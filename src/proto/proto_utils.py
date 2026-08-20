from einops import rearrange
from einops import rearrange
import torch
import torch.nn as nn

def warm_only(model):
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.add_on_layers.parameters():
        p.requires_grad = True
    model.prototype_vectors.requires_grad = True
    for p in model.last_layer.parameters():
        p.requires_grad = False


def joint(model):
    for p in model.features.parameters():
        p.requires_grad = True
    for p in model.add_on_layers.parameters():
        p.requires_grad = True
    model.prototype_vectors.requires_grad = True
    for p in model.last_layer.parameters():
        p.requires_grad = False


def last_only(model, log=print):
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.add_on_layers.parameters():
        p.requires_grad = False
    model.prototype_vectors.requires_grad = False
    for p in model.last_layer.parameters():
        p.requires_grad = True


def list_of_distances(X, Y):
    return torch.sum((torch.unsqueeze(X, dim=2) - torch.unsqueeze(Y.t(), dim=0)) ** 2, dim=1)


class KLDLoss(nn.Module):
    def __init__(self, prototype_class_identity: torch.Tensor):
        super(KLDLoss, self).__init__()
        self.prototype_class_identity = prototype_class_identity

    def forward(self, prototype_distances: torch.Tensor, target_labels: torch.Tensor) -> torch.Tensor:
        # calculate KLD over class pixels between prototypes from same class

        prototype_distances = rearrange(prototype_distances, "b p h w -> b (h w) p")
        target_labels = rearrange(target_labels, "b h w -> b (h w)")

        kld_loss = []
        for img_i in range(target_labels.shape[0]):
            for cls_i in torch.unique(target_labels[img_i]).cpu().detach().numpy():
                cls_protos = (
                    torch.nonzero(self.prototype_class_identity[:, cls_i]).flatten().cpu().detach().numpy()
                )
                if len(cls_protos) == 0:
                    continue

                cls_mask = target_labels[img_i] == cls_i

                log_cls_activations = [
                                torch.masked_select(prototype_distances[img_i, :, i], cls_mask) for i in cls_protos
                            ]

                log_cls_activations = [torch.nn.functional.log_softmax(act, dim=0) for act in log_cls_activations]

                for i in range(len(cls_protos)):
                    if len(cls_protos) < 2 or len(log_cls_activations[0]) < 2:
                        # no distribution over given class
                        continue

                    log_p1_scores = log_cls_activations[i]
                    for j in range(i + 1, len(cls_protos)):
                        log_p2_scores = log_cls_activations[j]

                        # add kld1 and kld2 to make 'symmetrical kld'
                        kld1 = torch.nn.functional.kl_div(
                            log_p1_scores, log_p2_scores, log_target=True, reduction="sum"
                        )
                        kld2 = torch.nn.functional.kl_div(
                            log_p2_scores, log_p1_scores, log_target=True, reduction="sum"
                        )
                        kld = (kld1 + kld2) / 2.0
                        kld_loss.append(kld)

        if len(kld_loss) > 0:
            kld_loss = torch.stack(kld_loss)
            # to make 'loss' (lower == better) take exponent of the negative (maximum value is 1.0, for KLD == 0.0)
            kld_loss = torch.exp(-kld_loss)
            kld_loss = torch.mean(kld_loss)
        else:
            kld_loss = torch.tensor(0.0)

        return kld_loss
