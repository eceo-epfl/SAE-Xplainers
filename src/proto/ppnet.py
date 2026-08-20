"""
Pytorch Module for training prototype segmentation model from https://github.com/gmum/proto-segmentation.

NO Modifications.
"""

from typing import Optional
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F


class PPNet(nn.Module):
    def __init__(
        self,
        features,
        prototype_shape,
        num_classes,
        init_weights=True,
        prototype_activation_function="log",
    ):

        super(PPNet, self).__init__()
        self.epsilon = 1e-4

        self.prototype_vectors = nn.Parameter(torch.rand(tuple(prototype_shape)), requires_grad=True)
        self.prototype_activation_function = prototype_activation_function
        self.prototype_class_identity = torch.zeros(self.num_prototypes, num_classes)

        num_prototypes_per_class = self.num_prototypes // self.num_classes
        for i in range(self.num_classes):
            self.prototype_class_identity[i * num_prototypes_per_class : (i + 1) * num_prototypes_per_class, i] = 1

        assert self.num_prototypes % self.num_classes == 0

        self.num_prototypes_per_class = num_prototypes_per_class
        self.features = features
        self.add_on_layers = nn.Sequential(nn.Identity())
        self.ones = nn.Parameter(torch.ones(self.prototype_shape), requires_grad=False)
        self.last_layer = nn.Linear(self.num_prototypes, self.num_classes * (self.features.patch_size ** 2), bias=False)

        if init_weights:
            self._initialize_weights()

    @property
    def prototype_shape(self):
        return self.prototype_vectors.shape

    @property
    def num_prototypes(self):
        return self.prototype_vectors.shape[0]

    @property
    def num_classes(self):
        return self.prototype_class_identity.shape[1]

    def run_last_layer(self, prototype_activations):
        return self.last_layer(prototype_activations)

    def encode_features(self, x, lead_times, variables):
        """
        the feature input to prototype layer
        """
        embed_dim = self.features.lead_time_embed.out_features
        out_transformers = self.features.forward_encoder(x, lead_times, variables)  # B, L, D
        out_transformers = rearrange(out_transformers, "b (h w) c -> b c h w",
                          h=self.features.img_size[0] // self.features.patch_size,
                          w=self.features.img_size[1] // self.features.patch_size,
                          c=embed_dim,
        )
        out_transformers = self.add_on_layers(out_transformers)
        return out_transformers

    def _l2_convolution(self, x):
        """
        Apply normalized prototype vectors as L2-convolution filters on input x.

        For normalized vectors:
            ||x - p||² = 2 - 2<x,p>

        This stabilizes distances for high-dimensional ViT embeddings.
        """

        # Normalize features across channel dimension
        x = F.normalize(x, p=2, dim=1)

        # Normalize prototype vectors across channel dimension
        prototypes = F.normalize(
            self.prototype_vectors,
            p=2,
            dim=1
        )

        # ||x||² term
        x2 = x ** 2
        x2_patch_sum = F.conv2d(
            input=x2,
            weight=self.ones
        )

        # ||p||² term
        p2 = prototypes ** 2
        p2 = torch.sum(p2, dim=(1, 2, 3))

        # reshape to (num_prototypes, 1, 1)
        p2_reshape = p2.view(-1, 1, 1)

        # <x, p>
        xp = F.conv2d(
            input=x,
            weight=prototypes
        )

        # ||x-p||² = ||x||² - 2<x,p> + ||p||²
        intermediate_result = -2 * xp + p2_reshape

        distances = x2_patch_sum + intermediate_result

        # Numerical stability
        distances = torch.clamp(distances, min=0.0)

        return distances

    def _cosine_convolution(self, x):
        """
        Cosine similarity between features and prototypes.
        Assumes both are L2-normalized.
        """

        # Normalize features
        x = F.normalize(x, p=2, dim=1)

        # Normalize prototypes
        p = F.normalize(self.prototype_vectors, p=2, dim=1)

        # Cosine similarity via convolution
        similarities = F.conv2d(x, p) / 0.1

        # Convert similarity → distance-like score (optional)
        distances = 1 - similarities

        return distances

    def prototype_distances(self, x, lead_times, variables):
        """
        x is the raw input
        """
        features = self.encode_features(x, lead_times, variables)
        distances = self._cosine_convolution(features)
        return distances

    def distance_2_similarity(self, distances):
        if self.prototype_activation_function == "log":
            return torch.log((distances + 1) / (distances + self.epsilon))
        elif self.prototype_activation_function == "linear":
            return -distances
        else:
            return self.prototype_activation_function(distances)

    def forward(self, x, lead_times, variables, **kwargs):
        features = self.encode_features(x, lead_times, variables)
        return self.forward_from_features(features, **kwargs)

    def forward_with_features(self, x, lead_times, variables, **kwargs):
        features = self.encode_features(x, lead_times, variables)

        logits, distances = self.forward_from_features(features, **kwargs)
        return logits, distances, features

    def forward_from_features(self, features, return_activations=False):

        # distances.shape = (batch_size, num_prototypes, n_patches_cols, n_patches_rows)
        distances = self._cosine_convolution(features)
        # flatten to get predictions per patch
        batch_size, num_prototypes, n_patches_cols, n_patches_rows = distances.shape

        # shape: (batch_size, n_patches_cols, n_patches_rows, num_prototypes)
        dist_view = distances.permute(0, 2, 3, 1).contiguous()
        dist_view = dist_view.reshape(-1, num_prototypes)
        prototype_activations = self.distance_2_similarity(dist_view)

        logits = self.run_last_layer(prototype_activations)

        # shape: (batch_size, n_patches_cols, n_patches_rows, num_classes)
        logits = logits.reshape(batch_size, n_patches_cols, n_patches_rows, -1)
        prototype_activations = prototype_activations.reshape(batch_size, n_patches_cols, n_patches_rows, -1)

        logits = rearrange(logits, "b h w (c p1 p2) -> b c (h p1) (w p2)", # TODO: Maybe place c last
                          #h=self.img_size[0] // self.patch_size,
                          #w=self.img_size[1] // self.patch_size,
                          c=self.num_classes, p1=self.features.patch_size, p2=self.features.patch_size
        )
        prototype_activations = rearrange(prototype_activations, "b h w p -> b p h w") # TODO: Maybe place p last

        if return_activations:
            return logits, prototype_activations

        return logits, distances

    def push_forward(self, x, lead_times, variables):
        """this method is needed for the pushing operation"""
        self.features = self.encode_features(x, lead_times, variables)

        distances = self._cosine_convolution(self.features)
        return self.features, distances

    def prune_prototypes(self, prototypes_to_prune):
        """
        prototypes_to_prune: a list of indices each in
        [0, current number of prototypes - 1] that indicates the prototypes to
        be removed
        """

        raise NotImplementedError("Prototype pruning is not implemented yet.")
        prototypes_to_keep = list(sorted(set(range(self.num_prototypes)) - set(prototypes_to_prune)))

        self.prototype_vectors = nn.Parameter(self.prototype_vectors.data[prototypes_to_keep, ...], requires_grad=True)

        # self.prototype_shape = list(self.prototype_vectors.size())
        # self.num_prototypes = self.prototype_shape[0]

        # changing self.last_layer in place
        # changing in_features and out_features make sure the numbers are consistent
        self.last_layer.in_features = self.num_prototypes
        self.last_layer.out_features = self.num_classes
        self.last_layer.weight.data = self.last_layer.weight.data[:, prototypes_to_keep]

        # self.ones is nn.Parameter
        self.ones = nn.Parameter(self.ones.data[prototypes_to_keep, ...], requires_grad=False)
        # self.prototype_class_identity is torch tensor
        # so it does not need .data access for value update
        self.prototype_class_identity = self.prototype_class_identity[prototypes_to_keep, :]


    def set_last_layer_incorrect_connection(self, incorrect_strength):
        """
        the incorrect strength will be actual strength if -0.5 then input -0.5
        """
        incorrect_class_connection = incorrect_strength
        correct_class_connection = 1

        positive_one_weights_locations = torch.t(self.prototype_class_identity)
        negative_one_weights_locations = 1 - positive_one_weights_locations

        per_class_weights = (
            correct_class_connection   * positive_one_weights_locations
            + incorrect_class_connection * negative_one_weights_locations
        )

        tiled = per_class_weights.unsqueeze(1)
        tiled = tiled.expand(-1, self.features.patch_size ** 2, -1)
        tiled = tiled.reshape(self.num_classes * self.features.patch_size ** 2, -1)

        self.last_layer.weight.data.copy_(tiled)

    def _initialize_weights(self):
        for m in self.add_on_layers.modules():
            if isinstance(m, nn.Conv2d):
                # every init technique has an underscore _ in the name
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.set_last_layer_incorrect_connection(incorrect_strength=-0.5)
