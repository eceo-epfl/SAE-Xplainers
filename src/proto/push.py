"""Computationally optimized code for the pushing mechanism at single-scale used for ADE and COCO"""
import time
from typing import Callable, Dict, List, Tuple


import numpy as np
from pytorch_lightning import LightningModule
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import Dataset


@torch.no_grad()
def compute_distances(
    model: LightningModule,
    sample: Dict[str, np.ndarray],
    num_classes: int,
    max_dist: float = 1e10,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the minimum distances for all prototypes to pixels assigned to the same class.

    Args:
        ppnet (PPNet): Input model to compute the distances.
        dataset (PatchClassificationDataset): Input dataset for target conversion.
        sample (Dict[str, np.ndarray]): Input sample containing image and target.
        num_classes (int): Number of classes for one hot encoding.
        max_dist (float, optional): Maximum distance to extract minimum. Defaults to 1e10.
        device (str, optional): Device for distance inferences. Defaults to "cpu".

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Minimum indices and values for all prototypes.
    """

    model.to(device)
    model.eval()
    x_local = torch.from_numpy(sample["x_local"]).unsqueeze(0).to(device)
    y_local = torch.from_numpy(sample["y_local"]).unsqueeze(0).to(device)

    variables = model.proto.features.default_vars
    predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * model.target_shift
    lead_times = model.hparams.hrs_each_step * predict_ranges / 100
    lead_times = lead_times.to(x_local.dtype)
    lead_times = lead_times.to(x_local.device)

        # Align Loss Processing with SeasFire Modules
    _, distances = model.proto.forward(x_local, lead_times, variables)

    target_tensor = F.interpolate(
            y_local.unsqueeze(1).float(),  # (32, 80, 80) -> (32, 1, 80, 80)
            size=(model.proto.features.img_size[0] // model.proto.features.patch_size, model.proto.features.img_size[1] // model.proto.features.patch_size),  # (20, 20)
            mode="nearest"
        ).squeeze(1).long()  # -> (32, 20, 20)

    class_identiy = model.proto.prototype_class_identity.T.clone().to(device)
    target_one_hot = F.one_hot(target_tensor, num_classes=num_classes).to(torch.float32)
    target_one_hot = torch.matmul(target_one_hot, class_identiy)
    target_one_hot = max_dist * (1 - target_one_hot.permute(0, 3, 1, 2))

    masked_distances = distances + target_one_hot
    masked_distances = masked_distances.flatten(-2, -1)

    return masked_distances.min(dim=-1).indices, masked_distances.min(dim=-1).values


def min_across_dataset(
    dataset: Dataset,
    model: LightningModule,
    num_classes: int,
    device: str = "cpu",
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Compute the minimum distances to all prototypes across all images.

    Args:
        dataset (Dataset): Input dataset to loop over all samples.
        ppnet (PPNet): Input model to compute all distances.
        num_classes (int): Number of classes.
        device (str, optional): Device for distance inference. Defaults to "cpu".

    Returns:
        Tuple[torch.Tensor, List[torch.Tensor]]: Return the image ids with the pixel ids for the minimum for all prototypes across the dataset.
    """

    list_idx = []
    list_dist = []
    for _, sample in tqdm(enumerate(dataset), desc="Computing Minimums on all Train", total=len(dataset)):

        idx, dist = compute_distances(
            model, sample, num_classes=num_classes, device=device
        )
        list_dist.append(dist)
        list_idx.append(idx)

    tot_dist = torch.concat(list_dist, dim=0)

    return tot_dist.argmin(dim=0), list_idx


@torch.no_grad()
def global_min(
    proto_min_dist: torch.Tensor,
    list_min_patch: List[torch.Tensor],
    dataset: Dataset,
    model: LightningModule,
    device: str = "cpu",
) -> List[torch.Tensor]:
    """Compute the closest patches encoded features for all prototypes.

    Args:
        proto_min_dist (torch.Tensor): Image Ids of the minimum distance for each prototype.
        list_min_patch (List[torch.Tensor]): List of ids for the minimum patch per image to each prototype.
        dataset (Dataset): Input dataset to get the image path.
        ppnet (PPNet): Input model to compute the feature mapp.
        device (str, optional): Device for inference. Defaults to "cpu".

    Returns:
        List[torch.Tensor]: List of encoded features for each prototype closest prototypes.
    """

    model.to(device)
    global_min_fmap_patches = []

    for p in tqdm(range(model.proto.num_prototypes), desc="Computing Minimums on all Prototypes", total=model.proto.num_prototypes):

        sample = dataset[proto_min_dist[p]]
        x_local = torch.from_numpy(sample["x_local"]).unsqueeze(0).to(device)
        variables = model.proto.features.default_vars
        predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * model.target_shift
        lead_times = model.hparams.hrs_each_step * predict_ranges / 100
        lead_times = lead_times.to(x_local.dtype)
        lead_times = lead_times.to(x_local.device)

        features = model.proto.encode_features(x_local, lead_times, variables)

        flattened_index = list_min_patch[proto_min_dist[p]][:, p].item()
        i = flattened_index // features.shape[-1]
        j = flattened_index % features.shape[-1]

        global_min_fmap_patches.append(
            features[0, :, i : i + 1, j : j + 1].detach().cpu().numpy()
        )

    return global_min_fmap_patches


def push_prototypes(
    dataset: Dataset,
    prototype_network_parallel: LightningModule,
    log: Callable = print,
    device: str = "cpu",
):
    """Wrapper function to compute the prototypes.

    Args:
        dataset (Dataset): Dataset for the extraction of samples.
        prototype_network_parallel (PPNet): Model with prototypes.
        log (callable): Function for logging. Defaults to print.
        prototype_activation_function_in_numpy (callable, optional): Function for the activations. Defaults to None.
        device (str, optional): Device for inference. Defaults to "cpu".
    """

    if hasattr(prototype_network_parallel, "module"):
        prototype_network_parallel = prototype_network_parallel.module

    prototype_network_parallel.eval()
    log("\tpush")

    start = time.time()
    prototype_shape = prototype_network_parallel.proto.prototype_shape
    num_classes = prototype_network_parallel.proto.num_classes

    log("Computing minimum distances between prototypes and images...")
    proto_min_dist, tot_list_idx = min_across_dataset(
        dataset, prototype_network_parallel, num_classes, device=device
    )

    log("Computing global minimum for all prototypes...")
    global_min_fmap_patches = global_min(
        proto_min_dist, tot_list_idx, dataset, prototype_network_parallel, device=device
    )

    log("\tExecuting push ...")
    prototype_update = np.reshape(global_min_fmap_patches, tuple(prototype_shape))
    prototype_network_parallel.proto.prototype_vectors.data.copy_(torch.tensor(prototype_update, dtype=torch.float32).to(device))

    end = time.time()
    log("\tpush time: \t{0}".format(end - start))
