import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import hydra
import joblib
import networkx as nx
import numpy as np
import pandas as pd
import pyrootutils
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import F1Score
from tqdm import tqdm

from src.absorption.absor_utils import (
    build_overlap_graph,
    extract_conditions,
    extract_rules,
    find_group_representatives,
    ruleset_distance_jaccard,
)
from src.model.sae_module import plSAE
from src.model.xplainer_utils import top_nn_sampling

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import utils

from src.absorption.probe_module import KSparseProbe, ProbeModule, _calc_pos_weights

log = utils.get_pylogger(__name__)


def get_base_var(var, valid_base_vars):
    for base in valid_base_vars:
        if var == base or var.startswith(base + "_"):
            return base
    raise KeyError(f"Cannot find base variable for {var}")


def construct_probes_dataset(
    group: Dict[str, Any],
    model_act_path: Union[os.PathLike, List[os.PathLike]],
    sae_act_path: Union[os.PathLike, List[os.PathLike]],
    coords_path: Union[os.PathLike, List[os.PathLike]],
    raw_data_path: Union[os.PathLike, List[os.PathLike]],
    seed: int = 42,
    size: int = 800,
    coords_shift: bool = False,
) -> Tuple[np.ndarray]:

    if isinstance(coords_path, str):
        coords_path = [coords_path]
    elif isinstance(coords_path, ListConfig):
        coords_path = OmegaConf.to_container(coords_path, resolve=True)

    if isinstance(sae_act_path, str):
        sae_act_path = [sae_act_path]
    elif isinstance(sae_act_path, ListConfig):
        sae_act_path = OmegaConf.to_container(sae_act_path, resolve=True)

    if isinstance(model_act_path, str):
        model_act_path = [model_act_path]
    elif isinstance(model_act_path, ListConfig):
        model_act_path = OmegaConf.to_container(model_act_path, resolve=True)

    if isinstance(raw_data_path, str):
        raw_data_path = [raw_data_path]
    elif isinstance(raw_data_path, ListConfig):
        raw_data_path = OmegaConf.to_container(raw_data_path, resolve=True)

    coords = np.concatenate([np.load(path) for path in coords_path], axis=0)
    raw_data = np.concatenate([np.load(path) for path in raw_data_path], axis=0)
    raw_data = np.moveaxis(raw_data, 1, -1)
    raw_data = raw_data.reshape(-1, raw_data.shape[-1])
    if coords_shift:  # ClimateNet has Degree [0, 360] small shift if there is any approximation in other dataset
        assert coords[:, 1].max() > 181, "Error Shifting Coords when not necessary"
        coords[:, 1] = ((coords[:, 1] + 180) % 360) - 180

        assert raw_data[:, 5].max() > 181, "Error Shifting Coords when not necessary"
        for k in range(5, raw_data.shape[1], 6):  # 6 variables in ClimateNet and the last each time is long
            raw_data[:, k] = ((raw_data[:, k] + 180) % 360) - 180

    tot_idx = []
    for code_id in group["nodes"]:
        c_codes = np.concatenate([np.load(path, mmap_mode="r")[:, code_id] for path in sae_act_path], axis=0)
        c_codes = c_codes.reshape(-1)
        log.info(f"Processing node {code_id}")
        log.info(np.sum(c_codes > 0))
        c_idx = top_nn_sampling(c_codes, coords, k=size, seed=seed, threshold=0.0)
        tot_idx.append(c_idx)

    tot_idx = np.unique(np.concatenate(tot_idx, axis=0))
    x_train = np.concatenate([np.load(path, mmap_mode="r") for path in model_act_path])[tot_idx]
    sae_x_train = np.concatenate([np.load(path, mmap_mode="r")[:, group["nodes"]] for path in sae_act_path], axis=0)
    sae_x_train = np.moveaxis(sae_x_train, 1, -1)
    sae_x_train = sae_x_train.reshape(-1, sae_x_train.shape[-1])
    sae_x_train = sae_x_train[tot_idx]

    raw_data = raw_data[tot_idx]
    rule_path = Path(group["rule_path"])
    rule_model = joblib.load(rule_path / f"white_box_concept_{group['main_node']}.pkl")
    y_train = rule_model.predict(raw_data)

    return x_train, sae_x_train, y_train.reshape(-1, 1)


def construct_groups(
    rules_path: os.PathLike,
    stats_path: os.PathLike,
    input_vars: List[str],
    base_vars: List[str],
    eps: float,
    eval_code_paths: List[os.PathLike],
    dict_rules_path: Dict[str, os.PathLike],
    cooc_th: float = 0.2,
    th_unmatched: int = 1,
) -> Tuple[List[Dict[str, Any]], float]:

    rules_df = pd.read_csv(rules_path, usecols=["concept_id", "rule_set", "complexity"])
    rules_df = rules_df[rules_df.concept_id != "mean"]
    rules_df.concept_id = rules_df.concept_id.astype(int)

    ### Extract STD Thresholds
    dict_mapping = {var: f"X{i}" for i, var in enumerate(input_vars)}
    with open(stats_path, "r") as f:
        stats_dict = json.load(f)

    dict_std = {dict_mapping[var]: stats_dict[f"{get_base_var(var, base_vars)}_std"] for var in input_vars}
    rules_df["conditions"] = rules_df["rule_set"].apply(extract_conditions)
    rules_df["rules"] = rules_df["rule_set"].apply(extract_rules)
    rules_df = rules_df[rules_df.conditions.str.len() > 0]

    pairs_df = rules_df[["concept_id", "rules"]].merge(
        rules_df[["concept_id", "rules"]], how="cross", suffixes=("_i", "_j")
    )
    pairs_df = pairs_df[pairs_df["concept_id_i"] < pairs_df["concept_id_j"]]
    pairs_df["unmatched"] = pairs_df.apply(
        lambda r: ruleset_distance_jaccard(r["rules_i"], r["rules_j"], eps=eps, dict_std=dict_std), axis=1
    )
    pairs_df["compatible"] = False
    pairs_df.loc[pairs_df["unmatched"].nsmallest(th_unmatched).index, "compatible"] = True

    ### Extract Groups
    compatible_pairs = pairs_df.query("compatible")
    nodes = set(
        map(int, np.concatenate([compatible_pairs["concept_id_i"].values, compatible_pairs["concept_id_j"].values]))
    )

    G = nx.Graph()
    G.add_nodes_from(nodes)
    edges = [(int(i), int(j)) for i, j in zip(compatible_pairs["concept_id_i"], compatible_pairs["concept_id_j"])]
    G.add_edges_from(edges)
    groups = list(nx.connected_components(G))
    log.info(f"Number of groups: {len(groups)}")

    group_extend = []
    count_cooc = 0

    # Metrics Could be Ratio of Co-Occurences among identified Groups and Average SAEBench Score among the group.
    for gid, group in enumerate(groups):
        group = set(map(int, group))
        nodes = list(group)
        group_codes = np.concatenate([np.load(path, mmap_mode="r")[:, nodes, :, :] for path in eval_code_paths], axis=0)
        group_codes = np.moveaxis(group_codes, 1, -1)
        group_codes = group_codes.reshape(-1, group_codes.shape[-1])
        code_pos = (group_codes > 0).astype(int)
        cooc = code_pos.T @ code_pos

        cooc_G = build_overlap_graph(cooc, th=cooc_th, contrib_th=cooc_th / 4)
        subgroups = list(nx.connected_components(cooc_G))
        if len(subgroups) == 0:
            log.info(f"Group {group} - No overlapping concepts found with cooc_th={cooc_th}")
            continue

        count_cooc += 1
        representatives = find_group_representatives(cooc_G, cooc)
        for sgid, subgroup in enumerate(subgroups):
            subgroup = set(map(int, subgroup))
            subgroup = [nodes[idx] for idx in subgroup]

            log.info(f"Group {group} - Subgroup {subgroup} and representative {nodes[int(representatives[sgid])]}")

            complexity = rules_df[rules_df.concept_id == nodes[int(representatives[sgid])]].complexity.values[0]

            group_extend.append(
                {
                    "group_id": f"{gid}_{sgid}",
                    "size": len(subgroup),
                    "nodes": subgroup,
                    "main_node": nodes[int(representatives[sgid])],
                    "main_complexity": complexity,
                    "rule_path": dict_rules_path[complexity],
                }
            )

    return group_extend, count_cooc / len(groups)


def run_eval(cfg: DictConfig):

    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    ### Placeholder
    if cfg.use_train_groups:
        groups, ratio_cooc_score = construct_groups(
            cfg.rules_path,
            cfg.stats_path,
            cfg.input_vars,
            cfg.base_vars,
            cfg.eps,
            [cfg.sae_act_path] + cfg.eval_sae_act_path,
            cfg.comp_to_model,
            cooc_th=cfg.cooc_th,
            th_unmatched=cfg.th_unmatched,
        )
    else:
        groups, ratio_cooc_score = construct_groups(
            cfg.rules_path,
            cfg.stats_path,
            cfg.input_vars,
            cfg.base_vars,
            cfg.eps,
            cfg.eval_sae_act_path,
            cfg.comp_to_model,
            cooc_th=cfg.cooc_th,
            th_unmatched=cfg.th_unmatched,
        )

    output_dir = Path(cfg.paths.log_dir) / cfg.output_name
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "groups.json", "w") as f:
        json.dump(groups, f, indent=2)

    group_results: Dict[int, Dict[str, Any]] = defaultdict(dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ### Loading SAEs for Absorption Analysis
    log.info(f"Instantiating SAE <{cfg.sae._target_}> at {cfg.sae_ckpt_path}")
    sae: plSAE = hydra.utils.instantiate(cfg.sae)
    ckpt = torch.load(cfg.sae_ckpt_path, map_location=device)
    error = sae.load_state_dict(ckpt["state_dict"], strict=False)  # Change to strict=False because of dead tracker
    log.info(f"Errors when loading SAE {error}")
    sae = sae.to(device)
    sae.eval()

    for group in tqdm(groups, desc="Processing the selected Groups", total=len(groups)):

        ### Training GT Probe
        checkpoint_cb = ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            dirpath=output_dir / f"group_{group['group_id']}",
            filename="probe_epoch_{epoch:03d}",
        )

        log.info(f"Instantiating probe trainer")
        trainer = Trainer(
            min_epochs=cfg.min_epochs,
            max_epochs=cfg.max_epochs,
            accelerator="gpu",
            devices=1,
            deterministic=False,
            default_root_dir=output_dir / f"group_{group['group_id']}",
            callbacks=[checkpoint_cb],
            logger=False,
            enable_progress_bar=True,
        )

        num_probes = 1

        # Building Set
        if "_spa" in group["main_complexity"]:
            raw_data_path = cfg.raw_data_path["spatial"]
            eval_raw_data_path = cfg.eval_raw_data_path["spatial"]
        else:
            raw_data_path = cfg.raw_data_path["no_spatial"]
            eval_raw_data_path = cfg.eval_raw_data_path["no_spatial"]
        x_tot, sae_x_tot, y_tot = construct_probes_dataset(
            group,
            [cfg.model_act_path] + cfg.eval_model_act_path,
            [cfg.sae_act_path] + cfg.eval_sae_act_path,
            [cfg.coords_path] + cfg.eval_coords_path,
            [raw_data_path] + eval_raw_data_path,
            size=(cfg.eval_size // 2 + cfg.train_size // 2),
            coords_shift=cfg.coords_shift,
        )
        log.info(x_tot.shape, sae_x_tot.shape, y_tot.shape)

        if np.sum(y_tot) == 0 or np.sum(y_tot) == len(y_tot):
            log.info(f"For Group {group['group_id']}, GT Probe has only one class in the samples, skipping...")
            continue

        # Resampling Sets
        x_train, x_eval, sae_x_train, sae_x_eval, y_train, y_eval = train_test_split(
            x_tot, sae_x_tot, y_tot, test_size=0.2, random_state=cfg.seed, shuffle=True, stratify=y_tot.reshape(-1)
        )

        dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train).float())
        dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

        eval_dataset_probe = TensorDataset(torch.from_numpy(x_eval), torch.from_numpy(y_eval).float())
        eval_dataloader_probe = DataLoader(eval_dataset_probe, batch_size=cfg.eval_batch_size, shuffle=False)

        pos_weights = _calc_pos_weights(torch.from_numpy(y_train))
        probe = ProbeModule(
            input_dim=x_train.shape[-1], num_concepts=num_probes, pos_weights=pos_weights, **cfg.probe_params
        )
        trainer.fit(probe, train_dataloaders=dataloader, val_dataloaders=eval_dataloader_probe)
        ckpt_path = checkpoint_cb.best_model_path
        log.info(f"Using checkpoint: {ckpt_path}")
        probe = ProbeModule.load_from_checkpoint(ckpt_path)

        ### Train K-sparse Probes on the SAE Activations
        l1_dataset = TensorDataset(torch.from_numpy(sae_x_train), torch.from_numpy(y_train).float())
        l1_dataloader = DataLoader(l1_dataset, batch_size=cfg.l1_batch_size, shuffle=True)
        l1_eval_dataset = TensorDataset(torch.from_numpy(sae_x_eval), torch.from_numpy(y_eval).float())
        l1_eval_dataloader = DataLoader(l1_eval_dataset, batch_size=cfg.eval_batch_size, shuffle=False)
        l1_reg = lambda probe, _x, _y: cfg.l1_decay * probe.weights.abs().sum(dim=-1).mean()
        l1_probe = ProbeModule(
            input_dim=sae_x_train.shape[-1],
            num_concepts=num_probes,
            pos_weights=pos_weights,
            extra_loss_fn=l1_reg,
            **cfg.l1_probe_params,
        )

        checkpoint_cb = ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            dirpath=output_dir / f"group_{group['group_id']}",
            filename="l1_probe_epoch_{epoch:03d}",
        )
        log.info(f"Instantiating l1 probe trainer")
        l1_trainer = Trainer(
            min_epochs=cfg.min_epochs,
            max_epochs=cfg.max_epochs,
            accelerator="gpu",
            devices=1,
            deterministic=False,
            default_root_dir=output_dir / f"group_{group['group_id']}",
            callbacks=[checkpoint_cb],
            logger=False,
            enable_progress_bar=True,
        )
        l1_trainer.fit(l1_probe, train_dataloaders=l1_dataloader, val_dataloaders=l1_eval_dataloader)
        ckpt_path = checkpoint_cb.best_model_path
        log.info(f"Using L1 checkpoint: {ckpt_path}")
        l1_probe = ProbeModule.load_from_checkpoint(ckpt_path)

        ### Extract K-sparse Probes
        k_sparse_probe_dict = defaultdict()
        ks = list(range(1, len(group["nodes"]) + 1))
        with torch.no_grad():
            with tqdm(total=len(group["nodes"]), desc="training k-probes") as pbar:
                for k in ks:
                    # using topk and not abs() because we only want features that directly predict the label
                    sparse_feat_ids = l1_probe.probe.weights[0].topk(k).indices  # Only Binary Class
                    train_k_x = (
                        sae_x_train[:, sparse_feat_ids.detach().cpu().numpy()]
                        .astype(np.float32)
                        .reshape(sae_x_train.shape[0], -1)
                    )
                    # Use SKLearn here because it's much faster than torch if the data is small
                    sk_probe = LogisticRegression(max_iter=500, class_weight="balanced").fit(
                        train_k_x, y_train.ravel().astype(np.int64)
                    )
                    kprobe = KSparseProbe(
                        weight=torch.tensor(sk_probe.coef_[0]).float().to(device),
                        bias=torch.tensor(sk_probe.intercept_[0]).float().to(device),  # type: ignore
                        feature_ids=sparse_feat_ids,
                    )
                    k_sparse_probe_dict[k] = kprobe
                    pbar.update(1)

            ### Evaluate k-sparse probing scores | Custom Code as SAEBench hard to Interpret
            probe.to(device)
            probe.eval()
            eval_dataset = TensorDataset(
                torch.from_numpy(x_eval), torch.from_numpy(sae_x_eval), torch.from_numpy(y_eval)
            )  # Float not necessary here
            eval_dataloader = DataLoader(eval_dataset, batch_size=cfg.eval_batch_size, shuffle=False)

            eval_f1_k = {k: F1Score(task="binary", threshold=0.5) for k in k_sparse_probe_dict.keys()}
            tot_mask_pred = []
            for eval_act, eval_sae_act, eval_label in tqdm(
                eval_dataloader, total=len(eval_dataloader), desc="Computing K-sparse scores on Eval"
            ):
                eval_act = eval_act.to(device)
                eval_sae_act = eval_sae_act.to(device)
                probe_logits = probe.probe(eval_act).float().cpu()  # Should we apply the sigmoid ?
                probe_prob = torch.sigmoid(probe_logits)
                mask_pred = (probe_prob > 0.5) == eval_label
                tot_mask_pred.append(mask_pred.numpy())

                for k, k_probe in k_sparse_probe_dict.items():
                    k_probe_prob = torch.sigmoid(k_probe(eval_sae_act).float()).cpu()
                    eval_f1_k[k].update(k_probe_prob, eval_label)

        ### Extract Main Feature Splits
        best_k = None
        best_f1 = 0.0
        for k, f1_score in eval_f1_k.items():
            score = f1_score.compute()
            log.info(f"K={k} - F1 Score {score}")
            if score > best_f1 + cfg.th_f1:
                best_f1 = score
                best_k = k
            else:
                break
        log.info(best_k, best_f1)
        indices = k_sparse_probe_dict[best_k].feature_ids.cpu().numpy()
        best_ids = indices.tolist()
        best_feature_ids = [group["nodes"][i] for i in indices]
        other_ids = [i for i in range(len(group["nodes"])) if i not in indices]
        other_feature_ids = [ids for ids in group["nodes"] if ids not in best_feature_ids]

        if best_k == len(group["nodes"]):
            log.info(f"For Group {group['group_id']}, All features in Main")
            continue  # TODO: Should it be 0

        ### Filter Test Set on GT Probe being True
        tot_mask_pred = np.concatenate(tot_mask_pred, axis=0).reshape(-1)
        f_eval_act = x_eval[tot_mask_pred]
        f_eval_sae_act = sae_x_eval[tot_mask_pred]
        f_eval_label = y_eval[tot_mask_pred]

        if f_eval_act.shape[0] == 0:
            log.info(f"For Group {group['group_id']}, GT Probe has 0 correct samples")
            continue  # TODO: Should it be 0
        else:
            log.info(f"For Group {group['group_id']}, GT Probe has {f_eval_act.shape[0]} correct samples")

        ### Computing Key Vectors ofr EVAL Score
        norm_probe_weights = (
            (probe.probe.weights / torch.norm(probe.probe.weights, dim=-1, keepdim=True)).detach().cpu()
        )
        norm_probe_weights = norm_probe_weights.numpy()
        log.info(f"GT Probe Shape {norm_probe_weights.shape}")
        # norm_W_enc = sae.W_enc / torch.norm(sae.W_enc, dim=0, keepdim=True)
        norm_W_dec = (
            (
                sae.net.dictionary.get_dictionary()
                / torch.norm(sae.net.dictionary.get_dictionary(), dim=-1, keepdim=True)
            )
            .detach()
            .cpu()
        )
        norm_W_dec = norm_W_dec.numpy()
        log.info(f"W Dec Shape {norm_W_dec.shape}")
        main_norm_W_dec = norm_W_dec[best_feature_ids, :]
        other_norm_W_dec = norm_W_dec[other_feature_ids, :]
        probe_dec_cos = other_norm_W_dec @ norm_probe_weights.T
        pos_cos_idx = np.where(probe_dec_cos > 0)[0]
        if len(pos_cos_idx) == 0:
            log.info(f"For Group {group['group_id']}, Other Features have no Positive Cosine")
            group_results[group["group_id"]] = {
                "abs_score": 0.0,
            }
            continue
        other_norm_W_dec = other_norm_W_dec[pos_cos_idx, :]

        ### Filter on Threshold
        model_probe_proj = f_eval_act @ norm_probe_weights.T
        main_sae_probe_proj = (f_eval_sae_act[:, best_ids, None] * main_norm_W_dec[None, :, :]).sum(
            axis=1
        ) @ norm_probe_weights.T
        mask_main_proj = main_sae_probe_proj < model_probe_proj
        other_sae_probe_proj = (f_eval_sae_act[:, other_ids, None] * other_norm_W_dec[None, :, :]).sum(
            axis=1
        ) @ norm_probe_weights.T
        ratio_other_sae_probe_proj = other_sae_probe_proj / model_probe_proj
        mask_other_proj = ratio_other_sae_probe_proj > cfg.th_cos
        tot_mask_proj = (mask_main_proj & mask_other_proj).squeeze()

        f_eval_act = f_eval_act[tot_mask_proj, :]
        f_eval_sae_act = f_eval_sae_act[tot_mask_proj, :]
        f_eval_label = f_eval_label[tot_mask_proj, :]
        tot_zero_shape = x_eval.shape[0] - f_eval_act.shape[0]
        zero_scores = np.zeros((tot_zero_shape,))

        if f_eval_act.shape[0] == 0:
            log.info(f"For Group {group['group_id']}, Abs Score has 0 correct samples")
            group_results[group["group_id"]] = {
                "abs_score": 0.0,
            }
            continue  # TODO: Should it be 0
        else:
            log.info(f"For Group {group['group_id']}, Abs Score has {f_eval_act.shape[0]} correct samples")

        ### Compute Scores / The rest score is = in SAEBench for non-mask features
        abs_score_arr = other_sae_probe_proj[tot_mask_proj] / (
            main_sae_probe_proj[tot_mask_proj] + other_sae_probe_proj[tot_mask_proj] + 1e-8
        )
        abs_score = np.concatenate(
            [
                abs_score_arr.reshape(
                    -1,
                ),
                zero_scores,
            ]
        ).mean()

        group_results[group["group_id"]] = {
            "abs_score": float(abs_score),
        }

    if len(group_results) == 0:
        group_results["mean_abs_score"] = 0.0
    else:
        group_results["mean_abs_score"] = float(
            np.mean([v["abs_score"] for k, v in group_results.items() if k != "mean_abs_score"])
        )
    group_results["ratio_cooc_score"] = ratio_cooc_score
    with open(output_dir / "absorption-score.json", "w") as f:
        json.dump(group_results, f, indent=2)

    return group_results


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="absorption.yaml")
def main(cfg: DictConfig):
    run_eval(cfg)


if __name__ == "__main__":
    main()
