import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import joblib
import numpy as np
import pandas as pd
import pyrootutils
import pytorch_lightning as pl
import torch
import torch.nn as nn
import wandb
from hydra.core.hydra_config import HydraConfig
from joblib import load
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningDataModule, LightningModule
from sklearn import metrics, tree
from sklearn.utils import shuffle
from tqdm import tqdm

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import utils

from src.model.sae_module import plSAE
from src.model.xplainer_utils import (
    average_tree_path_length,
    hungarian_rule_set_distance,
    jaccard_distance,
    rule_edit_distance,
    rule_to_tuple_set,
    split_indices,
    top_nn_sampling,
    top_random_sampling,
)
from src.proto.process_proto_utils import save_codes_raw_to_npy
from src.train.process_utils import stratified_sample_by_distribution

log = utils.get_pylogger(__name__)


def process_concept(
    concept_id: int,
    cfg: DictConfig,
    out_path: Path,
    data_train: np.ndarray,
    data_val: np.ndarray,
    data_test: np.ndarray,
    resample_idx: Optional[Tuple[List[int]]] = None,
) -> Optional[Dict[str, Any]]:
    concept_metrics = {"concept_id": str(concept_id)}

    # Load concept codes Train
    codes_train = np.load(cfg.get("train_codes_path"), mmap_mode="r")
    y_train = codes_train[:, concept_id]
    y_train = y_train.reshape(-1)  # TODO: Reshape

    # Load concept codes Val
    if cfg.get("ignore_val", False):
        codes_test = np.load(cfg.get("test_codes_path"), mmap_mode="r")
        y_test = codes_test[:, concept_id]
        y_test = y_test.reshape(-1)

        y_eval = y_test
        data_eval = data_test

    else:
        codes_val = np.load(cfg.get("val_codes_path"), mmap_mode="r")
        y_val = codes_val[:, concept_id]
        y_val = y_val.reshape(-1)

        # Load concept codes Test
        codes_test = np.load(cfg.get("test_codes_path"), mmap_mode="r")
        y_test = codes_test[:, concept_id]
        y_test = y_test.reshape(-1)

        y_eval = np.concatenate([y_val, y_test], axis=0)
        data_eval = np.concatenate([data_val, data_test], axis=0)

    threshold = 0 if cfg.get("percentile", None) is None else np.percentile(y_train, cfg.get("percentile"))

    if resample_idx is not None:
        y_train_s = np.concatenate([y[s_idx] for y, s_idx in zip([y_train, y_eval], resample_idx[0])])
        data_train_s = np.concatenate([data[s_idx] for data, s_idx in zip([data_train, data_eval], resample_idx[0])])
        y_eval_s = np.concatenate([y[s_idx] for y, s_idx in zip([y_train, y_eval], resample_idx[1])])
        data_eval_s = np.concatenate([data[s_idx] for data, s_idx in zip([data_train, data_eval], resample_idx[1])])

        y_train = y_train_s
        y_eval = y_eval_s
        data_train = data_train_s
        data_eval = data_eval_s

    if np.sum(y_train > threshold) < cfg.get("min_pos_samples_train", 160) or np.sum(y_eval > threshold) < cfg.get(
        "min_pos_samples_eval", 20
    ):
        return None

    # Train does no need to me as constrained as Eval
    if cfg.get("sampling") == "top-random":
        train_idx = top_random_sampling(
            y_train, k=int(cfg.get("min_pos_samples_train", 160) / 2), seed=cfg.get("seed"), threshold=threshold
        )
        eval_idx = top_random_sampling(
            y_eval, k=int(cfg.get("min_pos_samples_eval", 20) / 2), seed=cfg.get("seed"), threshold=threshold
        )
    elif cfg.get("sampling") == "top-nn":
        train_coords = np.load(cfg.get("train_coords_path"))
        if cfg.get("ignore_val", False):
            test_coords = np.load(cfg.get("test_coords_path"))
            eval_coords = test_coords
        else:
            val_coords = np.load(cfg.get("val_coords_path"))
            test_coords = np.load(cfg.get("test_coords_path"))
            eval_coords = np.concatenate([val_coords, test_coords], axis=0)

        if cfg.get(
            "coords_shift", False
        ):  # ClimateNet has Degree [0, 360] small shift if there is any approximation in other dataset
            assert (
                eval_coords[:, 1].max() > 181 and train_coords[:, 1].max() > 181
            ), "Error Shifting Coords when not necessary"
            train_coords[:, 1] = ((train_coords[:, 1] + 180) % 360) - 180
            eval_coords[:, 1] = ((eval_coords[:, 1] + 180) % 360) - 180

        if resample_idx is not None:
            train_coords_s = np.concatenate(
                [coord[s_idx] for coord, s_idx in zip([train_coords, eval_coords], resample_idx[0])]
            )
            eval_coords_s = np.concatenate(
                [coord[s_idx] for coord, s_idx in zip([train_coords, eval_coords], resample_idx[1])]
            )
            train_coords = train_coords_s
            eval_coords = eval_coords_s

        train_idx = top_nn_sampling(
            y_train,
            train_coords,
            k=int(cfg.get("min_pos_samples_train", 160) / 2),
            seed=cfg.get("seed"),
            threshold=threshold,
        )
        eval_idx = top_nn_sampling(
            y_eval,
            eval_coords,
            k=int(cfg.get("min_pos_samples_eval", 20) / 2),
            seed=cfg.get("seed"),
            threshold=threshold,
        )

    X_train = data_train[train_idx]
    y_train = y_train[train_idx]
    X_eval = data_eval[eval_idx]
    y_eval = y_eval[eval_idx]

    # Binarize
    y_train = (y_train > threshold).astype(int)
    y_eval = (y_eval > threshold).astype(int)

    X_train, y_train = shuffle(X_train, y_train, random_state=cfg.get("seed"))

    white_box = hydra.utils.instantiate(cfg.white_box)
    white_box.fit(X_train, y_train)
    y_train_pred = white_box.predict(X_train)
    y_train_prob = white_box.predict_proba(X_train)[:, 1]

    y_eval_pred = white_box.predict(X_eval)
    y_eval_prob = white_box.predict_proba(X_eval)[:, 1]

    acc_train = metrics.accuracy_score(y_train, y_train_pred)
    acc_val = metrics.accuracy_score(y_eval, y_eval_pred)
    f1_train = metrics.f1_score(y_train, y_train_pred)
    f1_val = metrics.f1_score(y_eval, y_eval_pred)
    precision_train = metrics.precision_score(y_train, y_train_pred)
    precision_val = metrics.precision_score(y_eval, y_eval_pred)
    recall_train = metrics.recall_score(y_train, y_train_pred)
    recall_val = metrics.recall_score(y_eval, y_eval_pred)

    pr_train = metrics.average_precision_score(y_train, y_train_prob)
    pr_val = metrics.average_precision_score(y_eval, y_eval_prob)

    # Extract rules
    if hasattr(white_box, "rules_"):
        rules = white_box.rules_
    elif hasattr(white_box, "rule_list_"):
        rules = white_box.rule_list_
    elif hasattr(white_box, "estimator_") and hasattr(white_box.estimator_, "tree_"):
        rules = white_box.estimator_.tree_
    else:
        raise AttributeError("The white-box model does not have rules_ or rule_list_ attribute.")

    if isinstance(rules, tree._tree.Tree):
        num_rules = rules.n_leaves
        avg_rule_length = average_tree_path_length(rules)
        n_feats = 0
    else:
        num_rules = len(rules)
        rule_lengths = []
        rule_feats = []
        rule_txt = ""

        # Maybe only work with Skopes
        total_weight = sum([precision for (_, (precision, _, _)) in white_box.rules_without_feature_names_])
        df_train = pd.DataFrame(
            X_train, columns=[col.replace("_", "") for col in white_box.feature_placeholders]
        )  # Check feature naming when specified

        for r in rules:

            if hasattr(r, "terms"):
                rule_lengths.append(len(r.terms))

                # Number of Features only implemented for Skopes
                feats = [keys[0] for keys, _ in r.agg_dict.items()]
                rule_feats.extend(feats)

                covered_idx = df_train.query(r.rule).index
                coverage = len(covered_idx) / len(df_train)

                # Extract rule as txt
                rule_txt += f"{r}"
                rule_txt += f" Rule Weight: {r.args[0] / total_weight}, Rule Coverage: {coverage}\n"

            else:
                rule_lengths.append(1)  # Greedy Rule List

        n_feats = np.unique(np.array(rule_feats)).shape[0] if len(rule_feats) > 0 else 0
        avg_rule_length = np.mean(rule_lengths) if len(rule_lengths) > 0 else 0

    concept_metrics.update(
        {
            "acc_train": acc_train,
            "acc_val": acc_val,
            "f1_train": f1_train,
            "f1_val": f1_val,
            "precision_train": precision_train,
            "precision_val": precision_val,
            "recall_train": recall_train,
            "recall_val": recall_val,
            "pr_train": pr_train,
            "pr_val": pr_val,
            "num_rules": int(num_rules),
            "avg_rule_length": float(avg_rule_length),
            "num_features": int(n_feats),
            "rule_set": rule_txt,
        }
    )

    # Save model
    model_path = out_path / f"white_box_concept_{concept_id}.pkl"
    joblib.dump(white_box, model_path)
    return concept_metrics


def train(cfg: DictConfig):
    """Training Script for SAE training [with black-box model inference prior]

    Args:
        cfg (DictConfig): Configuration composed by Hydra.
    """

    if not HydraConfig.initialized():
        HydraConfig.instance().clear()
        HydraConfig().set_config(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    if cfg.get("sae", None) is not None:
        log.info(f"Instantiating SAE <{cfg.sae._target_}> at {cfg.sae_ckpt_path}")
        sae: plSAE = hydra.utils.instantiate(cfg.sae)
        ckpt = torch.load(cfg.sae_ckpt_path, map_location=device)
        error = sae.load_state_dict(ckpt["state_dict"], strict=False)  # Change to strict=False because of dead tracker
        print(error)
        sae = sae.to(device)
        sae.eval()
    else:
        log.info("Neurons Baseline: NO SAE Instantiated")
        sae = None

    log.info(f"Instantiating Backbone <{cfg.model.proto.features._target_}>")
    net: nn.Module = hydra.utils.instantiate(cfg.model.proto.features)

    log.info(f"Instantiating Backbone <{cfg.model.proto._target_}>")
    proto: nn.Module = hydra.utils.instantiate(cfg.model.proto, features=net)

    log.info(f"Loading Trained Model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model, proto=proto)
    if cfg.get("ckpt_path_proto"):
        log.info(f"Loading proto weights from <{cfg.ckpt_path_proto}>")
        ckpt = torch.load(cfg.ckpt_path_proto, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        # No optimizer/scheduler/epoch state restored — fresh start for new phase
    model.set_target_shift(cfg.target_shift)
    model.eval()
    model = model.to(device)

    wandb_params = OmegaConf.to_container(cfg.get("logger").get("wandb"), resolve=True)
    del wandb_params["_target_"]
    del wandb_params["log_model"]
    del wandb_params["prefix"]
    wandb_params["dir"] = wandb_params.pop("save_dir")
    wandb_params["mode"] = "online" if wandb_params.pop("offline", False) is False else "offline"
    wandb.init(**wandb_params)

    # Compute Activations
    if cfg.get("mode_data") == "disk":
        for path, path_raw, stage in zip(
            [cfg.get("train_codes_path"), cfg.get("val_codes_path"), cfg.get("test_codes_path")],
            [cfg.get("train_raw_path"), cfg.get("val_raw_path"), cfg.get("test_raw_path")],
            ["train", "val", "test"],
        ):
            datamodule._has_setup = False
            if path is not None and not os.path.exists(path) or not os.path.exists(path_raw):
                flag_code = True if not os.path.exists(path) else False
                flag_raw = True if not os.path.exists(path_raw) else False
                flag_down = True if "down" in path_raw else False
                path = path.replace("-codes.npy", "")
                if not datamodule._has_setup:
                    datamodule.setup()  # This step load the WHOLE model in RAM
                    datamodule._has_setup = True

                if stage == "train":
                    dataloader = datamodule.train_dataloader(shuffle=False)
                elif stage == "val":
                    dataloader = datamodule.val_dataloader(shuffle=False)
                else:
                    dataloader = datamodule.test_dataloader()
                log.info(f"Saving Codes & RAW for stage {stage} at {path}")
                save_codes_raw_to_npy(
                    model,
                    sae,
                    dataloader,
                    path,
                    spatial_mode=cfg.get("spatial_mode", None),
                    flag_code=flag_code,
                    flag_down=flag_down,
                    flag_raw=flag_raw,
                    min_nan=cfg.get("min_nan"),
                    zoom_factor=cfg.get("zoom_factor"),
                )

    else:
        raise NotImplementedError("Only disk mode is implemented for data handling.")

    # For Saving Outputs
    out_path = Path(cfg.paths.output_dir)

    if cfg.get("mode_split") == "train-val-test":

        # Load data
        data_train = np.load(cfg.get("train_raw_path"))
        data_train = np.moveaxis(data_train, 1, -1)
        data_train = data_train.reshape(-1, data_train.shape[-1])

        data_val = np.load(cfg.get("val_raw_path"))
        data_val = np.moveaxis(data_val, 1, -1)
        data_val = data_val.reshape(-1, data_val.shape[-1])

        data_test = np.load(cfg.get("test_raw_path"))
        data_test = np.moveaxis(data_test, 1, -1)
        data_test = data_test.reshape(-1, data_test.shape[-1])

        resample_idx = split_indices(
            data_train.shape[0],
            data_test.shape[0] if cfg.get("ignore_val", False) else data_val.shape[0] + data_test.shape[0],
            seed=cfg.seed,
        )

        if cfg.get("coords_shift", False):
            assert (
                data_train[:, 5].max() > 181 and data_val[:, 5].max() > 181 and data_test[:, 5].max() > 181
            ), "Error Shifting Coords when not necessary"
            for k in range(5, data_train.shape[1], 6):  # 6 variables in ClimateNet and the last each time is long
                data_train[:, k] = ((data_train[:, k] + 180) % 360) - 180
                data_val[:, k] = ((data_val[:, k] + 180) % 360) - 180
                data_test[:, k] = ((data_test[:, k] + 180) % 360) - 180

        all_metrics = []

        if cfg.get("sample_concept_ids", False):
            with open(cfg.mean_codes_path, "r") as json_file:
                mean_codes = json.load(json_file)

            mean_pos_activation = np.array([mean["pos"] for mean in mean_codes])
            mean_neg_activation = np.array([mean["neg"] for mean in mean_codes])
            concept_list = np.array([mean["concept_id"] for mean in mean_codes])

            idx_pos = stratified_sample_by_distribution(
                mean_pos_activation, sample_size=cfg.get("sample_size", 0.05), n_bins=100, random_state=cfg.seed
            )
            idx_neg = stratified_sample_by_distribution(
                mean_neg_activation, sample_size=cfg.get("sample_size", 0.05), n_bins=100, random_state=cfg.seed
            )
            idx_tot = np.unique(np.concatenate([idx_pos, idx_neg]))
            all_concept_ids = concept_list[idx_tot]

        elif cfg.get("code_ids") is not None:
            all_concept_ids = cfg.get("code_ids")
        else:
            nb_concepts = cfg.get("nb_concepts")
            if nb_concepts is None:
                nb_concepts = cfg.model.net.get("embed_dim")
            all_concept_ids = list(range(nb_concepts))

        if cfg.get("max_workers", 10) == 1:
            for concept_id in tqdm(all_concept_ids, total=len(all_concept_ids), desc="Processing Concepts"):
                result = process_concept(
                    concept_id, cfg, out_path, data_train, data_val, data_test, resample_idx=resample_idx
                )
                if result is not None:
                    all_metrics.append(result)
        else:
            with ProcessPoolExecutor(max_workers=cfg.get("max_workers", 10)) as executor:
                futures = [
                    executor.submit(
                        process_concept,
                        concept_id,
                        cfg,
                        out_path,
                        data_train,
                        data_val,
                        data_test,
                        resample_idx=resample_idx,
                    )
                    for concept_id in all_concept_ids
                ]
                for future in tqdm(as_completed(futures), total=len(futures)):
                    result = future.result()
                    if result is not None:
                        all_metrics.append(result)

        cls = hydra.utils.get_class(cfg.white_box._target_)
        if "SkopeRules" in cls.__name__:
            # Extract all rule sets across models
            tot_rule_set = []
            for model_path in tqdm(out_path.rglob("*.pkl"), total=len(list(out_path.rglob("*.pkl")))):

                # Loading model and Total weight rules
                model = load(model_path)

                rule_set = []
                for r in model.rules_:
                    rule = rule_to_tuple_set(r)
                    rule_set.append(rule)

                tot_rule_set.append(rule_set)

            # Compute Avg Jaccard Distance between Rule Sets
            N = len(tot_rule_set)
            dist_matrix = np.zeros((N, N))

            for i in tqdm(range(N), total=N):
                for j in range(N):
                    dist_matrix[i, j] = hungarian_rule_set_distance(tot_rule_set[i], tot_rule_set[j], jaccard_distance)

            dist_matrix = dist_matrix + np.diag(np.full(N, np.inf))
            jac_dist = np.nanmean(np.nanmin(dist_matrix, axis=0))

            # Compute Avg Edit Distance
            dist_matrix = np.zeros((N, N))

            for i in tqdm(range(N), total=N):
                for j in range(N):
                    dist_matrix[i, j] = hungarian_rule_set_distance(
                        tot_rule_set[i], tot_rule_set[j], rule_edit_distance, "sum"
                    )

            dist_matrix = dist_matrix + np.diag(np.full(N, np.inf))
            r_edit_dist = np.nanmean(np.nanmin(dist_matrix, axis=0))

        else:
            jac_dist = 0.0
            r_edit_dist = 0.0

        # Save all metrics
        if all_metrics:
            keys = [k for k in all_metrics[0] if k != "concept_id"]
            avg_metrics = {"concept_id": "mean"}
            for key in keys:
                if key != "rule_set":
                    values = [m[key] for m in all_metrics if key in m]
                    avg_metrics[key] = float(np.mean(values))

            avg_metrics["jaccard_dist"] = jac_dist
            avg_metrics["rule_edit_dist"] = r_edit_dist

            all_metrics.append(avg_metrics)
            metrics_path = out_path / "concept_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(all_metrics, f, indent=2)

            df_metrics = pd.DataFrame(all_metrics)
            wandb_table = wandb.Table(dataframe=df_metrics)
            wandb.log({"stats": wandb_table})

    elif cfg.get("mode_split") == "k-fold":
        raise NotImplementedError("k-fold split not implemented yet.")
    else:
        raise NotImplementedError("Only train-val-test split is implemented.")


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="train_post_adapt.yaml")
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()
