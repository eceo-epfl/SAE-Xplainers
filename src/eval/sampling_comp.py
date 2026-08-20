import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import hydra
import numpy as np
import pandas as pd
import pyrootutils
from omegaconf import DictConfig

from src.absorption.absor_utils import extract_rules, ruleset_distance_jaccard
from src.absorption.train_score import get_base_var
from src.eval.fire_conds import compute_top_fire_concepts, filter_rules, load_codes

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


def load_runs(cfg: DictConfig) -> List[pd.DataFrame]:

    dfs = []

    for i, run in enumerate(cfg.runs):
        df = pd.read_json(Path(run) / "concept_metrics.json")
        df = df[df.concept_id != "mean"]
        df["seed"] = i
        dfs.append(df)

    return dfs


def build_dict_std(cfg: DictConfig) -> Dict[str, float]:

    with open(cfg.stats_path, "r") as f:
        stats_dict = json.load(f)

    mapping = {var: f"X{i}" for i, var in enumerate(cfg.input_vars)}

    dict_std = {mapping[var]: stats_dict[f"{get_base_var(var, cfg.base_vars)}_std"] for var in cfg.input_vars}

    return dict_std


def loc_percentage(dfs: List[pd.DataFrame]) -> List[float]:

    percentages = []

    for df in dfs:
        exploded = df.assign(lst_rule_sets=df.rule_set.str.split("\n")).explode("lst_rule_sets")
        score = (exploded.lst_rule_sets.str.contains("X12") | exploded.lst_rule_sets.str.contains("X13")).mean()
        percentages.append(score)

    return percentages


def build_pair(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    return df1[["concept_id", "rule_set"]].merge(df2[["concept_id", "rule_set"]], on="concept_id")


def stability_scores(dfs: List[pd.DataFrame], eps: float, dict_std: Dict[str, float]) -> List[float]:

    jac_scores = []

    for i, j in combinations(range(len(dfs)), 2):
        pair_df = build_pair(dfs[i], dfs[j])
        pair_df = pair_df.copy()

        pair_df["rules_x"] = pair_df.rule_set_x.apply(extract_rules)
        pair_df["rules_y"] = pair_df.rule_set_y.apply(extract_rules)

        pair_df["jac_dist"] = pair_df.apply(
            lambda r: ruleset_distance_jaccard(
                r.rules_x,
                r.rules_y,
                eps=eps,
                dict_std=dict_std,
            ),
            axis=1,
        )
        jac_scores.append(pair_df.jac_dist.mean())

    return jac_scores


def cond_scores(dfs: List[pd.DataFrame], top_ids: np.ndarray, patterns: Dict[str, str]) -> List[int]:

    cond_scores = []

    for df in dfs:
        filtered = filter_rules(
            df,
            top_ids,
            patterns,
        )
        cond_scores.append(filtered.shape[0])

    return cond_scores


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="sampling_comp.yaml")
def main(cfg):

    codes, labels = load_codes(cfg.test_data.codes, cfg.test_data.labels)
    top_ids = compute_top_fire_concepts(codes, labels, cfg.top_k)
    dict_std = build_dict_std(cfg)

    dfs = load_runs(cfg)

    c_scores = cond_scores(dfs=dfs, top_ids=top_ids, patterns=cfg.patterns)
    p_scores = loc_percentage(dfs=dfs)
    s_scores = stability_scores(dfs=dfs, eps=cfg.eps, dict_std=dict_std)

    print(f"True Cond: {np.mean(c_scores):.3f} ± {np.std(c_scores):.3f}")
    print(f"Lat/Lon: {np.mean(p_scores):.3f} ± {np.std(p_scores):.3f}")
    print(f"Stability Jaccard: {np.mean(s_scores):.3f} ± {np.std(s_scores):.3f}")


if __name__ == "__main__":
    main()
