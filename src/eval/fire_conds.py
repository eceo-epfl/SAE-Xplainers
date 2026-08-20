from typing import Dict, List, Tuple

import hydra
import numpy as np
import pandas as pd
import pyrootutils
from omegaconf import DictConfig

from src.absorption.absor_utils import extract_rules

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


def load_codes(code_path: str, label_path: str) -> Tuple[np.ndarray, np.ndarray]:

    codes = np.load(code_path)
    labels = np.load(label_path)

    codes = np.moveaxis(codes, 1, -1)
    codes = codes.reshape(-1, codes.shape[-1])

    return codes, labels


def compute_top_fire_concepts(
    codes: np.ndarray,
    labels: np.ndarray,
    top_k: int,
) -> np.ndarray:

    fire = np.abs(codes[labels == 1])
    no_fire = np.abs(codes[labels != 1])

    fire_sum = fire.sum(0)
    no_fire_sum = no_fire.sum(0)

    ratio = fire_sum / (fire_sum + no_fire_sum + 1e-12)

    return np.argsort(ratio)[-top_k:]


def extract_proto_ids(n_proto: int) -> np.ndarray:
    return np.arange(n_proto // 2, n_proto, 1)


def matches_patterns(ruleset: List[List[str]], patterns: Dict[str, str]):

    return any(
        cond["feature"] == feat and cond["op"] == op for rule in ruleset for cond in rule for feat, op in patterns
    )


def filter_rules(df: pd.DataFrame, selected_ids: np.ndarray, patterns: Dict[str, str]):

    df = df.copy()

    df["rules"] = df.rule_set.apply(extract_rules)

    df = df[df.concept_id.astype(int).isin(selected_ids)]

    assert df.shape[0] == 100, f"Please Increase Top-K as only {df.shape[0]} features have rules."

    mask = df.rules.apply(
        matches_patterns,
        patterns=patterns,
    )

    return df[mask]


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="fire_conds.yaml")
def main(cfg: DictConfig):

    rule_tables = pd.read_csv(cfg.path_rules)
    codes, labels = load_codes(cfg.test_data.codes, cfg.test_data.labels)

    if cfg.is_proto:
        top_ids = extract_proto_ids(cfg.n_proto)
    else:
        top_ids = compute_top_fire_concepts(codes, labels, cfg.top_k)

    filtered = filter_rules(
        rule_tables,
        top_ids,
        cfg.patterns,
    )

    inv_filtered = filter_rules(
        rule_tables,
        top_ids,
        cfg.inv_patterns,
    )

    print("Number of Top-100 Rules corresponding to True Patterns", filtered.shape[0])
    print("Number of Top-100 Rules corresponding to Inverse Patterns", inv_filtered.shape[0])


if __name__ == "__main__":
    main()
