import json
from pathlib import Path
from typing import Any, Dict, List

import hydra
import pandas as pd
import pyrootutils
from omegaconf import DictConfig

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


COMPLEXITY_ORDER = ["low", "low_spa", "mid", "mid_spa", "high", "high_spa"]
COMPLEXITY_RANK = {name: i for i, name in enumerate(COMPLEXITY_ORDER)}


def select_with_threshold(group: pd.DataFrame, threshold: float) -> pd.Series:

    group = group.sort_values("complexity_rank")
    best = group.iloc[0]
    best_acc = best.acc_train

    for _, row in group.iloc[1:].iterrows():
        if row.acc_train >= best_acc + threshold:
            best = row
            best_acc = row.acc_train
    return best


def load_method(method_cfg: Dict[str, str], metric_file: str) -> pd.DataFrame:

    dfs = []

    for complexity, path in method_cfg.items():

        with open(Path(path) / metric_file) as f:
            scores = json.load(f)

        df = pd.DataFrame(scores)
        df["complexity"] = complexity
        df["complexity_level"] = complexity.replace("_spa", "")
        df["source"] = "Spatial" if complexity.endswith("_spa") else "Non-Spatial"
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    df = df[df.concept_id != "mean"].copy()
    df["complexity_rank"] = df["complexity"].map(COMPLEXITY_RANK)

    return df


def evaluate_subset(df: pd.DataFrame, allowed: List[str], threshold: float) -> Dict[str, Any]:

    subset = df[df.complexity.isin(allowed)]
    selected = subset.groupby("concept_id", group_keys=False).apply(lambda g: select_with_threshold(g, threshold))

    return {
        "selected": selected,
        "acc": selected.acc_val.mean(),
        "complexity": (selected.num_rules * selected.avg_rule_length).mean(),
    }


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="merge_rules.yaml")
def main(cfg: DictConfig):

    Path(cfg.output_dir).mkdir(exist_ok=True, parents=True)

    df = load_method(
        cfg.runs,
        cfg.metric_file,
    )

    experiments = {
        "final": ["low", "low_spa", "mid", "mid_spa", "high", "high_spa"],
        "low": ["low", "low_spa"],
        "low_mid": ["low", "low_spa", "mid", "mid_spa"],
        "final_no_spatial": ["low", "low_spa", "mid", "mid_spa", "high"],
        "low_no_spatial": ["low"],
        "low_mid_no_spatial": ["low", "low_spa", "mid"],
        "non_spatial": ["low", "mid", "high"],
    }

    results = {}

    for name, subset in experiments.items():
        results[name] = evaluate_subset(
            df,
            subset,
            cfg.threshold,
        )
        print(f"{name}" f" acc={results[name]['acc']:.4f}" f" complexity={results[name]['complexity']:.4f}")
        output_name = Path(cfg.output_dir) / f"{cfg.out_name}_{name}_rules.csv"
        results[name]["selected"].to_csv(output_name, index=False)
        del results[name]["selected"]

    with open(Path(cfg.output_dir) / f"{cfg.out_name}_result_rules.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
