import re
from typing import Any, Dict, List, Set, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment


def extract_conditions(rule_text: str) -> List[str]:

    COND_PATTERN = re.compile(r"(X\d+)\s*(<=|>=|<|>)\s*(-?\d+\.?\d*)")
    conditions = []

    if not isinstance(rule_text, str):
        return conditions

    for feature, op, value in COND_PATTERN.findall(rule_text):
        conditions.append({"feature": feature, "op": op, "value": float(value)})

    return conditions


def extract_rules(rule_text: str) -> List[str]:

    RULE_SPLIT = re.compile(r"\n")
    rules = []

    if not isinstance(rule_text, str):
        return rules

    for rule in RULE_SPLIT.split(rule_text):
        conds = extract_conditions(rule)
        if conds:
            rules.append(conds)

    return rules


def build_overlap_graph(co_matrix: np.ndarray, th: float = 0.2, contrib_th: float = 0.05) -> nx.Graph:

    N = co_matrix.shape[0]

    diag = np.maximum(np.diag(co_matrix), 1e-12)
    ratio = (co_matrix.sum(axis=1) - diag) / diag
    valid_nodes = np.where(ratio >= th)[0]

    G = nx.Graph()
    G.add_nodes_from(valid_nodes)

    # check neighbors of valid nodes
    for i in valid_nodes:

        # contribution ratio per neighbor
        contrib_ratio = co_matrix[i] / diag[i]

        neighbors = np.where(contrib_ratio >= contrib_th)[0]

        for j in neighbors:
            if i != j:
                G.add_edge(i, j, weight=co_matrix[i, j])

    return G


def find_group_representatives(G: nx.Graph, co_matrix: np.ndarray) -> Dict[int, int]:

    representatives = {}
    groups = list(nx.connected_components(G))

    for gid, group in enumerate(groups):

        group = list(group)

        scores = {}
        for node in group:
            scores[node] = co_matrix[node, node]

        best_node = max(scores, key=scores.get)
        representatives[gid] = best_node

    return representatives


def condition_to_key(c: Dict[str, Any], eps: float, dict_std: Dict[str, float]) -> Tuple[str, str, int]:
    esp_f = eps * dict_std[c["feature"]]

    # quantize value using tolerance
    quantized_value = round(c["value"] / esp_f) if esp_f > 0 else c["value"]

    return (c["feature"], c["op"], quantized_value)


def rules_to_set(rule_list: List[Dict[str, Any]], eps: float, dict_std: Dict[str, float]) -> Set[Tuple[str, str, int]]:
    return set(condition_to_key(c, eps, dict_std) for c in rule_list)


def jaccard_distance_rules(
    a: List[Dict[str, Any]], b: List[Dict[str, Any]], eps: float, dict_std: Dict[str, float]
) -> float:

    A = rules_to_set(a, eps, dict_std)
    B = rules_to_set(b, eps, dict_std)

    if len(A) == 0 and len(B) == 0:
        return 0.0

    inter = len(A & B)
    union = len(A | B)

    return 1 - inter / union


def ruleset_distance_jaccard(
    rules_a: List[List[Dict[str, Any]]], rules_b: List[List[Dict[str, Any]]], eps: float, dict_std: Dict[str, float]
) -> float:
    n, m = len(rules_a), len(rules_b)
    size = max(n, m)

    if size == 0:
        return np.nan

    # initialize cost matrix with zeros
    cost = np.zeros((size, size))

    # fill real rule-to-rule costs
    for i in range(n):
        for j in range(m):
            cost[i, j] = jaccard_distance_rules(rules_a[i], rules_b[j], eps, dict_std)

    # unmatched rules in A → dummy columns
    for i in range(n):
        for j in range(m, size):
            cost[i, j] = 1

    # unmatched rules in B → dummy rows
    for i in range(n, size):
        for j in range(m):
            cost[i, j] = 1

    # dummy–dummy matches cost 0 (no rule on either side)
    # cost[i, j] already 0 for i,j >= n,m

    row_ind, col_ind = linear_sum_assignment(cost)
    return cost[row_ind, col_ind].mean()
