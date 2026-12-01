"""W5: merge-pair task labels, symmetric pair features, EBM entry, R evaluator.

The new task is a separate annotation stream: existing frontage/density/
continuity/stroll answers are never converted into merge labels. Question lists
are enumerated directly from the original walk adjacency, without any model
scores. With no completed answer file the training entry reports
`pending_task_labels` and nothing is scored or faked.
"""

import json
import math
from pathlib import Path

import numpy as np

from explicit_features import WALK_COLUMNS, js_divergence, top_shares

QUESTION_VERSION = "merge_pair_v1"
ANSWER_VALUES = ("merge", "separate", "both_reasonable", "insufficient_evidence")
PAIR_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "PACE merge-pair task answers",
    "type": "object",
    "required": ["area", "blocks", "annotator", "value", "question_version"],
    "properties": {
        "area": {"type": "string", "enum": ["hudson_yards", "flushing", "soho", "nomad"]},
        "blocks": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
        "annotator": {"type": "string", "enum": ["001", "002"]},
        "value": {"type": "string", "enum": list(ANSWER_VALUES)},
        "question_version": {"type": "string", "const": QUESTION_VERSION},
        "sufficient_cross_evidence": {"type": ["boolean", "null"],
                                      "description": "观测证据是否足以看到连接处两侧"},
        "comment": {"type": ["string", "null"]},
    },
    "additionalProperties": False,
}
QUESTION_TEXT = ("以图示这两块为当前比较范围，把它们作为同一个连续探索片区推荐，"
                 "还是分开推荐更合理？")


def build_questions(inputs):
    """Enumerate one question per original walk-adjacency pair, in fixed order."""
    questions = []
    for row in inputs["adjacency"]:
        a, b = sorted(row["blocks"])
        questions.append({"area": inputs["area"], "blocks": [a, b],
                          "question": QUESTION_TEXT,
                          "options": list(ANSWER_VALUES),
                          "question_version": QUESTION_VERSION})
    return questions


def consensus(records):
    """Binary consensus only when both annotators give the same merge/separate."""
    votes = {}
    for record in records:
        key = (record["area"], tuple(sorted(record["blocks"])), record["annotator"])
        if key in votes:
            raise ValueError(f"Duplicate answer {key}")
        votes[key] = record["value"]
    by_question = {}
    for (area, blocks, _), value in votes.items():
        by_question.setdefault((area, blocks), {})[_] = value
    out = {}
    for key, people in by_question.items():
        values = [people.get(p) for p in ("001", "002")]
        if all(v in ("merge", "separate") for v in values) and values[0] == values[1]:
            out[key] = values[0]
    excluded = len(by_question) - len(out)
    return out, {"questions": len(by_question), "consensus": len(out),
                 "excluded": excluded}


def load_answers(path):
    path = Path(path)
    if not path.is_file():
        return None
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    return records


WALK_DERIVED = ("poi_segment_length_share", "log1p_mean_contact_m",
                "log1p_max_contact_m", "reachable_length_share")
WALK_DERIVED_KEYS = (WALK_COLUMNS[4], WALK_COLUMNS[5], WALK_COLUMNS[6], WALK_COLUMNS[7])


def pair_features(block_a, block_b, counts_by_block, walk_rows, edge_row, tops):
    """Fixed symmetric features for one adjacent pair; a/b swap invariance exact.

    counts_by_block: {block: {level-2 category: n}}; walk_rows: W1 raw rows;
    edge_row: B3-style accessibility edge (ratio, harmonic mean, interfaces).
    Missing numeric inputs stay NaN for the EBM's native missing handling; inf
    never enters training.
    """
    def counts(block):
        return counts_by_block.get(block, {})

    def n_poi(block):
        return float(sum(counts(block).values()))

    ca, cb = counts(block_a), counts(block_b)
    sa, sb = top_shares(ca, tops), top_shares(cb, tops)
    combined = top_shares({k: ca.get(k, 0) + cb.get(k, 0) for k in set(ca) | set(cb)}, tops)
    features = {}
    for i, top in enumerate(tops):
        features[f"top_share_{top}"] = float(combined[i])
    features["top_share_UNK"] = float(combined[-1])
    for i, top in enumerate(tops):
        features[f"top_share_absdiff_{top}"] = float(abs(sa[i] - sb[i]))
    features["top_share_absdiff_UNK"] = float(abs(sa[-1] - sb[-1]))
    features["js_divergence_level2"] = js_divergence(
        counts(block_a) or None, counts(block_b) or None)
    features["log1p_n_poi_combined"] = math.log1p(n_poi(block_a) + n_poi(block_b))
    features["log1p_n_poi_absdiff"] = abs(math.log1p(n_poi(block_a))
                                          - math.log1p(n_poi(block_b)))
    length = (walk_rows[block_a]["total_walk_length_m"]
              + walk_rows[block_b]["total_walk_length_m"])
    total_poi = n_poi(block_a) + n_poi(block_b)
    features["log1p_poi_per_walk_m_combined"] = math.log1p(total_poi / length) if length > 0 else None
    ratio = (edge_row["reachable_poi_pairs"] / edge_row["poi_pairs"]
             if edge_row["poi_pairs"] else None)
    features["reachable_poi_pair_ratio"] = ratio
    features["harmonic_access_distance_m"] = edge_row.get("harmonic_access_distance_m")
    features["log1p_interfaces"] = math.log1p(edge_row["interfaces"])
    for name, key in zip(WALK_DERIVED, WALK_DERIVED_KEYS):
        va, vb = walk_rows[block_a][key], walk_rows[block_b][key]
        values = [v for v in (va, vb) if v is not None and math.isfinite(v)]
        features[f"{name}_mean"] = float(np.mean(values)) if values else None
        if va is not None and vb is not None:
            features[f"{name}_absdiff"] = abs(va - vb)
        else:
            features[f"{name}_absdiff"] = None
    return features


def feature_names(tops):
    row = pair_features("a", "b", {"a": {}, "b": {}},
                        {"a": {k: None for k in WALK_COLUMNS} | {"total_walk_length_m": 0.0},
                         "b": {k: None for k in WALK_COLUMNS} | {"total_walk_length_m": 0.0}},
                        {"poi_pairs": 0, "reachable_poi_pairs": 0,
                         "harmonic_access_distance_m": None, "interfaces": 0}, tops)
    return list(row)


EBM_PARAMS = dict(max_bins=16, max_interaction_bins=8, learning_rate=0.01, max_rounds=500,
                  max_leaves=3, min_samples_leaf=3, validation_size=0, outer_bags=1,
                  inner_bags=0, early_stopping_rounds=0, greedy_ratio=0,
                  cyclic_progress=True, smoothing_rounds=0, interaction_smoothing_rounds=0,
                  reg_alpha=0, reg_lambda=1, n_jobs=1)
EBM_INTERACTIONS = [("js_divergence_level2", "harmonic_access_distance_m"),
                    ("top_share_food_and_drink", "top_share_shopping"),
                    ("poi_segment_length_share_mean", "harmonic_access_distance_m")]


def train_ebm(features, labels, arm, seed):
    """W5-ADD (interactions=0) or W5-INT (exactly the three named pairs)."""
    from interpret.glassbox import ExplainableBoostingClassifier
    model = ExplainableBoostingClassifier(
        interactions=(0 if arm == "W5-ADD" else [list(pair) for pair in EBM_INTERACTIONS]),
        random_state=seed, **EBM_PARAMS)
    model.fit(features, labels)
    return model


def logit_costs(p_merge):
    """float64 machine-epsilon guard on probabilities before the log-odds cost."""
    p = np.clip(np.asarray(p_merge, dtype=np.float64), np.finfo(np.float64).eps,
                1 - np.finfo(np.float64).eps)
    clipped = int((p != np.asarray(p_merge, dtype=np.float64)).sum())
    return np.log(p / (1 - p)), clipped


def status(run_dir):
    """`pending_task_labels` until a completed answer file exists."""
    answers = run_dir / "w5" / "labels" / "merge_labels.jsonl"
    if not answers.is_file():
        return {"status": "pending_task_labels", "labels_path": str(answers),
                "schema": PAIR_SCHEMA}
    records = load_answers(answers)
    people = {record["annotator"] for record in records}
    if people != {"001", "002"}:
        return {"status": "pending_task_labels", "labels_path": str(answers),
                "annotators_present": sorted(people)}
    return {"status": "labels_available", "records": len(records)}


def evaluate_r(groups, adjacency, edge_labels):
    """Same-group/different-group prediction vs new merge labels (R track)."""
    from collections import Counter
    member = {block: i for i, group in enumerate(groups) for block in group}
    y_true, y_pred = [], []
    for (a, b), label in edge_labels.items():
        y_true.append(1 if label == "merge" else 0)
        y_pred.append(1 if member[a] == member[b] else 0)
    n = len(y_true)
    if n == 0 or len(set(y_true)) < 2:
        return {"n": n, "status": "insufficient_labels"}
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    recall, specificity = tp / (tp + fn) if tp + fn else None, tn / (tn + fp) if tn + fp else None
    balanced = ((recall + specificity) / 2) if recall is not None and specificity is not None else None
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den else None
    f1_merge = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    f1_sep = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else None
    macro_f1 = ((f1_merge + f1_sep) / 2) if f1_merge is not None and f1_sep is not None else None
    return {"n": n, "coverage": 1.0, "balanced_accuracy": balanced, "mcc": mcc,
            "macro_f1": macro_f1,
            "confusion": {"tp_merge": tp, "fp_merge_pred": fp, "tn_separate": tn,
                          "fn_missed_merge": fn}}


def degenerate_controls(adjacency, edge_labels):
    """All-merged and all-separate degenerate references for the R track."""
    keys = sorted({b for pair in edge_labels for b in pair})
    return {"all_merged": evaluate_r([tuple(keys)], adjacency, edge_labels),
            "all_separate": evaluate_r([(k,) for k in keys], adjacency, edge_labels)}
