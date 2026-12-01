"""Stage `audit`: final 002 evaluation - profile track P, representation track E,
R-track status. Produces the first complete main table plus stability/runtime.

Only this stage opens annotator 002 (and 001, for the already-frozen selection).
No parameter, seed, layer or input may change from here on.
"""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

import inputs as I
from inputs import ACCESSIBILITY, REFERENCE, digest, read, write_json
from streetview_profile_levels import edge_split, welch_t

BASELINE_TO_REFERENCE = {"B0": "shares_complete_link", "B1": "gat_complete_link",
                         "B2": "old_rule_infomap", "B3": "revised_infomap",
                         "B4": "walk_only_infomap"}
REFERENCE_TOLERANCE = 1e-8


def per_field_split(groups, adjacency, profiles, area):
    """Within/cross agreement for each of the three selection fields separately."""
    member = {b: i for i, group in enumerate(groups) for b in group}
    out = {}
    for field in I.P_FIELDS:
        within, across = [], []
        for a, b in adjacency:
            pa = profiles.get((area, a), {})
            pb = profiles.get((area, b), {})
            if field not in pa or field not in pb:
                continue
            score = 1.0 if pa[field] == pb[field] else 0.0
            (within if member.get(a) == member.get(b) else across).append(score)
        out[field] = {
            "within_n": len(within), "cross_n": len(across),
            "within": statistics.mean(within) if within else None,
            "cross": statistics.mean(across) if across else None,
            "gap": (statistics.mean(within) - statistics.mean(across))
                   if within and across else None,
            "t": welch_t(within, across)
                 if len(within) > 1 and len(across) > 1 else None}
    return out


def audit_groups(groups, valid_edges, profiles, area):
    within, across = edge_split(groups, valid_edges, profiles, area)
    return {"within_n": len(within), "cross_n": len(across),
            "within": statistics.mean(within) if within else None,
            "cross": statistics.mean(across) if across else None,
            "gap": (statistics.mean(within) - statistics.mean(across))
                   if within and across else None,
            "t": welch_t(within, across) if len(within) > 1 and len(across) > 1 else None}


def run_groups(output, run_id, meta, selected):
    """Groups under audit: frozen selected layer for trees, native groups else."""
    if meta["kind"] == "tree":
        row = read(Path(output) / "selected_partitions" / f"{run_id.replace('|', '_')}.json")
        return [tuple(g) for g in row["primary_groups"]], row["primary_layer"]
    payload = read(Path(output) / meta["path"])
    if meta.get("per_seed"):  # B5: one file, several historical seeds
        return None, None
    return [tuple(g) for g in payload["groups"]], None


def loo_1nn(vectors, labels):
    """Cosine LOO-1NN over (area, block) -> unit vector, like the frozen helper."""
    entries = [(vectors[key], label) for key, label in labels.items()
               if key in vectors and np.linalg.norm(vectors[key]) > 0]
    if len(entries) < 5:
        return None
    matrix = np.stack([e[0] for e in entries])
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    y = np.array([e[1] for e in entries])
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    predicted = y[similarity.argmax(axis=1)]
    recalls = {str(c): float((predicted[y == c] == c).mean()) for c in sorted(set(y))}
    return {"n": len(entries), "accuracy": float((predicted == y).mean()),
            "balanced_accuracy": statistics.mean(recalls.values()),
            "majority_baseline": Counter(y).most_common(1)[0][1] / len(entries)}


def e_track_methods(output):
    """Uniform {area: {block: vector}} loaders for every vector-capable method."""
    methods = {}

    def from_all_areas(path, name):
        payload = read(path)
        methods[name] = {area: {b: np.asarray(v, dtype=np.float64)
                                for b, v in vectors.items()}
                         for area, vectors in payload.items()}

    from_all_areas(output / "embeddings/B0/det/all_areas.json", "B0")
    for seed in I.SEEDS:
        from_all_areas(output / "embeddings" / "B1" / f"seed_{seed}" / "all_areas.json",
                       f"B1|{seed}")
    for arm in ("W1-S", "W1-P", "W1-PW"):
        payload = read(output / "embeddings" / arm / "det.json")
        methods[arm] = defaultdict(dict)
        for key, vector in payload.items():
            area, block = key.split("/", 1)
            methods[arm][area][block] = np.asarray(vector, dtype=np.float64)
    for arm in ("W3-CE", "W3-VIC"):
        for seed in I.SEEDS:
            for view, folder in (("poi", arm), ("walk", arm), ("poi+walk", f"{arm}+fused")):
                name = f"{arm}-{view}|{seed}"
                methods[name] = {}
                for area in I.ALL_AREAS:
                    path = output / "embeddings" / folder / f"seed_{seed}" / f"{area}.json"
                    if not path.is_file():
                        continue
                    payload = read(path)
                    rows = payload if view == "poi+walk" else payload[view]
                    methods[name][area] = {b: np.asarray(v, dtype=np.float64)
                                           for b, v in rows.items()}
    methods["W4-STAT"] = {
        area: {b: np.asarray(v, dtype=np.float64) for b, v in read(
            output / "embeddings/W4-STAT/det" / f"{area}.json").items()}
        for area in I.ALL_AREAS}
    for seed in I.SEEDS:
        methods[f"W4-GNN|{seed}"] = {
            area: {b: np.asarray(v, dtype=np.float64) for b, v in read(
                output / "embeddings/W4-GNN" / f"seed_{seed}" / f"{area}.json").items()}
            for area in I.ALL_AREAS}
        methods[f"W4-STAT+GNN|{seed}"] = {
            area: {b: np.asarray(v, dtype=np.float64) for b, v in read(
                output / "embeddings/W4-STAT+GNN" / f"seed_{seed}" / f"{area}.json").items()}
            for area in I.ALL_AREAS}
    return methods


def main(output):
    output = Path(output)
    I.claim_stage(output, "audit")
    protocol = read(output / "protocol.json")
    for name, expected in protocol["input_sha256"].items():
        assert digest(I.ROOT / name) == expected, f"input changed: {name}"
    selection = read(output / "select" / "selection.json")
    assert selection["selection_labels_used"] == "001"

    profiles, consensus = I.profiles_all(output / "labels")
    observed_profiles = {"001": I.profiles_for(output / "labels", "001")}
    assert observed_profiles["001"] == profiles["001"]

    manifest = read(output / "runs_manifest.json")
    areas_cache = {}
    p_rows, stability_rows, group_sizes = [], [], {}
    audit_json = {"areas": {}, "verification": {}}

    for area in I.DEV_AREAS:
        data = I.area_inputs(area)
        observed = I.observed_blocks(data)
        adjacency = [tuple(r["blocks"]) for r in data["adjacency"]]
        valid = I.valid_edges(data["adjacency"], observed)
        graph = I.walk_graph(adjacency, data["keys"])
        isolated = sorted(b for b in data["keys"] if graph.degree(b) == 0)
        areas_cache[area] = {"keys": data["keys"], "adjacency": adjacency, "valid": valid,
                             "observed": observed, "graph": graph, "isolated": isolated}

    runs_by_arm = defaultdict(list)
    for run_id, meta in sorted(manifest.items()):
        per_seed_payloads = []
        if meta.get("per_seed"):  # B5 historical: expand saved per-seed groups
            payload = read(Path(output) / meta["path"])
            for seed in sorted(payload):
                per_seed_payloads.append((f"{run_id}|s{seed}", meta, seed,
                                          [tuple(g) for g in payload[seed]]))
        else:
            groups, layer = run_groups(output, run_id, meta, None)
            per_seed_payloads.append((run_id, meta, meta["optimizer_seed"], groups))
        for entry_run_id, meta, seed, groups in per_seed_payloads:
            area = meta["area"]
            cache = areas_cache[area]
            keys, observed = cache["keys"], cache["observed"]
            assert sorted(b for g in groups for b in g) == sorted(keys), entry_run_id
            assert all(nx.is_connected(cache["graph"].subgraph(g)) for g in groups), entry_run_id
            sizes = sorted([len(set(g) & observed) for g in groups if set(g) & observed],
                           reverse=True)
            primary = audit_groups(groups, cache["valid"], profiles["002"], area)
            row = {"workflow": meta["workflow"], "arm": meta["arm"], "area": area,
                   "model_seed": meta["model_seed"], "optimizer_seed": seed,
                   "epochs": meta["epochs"], "decoder": meta["decoder"],
                   "run": entry_run_id,
                   "selection_labels_used": meta["selection_labels_used"],
                   "groups": len(groups), "observed_groups": len(sizes),
                   "observed_group_sizes": sizes,
                   "largest_observed_group_share": max(sizes) / len(observed) if sizes else None,
                   "singleton_group_share": (
                       sum(1 for g in groups if len(g) == 1) / len(groups) if groups else None),
                   "isolated_blocks": len(cache["isolated"]),
                   "profile_gap_002": primary["gap"], "t": primary["t"],
                   "within": primary["within"], "cross": primary["cross"],
                   "within_n": primary["within_n"], "cross_n": primary["cross_n"]}
            row.update({f"gap_{field}": value["gap"] for field, value in
                        per_field_split(groups, cache["valid"], profiles["002"],
                                        area).items()})
            if meta["kind"] == "tree":
                legacy = read(Path(output) / "selected_partitions" /
                              f"{run_id.replace('|', '_')}.json")
                legacy_groups = [tuple(g) for g in legacy["legacy_groups"]]
                legacy_audit = audit_groups(legacy_groups, cache["adjacency"],
                                            profiles["002"], area)
                row["legacy_gap_all_edges"] = legacy_audit["gap"]
                row["legacy_layer"] = legacy["legacy_layer"]
                row["legacy_groups"] = len(legacy_groups)
            p_rows.append({k: v for k, v in row.items() if k != "observed_group_sizes"})
            runs_by_arm[(meta["arm"], meta["epochs"], area)].append(
                (seed, groups, row))
            group_sizes[entry_run_id] = {"sizes": sorted((len(g) for g in groups),
                                                         reverse=True),
                                         "groups": len(groups),
                                         "observed_sizes": sizes}

    # stability: pairwise ARI between seeds of the same arm (same epochs, area)
    for (arm, epochs, area), runs in sorted(runs_by_arm.items()):
        cache = areas_cache[area]
        for (s1, g1, _), (s2, g2, _) in combinations(runs, 2):
            stability_rows.append({
                "arm": arm, "epochs": epochs, "area": area, "seed_a": s1, "seed_b": s2,
                "ari": I.ari(g1, g2, cache["keys"])})
        seeds_ari = [row["ari"] for row in stability_rows
                     if row["arm"] == arm and row["area"] == area and row["epochs"] == epochs]
        audit_json.setdefault("stability_summary", {})[f"{arm}|{epochs}|{area}"] = {
            "mean_ARI": statistics.mean(seeds_ari) if seeds_ari else None}

    # ------------------------------------------------ baseline reproduction check
    reference = read(ACCESSIBILITY / "comparison.json")
    for area in ("hudson_yards", "soho", "nomad"):
        checks = {}
        for baseline, ref_name in BASELINE_TO_REFERENCE.items():
            gaps = [row["profile_gap_002"] for row in p_rows
                    if row["arm"] == baseline and row["area"] == area
                    and row["epochs"] is None
                    and row["profile_gap_002"] is not None]
            if not gaps or area not in reference["areas"] or \
                    ref_name not in reference["areas"][area]["methods"]:
                continue
            expected = reference["areas"][area]["methods"][ref_name]["summary"]["mean_gap"]
            actual = statistics.mean(gaps)
            checks[baseline] = {"expected": expected, "actual": actual,
                                "n_runs": len(gaps),
                                "match": math.isclose(actual, expected,
                                                      abs_tol=REFERENCE_TOLERANCE)}
        audit_json["verification"][area] = checks

    # ---------------------------------------------------------------- E track
    methods = e_track_methods(output)
    observed_by_area = {a: I.observed_blocks(I.area_inputs(a)) for a in I.ALL_AREAS}
    support = {}
    for field in I.E_FIELDS:
        labels = consensus.get(field, {})
        keys = sorted(key for key, value in labels.items()
                      if value != "X" and key[1] in observed_by_area[key[0]])
        support[field] = {key: labels[key] for key in keys}
    e_rows = []
    for name, vectors_by_area in sorted(methods.items()):
        for field in I.E_FIELDS:
            labels = support[field]
            flat = {}
            for (area, block), label in labels.items():
                vector = vectors_by_area.get(area, {}).get(block)
                if vector is not None and np.linalg.norm(vector) > 0:
                    flat[(area, block)] = vector
            coverage = len(flat) / len(labels) if labels else None
            metrics = loo_1nn(flat, labels)
            e_rows.append({
                "method": name, "field": field, "seed": name.split("|")[-1]
                          if "|" in name else "det",
                "status": "ok" if coverage == 1.0 else "invalid_embedding_run",
                "coverage": coverage, "n": metrics["n"] if metrics else 0,
                "accuracy": metrics["accuracy"] if metrics else None,
                "balanced_accuracy": metrics["balanced_accuracy"] if metrics else None,
                "majority_baseline": metrics["majority_baseline"] if metrics else None,
                "n_support": len(labels)})
    # walk-observed, no-POI blocks reported separately (never inside the support)
    walk_only = {}
    for area in I.ALL_AREAS:
        data = I.area_inputs(area)
        observed = I.observed_blocks(data)
        walk_only[area] = sorted(set(data["walks"]) - observed)

    # ---------------------------------------------------------------- R track
    w5_status = read(output / "w5" / "status.json")
    r_rows = [{"method": "*", "status": w5_status["status"]}]

    header_p = ["workflow", "arm", "area", "model_seed", "optimizer_seed", "epochs",
                "decoder", "run", "selection_labels_used", "groups", "observed_groups",
                "largest_observed_group_share", "singleton_group_share",
                "isolated_blocks", "profile_gap_002", "t", "within", "cross",
                "within_n", "cross_n", "gap_frontage", "gap_door_density",
                "gap_continuity", "legacy_gap_all_edges", "legacy_layer",
                "legacy_groups"]
    I.write_csv(output / "profiles_P.csv", header_p, p_rows)
    I.write_csv(output / "representations_E.csv",
                ["method", "field", "seed", "status", "coverage", "n", "n_support",
                 "accuracy", "balanced_accuracy", "majority_baseline"], e_rows)
    I.write_csv(output / "task_R.csv", ["method", "status"], r_rows)
    I.write_csv(output / "stability.csv",
                ["arm", "epochs", "area", "seed_a", "seed_b", "ari"], stability_rows)
    write_json(output / "all_group_sizes.json", group_sizes)
    audit_json["E_support"] = {field: {"n": len(rows), "areas": dict(Counter(
        key[0] for key in rows))} for field, rows in support.items()}
    audit_json["walk_observed_no_poi_blocks"] = walk_only
    audit_json["W5_status"] = w5_status
    audit_json["labels_sha256"] = {str(p.relative_to(output / "labels")): digest(p)
                                   for p in sorted((output / "labels").rglob("*"))
                                   if p.is_file()}
    write_json(output / "audit" / "audit.json", audit_json)

    failed = [(a, c["actual"]) for a, checks in audit_json["verification"].items()
              for base, c in checks.items() if not c["match"]]
    print(f"[audit] {len(p_rows)} P rows, {len(e_rows)} E rows, "
          f"baseline reproduction {'OK' if not failed else failed}", flush=True)
    for area, checks in audit_json["verification"].items():
        for baseline, check in checks.items():
            print(f"  {area}/{baseline}: expected {check['expected']:.6f} "
                  f"actual {check['actual']:.6f} match={check['match']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
