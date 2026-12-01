"""Street-unit W1-P statistical baseline: cosine + street-graph CL tree.

The no-learning control for the stroll-unit line, mirroring block-level
W1-P as closely as the data allows:

  vectors   poi_view from street_unit_graph (96-d, unit-normalized,
            same actual-build_w1 assembly as block W1-P)
  tree      adjacency-constrained complete-link merge tree over the street
            graph, via the frozen block_boundary_benchmark.predict
  cut       label-free selection by standard weighted modularity over tree
            levels only (select_block_partition.select_cut, resolution 1,
            tie-break finer) — the repo's existing no-human-label rule;
            street-level profile labels do not exist yet, so Welch-t layer
            selection is NOT used here.

Also projects the street partition to blocks (majority of incident streets,
ties to the smallest group index, deterministic) and reports agreement with
the frozen block W1-P selected partition (ARI + boundary-edge agreement on
the frozen block adjacency) — as a unit-shift diagnostic, not a score
against truth.

Outputs -> outputs/street_cl_baseline_<stamp>/<area>/
  tree.json (merge candidates), cut.json (selected partition + levels),
  and a shared report.md.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from block_boundary_benchmark import predict
from select_block_partition import select_cut

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
FROZEN = REPO / "outputs/workflow_benchmark_2026-11-16T23-13-43Z"
AREAS = ("soho", "nomad", "hudson_yards", "flushing")


def ari(labels_a, labels_b):
    """Standard Adjusted Rand Index over paired samples."""
    from math import comb
    pairs = list(zip(labels_a, labels_b))
    table = Counter(pairs)
    a = Counter(x for x, _ in pairs)
    b = Counter(y for _, y in pairs)
    n = len(pairs)
    sum_comb = sum(comb(c, 2) for c in table.values())
    sum_a = sum(comb(c, 2) for c in a.values())
    sum_b = sum(comb(c, 2) for c in b.values())
    expected = sum_a * sum_b / comb(n, 2)
    maximum = (sum_a + sum_b) / 2
    return (sum_comb - expected) / (maximum - expected) if maximum != expected else 1.0


def project_to_blocks(street_groups, streets_geojson):
    """Block group = majority over its incident streets; ties -> smaller index."""
    votes = defaultdict(Counter)
    for feature in streets_geojson["features"]:
        props = feature["properties"]
        group = street_groups.get(props["street_id"])
        if group is not None:
            for block in props["blocks"]:
                votes[block][group] += 1
    projection = {}
    for block, counter in votes.items():
        projection[block] = min(counter, key=lambda g: (-counter[g], g))
    return projection


def boundary_agreement(membership_a, membership_b, adjacency):
    """Cut/no-cut agreement between two block partitions on frozen adjacency."""
    same_rows = 0
    n = 0
    for a, b in adjacency:
        if a in membership_a and b in membership_a and a in membership_b and b in membership_b:
            cut_a = membership_a[a] != membership_a[b]
            cut_b = membership_b[a] != membership_b[b]
            same_rows += cut_a == cut_b
            n += 1
    return {"n_edges": n, "agreement": same_rows / n if n else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_cl_baseline_{stamp}"
    output.mkdir(parents=True)
    if any(output.iterdir()):
        raise SystemExit(f"refusing to write into non-empty directory: {output}")

    report = []
    for area in AREAS:
        bundle = np.load(UNITS / area / "street_vectors.npz")
        keys = [str(s) for s in bundle["street_ids"]]
        vectors = bundle["poi_view"]
        graph = json.loads((UNITS / area / "street_graph.json").read_text())
        adjacency = [tuple(edge) for edge in graph["edges"]]

        tree = predict(keys, vectors, adjacency)
        cut = select_cut(keys, adjacency, tree["edge_scores"], tree["candidates"])
        groups = cut["partition"]
        street_groups = {street: index for index, group in enumerate(groups)
                         for street in group}
        sizes = sorted((len(g) for g in groups), reverse=True)
        cross_edges = sum(1 for a, b in adjacency if street_groups[a] != street_groups[b])

        (output / f"{area}_tree.json").write_text(json.dumps(
            {"candidates": [list(c) for c in tree["candidates"]],
             "edge_scores": tree["edge_scores"], "adjacency": [list(e) for e in adjacency]}))
        (output / f"{area}_cut.json").write_text(json.dumps(
            {"groups": [list(g) for g in groups], "modularity": cut["modularity"],
             "n_groups": len(groups), "levels": cut["levels"]}))

        # unit-shift diagnostic vs frozen block W1-P (training-only areas have none)
        streets_geojson = json.loads((UNITS / area / "streets.geojson").read_text())
        frozen_path = FROZEN / "selected_partitions" / f"W1-P_{area}.json"
        if frozen_path.exists():
            frozen_groups = json.loads(frozen_path.read_text())["primary_groups"]
            frozen_membership = {block: i for i, g in enumerate(frozen_groups) for block in g}
            street_membership = project_to_blocks(street_groups, streets_geojson)
            common = sorted(set(street_membership) & set(frozen_membership))
            score_ari = ari([street_membership[b] for b in common],
                            [frozen_membership[b] for b in common])
            block_adjacency = [tuple(row["blocks"]) for row in json.loads(
                (FROZEN / "w5/questions" / f"{area}_questions.json").read_text())["questions"]]
            agreement = boundary_agreement(street_membership, frozen_membership, block_adjacency)
            agreement_text = f"{score_ari:.3f} / {agreement['agreement']:.3f}"
        else:
            agreement_text = "—（训练区无冻结分区）"

        streets_by_id = {f["properties"]["street_id"]: f["properties"]
                         for f in streets_geojson["features"]}
        top_names = [", ".join(sorted({streets_by_id[s]["name"]
                                       for s in g if s in streets_by_id})[:5])
                     for g in sorted(groups, key=len, reverse=True)[:3]]

        report.append({
            "area": area, "n_streets": len(keys), "n_groups": len(groups),
            "modularity": round(cut["modularity"], 4),
            "largest_group_share": round(sizes[0] / len(keys), 3),
            "top_sizes": sizes[:6], "cross_edges": cross_edges,
            "block_ari_vs_frozen_w1p": agreement_text,
            "top3_group_street_names": top_names})
        print(area, json.dumps(report[-1], ensure_ascii=False))

    lines = ["# 街版 W1-P 统计基线（cosine＋街图 CL 树＋模块度切层）", "",
             "无学习对照；切层用仓库既有无标签规则（模块度，resolution=1，趋细决胜）。"
             "ARI 与边界一致率为相对冻结 block W1-P 的**单元迁移诊断**，非对错分数。", "",
             "| 区 | 街段 | 组数 | 模块度 | 最大组占比 | 跨组边 | 与block W1-P: ARI / 边界一致 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in report:
        lines.append(f"| {row['area']} | {row['n_streets']} | {row['n_groups']} "
                     f"| {row['modularity']} | {row['largest_group_share']} | {row['cross_edges']} "
                     f"| {row['block_ari_vs_frozen_w1p']} |")
    lines += [""]
    for row in report:
        lines.append(f"- {row['area']} 最大三组（按街名）："
                     + "；".join(f"〔{names}〕" for names in row["top3_group_street_names"]))
    (output / "report.md").write_text("\n".join(lines))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
