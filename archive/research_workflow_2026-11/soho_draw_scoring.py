"""Score hand-drawn SoHo AOIs against frozen workflow partitions.

The drawing is a block-level AOI assignment made in the local map UI
(experiments/soho_draw.html, served by experiments/soho_draw_server.py).
Per the Part-1 evaluation discussion the primary score is boundary F1:
the drawing induces a merge/separate decision on every original
walk-adjacency edge, the frozen selected partition induces a cut/no-cut
decision, and we report precision/recall/F1 of the cut edges against the
drawing's separate edges.  Region diagnostics (per-AOI best IoU,
coverage, extra share) and degenerate references (all-merged,
all-separate) are always reported alongside.

Scope note: a self-drawn partition is a single-annotator draft.  These
scores are development diagnostics for comparing arms, not the
registered evaluation; the registered gold remains the two-annotator W5
merge-pair consensus.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO / "outputs/workflow_benchmark_2026-11-16T23-13-43Z"
DEFAULT_AREA_DIR = REPO / "data/processed/nyc-2026-11-09-block-inputs/soho"
SEEDS = (13, 29, 53)

# label -> selected_partitions stem ("{seed}" expands over SEEDS)
DEFAULT_ARMS = [
    ("B0 类别比例", "B0"),
    ("B1 GAT", "B1_{seed}"),
    ("W1-S", "W1-S"),
    ("W1-P", "W1-P"),
    ("W1-PW-CL", "W1-PW-CL"),
    ("W1-PW-WARD", "W1-PW-WARD"),
    ("W3-CE poi+walk CL", "W3-CE-poi+walk-CL_{seed}"),
    ("W3-VIC poi+walk CL", "W3-VIC-poi+walk-CL_{seed}"),
    ("W4-STAT CL", "W4-STAT-CL_det"),
    ("W4-GNN CL", "W4-GNN-CL_{seed}"),
]
DRAWING_VERSION = "soho_draw_v1"


def load_adjacency(run_dir, area):
    """Original walk adjacency, one (a, b) per W5 merge-pair question."""
    path = Path(run_dir) / "w5/questions" / f"{area}_questions.json"
    data = json.loads(path.read_text())
    return [tuple(row["blocks"]) for row in data["questions"]]


def load_partition(run_dir, stem, area):
    path = Path(run_dir) / "selected_partitions" / f"{stem}_{area}.json"
    return json.loads(path.read_text())


def arm_stems(run_dir, pattern, area):
    """Expand a stem pattern into existing (seed or None, stem) pairs."""
    if "{seed}" not in pattern:
        return [(None, pattern)]
    out = []
    for seed in SEEDS:
        stem = pattern.format(seed=seed)
        if (Path(run_dir) / "selected_partitions" / f"{stem}_{area}.json").exists():
            out.append((seed, stem))
    return out


def drawing_memberships(drawing):
    """block_id -> AOI key, for blocks inside a drawn AOI."""
    return {block: key for key, blocks in drawing["aois"].items() for block in blocks}


def edge_labels_same(membership, adjacency):
    """Per edge: True = same AOI, False = separate, None = unconstrained.

    An edge is unconstrained when neither endpoint is inside a drawn AOI:
    the drawing only asserts positive membership, so how the method groups
    two outside blocks carries no boundary information.
    """
    out = []
    for a, b in adjacency:
        if membership.get(a) is None and membership.get(b) is None:
            out.append(None)
        else:
            out.append(membership.get(a) is not None and membership.get(a) == membership.get(b))
    return out


def boundary_prf(user_same, part_same):
    """Cut-edge precision/recall/F1 on constrained edges only."""
    pairs = [(u, p) for u, p in zip(user_same, part_same) if u is not None]
    user_sep = [not u for u, _ in pairs]
    part_cut = [not p for _, p in pairs]
    n_user_sep = sum(user_sep)
    n_part_cut = sum(part_cut)
    tp = sum(1 for u, p in zip(user_sep, part_cut) if u and p)
    precision = tp / n_part_cut if n_part_cut else 0.0
    recall = tp / n_user_sep if n_user_sep else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "n_constrained_edges": len(pairs),
            "n_user_separate": n_user_sep, "n_partition_cut": n_part_cut, "tp": tp}


def aoi_region_scores(drawing, groups):
    """Per drawn AOI: best IoU group, its coverage and extra share."""
    memberships = {}
    for index, group in enumerate(groups):
        for block in group:
            memberships[block] = index
    rows = []
    for key, blocks in drawing["aois"].items():
        wanted = set(blocks)
        best = None
        for index, group in enumerate(groups):
            have = set(group)
            inter = len(wanted & have)
            if not inter:
                continue
            iou = inter / len(wanted | have)
            if best is None or iou > best["iou"]:
                best = {"iou": iou, "inter": inter,
                        "coverage": inter / len(wanted),
                        "extra": (len(have) - inter) / len(have)}
        if best is None:
            best = {"iou": 0.0, "inter": 0, "coverage": 0.0, "extra": 0.0}
        best.update({"aoi": key, "n_blocks": len(blocks)})
        rows.append(best)
    macro = lambda name: (sum(r[name] for r in rows) / len(rows)) if rows else 0.0
    return {"per_aoi": rows, "macro_iou": macro("iou"),
            "macro_coverage": macro("coverage"), "macro_extra": macro("extra")}


def score_partition(drawing, adjacency, partition):
    membership = drawing_memberships(drawing)
    user_same = edge_labels_same(membership, adjacency)
    groups = partition["primary_groups"]
    part_same = edge_labels_same(
        {block: index for index, group in enumerate(groups) for block in group},
        adjacency)
    row = {"boundary": boundary_prf(user_same, part_same),
           "regions": aoi_region_scores(drawing, groups),
           "n_groups": len(groups),
           "largest_group_share": max(len(g) for g in groups) / sum(len(g) for g in groups),
           "layer": partition.get("primary_layer"),
           "definition": partition.get("definition")}
    return row


def degenerate_rows(drawing, adjacency):
    membership = drawing_memberships(drawing)
    user_same = edge_labels_same(membership, adjacency)
    n_blocks = len({b for pair in adjacency for b in pair} | set(membership))
    merged_groups = [[b for b in {block for pair in adjacency for block in pair}]]
    return {
        "all_merged": {"boundary": boundary_prf(user_same, [True] * len(adjacency)),
                       "regions": aoi_region_scores(drawing, merged_groups),
                       "n_groups": 1, "largest_group_share": 1.0},
        "all_separate": {"boundary": boundary_prf(user_same, [False] * len(adjacency)),
                         "regions": aoi_region_scores(drawing, [[b] for b in merged_groups[0]]),
                         "n_groups": n_blocks, "largest_group_share": 1.0 / n_blocks},
    }


def score_drawing(drawing, run_dir, area, arms=None):
    arms = arms or DEFAULT_ARMS
    adjacency = load_adjacency(run_dir, area)
    constrained = sum(1 for label in edge_labels_same(drawing_memberships(drawing), adjacency)
                      if label is not None)
    results = {"drawing": drawing, "area": area,
               "n_adjacency_edges": len(adjacency),
               "n_constrained_edges": constrained,
               "source_run": str(Path(run_dir).name),
               "generated_at": datetime.now(timezone.utc).isoformat(),
               "arms": {}, "degenerate": degenerate_rows(drawing, adjacency)}
    for label, pattern in arms:
        runs = []
        for seed, stem in arm_stems(run_dir, pattern, area):
            partition = load_partition(run_dir, stem, area)
            row = score_partition(drawing, adjacency, partition)
            row.update({"seed": seed, "stem": stem,
                        "decoder": partition.get("decoder")})
            runs.append(row)
        if not runs:
            continue
        def mean(name):
            return sum(run[name] for run in runs) / len(runs)
        def mean_nested(name, key):
            return sum(run[name][key] for run in runs) / len(runs)
        results["arms"][label] = {
            "mean": {"boundary_precision": mean_nested("boundary", "precision"),
                     "boundary_recall": mean_nested("boundary", "recall"),
                     "boundary_f1": mean_nested("boundary", "f1"),
                     "macro_iou": mean_nested("regions", "macro_iou"),
                     "macro_coverage": mean_nested("regions", "macro_coverage"),
                     "macro_extra": mean_nested("regions", "macro_extra"),
                     "n_groups": mean("n_groups"),
                     "largest_group_share": mean("largest_group_share")},
            "n_runs": len(runs), "runs": runs}
    return results


def markdown_report(results):
    lines = ["# SoHo 手绘 AOI 开发诊断（单标注草稿，非注册评价）", "",
             f"- 参照 run：`{results['source_run']}`，邻接边 {results['n_adjacency_edges']} 条"
             f"（触及手绘 AOI 的约束边 {results['n_constrained_edges']} 条），"
             f"生成于 {results['generated_at']}",
             f"- 手绘 AOI："
             + "，".join(f"{k}（{len(v)} 块）" for k, v in results["drawing"]["aois"].items()),
             "- 主指标＝边界 F1：手绘诱导的逐边 merge/separate vs 分区切边；"
             "IoU/覆盖率/多圈率为区域级诊断。", "",
             "| 方案 | 边界P | 边界R | 边界F1 | IoU | 覆盖率 | 多圈率 | 组数 | 最大组占比 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def fmt_row(label, bp, br, bf, iou, cov, extra, n_groups, largest):
        return (f"| {label} | {bp:.3f} | {br:.3f} | {bf:.3f} "
                f"| {iou:.3f} | {cov:.3f} | {extra:.3f} "
                f"| {n_groups:.1f} | {largest:.3f} |")

    ranked = sorted(results["arms"].items(),
                    key=lambda item: -item[1]["mean"]["boundary_f1"])
    for label, payload in ranked:
        m = payload["mean"]
        suffix = f"（{payload['n_runs']}种子均值）" if payload["n_runs"] > 1 else ""
        lines.append(fmt_row(label + suffix, m["boundary_precision"], m["boundary_recall"],
                             m["boundary_f1"], m["macro_iou"], m["macro_coverage"],
                             m["macro_extra"], m["n_groups"], m["largest_group_share"]))
    for label, row in results["degenerate"].items():
        b, r = row["boundary"], row["regions"]
        lines.append(fmt_row(f"参照：{label}", b["precision"], b["recall"], b["f1"],
                             r["macro_iou"], r["macro_coverage"], r["macro_extra"],
                             row["n_groups"], row["largest_group_share"]))
    lines += ["", "逐种子明细与逐 AOI IoU 见 `scores.json`。"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawing", required=True, help="drawing JSON from the map UI")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--area", default="soho")
    parser.add_argument("--output-dir", default=None,
                        help="default: directory holding the drawing")
    args = parser.parse_args()

    drawing = json.loads(Path(args.drawing).read_text())
    results = score_drawing(drawing, args.run_dir, args.area)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.drawing).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scores.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    report = markdown_report(results)
    (output_dir / "scores.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
