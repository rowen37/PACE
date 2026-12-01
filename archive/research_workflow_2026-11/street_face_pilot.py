"""Street-face pilot: is the street segment, not the block, the homogeneous unit?

Pre-registered analysis plan (fixed before any result was computed).

Motivation.  Hand annotation of SoHo suggested (1) whole blocks read as
internally split between walkable and non-walkable faces, and (2) the
unit of pedestrian experience is the street one is standing on, i.e. the
interface between two blocks, not the block as an area.

Hypotheses.
  H1 (primary):   across-street segment pairs (B) have smaller
                  Jensen-Shannon divergence of commercial-category
                  profiles than same-block corner pairs (A).
                  One-sided Mann-Whitney U, alpha = 0.05 (user-approved
                  2026-11-17), reported with Cliff's delta and a
                  bootstrap 95% CI of median(B) - median(A).
  H2 (secondary, descriptive gradient): D >= A > B ~= C, with
                  C = same-face continuation, D = perpendicular pairs
                  meeting at an intersection.
  H3 (descriptive): share of blocks whose maximum within-block A-pair JS
                  exceeds the 75th percentile of that area's B-pair JS
                  (reference percentile is data-derived, not hand-set).

Threshold-free rules (no hand-set constants anywhere).
  Unit:          walk segments from the frozen block inputs (u/v nodes,
                 source_id, block_id per segment).
  POI attach:    each frozen commercial POI -> nearest segment by
                 perpendicular distance in EPSG:6538, brute-force argmin,
                 tie-break smallest edge_id.  No distance cap: every POI
                 attaches somewhere.
  Pair types:    pure topology.  Two segments sharing a u/v node form
                 exactly one of A/B/C/D by (same/different source_id) x
                 (same/different block_id):
                 A = diff source, same block (corner faces of one block)
                 B = same source, diff block (one path crossing a street)
                 C = same source, same block (continuation of one face)
                 D = diff source, diff block (across an intersection)
  Divergence:    workflow_benchmark.explicit_features.js_divergence on
                 category count dicts (natural log; repo convention: one
                 empty side is a defined divergence, both empty is
                 undefined and excluded, with support counts reported).
  Statistics:    rank tests only; bootstrap B=10000 resamples,
                 rng seed 20261117 (declared provenance, standard
                 bootstrap size); no acceptance rule beyond the
                 pre-registered one-sided alpha=0.05 for H1.

Areas: all four frozen areas, per-area results plus pooled.  Outputs are
written to a fresh timestamped directory and never overwritten.
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, shape
from shapely.ops import transform
from scipy.stats import mannwhitneyu

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/workflow_benchmark"))
from explicit_features import js_divergence  # repo convention, natural log

AREAS = ("soho", "nomad", "hudson_yards", "flushing")
COMMERCIAL = {"shopping", "food_and_drink", "lifestyle_services"}  # prepare_block_inputs.COMMERCIAL
BOOTSTRAP_B = 10_000
RNG_SEED = 20261117
ALPHA = 0.05  # user-approved 2026-11-17


def to_metres():
    from pyproj import Transformer
    return Transformer.from_crs(4326, 6538, always_xy=True).transform


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_area(area):
    base = REPO / "data/processed/nyc-2026-11-09-block-inputs" / area
    walk = json.loads((base / "walk.geojson").read_text())["features"]
    places = json.loads((base / "places.geojson").read_text())["features"]
    return walk, places


def attach_pois(walk, places, project):
    """Nearest-segment attachment by brute-force argmin (no cap, no ties left)."""
    import shapely
    seg_lines = np.array([transform(project, LineString(f["geometry"]["coordinates"]))
                          for f in walk], dtype=object)
    edge_ids = [f["properties"]["edge_id"] for f in walk]
    points = np.array([transform(project, shape(f["geometry"])) for f in places], dtype=object)
    distances = shapely.distance(points[:, None], seg_lines[None, :])
    nearest = distances.argmin(axis=1)  # argmin ties -> lowest index = smallest edge_id order in file
    counts = defaultdict(lambda: defaultdict(int))
    for poi, index in zip(places, nearest):
        counts[edge_ids[index]][poi["properties"]["category"]] += 1
    return counts, distances.min(axis=1)


def pair_types(walk):
    """A/B/C/D pairs from shared u/v nodes; deduplicated across both endpoints."""
    at_node = defaultdict(list)
    for f in walk:
        p = f["properties"]
        for node in (p["u"], p["v"]):
            at_node[node].append((p["edge_id"], p["source_id"], p["block_id"]))
    pairs = {"A": set(), "B": set(), "C": set(), "D": set()}
    for segments in at_node.values():
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                (e1, s1, b1), (e2, s2, b2) = segments[i], segments[j]
                kind = ("A" if b1 == b2 else "D") if s1 != s2 else ("C" if b1 == b2 else "B")
                pairs[kind].add(tuple(sorted((e1, e2))))
    return pairs


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def bootstrap_median_diff(x, y, rng):
    """95% CI of median(x) - median(y), B resamples."""
    x, y = np.asarray(x), np.asarray(y)
    stats = np.empty(BOOTSTRAP_B)
    for b in range(BOOTSTRAP_B):
        stats[b] = (np.median(rng.choice(x, len(x), replace=True))
                    - np.median(rng.choice(y, len(y), replace=True)))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def analyse_area(area):
    walk, places = load_area(area)
    project = to_metres()
    counts, snap = attach_pois(walk, places, project)
    pairs = pair_types(walk)
    js = {kind: [] for kind in pairs}
    undefined = {}
    stratified = {}  # post-hoc diagnostic: both sides observed vs one side empty
    for kind, edge_pairs in pairs.items():
        skipped = 0
        both_observed, one_empty = [], []
        for e1, e2 in edge_pairs:
            c1, c2 = dict(counts.get(e1, {})), dict(counts.get(e2, {}))
            value = js_divergence(c1, c2)
            if value is None:
                skipped += 1
                continue
            js[kind].append(float(value))
            (both_observed if (c1 and c2) else one_empty).append(float(value))
        undefined[kind] = skipped
        stratified[kind] = {
            "n_both_observed": len(both_observed),
            "median_both_observed": float(np.median(both_observed)) if both_observed else None,
            "n_one_side_empty": len(one_empty),
            "share_one_side_empty": len(one_empty) / len(js[kind]) if js[kind] else None}

    # H1: B < A, one-sided
    a, b = np.array(js["A"]), np.array(js["B"])
    u, p = mannwhitneyu(b, a, alternative="less")
    delta = cliffs_delta(a, b)  # positive = A diverges more
    rng = np.random.default_rng(RNG_SEED)
    ci = bootstrap_median_diff(b, a, rng)

    # H3: within-block split vs data-derived B reference
    b_p75 = float(np.percentile(js["B"], 75)) if len(js["B"]) else None
    seg_block = {f["properties"]["edge_id"]: f["properties"]["block_id"] for f in walk}
    block_max = defaultdict(float)
    for e1, e2 in pairs["A"]:
        value = js_divergence(dict(counts.get(e1, {})), dict(counts.get(e2, {})))
        if value is not None:
            for block in {seg_block[e1], seg_block[e2]}:
                block_max[block] = max(block_max[block], value)
    split_share = (float(np.mean([v > b_p75 for v in block_max.values()]))
                   if b_p75 is not None and block_max else None)

    summary = {"n_pairs": {k: len(v) for k, v in pairs.items()},
               "n_with_js": {k: len(v) for k, v in js.items()},
               "n_both_empty": undefined,
               "median": {k: float(np.median(v)) if len(v) else None for k, v in js.items()},
               "iqr": {k: [float(np.percentile(v, 25)), float(np.percentile(v, 75))]
                       if len(v) else None for k, v in js.items()},
               "H1": {"U": float(u), "p_one_sided": float(p), "alpha": ALPHA,
                      "cliffs_delta_A_vs_B": delta, "ci95_median_B_minus_A": ci,
                      "supported": bool(p < ALPHA)},
               "H3": {"b_p75": b_p75, "n_blocks": len(block_max),
                      "split_share": split_share},
               "pois": len(places), "segments": len(walk),
               "snap_distance_m": {"median": float(np.median(snap)),
                                   "p90": float(np.percentile(snap, 90))},
               "stratified_posthoc": stratified,
               }
    detail = {k: [round(x, 6) for x in v] for k, v in js.items()}
    return summary, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_face_pilot_{stamp}"
    output.mkdir(parents=True)
    if any(output.iterdir()):
        raise SystemExit(f"refusing to write into non-empty directory: {output}")

    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "bootstrap": {"B": BOOTSTRAP_B, "rng_seed": RNG_SEED},
              "areas": {}}
    for area in AREAS:
        summary, detail = analyse_area(area)
        base = REPO / "data/processed/nyc-2026-11-09-block-inputs" / area
        summary["input_hashes"] = {name: digest(base / name)
                                   for name in ("walk.geojson", "places.geojson")}
        report["areas"][area] = summary
        (output / f"{area}_js_values.json").write_text(json.dumps(detail))
        print(area, json.dumps(summary["H1"], ensure_ascii=False))
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    lines = ["# 街面试点：街段是否比 block 更同质（预注册分析）", ""]
    for area, s in report["areas"].items():
        lines.append(f"## {area}（POI {s['pois']}，街段 {s['segments']}，吸附距离中位 "
                     f"{s['snap_distance_m']['median']:.1f} m / P90 {s['snap_distance_m']['p90']:.1f} m）")
        lines.append("")
        lines.append("| 配对 | 定义 | n | 有JS | 中位JS | IQR |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- |")
        names = {"A": "同块转角（块内不同街）", "B": "同源线跨界（隔街相望）",
                 "C": "同面延续", "D": "路口垂直（不同街不同块）"}
        for kind in "ABCD":
            median = s['median'][kind]
            iqr = s['iqr'][kind]
            lines.append(f"| {kind} | {names[kind]} | {s['n_pairs'][kind]} | {s['n_with_js'][kind]} "
                         f"| {'—' if median is None else f'{median:.4f}'} "
                         f"| {'—' if iqr is None else f'{iqr[0]:.4f}–{iqr[1]:.4f}'} |")
        h1 = s["H1"]
        lines.append("")
        lines.append(f"- H1（B<A，单侧 MWU，预注册）：U={h1['U']:.0f}，p={h1['p_one_sided']:.2e}，"
                     f"α={h1['alpha']}；Cliff's δ(A vs B)={h1['cliffs_delta_A_vs_B']:.3f}；"
                     f"median(B−A) 95%CI=[{h1['ci95_median_B_minus_A'][0]:.4f}, "
                     f"{h1['ci95_median_B_minus_A'][1]:.4f}]；支持={h1['supported']}")
        b_p75 = "—" if s['H3']['b_p75'] is None else f"{s['H3']['b_p75']:.4f}"
        split = "—" if s['H3']['split_share'] is None else f"{s['H3']['split_share']:.1%}"
        lines.append(f"- H3：块内最大JS超过B分布P75（{b_p75}）的 block 占比 "
                     f"{split}（{s['H3']['n_blocks']} 块）")
        def opt(value, fmt="{:.4f}"):
            return "—" if value is None else fmt.format(value)
        st = s["stratified_posthoc"]
        lines.append(f"- 事后诊断（非预注册）：A 双面有POI {st['A']['n_both_observed']} 对"
                     f"（中位 {opt(st['A']['median_both_observed'])}，单面空 {opt(st['A']['share_one_side_empty'], '{:.0%}')}）；"
                     f"B 双面有POI {st['B']['n_both_observed']} 对"
                     f"（中位 {opt(st['B']['median_both_observed'])}，单面空 {opt(st['B']['share_one_side_empty'], '{:.0%}')}）")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines))
    print(f"\nwritten: {output}")


if __name__ == "__main__":
    main()
