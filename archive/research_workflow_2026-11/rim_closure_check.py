#!/usr/bin/env python3
"""Rim closure forensic check (2026-11-19).

问题：给定一套官方街道集合（与 SoHo Broadway BID 相交的命名街道段），
渲染规则"沿这些街道的第一排地块拼装"能否拼出与官方 BID 范围一致的
多边形？残差（对不上的地块）集中在哪里？

定位：几何取证，不是模型得分。BID 只作事后几何参照（与
MAPPLUTO_AND_INFOMAP_PILOT 同一口径；该试点的地块 IoU 上限 0.999998
一并引用作天花板）。几何常数：街道中心线到地块的缓冲距离（默认 20 m
= 半路权 + 步道余量；敏感性 15/25 m 同报），地位同 4.5 km/h。

用法：
  .venv/bin/python experiments/rim_closure_check.py \
      --output outputs/rim_closure_check_2026-11-19
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import transform, unary_union
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
# EPSG:6538 的坐标轴单位经实测为米（对照 streets.geojson 的 length_m 字段
# 与 MAPPLUTO 试点的 7.2 公顷口径，2026-11-19 验证）。换算因子保留为 1，
# 所有距离/面积直接以米计。
FT_TO_M = 1.0
SRC = "EPSG:4326"
DST = "EPSG:6538"  # 与 nyc_boundary_pilot / MAPPLUTO 试点一致
PARCEL_CEILING = 0.999998  # MAPPLUTO_AND_INFOMAP_PILOT：SoHo 地块最佳组合 IoU

STREETS = ROOT / "data/processed/nyc-street-units-2026-11-18/soho/streets.geojson"
PARCELS = ROOT / "data/raw/nyc/mappluto_live_snapshot/soho.geojson"
BIDS = ROOT / "data/annotations/nyc_boundary_pilot/commercial_bids.geojson"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_geojson(path: Path):
    doc = json.loads(path.read_text())
    return [(shape(f["geometry"]), f.get("properties") or {}) for f in doc["features"]]


def to_state_plane(geom):
    tr = Transformer.from_crs(SRC, DST, always_xy=True)
    return transform(tr.transform, geom)


def polygon_exterior_paths(geom):
    geoms = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    for g in geoms:
        if g.is_empty:
            continue
        yield list(g.exterior.coords)
        for hole in g.interiors:
            yield list(hole.coords)


def line_paths(geom):
    yield list(geom.coords)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--buffers-m", default="15,20,25")
    ap.add_argument("--primary-m", type=float, default=20.0)
    ap.add_argument("--area", default="soho")
    ap.add_argument("--output", default="outputs/rim_closure_check_2026-11-19")
    args = ap.parse_args()

    streets_raw = load_geojson(STREETS)
    parcels_raw = load_geojson(PARCELS)
    bids_raw = load_geojson(BIDS)

    streets = [(to_state_plane(g), p) for g, p in streets_raw]
    parcels = [make_valid(to_state_plane(g)) for g, _ in parcels_raw if g.area > 0]
    bid = next(
        make_valid(to_state_plane(g))
        for g, p in bids_raw
        if p.get("f_all_bi_2") == "SoHo Broadway"
    )

    # 参照面：BID 与地块空间的交（道路不属于地块，两侧都落在地块空间内，
    # 与地块上限口径一致；地块快照已按研究窗口裁切）。
    parcels_union = unary_union(parcels)
    reference = bid.intersection(parcels_union)

    # 事实核对（2026-11-19 发现）：BID 官方多边形不含路床——它由业主地块
    # 拼成，距街道中心线 ≈ 12 m（半路权）。因此官方边界本身就是"沿街第一排"
    # 的 rim；"BID 内街道"须按邻接定义，而非中心线入面。
    min_street_dist_m = min(g.distance(bid) for g, _ in streets) * FT_TO_M

    # 街道集合的两个透明变体（邻接常数 = 半路权，同一物理常数族）
    def segment_midpoint(seg):
        return seg.interpolate(0.5, normalized=True)

    sel_intersect = [g for g, _ in streets if g.distance(bid) <= 20.0 / FT_TO_M]
    sel_midpoint = [
        g
        for g, _ in streets
        if segment_midpoint(g).distance(bid) <= 20.0 / FT_TO_M
    ]
    # 走廊变体：BID 得名于其骨干街（SoHo Broadway），只用 Broadway 自己的
    # 段作街道集——检验"过度延伸是否来自横街整段原子"。
    sel_corridor = [
        g
        for g, p in streets
        if p.get("name") == "Broadway" and g.distance(bid) <= 20.0 / FT_TO_M
    ]

    buffers = [float(x) for x in args.buffers_m.split(",")]
    results = {}
    for variant, segs in (
        ("adjacent", sel_intersect),
        ("midpoint-adjacent", sel_midpoint),
        ("corridor-broadway", sel_corridor),
    ):
        for buf_m in buffers:
            buf_ft = buf_m / FT_TO_M
            reach = unary_union([seg.buffer(buf_ft) for seg in segs]) if segs else None
            if reach is None or reach.is_empty:
                results[f"{variant}@{buf_m:g}m"] = {"n_streets": len(segs), "iou": None}
                continue
            sel_mask = [p.intersection(reach).area > 0 for p in parcels]
            cand = unary_union([p for p, m in zip(parcels, sel_mask) if m])
            inter = cand.intersection(reference).area
            union = cand.union(reference).area
            results[f"{variant}@{buf_m:g}m"] = {
                "n_streets": len(segs),
                "n_parcels_selected": int(sum(sel_mask)),
                "iou": round(inter / union, 4) if union else None,
                "recall_of_reference": round(inter / reference.area, 4),
                "precision_of_candidate": round(inter / cand.area, 4) if cand.area else None,
            }

    # 主设定残差分析（intersect @ primary buffer）
    buf_ft = args.primary_m / FT_TO_M
    reach = unary_union([seg.buffer(buf_ft) for seg in sel_intersect])
    sel_mask = [p.intersection(reach).area > 0 for p in parcels]
    seg_union = unary_union(sel_intersect)
    missed, extra = [], []
    for p, m in zip(parcels, sel_mask):
        frac_in = p.intersection(reference).area / p.area if p.area else 0.0
        if frac_in >= 0.5 and not m:
            dist_m = p.distance(seg_union) * FT_TO_M
            missed.append({"dist_to_nearest_selected_street_m": round(dist_m, 1)})
        elif m and frac_in < 0.5:
            centroid = p.centroid
            dist_m = centroid.distance(bid.boundary) * FT_TO_M
            extra.append({"centroid_dist_to_bid_boundary_m": round(dist_m, 1)})

    def summarize(items, key):
        vals = sorted(x[key] for x in items)
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals),
            "median": round(vals[len(vals) // 2], 1),
            "min": round(vals[0], 1),
            "max": round(vals[-1], 1),
        }

    metrics = {
        "question": "first-row parcel assembly along official street set vs BID extent",
        "constants": {
            "buffer_primary_m": args.primary_m,
            "buffer_sensitivity_m": buffers,
            "buffer_provenance": "half right-of-way + sidewalk margin, physical constant",
            "parcel_in_bid_threshold": 0.5,
            "projection": DST,
        },
        "inputs": {
            "streets": str(STREETS.relative_to(ROOT)),
            "parcels": str(PARCELS.relative_to(ROOT)),
            "bid": str(BIDS.relative_to(ROOT)),
            "sha256": {p.name: sha256(p) for p in (STREETS, PARCELS, BIDS)},
        },
        "reference": {
            "bid_area_m2": round(bid.area * FT_TO_M**2, 1),
            "reference_area_m2": round(reference.area * FT_TO_M**2, 1),
            "n_parcels_total": len(parcels),
            "bid_excludes_streetbed": True,
            "min_street_centerline_to_bid_m": round(min_street_dist_m, 1),
        },
        "grid": results,
        "residuals_primary": {
            f"adjacent@{args.primary_m:g}m": {
                "missed_in_bid_not_selected": summarize(
                    missed, "dist_to_nearest_selected_street_m"
                ),
                "extra_selected_not_in_bid": summarize(
                    extra, "centroid_dist_to_bid_boundary_m"
                ),
            }
        },
        "context": {"parcel_assembly_ceiling_from_mappluto_pilot": PARCEL_CEILING},
    }

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    # 残差图：主设定（adjacent）与走廊变体各一张
    def draw_map(segs, mask, variant, fname):
        fig, ax = plt.subplots(figsize=(9, 9))
        for g, _ in streets:
            xs = [c[0] for c in g.coords]
            ys = [c[1] for c in g.coords]
            ax.plot(xs, ys, color="#bbbbbb", lw=0.6, zorder=1)
        for g in segs:
            xs = [c[0] for c in g.coords]
            ys = [c[1] for c in g.coords]
            ax.plot(xs, ys, color="#555555", lw=1.4, zorder=1.5)
        for p, m in zip(parcels, mask):
            frac_in = p.intersection(reference).area / p.area if p.area else 0.0
            if m and frac_in >= 0.5:
                color = "#7fbf7f"  # 选中且在 BID 内
            elif m:
                color = "#ff9a3c"  # 选中但主要在 BID 外（过度延伸）
            elif frac_in >= 0.5:
                color = "#d62728"  # 在 BID 内但未选中（漏）
            else:
                color = "#eeeeee"  # 无关
            for ring in polygon_exterior_paths(p):
                xs = [c[0] for c in ring]
                ys = [c[1] for c in ring]
                ax.fill(xs, ys, facecolor=color, edgecolor="white", lw=0.2, zorder=2)
        for ring in polygon_exterior_paths(bid):
            xs = [c[0] for c in ring]
            ys = [c[1] for c in ring]
            ax.plot(xs, ys, color="#1f77b4", lw=1.8, zorder=3)
        key = f"{variant}@{args.primary_m:g}m"
        r = results[key]
        ax.set_title(
            f"SoHo Broadway BID — first-row parcel assembly ({key})\n"
            f"IoU {r['iou']} (recall {r['recall_of_reference']} / precision {r['precision_of_candidate']})"
            f"  vs parcel ceiling {PARCEL_CEILING}"
        )
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.savefig(out_dir / fname, dpi=160, bbox_inches="tight")
        plt.close(fig)

    corridor_mask = None
    if sel_corridor:
        reach_c = unary_union([seg.buffer(buf_ft) for seg in sel_corridor])
        corridor_mask = [p.intersection(reach_c).area > 0 for p in parcels]
    draw_map(sel_intersect, sel_mask, "adjacent", "map_adjacent.png")
    if corridor_mask is not None:
        draw_map(sel_corridor, corridor_mask, "corridor-broadway", "map_corridor.png")

    print(json.dumps(metrics["grid"], indent=2))
    print(json.dumps(metrics["residuals_primary"], indent=2))
    print(f"\nwrote {out_dir/'metrics.json'} and maps")


if __name__ == "__main__":
    main()
