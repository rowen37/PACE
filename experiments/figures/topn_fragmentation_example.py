"""One-off illustration for the POI-buffer exam: why the top-10 arm yields a
fragmented boundary while the demo formula yields one connected area, for the
same query (upper_west b009, books, 30 min) — the max-fragmentation case
(10 mutually disjoint discs, farthest POI 1507 m).

Reads the frozen exam row, recomputes both footprints deterministically
(same engine, same rules), renders both at the same map extent, and saves a
single PNG next to the exam results.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer
from shapely.geometry import shape, Point

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "annotation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo" / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo" / "data_prep"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_style import INK, BLUE, ACCENT, GREY, FONT
from streetview_common import ROOT
from business_hours import evaluate, visit_window

plt.rcParams["font.family"] = FONT
TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform

RESULTS = ROOT / "outputs/demo_stroll_exam_poibuf_v1/results.json"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
TARGET = {"area": "upper_west", "origin_block": "b009", "theme": "books"}
OUT = ROOT / "outputs/demo_stroll_exam_poibuf_v1/topn_fragmentation_example.png"


def pick_query():
    rows = json.loads(RESULTS.read_bytes())["queries"]
    row = next(r for r in rows
               if r["area"] == TARGET["area"] and r["origin_block"] == TARGET["origin_block"]
               and r["theme"] == TARGET["theme"] and r["status"] == "ok")
    return row


def topn_points(engine, theme, x, y, top_n=10):
    start, end = visit_window("2026-12-01T14:00", 30)
    origin = Point(x, y)
    picked = []
    for p in engine.area["pois"]:
        if theme not in p["themes"]:
            continue
        if evaluate(p, start, end)["status"] == "closed":
            continue
        picked.append((origin.distance(Point(p["xy"])), p["xy"], p["name"]))
    picked.sort(key=lambda v: v[0])
    return picked[:top_n]


def main():
    from area_engine import AreaEngine
    engine = AreaEngine()
    row = pick_query()

    demo = engine.recommend(row["x"], row["y"], row["theme"], row["budget"],
                            depart_at=row["depart_at"], enrich=False)
    demo_area = shape(demo["geometry"])
    radius = row["topn_radius_m"]
    pois = topn_points(engine, row["theme"], row["x"], row["y"])
    discs = [Point(xy).buffer(radius) for _, xy, _ in pois]

    features = json.loads((INPUTS / row["area"] / "blocks.geojson").read_bytes())["features"]
    from shapely.ops import transform as geom_transform
    block_geoms = [geom_transform(TO_M, shape(f["geometry"])) for f in features]

    # shared extent: demo + discs + origin, padded
    from shapely.geometry import MultiPoint
    everything = MultiPoint(list(demo_area.exterior.coords)
                            + [pt for d in discs for pt in d.exterior.coords]
                            + [(row["x"], row["y"])])
    x0, y0, x1, y1 = everything.bounds
    pad = max(x1 - x0, y1 - y0) * .08
    lims = (x0 - pad, x1 + pad, y0 - pad, y1 + pad)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6))
    fig.suptitle(f"同一查询的两个答案：demo 连成一片，top-10 切成 {len(discs)} 个孤岛"
                 f"（{row['area']} {row['origin_block']} · {row['theme']} · 30 分钟）",
                 fontsize=13, color=INK, fontweight="bold", x=.01, ha="left")

    for ax in axes:
        ax.set_facecolor("white")
        for g in block_geoms:
            ax.fill(*g.exterior.coords.xy, color="#F0F2F5", zorder=1)
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        # scale bar (200 m)
        sbx = lims[0] + (lims[1] - lims[0]) * .06
        sby = lims[2] + (lims[3] - lims[2]) * .06
        ax.plot([sbx, sbx + 200], [sby, sby], color=INK, lw=2, zorder=6)
        ax.text(sbx + 100, sby + (lims[3] - lims[2]) * .015, "200 m", fontsize=8,
                color=INK, ha="center", zorder=6)

    left, right = axes

    # left: demo
    left.fill(*demo_area.exterior.coords.xy, color=ACCENT, alpha=.30, zorder=2)
    left.plot(*demo_area.exterior.coords.xy, color=BLUE, lw=2.4, zorder=4)
    left.plot(row["x"], row["y"], marker="^", ms=11, color=INK, zorder=5)
    left.set_title(f"demo 生长：1 个连通片，步行 {demo['walk_minutes_upper']:.0f} 分钟走完",
                   fontsize=11, color=BLUE, loc="left", pad=10)
    left.annotate(f"足迹 {row['footprint_demo_m2']/1e4:.1f} ha · {row['n_cells']} 个街区单元",
                  (lims[0] + (lims[1]-lims[0])*.06, lims[2] + (lims[3]-lims[2])*.88),
                  fontsize=9, color=INK)

    # right: top-10 discs
    for d in discs:
        right.fill(*d.exterior.coords.xy, color=ACCENT, alpha=.30, zorder=2)
        right.plot(*d.exterior.coords.xy, color=BLUE, lw=1.2, zorder=4)
    for dist, xy, name in pois:
        right.plot(*xy, "o", ms=4.5, color=INK, zorder=5)
    right.plot(row["x"], row["y"], marker="^", ms=11, color=INK, zorder=5)
    right.set_title(f"top-10 POI 缓冲：{len(discs)} 个互不相连的圆盘（单盘半径 {radius:.0f} m）",
                    fontsize=11, color=BLUE, loc="left", pad=10)
    far = max(pois, key=lambda v: v[0])
    right.annotate(f"最远书店 {far[0]:.0f} m\n「{far[2]}」", xy=(far[1][0], far[1][1]),
                   xytext=(12, 12), textcoords="offset points", fontsize=8.5, color=INK,
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
    right.annotate(f"总面积同样 {row['topn_footprint_m2']/1e4:.1f} ha，但散布在 "
                   f"{row['topn_farthest_m']:.0f} m 范围内",
                   (lims[0] + (lims[1]-lims[0])*.06, lims[2] + (lims[3]-lims[2])*.88),
                   fontsize=9, color=INK)

    fig.text(.01, .015,
             "为什么碎：top-10 按欧氏距离取最近 10 家主题店（本例书店彼此相隔数百米），"
             "面积预算只约束总面积 Σπr²=r 校准到与 demo 足迹等积 → 每盘仅 "
             f"{radius:.0f} m，圆盘间距 >> 2r，故不交叠；demo 受邻接约束逐格生长，"
             "步行网再强制内部回路 ≤ 30 分钟。",
             fontsize=9, color=GREY)
    fig.tight_layout(rect=(0, .05, 1, .94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved: {OUT}")
    print(f"query: {TARGET}, discs={len(discs)}, radius={radius:.1f} m, "
          f"farthest={row['topn_farthest_m']:.0f} m, footprint={row['footprint_demo_m2']/1e4:.2f} ha")


if __name__ == "__main__":
    main()
