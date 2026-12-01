"""E-group figures: winner's evidence (E1 SoHo overlay, E2 stroll heat surface)."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_root = Path(__file__).resolve().parents[2]
for _p in ("demo", "demo/engine", "demo/data_prep"):
    sys.path.insert(0, str(_root / _p))
from figure_style import INK, BLUE, SLATE, ACCENT, GREY, DOUBLE, apply_fonts, caption, save, ramp

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"
apply_fonts()

MAPPING = {"A": 1.0, "C": 0.75, "B": 0.5, "D": 0.25, "E": 0.0}
NAMES = {"A": "闲逛", "B": "目的", "C": "混合", "D": "服务", "E": "非商业"}


def load_soho_consensus():
    """Two-annotator strict consensus stroll labels for SoHo (v1 research set)."""
    votes = defaultdict(dict)
    for annotator in ("001", "002"):
        path = ROOT / "data/annotations/nyc_streetview_v1/responses" / f"{annotator}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("area") == "soho" and row.get("field") == "stroll" and row.get("kind") == "rating":
                votes[row["block"]][row["annotator"]] = row["value"]
    return {b: both["001"] for b, both in votes.items()
            if "001" in both and "002" in both
            and both["001"] == both["002"] and both["001"] != "X"}


def _base_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8)
    ax.set_facecolor("white")


def figure_e1():
    """SoHo: demo recommended area overlaid on human-rated blocks."""
    from shapely.geometry import shape
    from area_engine import AreaEngine

    engine = AreaEngine()
    result = engine.recommend(299966.21, 61822.91, "shopping", 30,
                              depart_at="2026-12-01T14:00", enrich=False)
    area = shape(result["geometry"])

    consensus = load_soho_consensus()
    blocks = {f["properties"]["block_id"]: shape(f["geometry"])
              for f in json.loads((ROOT / "data/processed/nyc-2026-11-09-block-inputs/soho/blocks.geojson").read_bytes())["features"]}

    fig, ax = plt.subplots(figsize=DOUBLE)
    _base_axis(ax)
    ax.set_title("E1 · 胜出方案实测：SoHo 推荐片区 vs 人判 stroll 分数",
                 fontsize=13, color=INK, fontweight="bold", loc="left", pad=12)

    captured, missed, others = [], [], []
    for bid, geom in blocks.items():
        label = consensus.get(bid)
        center = geom.representative_point()
        inside = area.covers(center)
        if label in ("A", "E"):
            (captured if inside else missed).append((geom, label))
        else:
            others.append(geom)

    for geom in others:
        ax.fill(*geom.exterior.coords.xy, color="#F0F2F5", zorder=1)
    for geom, label in captured + missed:
        color = ACCENT if label == "A" else INK
        ax.fill(*geom.exterior.coords.xy, color=color, alpha=.75 if label == "A" else .55, zorder=2)

    ax.fill(*area.exterior.coords.xy, facecolor="none", edgecolor=BLUE,
            lw=2.6, zorder=4, linestyle="-")

    origin = shape({"type": "Point",
                    "coordinates": list(result["snap"]["coords"])})
    from pyproj import Transformer
    to_m = Transformer.from_crs(4326, 6538, always_xy=True).transform
    ax.plot(*to_m(origin.x, origin.y), marker="^", ms=11, color=INK, zorder=5)
    ax.annotate("起点（购物 · 30 分钟）", (to_m(origin.x, origin.y)), xytext=(8, -14),
                textcoords="offset points", fontsize=9, color=INK)

    n_a_in = sum(1 for g, l in captured if l == "A")
    n_e_in = sum(1 for g, l in captured if l == "E")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label=f"人判闲逛块 · 片区内 {n_a_in}"),
        plt.Rectangle((0, 0), 1, 1, color=INK, alpha=.55, label=f"人判非商业块 · 片区内 {n_e_in}"),
        plt.Line2D([0], [0], color=BLUE, lw=2.6, label=f"demo 推荐边界（{len(result['cells'])} 单元 · 约 {result['walk_minutes_upper']:.0f} 分钟）"),
        plt.Line2D([0], [0], marker="^", color=INK, lw=0, ms=10, label="查询起点"),
    ]
    ax.legend(handles=handles, fontsize=9, frameon=False, loc="upper left")
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    caption(fig, "推荐范围圈住闲逛块、避开非商业块即查准的直接视觉证据。未标注/中间类块淡灰显示（SoHo 窗口 v1 研究标注，两人共识 43 块参与判读）。")
    save(fig, "E1_soho_recommend_vs_labels", FIG)


def figure_e2():
    """Human stroll labels mapped to a continuous score, rendered as a heat surface."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    merged = json.loads((ROOT / "data/annotations/demo_stroll_exam_merged_v1.json").read_bytes())
    labels = {(b["area"], b["block"]): b["consensus"] for b in merged["blocks"] if b["consensus"]}

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    fig.suptitle("E2 · 人判『逛法景观』：五类标签 → 连续分数 → 热力面",
                 fontsize=13, color=INK, fontweight="bold", x=.01, ha="left")

    windows = [("上西区", "upper_west"), ("东村", "east_village"), ("Carnegie Hill", "carnegie_hill")]
    for ax, (name, area) in zip(axes, windows):
        _base_axis(ax)
        blocks = {f["properties"]["block_id"]: shape(f["geometry"])
                  for f in json.loads((ROOT / f"data/processed/nyc-2026-11-09-block-inputs/{area}/blocks.geojson").read_bytes())["features"]}
        for bid, geom in blocks.items():
            label = labels.get((area, bid))
            score = MAPPING.get(label)
            if score is None:
                ax.fill(*geom.exterior.coords.xy, color="#F0F2F5", zorder=1)
            else:
                color = ramp(256)(score)
                ax.fill(*geom.exterior.coords.xy, color=color, zorder=2)
            ax.plot(*geom.exterior.coords.xy, color="white", lw=.4, zorder=3)
        ax.set_title(f"{name}", fontsize=10.5, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=ramp(256)),
                         ax=axes, orientation="horizontal", fraction=.045, pad=.10)
    cbar.set_ticks([0, .25, .5, .75, 1])
    cbar.set_ticklabels(["E 非商业", "D 服务", "B 目的", "C 混合", "A 闲逛"])
    cbar.ax.tick_params(labelsize=9, colors=INK)
    cbar.set_label("连续逛法分（两极判据校准：A=1.0 … E=0.0）", fontsize=9, color=INK)
    caption(fig, "序数映射为主分析口径（ladder）；collapsed 变体作敏感性检验，方向结论一致。颜色越深越『值得逛』——负例窗口整体浅色即为均衡设计的直接呈现。")
    save(fig, "E2_stroll_heat_surface", FIG)


if __name__ == "__main__":
    figure_e1()
    figure_e2()
