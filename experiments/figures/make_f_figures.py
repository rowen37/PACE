"""F-group figures: perception layers as heat maps (F1 six dimensions, F2 GCN)."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import INK, BLUE, SLATE, ACCENT, GREY, apply_fonts, caption, save, ramp

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"
apply_fonts()

DIMS = ("lively", "boring", "depressing", "safety", "beautiful", "wealthy")
NAMES = {"lively": "热闹", "boring": "无聊", "depressing": "压抑",
         "safety": "安全感", "beautiful": "美感", "wealthy": "富足"}


def _axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")


def figure_f1():
    """Six perception dimensions, predicted on every walk segment by the demo formula."""
    from shapely.geometry import shape

    city = json.loads((ROOT / "outputs/pace_manhattan/city.json").read_bytes())
    perception = json.loads((ROOT / "outputs/pace_manhattan/perception.json").read_bytes())
    segments = city["segments"]
    preds = perception["predictions"]
    seg_tree = {s["id"]: s for s in segments} if "id" in segments[0] else None
    # segment order in city.json aligns with prediction arrays (train_city contract)
    xs_all, ys_all = [], []
    for s in segments:
        coords = s["coords"]
        xs_all.append(coords[0][0]); ys_all.append(coords[0][1])
    length = len(segments)

    fig, axes = plt.subplots(2, 3, figsize=(11, 8.2))
    fig.suptitle("F1 · 感知层六维热力图：地图特征推断的全岛路段分",
                 fontsize=13, color=INK, fontweight="bold", x=.01, ha="left")
    cmap = ramp(256)
    for ax, dim in zip(axes.flat, DIMS):
        _axis(ax)
        values = np.array(preds.get(dim, np.full(length, np.nan)), dtype=float)
        order = np.argsort(np.nan_to_num(values, nan=-1))
        step = max(1, length // 26000)  # thin strokes for legibility
        for i in order[::step]:
            s = segments[i]
            coords = s["coords"]
            v = values[i]
            ax.plot([c[0] for c in coords], [c[1] for c in coords],
                    lw=.7, color=cmap(np.nan_to_num(v, nan=0.0)), alpha=.85,
                    solid_capstyle="round")
        valid = values[~np.isnan(values)]
        spread = float(np.nanmax(valid) - np.nanmin(valid))
        subtitle = f"{NAMES[dim]}（{dim}）"
        note = "常数退化 — 无空间区分" if spread < 1e-6 else ""
        ax.set_title(subtitle + (f" · {note}" if note else ""), fontsize=10, color=INK)

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=axes,
                        orientation="horizontal", fraction=.04, pad=.04)
    cbar.set_label("预测分（0–1，逐维归一）", fontsize=9, color=INK)
    cbar.ax.tick_params(labelsize=8, colors=INK)
    caption(fig, "模型为 demo 感知层（2 跳图 ridge，Place Pulse 444 点训练）。美感维已如实退化为常数——这正是界面只保留有效维、并在方法文档中披露的原因。")
    save(fig, "F1_six_dimension_heatmap", FIG)


def figure_f2():
    """GCN ordinal browse scores over exam-window blocks."""
    from shapely.geometry import shape

    gcn = json.loads((ROOT / "outputs/gcn_stroll_ordinal_v1/results.json").read_bytes())
    scores = gcn["runs"]["ladder"]["exam_block_scores"]
    merged = json.loads((ROOT / "data/annotations/demo_stroll_exam_merged_v1.json").read_bytes())
    labels = {(b["area"], b["block"]): b["consensus"] for b in merged["blocks"] if b["consensus"]}

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    fig.suptitle("F2 · 学习分（GCN 序数）在考窗的空间分布：为什么它不敢用",
                 fontsize=13, color=INK, fontweight="bold", x=.01, ha="left")
    cmap = ramp(256)
    windows = [("上西区", "upper_west"), ("东村", "east_village"), ("Carnegie Hill", "carnegie_hill")]
    stats = {}
    for ax, (name, area) in zip(axes, windows):
        _axis(ax)
        blocks = {f["properties"]["block_id"]: shape(f["geometry"])
                  for f in json.loads((ROOT / f"data/processed/nyc-2026-11-09-block-inputs/{area}/blocks.geojson").read_bytes())["features"]}
        area_scores = scores.get(area, {})
        pos, neg = [], []
        for bid, geom in blocks.items():
            v = area_scores.get(bid)
            if v is None:
                ax.fill(*geom.exterior.coords.xy, color="#F0F2F5", zorder=1)
            else:
                ax.fill(*geom.exterior.coords.xy, color=cmap(v), zorder=2)
                label = labels.get((area, bid))
                if label == "A":
                    pos.append(v)
                elif label == "E":
                    neg.append(v)
            ax.plot(*geom.exterior.coords.xy, color="white", lw=.4, zorder=3)
        if pos and neg:
            auc = float((np.array(pos)[:, None] > np.array(neg)[None, :]).mean()
                        + .5 * (np.array(pos)[:, None] == np.array(neg)[None, :]).mean())
        else:
            auc = float("nan")
        stats[area] = auc
        ax.set_title(f"{name} · 两极 AUC {auc:.2f}" if pos and neg else name, fontsize=10, color=INK)

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=axes,
                        orientation="horizontal", fraction=.045, pad=.10)
    cbar.set_label("GCN 序数分（P(值得逛)，越深越高）", fontsize=9, color=INK)
    cbar.ax.tick_params(labelsize=8, colors=INK)
    caption(fig, "训练区 CV Spearman 0.43 的信号到考窗即衰减（东村残留、上西≈无、负例窗反而偏深）——视觉上直接可见『不可部署』。")
    save(fig, "F2_gcn_scores_heatmap", FIG)


if __name__ == "__main__":
    figure_f1()
    figure_f2()
