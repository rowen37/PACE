"""D-group figures: multi-dimension breakdown (D1) and precision-vs-footprint (D2)."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import INK, BLUE, SLATE, ACCENT, GREY, DOUBLE, apply_fonts, caption, save

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"
apply_fonts()

d = json.loads((ROOT / "outputs/demo_stroll_exam_balanced_v1/results.json").read_bytes())
rows = [r for r in d["queries"] if r["status"] == "ok"]


def _axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=9)


def figure_d1():
    """Three-panel: per-area precision, per-theme precision, refusal behavior."""
    fig, axes = plt.subplots(1, 3, figsize=DOUBLE)
    fig.suptitle("D1 · 主指标之外：分区、分主题、拒绝行为",
                 fontsize=13, color=INK, fontweight="bold", x=.01, ha="left")

    # panel 1: per-area
    ax = axes[0]; _axis(ax)
    areas = ("upper_west", "east_village", "carnegie_hill")
    labels = ("上西区\n(正例)", "东村\n(正例)", "Carnegie Hill\n(负例)")
    precisions, counts = [], []
    for area in areas:
        values = [r["precision_demo"] for r in rows
                  if r["area"] == area and r.get("precision_demo") is not None]
        precisions.append(np.mean(values) if values else 0.0)
        counts.append(len(values))
    bars = ax.bar(labels, precisions, color=[BLUE, "#9DC3E6", "#E8EAEE"],
                  edgecolor=INK, linewidth=.8)
    bars[2].set_edgecolor(SLATE); bars[2].set_linestyle("--")
    for bar, value, n in zip(bars, precisions, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, value + .02, f"{value:.0%}",
                ha="center", fontsize=10, color=INK, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, max(value / 2, .06), f"n={n}",
                ha="center", fontsize=8, color="white" if bar.get_facecolor()[0] < .5 else INK)
    ax.axhline(0.661, color=INK, lw=1, ls="--", alpha=.5)
    ax.text(2.42, .68, "基率", fontsize=8, color=INK, ha="right")
    ax.set_title("分区查准", fontsize=10.5, color=INK)
    ax.set_ylim(0, 1)

    # panel 2: per-theme
    ax = axes[1]; _axis(ax)
    themes = ("shopping", "food", "coffee", "dessert", "art", "books")
    theme_names = {"shopping": "购物", "food": "美食", "coffee": "咖啡",
                   "dessert": "甜品", "art": "艺术", "books": "书店"}
    t_demo, t_circ = [], []
    for theme in themes:
        sub = [r for r in rows if r["theme"] == theme]
        t_demo.append(np.mean([r["precision_demo"] for r in sub if r.get("precision_demo") is not None] or [0]))
        t_circ.append(np.mean([r["precision_matched"] for r in sub if r.get("precision_matched") is not None] or [0]))
    x = np.arange(len(themes)); w = .38
    ax.bar(x - w / 2, t_demo, w, color=BLUE, label="demo")
    ax.bar(x + w / 2, t_circ, w, color=SLATE, label="等脚印圆")
    ax.set_xticks(x, [theme_names[t] for t in themes])
    ax.axhline(0.661, color=INK, lw=1, ls="--", alpha=.5)
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    ax.set_title("分主题查准（书店主题优势最大）", fontsize=10.5, color=INK)
    ax.set_ylim(0, 1)

    # panel 3: refusal vs hard-recommend
    ax = axes[2]; _axis(ax)
    all_queries = d["queries"]
    per_area = {}
    for area in ("upper_west", "east_village", "carnegie_hill"):
        sub = [r for r in all_queries if r["area"] == area]
        refuse = sum(1 for r in sub if r["status"] != "ok")
        per_area[area] = (refuse, len(sub) - refuse)
    labels = ("上西区", "东村", "Carnegie Hill")
    refusals = [per_area[a][0] for a in ("upper_west", "east_village", "carnegie_hill")]
    recommends = [per_area[a][1] for a in ("upper_west", "east_village", "carnegie_hill")]
    x = np.arange(3)
    ax.bar(x, recommends, .5, color=BLUE, label="返回推荐")
    ax.bar(x, refusals, .5, bottom=recommends, color=INK, label="诚实拒绝")
    for i, (ref, rec) in enumerate(zip(refusals, recommends)):
        ax.text(i, rec + ref + .4, f"拒{ref}/总{ref + rec}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.legend(fontsize=8.5, frameon=False, loc="center left")
    ax.set_title("拒绝行为（负例区 0 拒绝 = 已登记缺陷）", fontsize=10.5, color=INK)
    ax.set_ylim(0, max(r + f for r, f in zip(recommends, refusals)) + 8)

    caption(fig, "分区/分主题未做多重校正，作为观察项报告。负例区查准 0% 与 0 拒绝共同刻画『不识贫』缺陷（修复已注册：绝对分门槛）。")
    fig.tight_layout(rect=[0, .05, 1, .94])
    save(fig, "D1_multidimension", FIG)


def figure_d2():
    """Precision vs footprint size per method."""
    fig, ax = plt.subplots(figsize=DOUBLE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)

    pairs = [(r["footprint_m2"] / 10000, r["precision_demo"])
             for r in rows if r.get("footprint_m2") and r.get("precision_demo") is not None]
    demo_fp = [p[0] for p in pairs]
    demo_pr = [p[1] for p in pairs]
    ax.scatter(demo_fp, demo_pr, s=22, c=BLUE, alpha=.55,
               edgecolors="white", linewidths=.3, label="demo 各查询 (n=%d)" % len(demo_fp))

    ax.axhline(0.732, color=BLUE, lw=1.6, label="demo 均值 73.2%")
    ax.axhline(0.661, color=INK, lw=1.2, ls="--", alpha=.6, label="乱圈基率 66.1%")

    ax.set_xlabel("推荐脚印面积（万㎡，对数轴）", fontsize=10)
    ax.set_ylabel("每查询查准", fontsize=10)
    ax.set_xscale("log")
    ax.set_title("D2 · 查准 vs 推荐脚印：小而准不是靠缩小范围换的",
                 fontsize=13, color=INK, fontweight="bold", loc="left", pad=12)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.tick_params(colors=INK, labelsize=9)

    caption(fig, "脚印与查准无相关趋势——demo 的超额来自选址质量而非『只圈最有把握的一小块』。等脚印圆基线已在查准上配平面积（见 C3）。")
    save(fig, "D2_precision_footprint", FIG)


if __name__ == "__main__":
    figure_d1()
    figure_d2()
