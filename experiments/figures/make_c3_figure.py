"""C3 · per-query precision distribution: demo vs footprint-matched circle."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import INK, BLUE, SLATE, GREY, DOUBLE, new_figure, apply_fonts, caption, save

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"
apply_fonts()

d = json.loads((ROOT / "outputs/demo_stroll_exam_balanced_v1/results.json").read_bytes())
rows = [r for r in d["queries"] if r["status"] == "ok"]
demo = np.array([r["precision_demo"] for r in rows if r.get("precision_demo") is not None])
circ = np.array([r["precision_matched"] for r in rows if r.get("precision_matched") is not None])

fig, ax = new_figure(DOUBLE, "C3 · 逐查询查准分布：demo vs 同大小原地圆")

positions = [1, 1.55]
bp = ax.boxplot([demo, circ], positions=positions, widths=.34, showmeans=True,
                patch_artist=True, meanprops=dict(marker="D", markerfacecolor="white",
                                                 markeredgecolor=INK, markersize=5),
                medianprops=dict(color=INK, lw=1.6),
                flierprops=dict(marker="o", markersize=3.5, markerfacecolor=SLATE,
                                markeredgecolor="none", alpha=.6))
for patch, color in zip(bp["boxes"], [BLUE, SLATE]):
    patch.set_facecolor(color)
    patch.set_alpha(.85)
    patch.set_edgecolor(INK)
    patch.set_linewidth(1.1)
for whisk, cap in zip(bp["whiskers"], bp["caps"]):
    whisk.set_color(INK); whisk.set_linewidth(1.1)
    cap.set_color(INK); cap.set_linewidth(1.1)

rng = np.random.default_rng(7)
for values, position, color in ((demo, 1, BLUE), (circ, 1.55, SLATE)):
    jitter = rng.uniform(-.09, .09, len(values))
    ax.scatter(np.full(len(values), position) + jitter, values, s=13, c=color,
               alpha=.5, edgecolors="white", linewidths=.3, zorder=3)

ax.axhline(0.661, color=INK, lw=1.1, ls="--", alpha=.55)
ax.text(1.92, 0.665, "乱圈基率 66.1%", fontsize=9, color=INK, ha="right", va="bottom")

for values, position, color, label in ((demo, 1, BLUE, "73.2%"), (circ, 1.55, SLATE, "68.0%")):
    mean = values.mean()
    ax.text(position + .18, mean, f"均值 {label}", fontsize=10, color=color,
            fontweight="bold", va="center")

ax.set_xticks(positions, ["demo 统计配方\n(n=%d 查询)" % len(demo),
                          "等脚印圆基线\n（同样大小，原地画圈）"])
ax.set_ylabel("每查询查准（推荐范围内两极标注块的好街占比）", fontsize=10)
ax.set_xlim(.7, 2.0)
ax.set_ylim(-.05, 1.08)

wins = sum(1 for r in rows if r.get("precision_demo") is not None and r.get("precision_matched") is not None
           and r["precision_demo"] > r["precision_matched"])
losses = sum(1 for r in rows if r.get("precision_demo") is not None and r.get("precision_matched") is not None
             and r["precision_demo"] < r["precision_matched"])
ties = sum(1 for r in rows if r.get("precision_demo") is not None and r.get("precision_matched") is not None
           and r["precision_demo"] == r["precision_matched"])
caption(fig, f"配对逐题：demo 胜 {wins} / 负 {losses} / 平 {ties}（均衡考卷 113 个有效查询）。分布不含 Carnegie Hill 的 0 分查询——"
             f"该窗口两法皆 0，另见 D 组分区披露。")
save(fig, "C3_precision_distribution", FIG)
