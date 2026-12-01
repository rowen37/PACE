"""B-group figures: data foundations (camera points, Place Pulse, label quality)."""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (INK, BLUE, SLATE, ACCENT, GREY, SINGLE, DOUBLE,
                           new_figure, apply_fonts, caption, save, ramp)

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"

apply_fonts()



def land_outline(land):
    """Yield exterior rings for Polygon or MultiPolygon land geometry."""
    if land.geom_type == "Polygon":
        yield land.exterior.coords.xy
    else:
        for part in land.geoms:
            yield part.exterior.coords.xy


def load_points(area, dataset):
    path = dataset / "points" / f"{area}_points.geojson"
    return [(f["geometry"]["coordinates"][0], f["geometry"]["coordinates"][1])
            for f in json.loads(path.read_bytes())["features"]]


def figure_b1():
    """Street-view camera positions across all annotated windows on Manhattan."""
    fig, ax = new_figure(DOUBLE, "B1 · 街景标注机位分布")
    from shapely.geometry import shape

    land = shape(json.loads((ROOT / "outputs/pace_manhattan/city.json").read_bytes())["land"])
    for xs, ys in land_outline(land):
        ax.fill(xs, ys, color="#F0F2F5", zorder=1)
        ax.plot(xs, ys, color="#C6CCD4", lw=1.0, zorder=2)

    groups = [
        ("研究线 v1（SoHo/HY/NoMad）", "nyc_streetview_v1", ["soho", "hudson_yards", "nomad"], SLATE, 7),
        ("正例考窗（上西区+东村）", "demo_stroll_eval_v1", ["upper_west", "east_village"], BLUE, 12),
        ("负例考窗（Carnegie Hill）", "demo_stroll_neg_v1", ["carnegie_hill"], ACCENT, 26),
    ]
    for label, dataset, areas, color, size in groups:
        pts = []
        for a in areas:
            pts.extend(load_points(a, ROOT / "data/annotations" / dataset))
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=size, c=color,
                       label=f"{label} · {len(pts)} 点", zorder=3, alpha=.85, edgecolors="white", linewidths=.4)
    ax.set_xlabel("经度", fontsize=10); ax.set_ylabel("纬度", fontsize=10)
    ax.set_aspect(1.19)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    caption(fig, "圆点大小 ∝ 抽样密度；各窗口整窗普查（非商圈精选）。Flushing 窗口不在曼哈顿岛上，故未画。")
    save(fig, "B1_camera_points", FIG)


def figure_b2():
    """Place Pulse observation points on Manhattan."""
    fig, ax = new_figure(SINGLE, "B2 · Place Pulse 街景人判点位（外部数据）")
    from shapely.geometry import shape

    land = shape(json.loads((ROOT / "outputs/pace_manhattan/city.json").read_bytes())["land"])
    for xs, ys in land_outline(land):
        ax.fill(xs, ys, color="#F0F2F5", zorder=1)
        ax.plot(xs, ys, color="#C6CCD4", lw=1.0, zorder=2)

    data = json.loads((ROOT / "data/raw/manhattan-demo/placepulse_points.json").read_bytes())
    points = data["points"]
    ax.scatter([p["coords"][0] for p in points], [p["coords"][1] for p in points],
               s=14, c=BLUE, edgecolors="white", linewidths=.4, zorder=3)
    counts = Counter()
    for p in points:
        for dim in p["attributes"]:
            counts[dim] += p["attributes"][dim][1]
    note = " · ".join(f"{k}:{v}" for k, v in counts.most_common())
    ax.set_xlabel("经度", fontsize=10); ax.set_ylabel("纬度", fontsize=10)
    ax.set_aspect(1.19)
    ax.text(.01, -.13, f"每维人判样本量：{note[:80]}", transform=ax.transAxes, fontsize=8.5, color=GREY)
    caption(fig, f"共 {len(points)} 个点位（六维各自 421–444 点）。此为外部数据，与本项目自标 stroll 考卷相互独立。")
    save(fig, "B2_placepulse_points", FIG)


def figure_b3():
    """Annotation quality triptych: class mix, agreement, repeatability."""
    fig, axes = plt.subplots(1, 3, figsize=DOUBLE)
    fig.suptitle("B3 · 人判考卷的构成与质量（两轮合并）", fontsize=13, color=INK,
                 fontweight="bold", x=.01, ha="left")
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)

    names = {"A": "闲逛", "C": "混合", "D": "服务", "B": "目的", "E": "非商业"}
    merged = json.loads((ROOT / "data/annotations/demo_stroll_exam_merged_v1.json").read_bytes())
    dist = Counter()
    for b in merged["blocks"]:
        if b["consensus"]:
            dist[b["consensus"]] += 1
    keys = ["A", "C", "B", "D", "E"]
    colors = [ACCENT, "#9DC3E6", "#7A8BA3", "#4A5568", INK]
    axes[0].bar([names[k] for k in keys], [dist[k] for k in keys], color=colors)
    axes[0].set_title("考卷五类分布（122 块共识）", fontsize=10.5, color=INK)
    for i, k in enumerate(keys):
        axes[0].text(i, dist[k] + 1, str(dist[k]), ha="center", fontsize=9, color=INK)

    rounds = [("正例轮（上西+东村）", ROOT / "data/annotations/demo_stroll_eval_v1/stroll_consensus_v1.json"),
              ("负例轮（CH）", ROOT / "data/annotations/demo_stroll_neg_v1/stroll_consensus_v1.json")]
    rows = []
    for label, path in rounds:
        d = json.loads(path.read_bytes())
        rows.append((label, d["agreement"]["raw_agreement"], d["agreement"]["cohens_kappa"],
                     d["agreement"]["two_pole_agreement"]))
    x = np.arange(3)
    w = .34
    axes[1].bar(x - w / 2, [rows[0][1], rows[0][2], rows[0][3]], w, color=BLUE, label=rows[0][0])
    axes[1].bar(x + w / 2, [rows[1][1], rows[1][2], rows[1][3]], w, color=SLATE, label=rows[1][0])
    axes[1].axhline(0, color=INK, lw=1)
    axes[1].set_xticks(x, ["原始一致率", "Cohen κ", "两极一致率"])
    axes[1].legend(fontsize=8.5, frameon=False)
    axes[1].set_title("双人一致性（两极判据最可靠）", fontsize=10.5, color=INK)

    rep_labels, rep_vals = [], []
    for label, path in rounds:
        d = json.loads(path.read_bytes())
        for r in d["repeat_self_consistency"]:
            rep_labels.append(f"{label[:3]}\n{r['annotator']}")
            rep_vals.append(r["agree"] / r["total"])
    axes[2].bar(rep_labels, rep_vals, color=[BLUE, BLUE, SLATE, SLATE])
    axes[2].axhline(np.mean(rep_vals), color=INK, lw=1, ls="--", alpha=.6)
    axes[2].set_title("隐藏质检题自一致率（均 %.0f%%）" % (100 * np.mean(rep_vals)), fontsize=10.5, color=INK)
    axes[2].tick_params(labelsize=8)
    caption(fig, "分歧集中在中间三类（目的/混合/服务）；两极（闲逛 vs 非商业）一致率 97–100%，主指标只计两极。")
    save(fig, "B3_label_quality", FIG)


if __name__ == "__main__":
    figure_b1()
    figure_b2()
    figure_b3()
