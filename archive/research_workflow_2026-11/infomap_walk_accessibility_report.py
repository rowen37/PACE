"""Render frozen Infomap comparisons without changing partitions or scores."""

import argparse
import colorsys
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon


ROOT = Path(__file__).resolve().parents[1]
ARMS = (("gat_complete_link", "Current GAT + complete link", "13"),
        ("old_rule_infomap", "Infomap: old cosine weights", "model13_opt13"),
        ("revised_infomap", "Infomap: walk accessibility", "13"),
        ("shares_complete_link", "POI shares + complete link", "deterministic"))


def main(output):
    report = json.loads((output / "comparison.json").read_text())
    areas = [a for a in ("nomad", "soho", "hudson_yards") if a in report["areas"]]
    frozen = json.loads((output / "frozen_partitions.json").read_text())
    fig, axes = plt.subplots(len(areas), len(ARMS), figsize=(16, 4 * len(areas)), squeeze=False)
    for r, area in enumerate(areas):
        name = "nyc-full-taxonomy-nomad-2026-11-16" if area == "nomad" else "nyc-full-taxonomy"
        features = json.loads((ROOT / "data/processed" / name / area / "blocks.geojson").read_text())["features"]
        latitude = sum(f["geometry"]["coordinates"][0][0][1] for f in features) / len(features)
        factor = math.cos(math.radians(latitude))
        observed = set(frozen[area]["observed"])
        for c, (arm, title, seed) in enumerate(ARMS):
            ax = axes[r, c]
            row = report["areas"][area]["methods"][arm]["runs"][seed]
            groups = row["selected_groups"]
            member = {b: i for i, g in enumerate(groups) for b in g}
            for f in features:
                b, geom = f["properties"]["block_id"], f["geometry"]
                polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
                color = colorsys.hsv_to_rgb((member[b] * .618033988749895) % 1, .46, .94)
                for polygon in polygons:
                    vertices = [(x * factor, y) for x, y, *_ in polygon[0]]
                    ax.add_patch(Polygon(vertices, facecolor=color if b in observed else "#dedede",
                                         edgecolor="#333333", linewidth=.45,
                                         hatch=None if b in observed else "///"))
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.set_axis_off()
            gap = row["audit"]["gap"]
            ax.set_title(f"{title}\n{row['observed_groups']} observed groups; gap={gap:+.3f}", fontsize=10)
            if c == 0:
                ax.text(-.04, .5, area.replace("_", " ").title(), transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=12, fontweight="bold")
    fig.suptitle("Fixed seed 13: partitions on the same blocks and walking adjacency", fontsize=14)
    fig.text(.5, .015, "Hatched grey: no POIs. Colors identify groups within each panel, not across panels.\n"
             "Gap: 002 within-minus-cross profile agreement on POI-observed edges; not recommendation accuracy.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(.02, .05, 1, .965))
    fig.savefig(output / "partition_comparison.png", dpi=180)
    fig.savefig(output / "partition_comparison.pdf")
    plt.close(fig)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("area", "method", "observed_group_counts", "mean_profile_gap_002", "gap_sd",
                         "mean_ARI", "mean_largest_group_fraction", "runs"))
        for area, info in report["areas"].items():
            for arm, result in info["methods"].items():
                s = result["summary"]
                writer.writerow((area, arm, json.dumps(s["observed_group_counts"]), s["mean_gap"],
                                 s["gap_population_sd"], s["mean_ARI"], s["mean_largest_group_share"], s["runs"]))
    print(output / "partition_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
