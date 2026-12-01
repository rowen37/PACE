#!/usr/bin/env python3
"""审计 Google AOI 涂色：SoHo+NoLIta 黄色热区（2026-11-19）。

对象：用户截图（2026-11-19 09:34）中覆盖 SoHo 与 NoLIta 的连续黄色商业
热区（Google "areas of interest" 渲染层）。

描摹方法（provenance，重要）：边界街道从截图人工读出——西=6th Avenue、
北=Houston St（北侧两处溢出未建模）、东=Bowery、南=Canal St（Centre St
南向溢出未建模）；顶点取自冻结街道几何的真实交点。本描摹仅用于审计与
对比图，不发布为数据集（Google ToS：涂色不开放导出；O'Beirne 2017 为
该层唯一的公开分析）。

统计：黄内 vs 跨黄 步行邻接边上的共识标签一致率，对照 (a) SoHo
Broadway BID 同口径（已知结论：无街面结构），(b) 同尺寸随机分组置换零
假设，(c) SoHo/NoLIta 缝（Lafayette 街两侧）专项。

用法：
  .venv/bin/python experiments/google_aoi_audit.py \
      --output outputs/google_aoi_audit_2026-11-19
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from streetview_profile_audit import consensus_profiles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = "EPSG:4326", "EPSG:6538"
TR = Transformer.from_crs(SRC, DST, always_xy=True)
to_sp = lambda g: transform(TR.transform, g)
FIELDS = ["frontage", "door_density", "continuity", "stroll"]

STREETS = ROOT / "data/processed/nyc-street-units-2026-11-18/soho/streets.geojson"
BLOCKS = ROOT / "data/processed/nyc-2026-11-09-block-inputs/soho/blocks.geojson"
ADJ = ROOT / "data/processed/nyc-2026-11-09-block-inputs/soho/adjacency.json"
BIDS = ROOT / "data/annotations/nyc_boundary_pilot/commercial_bids.geojson"
DATASET = ROOT / "data/annotations/nyc_streetview_v1"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corner(streets_by_name, a, b):
    """真实交点；街道段端点不严格相接时退化为两街最近点对的中点。"""
    A, B = streets_by_name[a], streets_by_name[b]
    if A.intersects(B):
        inter = A.intersection(B)
        pts = [g for g in (getattr(inter, "geoms", [inter])) if g.geom_type == "Point"]
        if pts:
            return pts[0]
    from shapely.ops import nearest_points

    pa, pb = nearest_points(A, B)
    return Point((pa.x + pb.x) / 2, (pa.y + pb.y) / 2)


def edge_stats(edges, labels, inside):
    """within vs across agreement per field; skip X/missing labels."""
    out = {}
    for f in FIELDS:
        w_tot = w_agr = a_tot = a_agr = 0
        for a, b in edges:
            la, lb = labels.get((a, f)), labels.get((b, f))
            if not la or not lb or la == "X" or lb == "X":
                continue
            if inside.get(a, False) == inside.get(b, False):
                w_tot += 1
                w_agr += la == lb
            else:
                a_tot += 1
                a_agr += la == lb
        out[f] = {
            "within": round(w_agr / w_tot, 4) if w_tot else None,
            "n_within": w_tot,
            "across": round(a_agr / a_tot, 4) if a_tot else None,
            "n_across": a_tot,
            "diff": round(a_agr / a_tot - w_agr / w_tot, 4) if (a_tot and w_tot) else None,
        }
    return out


def mean_diff(stats):
    ds = [v["diff"] for v in stats.values() if v["diff"] is not None]
    return float(np.mean(ds)) if ds else None


def side_of(line, pt):
    """+1 east, -1 west of a mostly-N-S line（多段线用投影±1m 近似切向）。"""
    d = line.project(pt)
    p1 = line.interpolate(max(d - 1, 0))
    p2 = line.interpolate(d + 1)
    fx, fy = p1.x, p1.y
    lx, ly = p2.x, p2.y
    s = line.interpolate(d)
    dx, dy = pt.x - s.x, pt.y - s.y
    cross = (lx - fx) * dy - (ly - fy) * dx
    return 1 if cross < 0 else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/google_aoi_audit_2026-11-19")
    ap.add_argument("--permutations", type=int, default=2000)
    args = ap.parse_args()

    feats = json.loads(STREETS.read_text())["features"]
    streets_by_name = {}
    for f in feats:
        nm = f["properties"].get("name")
        if nm:
            streets_by_name.setdefault(nm, []).append(to_sp(shape(f["geometry"])))
    streets_by_name = {k: unary_union(v) for k, v in streets_by_name.items()}

    nw = corner(streets_by_name, "6th Avenue", "West Houston Street")
    try:
        ne = corner(streets_by_name, "East Houston Street", "Bowery")
    except RuntimeError:
        ne = corner(streets_by_name, "West Houston Street", "Bowery")
    se = corner(streets_by_name, "Bowery", "Canal Street")
    sw = corner(streets_by_name, "Canal Street", "6th Avenue")
    blob = Polygon([nw, ne, se, sw])

    bid = to_sp(
        shape(
            next(
                f["geometry"]
                for f in json.loads(BIDS.read_text())["features"]
                if f["properties"].get("f_all_bi_2") == "SoHo Broadway"
            )
        )
    )
    lafayette = streets_by_name["Lafayette Street"]

    blocks = {
        f["properties"]["block_id"]: to_sp(shape(f["geometry"]))
        for f in json.loads(BLOCKS.read_text())["features"]
    }
    edges = [tuple(e["blocks"]) for e in json.loads(ADJ.read_text())]

    profiles = consensus_profiles(DATASET)
    labels = {(b, f): v for (area, b), prof in profiles.items() if area == "soho" for f, v in prof.items()}
    labeled = sorted({b for (b, f) in labels})

    in_blob = {b: blob.covers(blocks[b].centroid) if b in blocks else False for b in labeled}
    in_bid = {b: bid.covers(blocks[b].centroid) if b in blocks else False for b in labeled}
    side_laf = {b: side_of(lafayette, blocks[b].centroid) if b in blocks else 0 for b in labeled}

    stats_blob = edge_stats(edges, labels, in_blob)
    stats_bid = edge_stats(edges, labels, in_bid)
    stats_seam = edge_stats(edges, labels, side_laf)

    # 置换零假设：同数量"黄内/东侧"块的随机分组（黄块、BID、缝各一套）
    rng = np.random.default_rng(20261119)

    def permute(inside_obs, stats_obs):
        n = sum(inside_obs.values())
        obs_d = mean_diff(stats_obs)
        null = []
        for _ in range(args.permutations):
            sel = set(rng.choice(labeled, size=n, replace=False))
            null.append(mean_diff(edge_stats(edges, labels, {b: b in sel for b in labeled})))
        null = np.array([x for x in null if x is not None])
        p = float(np.mean(np.abs(null) >= abs(obs_d))) if obs_d is not None else None
        return {
            "n_draws": int(len(null)),
            "observed_mean_diff": obs_d,
            "null_abs_mean": round(float(np.mean(np.abs(null))), 4),
            "p_two_sided": p,
        }

    perm_blob = permute(in_blob, stats_blob)
    perm_bid = permute(in_bid, stats_bid)
    perm_seam = permute({b: v > 0 for b, v in side_laf.items()}, stats_seam)
    obs, p = perm_blob["observed_mean_diff"], perm_blob["p_two_sided"]

    metrics = {
        "digitization": {
            "source": "user screenshot 2026-11-19 09:34 (Google Maps areas-of-interest shading)",
            "method": "boundary streets read by eye from screenshot; corner vertices from frozen street geometries",
            "boundary_streets": {"west": "6th Avenue", "north": "Houston St (+2 unmodeled spills)", "east": "Bowery", "south": "Canal St (+1 unmodeled spill on Centre)"},
            "not_a_dataset": "traced for audit/figure only; Google ToS prohibits export of the shading",
        },
        "n_labeled_blocks": len(labeled),
        "blob_area_m2": round(blob.area, 1),
        "in_blob": sum(in_blob.values()),
        "in_bid": sum(in_bid.values()),
        "east_of_lafayette": sum(1 for v in side_laf.values() if v > 0),
        "edge_agreement": {"google_aoi_blob": stats_blob, "bid": stats_bid, "lafayette_seam": stats_seam},
        "permutation": {
            "google_aoi_blob": perm_blob,
            "bid": perm_bid,
            "lafayette_seam": perm_seam,
        },
        "inputs_sha256": {p.name: sha256(p) for p in (STREETS, BLOCKS, ADJ, BIDS)},
    }

    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    # 图
    fig, ax = plt.subplots(figsize=(9, 9))
    for e in [
        unary_union([g for nm, gg in streets_by_name.items() for g in getattr(gg, "geoms", [gg])])
    ]:
        pass
    for nm, gg in streets_by_name.items():
        for g in getattr(gg, "geoms", [gg]):
            xs, ys = zip(*g.coords)
            ax.plot(xs, ys, color="#cccccc", lw=0.6, zorder=1)
    for b, geo in blocks.items():
        if b not in labeled:
            color = "#f0f0f0"
        elif in_blob[b]:
            color = "#f5c26b" if side_laf[b] < 0 else "#e8a33d"
        else:
            color = "#9ec9e8"
        gs = getattr(geo, "geoms", [geo])
        for g in gs:
            xs, ys = zip(*g.exterior.coords)
            ax.fill(xs, ys, facecolor=color, edgecolor="white", lw=0.3, zorder=2)
    for ring in ([blob.exterior] ):
        xs, ys = zip(*ring.coords)
        ax.plot(xs, ys, color="#c0392b", lw=2.2, zorder=3, label="digitized Google AOI")
    for g in getattr(bid, "geoms", [bid]):
        xs, ys = zip(*g.exterior.coords)
        ax.plot(xs, ys, color="#1f77b4", lw=1.8, zorder=3, label="SoHo Broadway BID")
    for g in getattr(lafayette, "geoms", [lafayette]):
        xs, ys = zip(*g.coords)
        ax.plot(xs, ys, color="#333333", lw=1.5, ls="--", zorder=3.5, label="Lafayette (seam)")
    ax.legend(loc="upper left", fontsize=8)
    obs_s = f"{obs:+.3f}" if obs is not None else "n/a"
    ax.set_title(
        f"Audit: Google AOI shading vs street-view consensus labels (SoHo)\n"
        f"blob within/across diff {obs_s}, permutation p={p} (light orange=inside W of Lafayette, dark=E)"
    )
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out / "map.png", dpi=160, bbox_inches="tight")

    print(json.dumps(metrics["edge_agreement"], indent=2))
    print("permutation:", metrics["permutation"])
    print(f"wrote {out}/metrics.json, map.png")


if __name__ == "__main__":
    main()
