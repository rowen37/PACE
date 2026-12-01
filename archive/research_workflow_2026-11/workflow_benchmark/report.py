"""Stage `report`: candidate pool, Pareto diagnostic, seed-13 maps, report.md.

The candidate/Pareto appendix only exhibits quantity-vs-span trade-offs; it
never feeds back into layer selection or method ranking. Maps are fixed to
seed 13 with one shared basemap, extent and missing-legend per area.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

import inputs as I
from inputs import digest, read, write_json

MAP_AREAS = ("soho", "nomad")
MAP_ARM_SUFFIX_SEED = 13


def area_walk_geometry(inputs):
    """One union walk graph (endpoints as nodes, segments as weighted edges)."""
    graph = nx.Graph()
    lengths = {}
    for block_id, walks in inputs["walks"].items():
        lengths[block_id] = sum(float(w["properties"]["length_m"]) for w in walks)
        for walk in walks:
            p = walk["properties"]
            length = float(p["length_m"])
            if not graph.has_edge(p["u"], p["v"]) or length < graph[p["u"]][p["v"]]["length"]:
                graph.add_edge(p["u"], p["v"], length=length)
    return graph, lengths


def diameter(graph, weight="length"):
    """Exact weighted diameter; (None, largest_component_diameter) when disconnected."""
    if graph.number_of_nodes() == 0:
        return 0.0, None
    components = list(nx.connected_components(graph))
    diameters = []
    for component in components:
        sub = graph.subgraph(component)
        value = 0.0
        for node in sub.nodes():
            distances = nx.single_source_dijkstra_path_length(sub, node, weight=weight)
            value = max(value, max(distances.values()) if distances else 0.0)
        diameters.append(value)
    if len(components) == 1:
        return diameters[0], None
    return None, max(diameters)


def candidate_stats(blocks, inputs, walk_graph, block_lengths, counts, vocabulary,
                    w1_walk_rows):
    member_segments = [w for b in blocks for w in inputs["walks"].get(b, [])]
    sub = nx.Graph()
    for walk in member_segments:
        p = walk["properties"]
        length = float(p["length_m"])
        if not sub.has_edge(p["u"], p["v"]) or length < sub[p["u"]][p["v"]]["length"]:
            sub.add_edge(p["u"], p["v"], length=length)
    connected = sub.number_of_nodes() == 0 or nx.is_connected(sub)
    full_diameter, largest_component_diameter = diameter(sub)
    vector = np.zeros(vocabulary["unknown_index"] + 1)
    for b in blocks:
        if b in counts:
            vector += counts[b]
    n_poi = float(vector.sum())
    shares = vector / n_poi if n_poi > 0 else vector
    nz = shares[shares > 0]
    entropy = float(-(nz * np.log(nz)).sum()) if n_poi > 0 else None
    walk_length = sum(block_lengths.get(b, 0.0) for b in blocks)
    contact = [(w1_walk_rows[b]["contact_mean_m"], block_lengths[b]) for b in blocks
               if w1_walk_rows.get(b, {}).get("contact_mean_m") is not None
               and block_lengths.get(b, 0.0) > 0]
    contact_maxes = [w1_walk_rows[b]["contact_max_m"] for b in blocks
                     if w1_walk_rows.get(b, {}).get("contact_max_m") is not None]
    reachable = [w1_walk_rows[b]["reachable_length_share"] * block_lengths[b]
                 for b in blocks
                 if w1_walk_rows.get(b, {}).get("reachable_length_share") is not None]
    return {
        "blocks": sorted(blocks), "n_blocks": len(blocks),
        "poi_total": int(n_poi),
        "category_counts": {name: int(vector[index]) for name, index in
                            vocabulary["categories"].items()} if n_poi > 0 else {},
        "category_proportions": {name: float(shares[index]) for name, index in
                                 vocabulary["categories"].items()} if n_poi > 0 else {},
        "category_entropy": entropy,
        "walk_length_m": walk_length,
        "walk_graph_connected": bool(connected),
        "walk_diameter_m": full_diameter,
        "largest_component_diameter_m": largest_component_diameter,
        "mean_contact_m_length_weighted": (
            sum(m * w for m, w in contact) / sum(w for _, w in contact)) if contact else None,
        "max_contact_m": max(contact_maxes) if contact_maxes else None,
        "reachable_length_share": (sum(reachable) / walk_length
                                   if walk_length > 0 and reachable else None),
    }


def main(output):
    output = Path(output)
    I.claim_stage(output, "report")
    protocol = read(output / "protocol.json")
    for name, expected in protocol["input_sha256"].items():
        assert digest(I.ROOT / name) == expected, f"input changed: {name}"
    manifest = read(output / "runs_manifest.json")
    audit = read(output / "audit" / "audit.json")
    vocabulary = read(I.NOMAD_INFERENCE / "vocabulary.json")
    categories, unknown_index = I.load_vocabulary()

    inputs_by_area = {a: I.area_inputs(a) for a in I.DEV_AREAS}
    walk_graphs, block_lengths = {}, {}
    counts_by_area, w1_rows = {}, {}
    raw = read(output / "geometry" / "w1_raw_features.json")
    for area in I.DEV_AREAS:
        walk_graphs[area], block_lengths[area] = area_walk_geometry(inputs_by_area[area])
        counts_by_area[area] = I.category_counts(inputs_by_area[area], categories,
                                                 unknown_index)
        w1_rows[area] = raw[area]["walk"]

    # ------------------------------------------------------------- candidates
    seen = {}
    for run_id, meta in sorted(manifest.items()):
        if meta.get("epochs") not in (None, 50):  # main-budget runs only
            continue
        area = meta["area"]
        data = inputs_by_area[area]
        observed = I.observed_blocks(data)
        if meta["kind"] == "tree":
            selected = read(output / "selected_partitions" /
                            f"{run_id.replace('|', '_')}.json")
            payloads = [("selected", selected["primary_groups"])]
            tree = read(output / meta["path"])
            for layer in tree["layers"]:
                payloads.append((f"layer", layer))
        else:
            payload = read(output / meta["path"])
            groups = ([g for seed in payload for g in payload[seed]]
                      if meta.get("per_seed") else payload["groups"])
            payloads = [("native", groups)]
        for source, groups in payloads:
            for group in groups:
                key = (area, tuple(sorted(group)))
                seen.setdefault(key, {"sources": [], "observed_poi": 0})
                seen[key]["sources"].append(f"{meta['arm']}|{run_id}|{source}")
    candidates = {"areas": {}}
    pareto_rows = {"areas": {}}
    for area in I.DEV_AREAS:
        rows = []
        for (cand_area, blocks), info in sorted(seen.items()):
            if cand_area != area:
                continue
            stats = candidate_stats(blocks, inputs_by_area[area], walk_graphs[area],
                                    block_lengths[area], counts_by_area[area],
                                    vocabulary, w1_rows[area])
            stats["sources"] = sorted(set(info["sources"]))
            stats["observed_poi"] = stats["poi_total"]
            rows.append(stats)
        rows.sort(key=lambda r: (-r["poi_total"], r["blocks"]))
        candidates["areas"][area] = rows
        defined = [r for r in rows if r["walk_diameter_m"] is not None]
        undefined = [r for r in rows if r["walk_diameter_m"] is None]
        front = []
        for r in sorted(defined, key=lambda r: r["walk_diameter_m"]):
            if not front or r["poi_total"] > front[-1]["poi_total"]:
                front.append(r)
        pareto_rows["areas"][area] = {
            "pareto_front": [{"poi_total": r["poi_total"],
                              "walk_diameter_m": r["walk_diameter_m"],
                              "n_blocks": r["n_blocks"], "blocks": r["blocks"]}
                             for r in front],
            "n_candidates_total": len(rows), "n_diameter_defined": len(defined),
            "n_diameter_undefined_disconnected": len(undefined)}
    write_json(output / "candidates.json", candidates)
    write_json(output / "pareto_diagnostic.json", pareto_rows)

    # ------------------------------------------------------------------ maps
    maps_dir = output / "maps"
    maps_dir.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.ops import unary_union
    for area in MAP_AREAS:
        data = inputs_by_area[area]
        all_blocks = unary_union([b["geometry"] for b in data["blocks"].values()])
        minx, miny, maxx, maxy = all_blocks.bounds
        walk_lines = [walk["line"] for walks in data["walks"].values()
                      for walk in walks]
        observed = I.observed_blocks(data)
        area_runs = [m for m in manifest.values() if m["area"] == area]
        for arm in sorted({m["arm"] for m in area_runs}):
            runs = [m for m in area_runs if m["arm"] == arm
                    and m.get("epochs") in (None, 50)]  # main-budget runs only
            if not runs:
                continue  # extension-only arm naming has no main-budget map
            if runs[0].get("model_seed") is not None:  # seeded arm: fixed seed 13
                chosen = next((m for m in runs
                               if m.get("model_seed") == MAP_ARM_SUFFIX_SEED
                               and m.get("optimizer_seed") == MAP_ARM_SUFFIX_SEED),
                              next(m for m in runs
                                   if m.get("optimizer_seed") == MAP_ARM_SUFFIX_SEED))
                run_id = next(k for k, m in manifest.items() if m is chosen)
            elif runs[0].get("optimizer_seed") is not None:
                chosen = next(m for m in runs
                              if m.get("optimizer_seed") == MAP_ARM_SUFFIX_SEED)
                run_id = next(k for k, m in manifest.items() if m is chosen)
            else:
                chosen = runs[0]
                run_id = next(k for k, m in manifest.items() if m is chosen)
            if chosen["kind"] == "tree":
                path = output / "selected_partitions" / f"{run_id.replace('|', '_')}.json"
                if not path.is_file():
                    continue
                groups = read(path)["primary_groups"]
                title = f"{arm} / {area} / seed 13"
            else:
                payload = read(output / chosen["path"])
                if chosen.get("per_seed"):
                    key = str(MAP_ARM_SUFFIX_SEED) if str(MAP_ARM_SUFFIX_SEED) in payload \
                        else sorted(payload)[0]
                    groups = payload[key]
                    title = f"{arm} / {area} / historical seed {key}"
                else:
                    groups = payload["groups"]
                    title = (f"{arm} / {area} / seed 13"
                             if chosen.get("optimizer_seed") else f"{arm} / {area}")
            figure, axis = plt.subplots(figsize=(8, 8))
            for i, group in enumerate(groups):
                for b in group:
                    polygon = data["blocks"][b]["geometry"]
                    if b not in observed:
                        axis.fill(*polygon.exterior.xy, facecolor="white",
                                  edgecolor="grey", hatch="//", linewidth=0.4, zorder=1)
                    else:
                        axis.fill(*polygon.exterior.xy, color=f"C{i % 10}",
                                  alpha=0.65, edgecolor="black", linewidth=0.5, zorder=2)
            for line in walk_lines:
                axis.plot(*line.xy, color="0.35", linewidth=0.35, zorder=3)
            axis.set_xlim(minx, maxx)
            axis.set_ylim(miny, maxy)
            axis.set_aspect("equal")
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
            figure.tight_layout()
            figure.savefig(maps_dir / f"{arm}_{area}.png", dpi=150)
            plt.close(figure)
    write_json(output / "maps" / "map_index.json",
               {"fixed_seed": MAP_ARM_SUFFIX_SEED,
                "areas": list(MAP_AREAS),
                "legend": "colours = groups; hatched grey = no POI observation"})

    # ------------------------------------------------- consolidated artefacts
    associations = {}
    for area in I.ALL_AREAS:
        associations[area] = read(output / "geometry" / f"{area}_associations.json")
    write_json(output / "geometry" / "geometry_associations.json", associations)
    import w5_questions_html
    w5_questions_html.main(output)

    # -------------------------------------------------------------- report.md
    p_rows = list(csv_rows(output / "profiles_P.csv"))
    e_rows = list(csv_rows(output / "representations_E.csv"))
    stability = list(csv_rows(output / "stability.csv"))
    runtime = list(csv_rows(output / "runtime.csv"))
    extended = list(csv_rows(output / "profiles_P_200ep.csv")) \
        if (output / "profiles_P_200ep.csv").exists() else []
    lines = []
    lines.append("# Workflow benchmark report\n")
    lines.append(f"Run directory: `{output.name}`\n")
    state = read(output / "git_state.json")
    lines.append(f"Git head: `{state['head']}` on branch `{state['branch']}`.\n")
    lines.append("\n## Protocol\n")
    lines.append("- Training areas: hudson_yards + flushing; primary evaluation: soho + "
                 "nomad (cross-area development diagnostics); HY additionally as "
                 "training-area dev diagnostics.\n"
                 "- Selection labels: 001 only (read-only copy); audit labels: 002. "
                 "003 never loaded. stroll never selects a layer.\n"
                 "- Primary edge set: original walk adjacency with POI observed at both "
                 "ends; legacy all-edge variant kept for historical continuity.\n"
                 "- No grid search; parameter provenance in parameter_provenance.json.\n")
    lines.append("\n## Baseline reproduction (B0-B4 vs frozen 2026-11-16 reference)\n")
    lines.append("| area | baseline | expected gap | this run | runs | match |\n|---|---|"
                 "---|---|---|---|\n")
    for area, checks in audit["verification"].items():
        for baseline, check in checks.items():
            lines.append(f"| {area} | {baseline} | {check['expected']:.6f} | "
                         f"{check['actual']:.6f} | {check['n_runs']} | "
                         f"{'YES' if check['match'] else 'NO'} |\n")
    lines.append("\n## Profile track P (002 audit, primary edges)\n")
    by_arm = defaultdict(list)
    for row in p_rows:
        by_arm[(row["workflow"], row["arm"], row["area"])].append(row)
    lines.append("| workflow | arm | area | runs | mean gap | sd | mean groups | "
                 "mean largest share | mean ARI |\n|---|---|---|---|---|---|---|---|---|\n")
    ari_by_key = defaultdict(list)
    for row in stability:
        ari_by_key[(row["arm"], row["area"])].append(float(row["ari"]))
    for (workflow, arm, area), rows in sorted(by_arm.items()):
        gaps = [float(r["profile_gap_002"]) for r in rows
                if r["profile_gap_002"] not in ("", "None", None)]
        aris = ari_by_key.get((arm, area), [])
        mean_gap = f"{statistics.mean(gaps):+.4f}" if gaps else "null"
        sd_gap = f"{statistics.pstdev(gaps):.4f}" if len(gaps) > 1 else "-"
        mean_ari = f"{statistics.mean(aris):.3f}" if aris else "-"
        lines.append(
            f"| {workflow} | {arm} | {area} | {len(rows)} | {mean_gap} | {sd_gap} | "
            f"{statistics.mean(float(r['groups']) for r in rows):.1f} | "
            f"{statistics.mean(float(r['largest_observed_group_share']) for r in rows):.3f} | "
            f"{mean_ari} |\n")
    lines.append("\nTree cuts and native community partitions are separate tables; "
                 "rows carry `selection_labels_used=001` (trees) or `none` (native).\n")
    lines.append("\n## Representation track E (cosine LOO-1NN, strict 001/002 consensus)\n")
    lines.append("| method | field | n | accuracy | balanced | majority | status |\n|---|"
                 "---|---|---|---|---|---|\n")
    for row in e_rows:
        lines.append(f"| {row['method']} | {row['field']} | {row['n']} | "
                     f"{row['accuracy'] if row['accuracy'] else 'null'} | "
                     f"{row['balanced_accuracy'] if row['balanced_accuracy'] else 'null'} | "
                     f"{row['majority_baseline'] if row['majority_baseline'] else 'null'} | "
                     f"{row['status']} (coverage {row['coverage']}) |\n")
    lines.append("\n## Recommendation track R\n")
    w5 = read(output / "w5" / "status.json")
    lines.append(f"Status: `{w5['status']}` - new merge-pair task labels are not yet "
                 "provided, so no R-track score exists; nothing is fabricated.\n")
    if extended:
        lines.append("\n## 200-epoch extension (separate table; never blended)\n")
        lines.append("| arm | area | seed | groups | gap |\n|---|---|---|---|---|\n")
        for row in extended:
            lines.append(f"| {row['arm']} | {row['area']} | {row['seed']} | "
                         f"{row['groups']} | {row['profile_gap_002']} |\n")
    lines.append("\n## Candidates and Pareto diagnostic\n")
    for area, info in pareto_rows["areas"].items():
        lines.append(f"- {area}: {info['n_candidates_total']} unique connected candidates "
                     f"({info['n_diameter_defined']} with defined walk diameter); "
                     f"Pareto front has {len(info['pareto_front'])} points.\n")
    lines.append("\nThe Pareto table only shows POI-count vs walk-diameter span "
                 "trade-offs; it is not a recommendation success metric and does not "
                 "select any method.\n")
    lines.append("\n## Maps\n")
    lines.append("Fixed seed 13, shared basemap/extent/legend per area; see `maps/`.\n")
    lines.append("\n## Runtime\n")
    for workflow in sorted({row["workflow"] for row in runtime}):
        seconds = [float(row["wall_seconds"]) for row in runtime
                   if row["workflow"] == workflow and row["wall_seconds"]]
        lines.append(f"- {workflow}: {sum(seconds):.1f} s over {len(seconds)} timed steps\n")
    failures = read(output / "failures.json")
    lines.append(f"\n## Failures\n\n{len(failures.get('failures', []))} recorded "
                 "failures; see failures.json.\n")
    (output / "report.md").write_text("".join(lines), encoding="utf-8")
    print(f"[report] candidates={sum(len(v) for v in candidates['areas'].values())}, "
          f"maps written, report.md written", flush=True)


def csv_rows(path):
    import csv
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
