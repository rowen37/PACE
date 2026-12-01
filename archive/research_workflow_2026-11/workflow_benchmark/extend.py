"""Stage `extend`: the pre-committed 200-epoch W3/W4 budget, as its own table.

Runs only after every main experiment is frozen and the first complete main
table exists. Identical code, seeds and configuration to the 50-epoch run; the
two budgets are never blended into one score.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

import inputs as I
from inputs import digest, read, write_json
import neural as N
import prepare as P
from decoders import cl_layers, ward_layers


def main(output):
    output = Path(output)
    I.claim_stage(output, "extend")
    if not (output / ".stage_audit").exists():
        raise RuntimeError("extend runs only after the first complete main table (audit)")
    protocol = read(output / "protocol.json")
    for name, expected in protocol["input_sha256"].items():
        assert digest(I.ROOT / name) == expected, f"input changed: {name}"
    runtime_rows = []
    manifest_extra = {}

    vocabulary = read(I.NOMAD_INFERENCE / "vocabulary.json")
    categories, unknown_index = I.load_vocabulary()
    inputs_by_area = {area: I.area_inputs(area) for area in I.ALL_AREAS}

    # Rebuild exactly the prepare-stage graph construction (frozen scalers).
    seg_by_area = {}
    node_scalers = {}
    train_segments = []
    for area in I.TRAIN_AREAS:
        seg = N.segment_features(inputs_by_area[area], categories, unknown_index)
        seg_by_area[area] = seg
        train_segments.extend(row for payload in seg.values() for row in payload["segments"])
    for name in N.WALK_NODE_COLS:
        node_scalers[name] = N.fit_standardizer([row[name] for row in train_segments])
    edge_values = []
    for area in I.TRAIN_AREAS:
        for payload in seg_by_area[area].values():
            segments = payload["segments"]
            by_endpoint = {}
            for i, seg in enumerate(segments):
                by_endpoint.setdefault(seg["u"], []).append(i)
                by_endpoint.setdefault(seg["v"], []).append(i)
            for indices in by_endpoint.values():
                for a in indices:
                    for b in indices:
                        if a < b:
                            edge_values.append(math.log1p(
                                (segments[a]["length_m"] + segments[b]["length_m"]) / 2))
    edge_scaler = N.fit_standardizer(edge_values)
    saved = read(output / "geometry" / "w3w4_scalers.json")
    assert saved["node"] == node_scalers and saved["edge"] == edge_scaler, \
        "scalers changed between prepare and extend"

    poi_graph_by_area, walk_graph_by_area = {}, {}
    for area in I.ALL_AREAS:
        if area not in seg_by_area:
            seg_by_area[area] = N.segment_features(inputs_by_area[area], categories,
                                                   unknown_index)
        poi_graph_by_area[area] = N.poi_graphs(inputs_by_area[area], vocabulary)
        walk_graph_by_area[area] = {}
        for block_id, payload in seg_by_area[area].items():
            graph = N.build_walk_graph(payload["segments"], payload["semantic_counts"],
                                       node_scalers, edge_scaler, semantic=False)
            walk_graph_by_area[area][block_id] = (graph, [
                seg["length_m"] for seg in payload["segments"]] or None)
    poi_train = {f"{a}/{b}": (g, None) for a in I.TRAIN_AREAS
                 for b, g in poi_graph_by_area[a].items() if g is not None}
    walk_train = {f"{a}/{b}": walk_graph_by_area[a][b] for a in I.TRAIN_AREAS
                  for b in walk_graph_by_area[a] if walk_graph_by_area[a][b][0] is not None}
    w4_graphs, w4_lengths = {}, {}
    for area in I.ALL_AREAS:
        w4_graphs[area] = {b: N.build_walk_graph(p["segments"], p["semantic_counts"],
                                                 node_scalers, edge_scaler, semantic=True)
                           for b, p in seg_by_area[area].items()}
        w4_lengths[area] = {b: [s["length_m"] for s in p["segments"]]
                            for b, p in seg_by_area[area].items()}
    w4_train = {f"{a}/{b}": w4_graphs[a][b] for a in I.TRAIN_AREAS for b in w4_graphs[a]
                if w4_graphs[a][b] is not None}

    trees_dir = output / "trees"
    losses = []
    w1_pw = read(output / "embeddings/W1-PW/det.json")
    N.deterministic_torch()

    def export_and_register(kind, arm, seed, model, exports):
        """exports: {area: [(label, vectors, width)]}; label '' means the arm itself."""
        for area in I.DEV_AREAS:
            keys = inputs_by_area[area]["keys"]
            adjacency = [tuple(r["blocks"]) for r in inputs_by_area[area]["adjacency"]]
            for label, vectors, width in exports[area]:
                vec = {b: np.asarray(v) for b, v in vectors.items() if v}
                run_arm = f"{arm}-{label}" if label else arm
                tree_name = f"{run_arm}-CL_{area}_{seed}_200ep"
                with P.Timed(runtime_rows, kind, run_arm, area, seed=seed,
                             epochs=N.EPOCHS_EXTENDED, decoder="CL"):
                    layers, scores = cl_layers(
                        keys, {b: vec.get(b, np.zeros(width)) for b in keys}, adjacency)
                write_json(trees_dir / f"{tree_name}.json",
                           {"layers": [list(map(list, l)) for l in layers],
                            "edge_scores": scores})
                manifest_extra[f"{run_arm}-CL|{seed}|{area}|200"] = dict(
                    workflow=kind, arm=run_arm, area=area, model_seed=seed,
                    optimizer_seed=seed, epochs=N.EPOCHS_EXTENDED, decoder="CL",
                    kind="tree", path=f"trees/{tree_name}.json",
                    selection_labels_used="001")

    for arm in ("W3-CE", "W3-VIC"):
        for seed in I.SEEDS:
            with P.Timed(runtime_rows, "W3", arm, "train", seed=seed,
                         epochs=N.EPOCHS_EXTENDED):
                model, history, info = N.train_w3(arm, N.EPOCHS_EXTENDED, seed,
                                                  poi_train, walk_train)
            losses.extend(history)
            write_json(output / "checkpoints" / f"{arm}_{seed}_200ep.json",
                       {k: v.detach().cpu().numpy().tolist()
                        for k, v in model.state_dict().items()})
            exports = {}
            for area in I.ALL_AREAS:
                poi_area = {b: (g, None) for b, g in poi_graph_by_area[area].items()}
                export = N.export_w3(model, poi_area, walk_graph_by_area[area])
                fused = {block: N.fuse_w3(
                    np.asarray(export["poi"][block]) if export["poi"].get(block) else None,
                    np.asarray(export["walk"][block]) if export["walk"].get(block) else None
                ).tolist() for block in inputs_by_area[area]["keys"]}
                write_json(output / "embeddings_200ep" / arm / f"seed_{seed}" /
                           f"{area}.json", export)
                write_json(output / "embeddings_200ep" / f"{arm}+fused" / f"seed_{seed}" /
                           f"{area}.json", fused)
                exports[area] = [("poi", export["poi"], 64), ("walk", export["walk"], 64),
                                 ("poi+walk", fused, 128)]
            export_and_register("W3", arm, seed, model, exports)
            print(f"[extend] {arm} seed {seed}: {history[-1]['total_loss']:.4f}", flush=True)

    for seed in I.SEEDS:
        with P.Timed(runtime_rows, "W4", "W4-GNN", "train", seed=seed,
                     epochs=N.EPOCHS_EXTENDED):
            model, history, info = N.train_w4(N.EPOCHS_EXTENDED, seed, w4_train)
        losses.extend(history)
        write_json(output / "checkpoints" / f"W4-GNN_{seed}_200ep.json",
                   {k: v.detach().cpu().numpy().tolist()
                    for k, v in model.state_dict().items()})
        exports = {}
        for area in I.ALL_AREAS:
            export = N.export_w4(model, w4_graphs[area], w4_lengths[area])
            write_json(output / "embeddings_200ep" / "W4-GNN" / f"seed_{seed}" /
                       f"{area}.json", export)
            exports[area] = [("", export, 64)]
        export_and_register("W4", "W4-GNN", seed, model, exports)
        print(f"[extend] W4-GNN seed {seed}: {history[-1]['loss']:.4f}", flush=True)

    with (output / "losses_200ep.jsonl").open("w", encoding="utf-8") as handle:
        for row in losses:
            handle.write(json.dumps(row) + "\n")
    manifest = read(output / "runs_manifest.json")
    for key, value in manifest_extra.items():
        assert key not in manifest
        manifest[key] = value
    write_json(output / "runs_manifest.json", manifest)
    with (output / "runtime.csv").open("a", encoding="utf-8") as handle:
        for row in runtime_rows:
            handle.write(",".join(str(row.get(c)) for c in (
                "workflow", "arm", "area", "model_seed", "optimizer_seed", "epochs",
                "decoder", "wall_seconds", "peak_rss_mb")) + "\n")

    # selection for the 200-epoch trees with 001 only, then a separate audit table
    profiles = I.profiles_for(output / "labels", "001")
    import stage_select as select_stage
    rows = select_stage.select_tree_runs(output, manifest_extra, profiles)
    write_json(output / "select" / "selection_200ep.json",
               {"selection_labels_used": "001", "rows": rows})

    # separate 200-epoch audit table (never blended with the 50-epoch main table)
    profiles_all, _ = I.profiles_all(output / "labels")
    from audit import audit_groups, per_field_split
    p_rows = []
    for run_id, meta in sorted(manifest_extra.items()):
        area = meta["area"]
        data = inputs_by_area[area]
        observed = I.observed_blocks(data)
        adjacency = [tuple(r["blocks"]) for r in data["adjacency"]]
        valid = I.valid_edges(data["adjacency"], observed)
        selected = read(output / "selected_partitions" / f"{run_id.replace('|', '_')}.json")
        groups = [tuple(g) for g in selected["primary_groups"]]
        primary = audit_groups(groups, valid, profiles_all["002"], area)
        p_rows.append({"arm": meta["arm"], "area": area, "seed": meta["optimizer_seed"],
                       "epochs": 200, "layer": selected["primary_layer"],
                       "groups": len(groups), "profile_gap_002": primary["gap"],
                       "t": primary["t"], "within_n": primary["within_n"],
                       "cross_n": primary["cross_n"]})
    I.write_csv(output / "profiles_P_200ep.csv",
                ["arm", "area", "seed", "epochs", "layer", "groups", "profile_gap_002",
                 "t", "within_n", "cross_n"], p_rows)
    print(f"[extend] {len(p_rows)} rows in the separate 200-epoch table", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
