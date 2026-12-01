"""Stage `prepare`: freeze inputs, reproduce baselines B0-B5, export W1/W2/W3/W4.

Never opens a single human answer file: vectors, edge weights, complete merge
trees and native community partitions all leave this stage before select/audit
exist. The labels snapshot is copied byte-for-byte only.
"""

import argparse
import json
import math
import resource
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

import inputs as I
from inputs import (ACCESSIBILITY, CONFIG, EVAL_AREAS, DEV_AREAS, HISTORICAL,
                    HISTORICAL_SOURCE, NOMAD_INFERENCE, NO_NODE_DISTANCE, PROTOCOL_DOC,
                    REFERENCE, SEEDS, TRAIN_AREAS, ALL_AREAS, area_inputs, canonical,
                    digest, folder, read, write_json)
import explicit_features as EF
from explicit_features import (POI_SCALARS, WALK_COLUMNS, build_w1, fit_scaler,
                               block_poi_scalars, block_walk_stats)
import neural as N
import merge_labels as ML
from decoders import cl_layers, infomap_partition, leiden_partition, ward_layers


def now_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Timed:
    def __init__(self, runtime_rows, workflow, arm, area, seed=None, epochs=None,
                 decoder=None):
        self.rows, self.meta = runtime_rows, dict(workflow=workflow, arm=arm, area=area,
                                                  model_seed=seed, optimizer_seed=seed,
                                                  epochs=epochs, decoder=decoder)

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.meta["wall_seconds"] = round(time.perf_counter() - self.t0, 3)
        self.meta["peak_rss_mb"] = round(now_mb(), 1)
        self.rows.append(self.meta)


def b1_embeddings(inputs_by_area, vocabulary):
    """Frozen GAT embeddings: saved JSONs for soho/nomad, checkpoint inference
    for the training areas (hudson_yards and flushing)."""
    import torch
    import poi_encoder_ablation as model
    torch.set_num_threads(1)
    reference = read(REFERENCE / "evaluation.json")
    out = {}
    for seed in SEEDS:
        checkpoint = Path(reference["nomad_inference"]["checkpoints"][str(seed)]["path"])
        assert digest(checkpoint) == reference["nomad_inference"]["checkpoints"][str(seed)]["sha256"]
        encoder = model.Encoder(len(vocabulary["categories"]) + 1, 1, 2)
        encoder.load_state_dict(torch.load(checkpoint, weights_only=True))
        encoder.eval()
        per_area = {}
        for area in ALL_AREAS:
            base = (NOMAD_INFERENCE if area == "nomad"
                    else NO_NODE_DISTANCE if area == "soho" else None)
            if base is not None:
                vectors = {b: np.asarray(v, dtype=np.float32) for b, v in
                           read(base / f"seed_{seed}_embeddings.json").items()}
            else:  # hudson_yards, flushing: pure inference of the frozen checkpoint
                graphs = N.poi_graphs(inputs_by_area[area], vocabulary)
                vectors = model.embed(encoder, graphs)
            per_area[area] = vectors
        out[str(seed)] = per_area
    return out


def old_rule_edges(keys, adjacency, vectors):
    x = np.stack([vectors.get(b, np.zeros(64)) for b in keys])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms == 0, 1.0, norms)
    lookup = {b: i for i, b in enumerate(keys)}
    return [{"blocks": [a, b], "weight": (1 + float(np.clip(x[lookup[a]] @ x[lookup[b]],
                                                           -1, 1))) / 2}
            for a, b in adjacency]


def main(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to touch existing directory {output}")
    output.mkdir(parents=True)
    I.claim_stage(output, "prepare")
    runtime_rows = []
    failures = []
    source_dir = output / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ freeze
    inputs_to_hash = [PROTOCOL_DOC, CONFIG]
    reference = read(REFERENCE / "evaluation.json")
    inputs_to_hash.append(REFERENCE / "evaluation.json")
    inputs_to_hash.append(NOMAD_INFERENCE / "vocabulary.json")
    for name in reference["inputs"]["labels"]:
        inputs_to_hash.append(REFERENCE / "labels" / name)
    for seed in SEEDS:
        checkpoint = Path(reference["nomad_inference"]["checkpoints"][str(seed)]["path"])
        inputs_to_hash.append(checkpoint)
    for area in ALL_AREAS:
        for name in I.AREA_FILES:
            inputs_to_hash.append(folder(area) / name)
    for area in ("soho", "hudson_yards", "nomad"):
        inputs_to_hash.append(ACCESSIBILITY / f"{area}_walk_accessibility.json")
    inputs_to_hash.append(ACCESSIBILITY / "frozen_partitions.json")
    inputs_to_hash.append(ACCESSIBILITY / "comparison.json")
    for area in ("soho", "hudson_yards"):
        inputs_to_hash.append(HISTORICAL / f"{area}_partitions.json")
        inputs_to_hash.append(HISTORICAL_SOURCE / f"{area}_predictions.json")
    for name in I.source_scripts():
        inputs_to_hash.append(Path(__file__).parent / name)
    for name in ("block_boundary_benchmark.py", "poi_encoder_ablation.py",
                 "fusion_partition_benchmark.py", "streetview_common.py",
                 "streetview_evaluate.py", "streetview_profile_levels.py",
                 "view_ablation.py"):
        inputs_to_hash.append(I.EXPERIMENTS / name)
    input_sha256 = {str(p.relative_to(I.ROOT)): digest(p) for p in inputs_to_hash}
    write_json(output / "input_sha256.json", input_sha256)
    for name in I.source_scripts():
        shutil.copyfile(Path(__file__).parent / name, source_dir / name)
    shutil.copyfile(PROTOCOL_DOC, source_dir / PROTOCOL_DOC.name)
    shutil.copyfile(CONFIG, source_dir / "config.json")
    shutil.copytree(REFERENCE / "labels", output / "labels")
    write_json(output / "dependency_versions.json", I.dependency_versions())
    write_json(output / "git_state.json", I.git_state())
    protocol = {
        "stages": "prepare -> select(001) -> audit(002) -> extend(200 epochs) -> w5 -> report",
        "areas": {"training": list(TRAIN_AREAS), "evaluation": list(EVAL_AREAS),
                  "dev": list(DEV_AREAS)},
        "seeds": SEEDS,
        "labels": {"snapshot": "annotation_recheck_2026-11-16", "select": "001",
                   "audit": "002", "003_excluded": True},
        "primary_edges": "original walk adjacency with POI observed at both ends",
        "legacy_edges": "all original adjacency edges (historical continuity only)",
        "no_parameter_search": True,
        "input_sha256": input_sha256,
    }
    write_json(output / "protocol.json", protocol)
    config = read(CONFIG)
    write_json(output / "parameter_provenance.json",
               config["parameter_provenance"])

    vocabulary = read(NOMAD_INFERENCE / "vocabulary.json")
    categories, unknown_index = I.load_vocabulary()
    tops = I.top_categories(categories)
    inputs_by_area = {area: area_inputs(area) for area in ALL_AREAS}

    # ------------------------------------------------------- geometry + W1 data
    counts_by_area, poi_rows_by_area, walk_rows_by_area = {}, {}, {}
    associations = {}
    for area in ALL_AREAS:
        data = inputs_by_area[area]
        counts = I.category_counts(data, categories, unknown_index)
        counts_by_area[area] = counts
        poi_rows_by_area[area] = block_poi_scalars(data, counts)
        walk_rows_by_area[area] = block_walk_stats(data)
        from walk_attachment import attach_pois
        associations[area] = {block: attach_pois(data["walks"].get(block, []),
                                                 data["places"].get(block, []))
                              for block in data["keys"]}
        write_json(output / "geometry" / f"{area}_associations.json",
                   associations[area])
    scalers = {"poi": {name: fit_scaler(
        [poi_rows_by_area[a][b][name] for a in TRAIN_AREAS
         for b in inputs_by_area[a]["keys"]]) for name in POI_SCALARS},
        "walk": {name: fit_scaler(
            [walk_rows_by_area[a][b][name] for a in TRAIN_AREAS
             for b in inputs_by_area[a]["keys"]]) for name in WALK_COLUMNS}}
    write_json(output / "geometry" / "scalers.json",
               {group: {name: scaler.as_dict() for name, scaler in rows.items()}
                for group, rows in scalers.items()})
    w1_area_data = {area: (counts_by_area[area], poi_rows_by_area[area],
                           walk_rows_by_area[area]) for area in ALL_AREAS}
    w1_vectors, view_masks = build_w1(w1_area_data, scalers)
    write_json(output / "geometry" / "coverage.json",
               {"view_masks": view_masks,
                "observed_blocks": {a: sorted(I.observed_blocks(inputs_by_area[a]))
                                    for a in ALL_AREAS}})
    for arm, vectors in w1_vectors.items():
        write_json(output / "embeddings" / arm / "det.json",
                   {k: v.tolist() for k, v in vectors.items()})
    write_json(output / "geometry" / "w1_raw_features.json",
               {area: {"poi_scalars": {b: dict(row) for b, row in poi_rows_by_area[area].items()},
                       "walk": {b: dict(row) for b, row in walk_rows_by_area[area].items()}}
                for area in ALL_AREAS})

    # ------------------------------------------------------------------ baselines
    frozen_reference = read(ACCESSIBILITY / "frozen_partitions.json")
    comparison_reference = read(ACCESSIBILITY / "comparison.json")
    trees_dir, native_dir = output / "trees", output / "native_partitions"
    manifest = {}

    def register(arm_id, **meta):
        manifest[arm_id] = meta

    for area in DEV_AREAS:
        data = inputs_by_area[area]
        keys, adjacency = data["keys"], [tuple(r["blocks"]) for r in data["adjacency"]]
        from nomad_composition_comparison import category_shares
        share_vectors = {b: np.asarray(v) for b, v in
                         category_shares(read(folder(area) / "places.geojson")["features"],
                                         vocabulary["categories"],
                                         vocabulary["unknown_index"]).items()}
        width = unknown_index + 1
        with Timed(runtime_rows, "baseline", "B0", area, decoder="CL"):
            layers, scores = cl_layers(keys, {b: share_vectors.get(b, np.zeros(width))
                                              for b in keys}, adjacency)
        write_json(trees_dir / f"B0_{area}.json",
                   {"layers": [list(map(list, layer)) for layer in layers],
                    "edge_scores": scores})
        register(f"B0|{area}", workflow="baseline", arm="B0", area=area,
                 model_seed=None, optimizer_seed=None, epochs=None, decoder="CL",
                 kind="tree", path=f"trees/B0_{area}.json",
                 selection_labels_used="001",
                 definition="POI category proportions count/total + cosine + original CL tree")
        expected = frozen_reference[area]["runs"]["shares_complete_link"]["deterministic"]["layers"]
        assert [tuple(map(tuple, l)) for l in layers] == [tuple(map(tuple, l)) for l in expected], \
            f"B0 tree did not reproduce the frozen reference on {area}"

    b1 = b1_embeddings(inputs_by_area, vocabulary)
    for seed in SEEDS:
        write_json(output / "embeddings" / "B1" / f"seed_{seed}" / "all_areas.json",
                   {area: {b: np.asarray(v, dtype=np.float32).tolist()
                           for b, v in vectors.items()}
                    for area, vectors in b1[str(seed)].items()})
    # B0 vectors for every area (trees themselves only for the dev areas above)
    from nomad_composition_comparison import category_shares
    b0_vectors = {}
    for area in ALL_AREAS:
        b0_vectors[area] = {b: np.asarray(v).tolist() for b, v in
                            category_shares(read(folder(area) / "places.geojson")["features"],
                                            vocabulary["categories"],
                                            vocabulary["unknown_index"]).items()}
    write_json(output / "embeddings" / "B0" / "det" / "all_areas.json", b0_vectors)
    for seed in SEEDS:
        for area in DEV_AREAS:
            data = inputs_by_area[area]
            keys = data["keys"]
            adjacency = [tuple(r["blocks"]) for r in data["adjacency"]]
            vectors = b1[str(seed)][area]
            with Timed(runtime_rows, "baseline", "B1", area, seed=seed, decoder="CL"):
                layers, scores = cl_layers(
                    keys, {b: vectors.get(b, np.zeros(64)) for b in keys}, adjacency)
            write_json(trees_dir / f"B1_{area}_{seed}.json",
                       {"layers": [list(map(list, layer)) for layer in layers],
                        "edge_scores": scores})
            register(f"B1|{seed}|{area}", workflow="baseline", arm="B1", area=area,
                     model_seed=seed, optimizer_seed=seed, epochs=None, decoder="CL",
                     kind="tree", path=f"trees/B1_{area}_{seed}.json",
                     selection_labels_used="001",
                     definition="fixed GAT without node walk distance + original CL tree, frozen checkpoints")
            expected = frozen_reference[area]["runs"]["gat_complete_link"][str(seed)]["layers"]
            assert [tuple(map(tuple, l)) for l in layers] == [tuple(map(tuple, l)) for l in expected], \
                f"B1 tree did not reproduce the frozen reference on {area}/{seed}"

    # B2/B3/B4: rerun on the frozen inputs, verify exact group equality, else
    # fall back to exact re-scoring of the frozen groups (recorded either way).
    for area in DEV_AREAS:
        data = inputs_by_area[area]
        keys, adjacency = data["keys"], [tuple(r["blocks"]) for r in data["adjacency"]]
        b3_edges = read(ACCESSIBILITY / f"{area}_walk_accessibility.json")["edges"]
        control = [{"blocks": r["blocks"], "weight": len(set(r["connection_nodes"]))}
                   for r in data["adjacency"]]
        for seed in SEEDS:
            with Timed(runtime_rows, "baseline", "B3", area, seed=seed, decoder="Infomap"):
                rerun = infomap_partition(keys, b3_edges, seed)
            expected = frozen_reference[area]["runs"]["revised_infomap"][str(seed)]
            reproduced = rerun["groups"] == canonical(expected["groups"])
            groups = rerun["groups"] if reproduced else canonical(expected["groups"])
            write_json(native_dir / f"B3_{area}_{seed}.json",
                       {"groups": [list(g) for g in groups], "codelength": rerun["codelength"],
                        "reproduced_from_frozen": reproduced})
            register(f"B3|{seed}|{area}", workflow="baseline", arm="B3", area=area,
                     model_seed=None, optimizer_seed=seed, epochs=None, decoder="Infomap",
                     kind="native", path=f"native_partitions/B3_{area}_{seed}.json",
                     selection_labels_used="none",
                     definition="walk-accessibility sum(1/d_POI_pair) Infomap, frozen outputs")
            with Timed(runtime_rows, "baseline", "B4", area, seed=seed, decoder="Infomap"):
                rerun = infomap_partition(keys, control, seed)
            expected = frozen_reference[area]["runs"]["walk_only_infomap"][str(seed)]
            reproduced = rerun["groups"] == canonical(expected["groups"])
            groups = rerun["groups"] if reproduced else canonical(expected["groups"])
            write_json(native_dir / f"B4_{area}_{seed}.json",
                       {"groups": [list(g) for g in groups], "codelength": rerun["codelength"],
                        "reproduced_from_frozen": reproduced})
            register(f"B4|{seed}|{area}", workflow="baseline", arm="B4", area=area,
                     model_seed=None, optimizer_seed=seed, epochs=None, decoder="Infomap",
                     kind="native", path=f"native_partitions/B4_{area}_{seed}.json",
                     selection_labels_used="none",
                     definition="pure-walk Infomap, edge weight = shared interface count")
        for model_seed in SEEDS:
            weighted = old_rule_edges(keys, adjacency, b1[str(model_seed)][area])
            for opt_seed in SEEDS:
                with Timed(runtime_rows, "baseline", "B2", area, seed=opt_seed,
                           decoder="Infomap"):
                    rerun = infomap_partition(keys, weighted, opt_seed)
                key = f"model{model_seed}_opt{opt_seed}"
                expected = frozen_reference[area]["runs"]["old_rule_infomap"][key]
                reproduced = rerun["groups"] == canonical(expected["groups"])
                groups = rerun["groups"] if reproduced else canonical(expected["groups"])
                write_json(native_dir / f"B2_{area}_m{model_seed}_o{opt_seed}.json",
                           {"groups": [list(g) for g in groups],
                            "codelength": rerun["codelength"],
                            "reproduced_from_frozen": reproduced})
                register(f"B2|{model_seed}|{opt_seed}|{area}", workflow="baseline", arm="B2",
                         area=area, model_seed=model_seed, optimizer_seed=opt_seed,
                         epochs=None, decoder="Infomap", kind="native",
                         path=f"native_partitions/B2_{area}_m{model_seed}_o{opt_seed}.json",
                         selection_labels_used="none",
                         definition="old (1+cosine)/2 Infomap rule on the fixed GAT, 3x3 seeds")
    # B5: exact historical replay, soho/hudson_yards only
    for area in ("soho", "hudson_yards"):
        historical = read(HISTORICAL / f"{area}_partitions.json")["runs"]
        groups_by_seed = {seed: canonical(row["infomap"]) for seed, row in historical.items()}
        write_json(native_dir / f"B5_{area}.json",
                   {seed: [list(g) for g in groups] for seed, groups in groups_by_seed.items()})
        register(f"B5|{area}", workflow="baseline", arm="B5", area=area, model_seed=None,
                 optimizer_seed=None, epochs=None, decoder="Infomap-historical",
                 kind="native", path=f"native_partitions/B5_{area}.json",
                 selection_labels_used="none", per_seed=True,
                 definition="historical old multi-view Infomap groups, exact replay, "
                            "single historical-reference column (soho/HY only)")

    # ---------------------------------------------------------------------- W1
    for area in DEV_AREAS:
        data = inputs_by_area[area]
        keys = data["keys"]
        adjacency = [tuple(r["blocks"]) for r in data["adjacency"]]
        for arm, vector_key in (("W1-S", "W1-S"), ("W1-P", "W1-P"), ("W1-PW-CL", "W1-PW")):
            vectors = {k.split("/", 1)[1]: np.asarray(v)
                       for k, v in w1_vectors[vector_key].items()
                       if k.startswith(f"{area}/")}
            with Timed(runtime_rows, "W1", arm, area, decoder="CL"):
                layers, scores = cl_layers(keys, vectors, adjacency)
            write_json(trees_dir / f"{arm}_{area}.json",
                       {"layers": [list(map(list, layer)) for layer in layers],
                        "edge_scores": scores})
            register(f"{arm}|{area}", workflow="W1", arm=arm, area=area, model_seed=None,
                     optimizer_seed=None, epochs=None, decoder="CL", kind="tree",
                     path=f"trees/{arm}_{area}.json", selection_labels_used="001",
                     definition="explicit dual-view vectors + complete link")
        vectors = {k.split("/", 1)[1]: np.asarray(v) for k, v in w1_vectors["W1-PW"].items()
                   if k.startswith(f"{area}/")}
        with Timed(runtime_rows, "W1", "W1-PW-WARD", area, decoder="WARD"):
            layers = ward_layers(keys, vectors, adjacency)
        write_json(trees_dir / f"W1-PW-WARD_{area}.json",
                   {"layers": [list(map(list, layer)) for layer in layers]})
        register(f"W1-PW-WARD|{area}", workflow="W1", arm="W1-PW-WARD", area=area,
                 model_seed=None, optimizer_seed=None, epochs=None, decoder="WARD",
                 kind="tree", path=f"trees/W1-PW-WARD_{area}.json",
                 selection_labels_used="001",
                 definition="explicit POI+walk vectors + adjacency-constrained Ward")

    # ---------------------------------------------------------------------- W2
    for area in DEV_AREAS:
        data = inputs_by_area[area]
        keys = data["keys"]
        b3_edges = read(ACCESSIBILITY / f"{area}_walk_accessibility.json")["edges"]
        n_poi = {block: len(data["places"].get(block, [])) for block in keys}
        mean_edges = []
        for row in b3_edges:
            a, b = row["blocks"]
            denom = n_poi[a] * n_poi[b]
            mean_edges.append({"blocks": [a, b], "weight": row["weight"] / denom if denom else 0.0,
                               "b3_weight": row["weight"], "poi_pairs": row["poi_pairs"],
                               "reachable_poi_pairs": row["reachable_poi_pairs"],
                               "missing_commercial_observation": denom == 0})
        write_json(output / "edges" / f"W2_{area}.json", mean_edges)
        for seed in SEEDS:
            with Timed(runtime_rows, "W2", "W2-I", area, seed=seed, decoder="Infomap"):
                result = infomap_partition(keys, mean_edges, seed)
            write_json(native_dir / f"W2-I_{area}_{seed}.json",
                       {"groups": [list(g) for g in result["groups"]],
                        "codelength": result["codelength"]})
            register(f"W2-I|{seed}|{area}", workflow="W2", arm="W2-I", area=area,
                     model_seed=None, optimizer_seed=seed, epochs=None, decoder="Infomap",
                     kind="native", path=f"native_partitions/W2-I_{area}_{seed}.json",
                     selection_labels_used="none",
                     definition="mean accessibility w=B3.weight/(Na*Nb), Infomap")
            with Timed(runtime_rows, "W2", "W2-L", area, seed=seed, decoder="Leiden"):
                result = leiden_partition(keys, mean_edges, seed)
            write_json(native_dir / f"W2-L_{area}_{seed}.json",
                       {"groups": [list(g) for g in result["groups"]],
                        "quality": result["quality"]})
            register(f"W2-L|{seed}|{area}", workflow="W2", arm="W2-L", area=area,
                     model_seed=None, optimizer_seed=seed, epochs=None, decoder="Leiden",
                     kind="native", path=f"native_partitions/W2-L_{area}_{seed}.json",
                     selection_labels_used="none",
                     definition="same mean-accessibility graph, Leiden RBConfiguration gamma=1")

    # ---------------------------------------------------------------------- W3
    torch_settings = N.deterministic_torch()
    seg_by_area, poi_graph_by_area, walk_graph_by_area, lengths_by_area = {}, {}, {}, {}
    node_scalers = {}
    train_segments = []
    for area in TRAIN_AREAS:
        seg = N.segment_features(inputs_by_area[area], categories, unknown_index)
        seg_by_area[area] = seg
        train_segments.extend(row for payload in seg.values() for row in payload["segments"])
    for name in N.WALK_NODE_COLS:
        node_scalers[name] = N.fit_standardizer([row[name] for row in train_segments])
    # Edge scaler fits only over genuinely adjacent segment pairs of training blocks.
    edge_values = []
    for area in TRAIN_AREAS:
        for payload in seg_by_area[area].values():
            segments = payload["segments"]
            by_endpoint = defaultdict(list)
            for i, seg in enumerate(segments):
                by_endpoint[seg["u"]].append(i)
                by_endpoint[seg["v"]].append(i)
            for indices in by_endpoint.values():
                for a in indices:
                    for b in indices:
                        if a < b:
                            edge_values.append(math.log1p(
                                (segments[a]["length_m"] + segments[b]["length_m"]) / 2))
    edge_scaler = N.fit_standardizer(edge_values)
    write_json(output / "geometry" / "w3w4_scalers.json",
               {"node": node_scalers, "edge": edge_scaler})
    for area in ALL_AREAS:
        if area not in seg_by_area:
            seg_by_area[area] = N.segment_features(inputs_by_area[area], categories,
                                                   unknown_index)
        poi_graph_by_area[area] = N.poi_graphs(inputs_by_area[area], vocabulary)
        walk_graph_by_area[area] = {}
        lengths_by_area[area] = {}
        for block_id, payload in seg_by_area[area].items():
            graph = N.build_walk_graph(payload["segments"], payload["semantic_counts"],
                                       node_scalers, edge_scaler, semantic=False)
            weights = [seg["length_m"] for seg in payload["segments"]]
            walk_graph_by_area[area][block_id] = (graph, weights or None)
            lengths_by_area[area][block_id] = weights
        write_json(output / "geometry" / f"{area}_n_segment.json",
                   {block: sum(1 for seg in payload["segments"] if seg["n_segment"] > 0)
                    for block, payload in seg_by_area[area].items()})

    poi_train = {f"{a}/{b}": (g, None) for a in TRAIN_AREAS
                 for b, g in poi_graph_by_area[a].items() if g is not None}
    walk_train = {f"{a}/{b}": walk_graph_by_area[a][b] for a in TRAIN_AREAS
                  for b in walk_graph_by_area[a] if walk_graph_by_area[a][b][0] is not None}
    w3_losses = []
    for arm in ("W3-CE", "W3-VIC"):
        for seed in SEEDS:
            with Timed(runtime_rows, "W3", arm, "train", seed=seed, epochs=N.EPOCHS_MAIN,
                       decoder=None):
                model, history, info = N.train_w3(arm, N.EPOCHS_MAIN, seed,
                                                  {k: v for k, v in poi_train.items()},
                                                  {k: v for k, v in walk_train.items()})
            for row in history:
                w3_losses.append(row)
            torch_state = {k: v.detach().cpu().numpy().tolist() for k, v in
                           model.state_dict().items()}
            write_json(output / "checkpoints" / f"{arm}_{seed}_50ep.json", torch_state)
            parameters = sum(p.numel() for p in model.parameters())
            exports = {}
            for area in ALL_AREAS:
                poi_area = {b: (g, None) for b, g in poi_graph_by_area[area].items()}
                export = N.export_w3(model, poi_area, walk_graph_by_area[area])
                write_json(output / "embeddings" / arm / f"seed_{seed}" / f"{area}.json",
                           export)
                fused = {}
                for block in inputs_by_area[area]["keys"]:
                    pv = export["poi"].get(block)
                    wv = export["walk"].get(block)
                    fused[block] = N.fuse_w3(
                        np.asarray(pv) if pv else None,
                        np.asarray(wv) if wv else None).tolist()
                write_json(output / "embeddings" / f"{arm}+fused" / f"seed_{seed}" /
                           f"{area}.json", fused)
                exports[area] = (export, fused)
            for area in DEV_AREAS:
                export, fused = exports[area]
                keys = inputs_by_area[area]["keys"]
                adjacency = [tuple(r["blocks"]) for r in inputs_by_area[area]["adjacency"]]
                for name, vectors in (("poi", export["poi"]), ("walk", export["walk"]),
                                      ("poi+walk", fused)):
                    vec = {b: np.asarray(v) for b, v in vectors.items() if v}
                    width = {"poi": 64, "walk": 64, "poi+walk": 128}[name]
                    with Timed(runtime_rows, "W3", f"{arm}-{name}", area, seed=seed,
                               epochs=N.EPOCHS_MAIN, decoder="CL"):
                        layers, scores = cl_layers(
                            keys, {b: vec.get(b, np.zeros(width)) for b in keys}, adjacency)
                    tree_name = f"{arm}-{name}-CL_{area}_{seed}"
                    write_json(trees_dir / f"{tree_name}.json",
                               {"layers": [list(map(list, layer)) for layer in layers],
                                "edge_scores": scores})
                    register(f"{arm}-{name}-CL|{seed}|{area}", workflow="W3",
                             arm=f"{arm}-{name}", area=area, model_seed=seed,
                             optimizer_seed=seed, epochs=N.EPOCHS_MAIN, decoder="CL",
                             kind="tree", path=f"trees/{tree_name}.json",
                             selection_labels_used="001", parameters=parameters)
                    if name == "poi+walk":
                        with Timed(runtime_rows, "W3", f"{arm}-{name}", area, seed=seed,
                                   epochs=N.EPOCHS_MAIN, decoder="WARD"):
                            wlayers = ward_layers(
                                keys, {b: vec.get(b, np.zeros(128)) for b in keys}, adjacency)
                        tree_name = f"{arm}-{name}-WARD_{area}_{seed}"
                        write_json(trees_dir / f"{tree_name}.json",
                                   {"layers": [list(map(list, layer)) for layer in wlayers]})
                        register(f"{arm}-{name}-WARD|{seed}|{area}", workflow="W3",
                                 arm=f"{arm}-{name}", area=area, model_seed=seed,
                                 optimizer_seed=seed, epochs=N.EPOCHS_MAIN, decoder="WARD",
                                 kind="tree", path=f"trees/{tree_name}.json",
                                 selection_labels_used="001", parameters=parameters)
            print(f"[prepare] {arm} seed {seed} done: "
                  f"{history[-1]['total_loss']:.4f} final loss", flush=True)

    # ---------------------------------------------------------------------- W4
    w4_graphs, w4_lengths = {}, {}
    for area in ALL_AREAS:
        w4_graphs[area] = {}
        w4_lengths[area] = {}
        for block_id, payload in seg_by_area[area].items():
            graph = N.build_walk_graph(payload["segments"], payload["semantic_counts"],
                                       node_scalers, edge_scaler, semantic=True)
            w4_graphs[area][block_id] = graph
            w4_lengths[area][block_id] = [s["length_m"] for s in payload["segments"]]
    w4_train = {f"{a}/{b}": w4_graphs[a][b] for a in TRAIN_AREAS for b in w4_graphs[a]
                if w4_graphs[a][b] is not None}
    w4_losses = []
    # W4-STAT: untrained control, deterministic; embeddings everywhere, trees dev-only
    for area in ALL_AREAS:
        stat = N.w4_stat_vectors(w4_graphs[area], w4_lengths[area])
        write_json(output / "embeddings" / "W4-STAT" / "det" / f"{area}.json", stat)
    for area in DEV_AREAS:
        stat = read(output / "embeddings" / "W4-STAT" / "det" / f"{area}.json")
        keys = inputs_by_area[area]["keys"]
        adjacency = [tuple(r["blocks"]) for r in inputs_by_area[area]["adjacency"]]
        vec = {b: np.asarray(v) for b, v in stat.items() if v}
        with Timed(runtime_rows, "W4", "W4-STAT", area, seed=None, decoder="CL"):
            layers, scores = cl_layers(keys, {b: vec.get(b, np.zeros(95)) for b in keys},
                                       adjacency)
        write_json(trees_dir / f"W4-STAT-CL_{area}.json",
                   {"layers": [list(map(list, l)) for l in layers], "edge_scores": scores})
        register(f"W4-STAT-CL|det|{area}", workflow="W4", arm="W4-STAT", area=area,
                 model_seed=None, optimizer_seed=None, epochs=None, decoder="CL",
                 kind="tree", path=f"trees/W4-STAT-CL_{area}.json",
                 selection_labels_used="001", parameters=0,
                 definition="length-weighted raw 95-dim inputs, no training, CL")
    for seed in SEEDS:
        with Timed(runtime_rows, "W4", "W4-GNN", "train", seed=seed, epochs=N.EPOCHS_MAIN):
            model, history, info = N.train_w4(N.EPOCHS_MAIN, seed, w4_train)
        for row in history:
            w4_losses.append(row)
        write_json(output / "checkpoints" / f"W4-GNN_{seed}_50ep.json",
                   {k: v.detach().cpu().numpy().tolist() for k, v in
                    model.state_dict().items()})
        parameters = sum(p.numel() for p in model.parameters())
        exports = {}
        for area in ALL_AREAS:
            export = N.export_w4(model, w4_graphs[area], w4_lengths[area])
            write_json(output / "embeddings" / "W4-GNN" / f"seed_{seed}" / f"{area}.json",
                       export)
            fused = {}
            for block in inputs_by_area[area]["keys"]:
                a = w1_vectors["W1-PW"].get(f"{area}/{block}")
                b = export.get(block)
                # fixed 112/64 slots: missing side zero-filled, k counts observed
                left = (np.asarray(a) / np.linalg.norm(a)) \
                    if a is not None and np.linalg.norm(a) > 0 else np.zeros(112)
                right = (np.asarray(b) / np.linalg.norm(b)) \
                    if b is not None and np.linalg.norm(b) > 0 else np.zeros(64)
                k = int(np.linalg.norm(left) > 0) + int(np.linalg.norm(right) > 0)
                fused[block] = (np.concatenate((left, right)) / math.sqrt(k)
                                if k else np.zeros(176)).tolist()
            write_json(output / "embeddings" / "W4-STAT+GNN" / f"seed_{seed}" / f"{area}.json",
                       fused)
            exports[area] = (export, fused)
        for area in DEV_AREAS:
            export, fused = exports[area]
            keys = inputs_by_area[area]["keys"]
            adjacency = [tuple(r["blocks"]) for r in inputs_by_area[area]["adjacency"]]
            for decoder in ("CL", "WARD"):
                vec = {b: np.asarray(v) for b, v in export.items() if v}
                with Timed(runtime_rows, "W4", "W4-GNN", area, seed=seed,
                           epochs=N.EPOCHS_MAIN, decoder=decoder):
                    if decoder == "CL":
                        layers, scores = cl_layers(
                            keys, {b: vec.get(b, np.zeros(64)) for b in keys}, adjacency)
                        payload_out = {"layers": [list(map(list, l)) for l in layers],
                                       "edge_scores": scores}
                    else:
                        layers = ward_layers(
                            keys, {b: vec.get(b, np.zeros(64)) for b in keys}, adjacency)
                        payload_out = {"layers": [list(map(list, l)) for l in layers]}
                write_json(trees_dir / f"W4-GNN-{decoder}_{area}_{seed}.json", payload_out)
                register(f"W4-GNN-{decoder}|{seed}|{area}", workflow="W4", arm="W4-GNN",
                         area=area, model_seed=seed, optimizer_seed=seed,
                         epochs=N.EPOCHS_MAIN, decoder=decoder, kind="tree",
                         path=f"trees/W4-GNN-{decoder}_{area}_{seed}.json",
                         selection_labels_used="001", parameters=parameters)
            vec = {b: np.asarray(v) for b, v in fused.items()}
            with Timed(runtime_rows, "W4", "W4-STAT+GNN", area, seed=seed, decoder="CL"):
                layers, scores = cl_layers(keys, {b: vec.get(b, np.zeros(176))
                                                  for b in keys}, adjacency)
            write_json(trees_dir / f"W4-STAT+GNN-CL_{area}_{seed}.json",
                       {"layers": [list(map(list, l)) for l in layers],
                        "edge_scores": scores})
            register(f"W4-STAT+GNN-CL|{seed}|{area}", workflow="W4", arm="W4-STAT+GNN",
                     area=area, model_seed=seed, optimizer_seed=seed,
                     epochs=N.EPOCHS_MAIN, decoder="CL", kind="tree",
                     path=f"trees/W4-STAT+GNN-CL_{area}_{seed}.json",
                     selection_labels_used="001", parameters=parameters)
        print(f"[prepare] W4-GNN seed {seed} done: {history[-1]['loss']:.4f} final loss",
              flush=True)
    with (output / "losses.jsonl").open("w", encoding="utf-8") as handle:
        for row in w3_losses + w4_losses:
            handle.write(json.dumps(row) + "\n")

    # ---------------------------------------------------------------------- W5
    w5_dir = output / "w5"
    w5_dir.mkdir(parents=True, exist_ok=True)
    write_json(w5_dir / "schema.json", ML.PAIR_SCHEMA)
    write_json(w5_dir / "status.json", ML.status(output))
    category_counts_by_area = {}
    for area in ALL_AREAS:
        data = inputs_by_area[area]
        questions = ML.build_questions(data)
        write_json(w5_dir / "questions" / f"{area}_questions.json",
                   {"area": area, "question_version": ML.QUESTION_VERSION,
                    "n_questions": len(questions), "questions": questions})
        counts = defaultdict(dict)
        for block_id, rows in data["places"].items():
            for row in rows:
                category = row["properties"]["category"]
                counts[block_id][category] = counts[block_id].get(category, 0) + 1
        category_counts_by_area[area] = dict(counts)
    from walk_attachment import accessibility_edges
    pair_rows = {}
    for area in ALL_AREAS:
        data = inputs_by_area[area]
        if area in DEV_AREAS:  # verify our geometry reproduces frozen B3 exactly
            mine = accessibility_edges(data)
            frozen = read(ACCESSIBILITY / f"{area}_walk_accessibility.json")["edges"]
            for left, right in zip(mine, frozen, strict=True):
                assert left["blocks"] == right["blocks"]
                assert math.isclose(left["weight"], right["weight"], abs_tol=1e-12)
                assert left["poi_pairs"] == right["poi_pairs"]
                assert left["reachable_poi_pairs"] == right["reachable_poi_pairs"]
            edges = mine
        else:
            edges = accessibility_edges(data)
        rows = []
        for row, edge in zip(data["adjacency"], edges, strict=True):
            a, b = sorted(row["blocks"])
            features = ML.pair_features(a, b, category_counts_by_area[area],
                                        walk_rows_by_area[area], edge, tops)
            rows.append({"area": area, "blocks": [a, b],
                         "question_version": ML.QUESTION_VERSION,
                         "features": features})
            swapped = ML.pair_features(b, a, category_counts_by_area[area],
                                       walk_rows_by_area[area], edge, tops)
            if list(swapped) != list(features) or any(
                    not (values_equal(swapped[k], features[k])) for k in features):
                raise ValueError(f"W5 pair features not symmetric: {area} {a} {b}")
            rows[-1]["features_symmetric"] = True
        pair_rows[area] = rows
    write_json(w5_dir / "pair_features.json", pair_rows)
    write_json(w5_dir / "feature_names.json",
               {"names": ML.feature_names(tops), "types": "float, NaN = missing (EBM native)"})

    I.write_csv(output / "runtime.csv",
                ["workflow", "arm", "area", "model_seed", "optimizer_seed", "epochs",
                 "decoder", "wall_seconds", "peak_rss_mb"], runtime_rows)
    write_json(output / "runs_manifest.json", manifest)
    write_json(output / "failures.json", {"failures": failures,
                                          "torch_settings": torch_settings,
                                          "note": "prepare completed without reading any human answer"})
    # verify nothing moved underneath us
    for name, expected in input_sha256.items():
        assert digest(I.ROOT / name) == expected, name
    print(f"[prepare] complete: {len(manifest)} registered runs", flush=True)


def values_equal(x, y):
    if x is None or y is None:
        return x is y
    if isinstance(x, float) and isinstance(y, float):
        return (math.isnan(x) and math.isnan(y)) or x == y
    return x == y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
