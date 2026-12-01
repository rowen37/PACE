"""Stage `select`: pick merge-tree layers using annotator 001 only.

The 001 profile loader builds a temporary read-only copy holding nothing but
001's answers; 002 is physically absent from that copy. Native community
partitions need no selection (`selection_labels_used=none`).
"""

import argparse
import json
from pathlib import Path

import inputs as I
from inputs import digest, read, write_json


def select_tree_runs(output, manifest, profiles):
    from view_ablation import select_layer
    selected_dir = Path(output) / "selected_partitions"
    selected_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    areas_cache = {}
    for run_id, meta in sorted(manifest.items()):
        if meta["kind"] != "tree":
            continue
        area = meta["area"]
        if area not in areas_cache:
            data = I.area_inputs(area)
            observed = I.observed_blocks(data)
            areas_cache[area] = {
                "keys": data["keys"],
                "adjacency": [tuple(r["blocks"]) for r in data["adjacency"]],
                "valid": I.valid_edges(data["adjacency"], observed)}
        cache = areas_cache[area]
        payload = read(Path(output) / meta["path"])
        layers = [tuple(tuple(group) for group in layer) for layer in payload["layers"]]
        index = select_layer(layers, cache["valid"], profiles, area)
        legacy_index = select_layer(layers, cache["adjacency"], profiles, area)
        name = run_id.replace("|", "_")
        write_json(selected_dir / f"{name}.json",
                   {"run": run_id, **{k: v for k, v in meta.items() if k != "path"},
                    "primary_layer": index, "primary_groups": [list(g) for g in layers[index]],
                    "legacy_layer": legacy_index,
                    "legacy_groups": [list(g) for g in layers[legacy_index]],
                    "n_layers": len(layers)})
        rows.append({"run": run_id, "area": area, "primary_layer": index,
                     "primary_groups": len(layers[index]), "n_layers": len(layers),
                     "legacy_layer": legacy_index})
        print(f"[select] {run_id}: layer {index}/{len(layers) - 1} "
              f"({len(layers[index])} groups)", flush=True)
    return rows


def main(output):
    output = Path(output)
    I.claim_stage(output, "select")
    protocol = read(output / "protocol.json")
    for name, expected in protocol["input_sha256"].items():
        assert digest(I.ROOT / name) == expected, f"input changed: {name}"
    # 001 only - this is the sole place selection labels are opened.
    profiles = I.profiles_for(output / "labels", "001")
    manifest = read(output / "runs_manifest.json")
    rows = select_tree_runs(output, manifest, profiles)
    write_json(output / "select" / "selection.json",
               {"selection_labels_used": "001", "annotators_loaded": ["001"],
                "selection": "Welch t, 3-layer moving average, primary POI-observed edges",
                "rows": rows,
                "labels_sha256": {p.name: digest(p) for p in
                                  sorted((output / "labels").rglob("*")) if p.is_file()}})
    print(f"[select] {len(rows)} tree runs selected; native partitions untouched",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
