"""Frozen inputs, vocabulary, shared IDs and IO for the workflow benchmark.

Everything downstream imports from here so paths and hashes exist in one place.
Historical inputs are read-only; this benchmark never writes outside its own
freshly created run directory.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parent.parent
ROOT = EXPERIMENTS.parent
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from streetview_common import ANNOTATORS, write_json  # noqa: E402

SEEDS = (13, 29, 53)
TRAIN_AREAS = ("hudson_yards", "flushing")  # fit scalers / vocabulary / training only
EVAL_AREAS = ("soho", "nomad")  # primary evaluation, cross-area development diagnostics
DEV_AREAS = ("soho", "hudson_yards", "nomad")  # partition diagnostics; flushing trains only
ALL_AREAS = ("hudson_yards", "flushing", "soho", "nomad")

DATA_ROOT = ROOT / "data/processed"
NOMAD_DATA = DATA_ROOT / "nyc-full-taxonomy-nomad-2026-11-16"
REFERENCE = ROOT / "outputs/annotation_recheck_2026-11-16"
NOMAD_INFERENCE = REFERENCE / "nomad_inference"
NO_NODE_DISTANCE = ROOT / "outputs/poi_no_node_walk_distance_2026-11-15/without_node_distance"
ACCESSIBILITY = ROOT / "outputs/infomap_walk_accessibility_2026-11-16"
HISTORICAL = ROOT / "outputs/infomap_partition_pilot"
HISTORICAL_SOURCE = ROOT / "outputs/fusion_partition_topology_v2"

PROTOCOL_DOC = ROOT / "docs/BENCHMARK_WORKFLOWS_FOR_DOWNSTREAM_AGENT_2026-11-16.md"
CONFIG = ROOT / "configs/workflow_benchmark_2026-11-16.json"

AREA_FILES = ("blocks.geojson", "places.geojson", "walk.geojson", "adjacency.json")
P_FIELDS = ("frontage", "door_density", "continuity")  # selection fields; stroll excluded
E_FIELDS = ("door_density", "continuity", "frontage", "stroll")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def folder(area):
    return (NOMAD_DATA if area == "nomad" else DATA_ROOT / "nyc-full-taxonomy") / area


def new_run(stamp=None):
    """Create the frozen, never-overwritten run directory."""
    import datetime
    stamp = stamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = ROOT / f"outputs/workflow_benchmark_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def claim_stage(output, stage):
    """Each stage refuses to silently overwrite a previous stage's products."""
    marker = Path(output) / f".stage_{stage}"
    if marker.exists():
        raise FileExistsError(f"Stage {stage} already completed in {output}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=marker.parent, delete=False) as handle:
        handle.write(f"{stage}\n")
    os.replace(handle.name, marker)
    return marker


def load_vocabulary():
    """Frozen 90-d vocabulary: 89 training-seen level-2 categories plus UNK."""
    payload = read(NOMAD_INFERENCE / "vocabulary.json")
    return payload["categories"], payload["unknown_index"]


def area_inputs(area):
    """Load one area's frozen inputs with projected geometries."""
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    to_metres = Transformer.from_crs(4326, 6538, always_xy=True).transform
    base = folder(area)
    blocks = {}
    for feature in read(base / "blocks.geojson")["features"]:
        p = feature["properties"]
        blocks[p["block_id"]] = {"area_m2": float(p["area_m2"]),
                                 "geometry": transform(to_metres, shape(feature["geometry"]))}
    places = defaultdict(list)
    for feature in read(base / "places.geojson")["features"]:
        p = feature["properties"]
        places[p["block_id"]].append({"properties": p,
                                      "point": transform(to_metres, shape(feature["geometry"]))})
    walks = defaultdict(list)
    for feature in read(base / "walk.geojson")["features"]:
        p = feature["properties"]
        walks[p["block_id"]].append({"properties": p,
                                     "line": transform(to_metres, shape(feature["geometry"]))})
    adjacency = read(base / "adjacency.json")
    keys = sorted(blocks)
    for block_id in set(places) | set(walks):
        if block_id not in blocks:
            raise ValueError(f"{area}: feature references unknown block {block_id}")
    return {"area": area, "keys": keys, "blocks": blocks, "places": dict(places),
            "walks": dict(walks), "adjacency": adjacency}


def observed_blocks(inputs):
    """Blocks with at least one POI observation."""
    return {b for b, rows in inputs["places"].items() if rows}


def valid_edges(adjacency, observed):
    """Primary evaluation edge set: original walk adjacency, POI observed at both ends."""
    return [tuple(row["blocks"]) for row in adjacency
            if all(block in observed for block in row["blocks"])]


# ---------------------------------------------------------------------------
# Human answers. select() must only ever see annotator 001: build a temporary
# directory holding nothing but 001's response file plus the question metadata.
# ---------------------------------------------------------------------------

def profiles_for(labels_dir, annotator):
    """Load one annotator's block profiles without touching the other's answers."""
    from streetview_evaluate import load_responses, rating_profiles
    if annotator not in ANNOTATORS:
        raise ValueError(f"Unknown annotator {annotator}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "responses").mkdir()
        (tmp / "ratings.json").write_bytes((Path(labels_dir) / "ratings.json").read_bytes())
        (tmp / "responses" / f"{annotator}.jsonl").write_bytes(
            (Path(labels_dir) / "responses" / f"{annotator}.jsonl").read_bytes())
        # Read-only from here on: the loader physically cannot open the other
        # annotator's answers, and none exist in this copy anyway.
        os.chmod(tmp / "responses" / f"{annotator}.jsonl", 0o400)
        os.chmod(tmp / "ratings.json", 0o400)
        os.chmod(tmp / "responses", 0o500)
        os.chmod(tmp, 0o500)
        loaded = load_responses(tmp)
        assert set(loaded) == {annotator}, "response loader opened unauthorised files"
        return rating_profiles(loaded, annotator)


def profiles_all(labels_dir):
    """audit() only: both annotators, from the frozen label snapshot."""
    from streetview_evaluate import consensus_ratings, load_responses, rating_profiles
    responses = load_responses(Path(labels_dir))
    profiles = {person: rating_profiles(responses, person) for person in ANNOTATORS}
    return profiles, consensus_ratings(responses)


def consensus_from_snapshot(labels_dir):
    from streetview_evaluate import consensus_ratings, load_responses
    return consensus_ratings(load_responses(Path(labels_dir)))


def category_counts(inputs, categories, unknown_index):
    """POI counts per block in the frozen vocabulary; unseen categories -> UNK."""
    width = unknown_index + 1
    counts = {}
    for block_id, rows in inputs["places"].items():
        vector = np.zeros(width, dtype=np.float64)
        for row in rows:
            vector[categories.get(row["properties"]["category"], unknown_index)] += 1
        counts[block_id] = vector
    return counts


def top_categories(categories):
    """The 13 Overture top classes actually present in the frozen vocabulary."""
    tops = sorted({category.split("/")[0] for category in categories})
    if len(tops) != 13:
        raise ValueError(f"Expected 13 top categories in frozen vocabulary, found {len(tops)}")
    return tops


def source_scripts():
    return ["inputs.py", "walk_attachment.py", "explicit_features.py", "decoders.py",
            "neural.py", "merge_labels.py", "prepare.py", "stage_select.py", "audit.py",
            "extend.py", "report.py", "checks.py", "run.py"]


def dependency_versions():
    from importlib.metadata import version, PackageNotFoundError
    names = ["numpy", "scipy", "networkx", "shapely", "pyproj", "torch", "torch-geometric",
             "infomap", "leidenalg", "igraph", "interpret", "scikit-learn", "pandas",
             "matplotlib", "python"]
    out = {}
    for name in names:
        if name == "python":
            out[name] = sys.version.split()[0]
            continue
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    out["platform"] = sys.platform
    return out


def git_state():
    import subprocess
    def run(cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False).stdout
    return {"head": run(["git", "rev-parse", "HEAD"]).strip(),
            "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip(),
            "status": run(["git", "status", "--porcelain"])}


def write_csv(path, header, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def ari(a, b, keys):
    pa = {k: i for i, g in enumerate(a) for k in g}
    pb = {k: i for i, g in enumerate(b) for k in g}
    choose = lambda n: n * (n - 1) / 2
    total = choose(len(keys))
    shared = sum(choose(n) for n in Counter((pa[k], pb[k]) for k in keys).values())
    left = sum(choose(n) for n in Counter(pa[k] for k in keys).values())
    right = sum(choose(n) for n in Counter(pb[k] for k in keys).values())
    expected = left * right / total if total else 0
    denominator = (left + right) / 2 - expected
    return (shared - expected) / denominator if denominator else 1.0


def walk_graph(adjacency, keys):
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    for row in adjacency:
        pair = row["blocks"] if isinstance(row, dict) else row
        graph.add_edge(*pair)
    return graph


def canonical(groups):
    return tuple(sorted(tuple(sorted(group)) for group in groups if group))
