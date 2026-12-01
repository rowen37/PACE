"""Stage `checks`: every must-pass verification from the protocol document.

Analytic geometry examples, invariances, decoder properties, loss definitions,
W5 symmetry, multicut brute-force cross-validation, coverage and label hygiene.
Exits non-zero if anything fails; writes checks_report.json.
"""

import argparse
import csv
import math
from pathlib import Path

import networkx as nx
import numpy as np
import torch

import inputs as I
from inputs import digest, read, write_json
from walk_attachment import attach_pois, block_access, contact_distance
from explicit_features import Scaler, fit_scaler
from decoders import brute_force_multicut, multicut, ward_layers
import neural as N
import merge_labels as ML

CHECKS = []
RESULTS = []
CHECK_OUTPUT = None


def check(name):
    def wrap(fn):
        CHECKS.append((name, fn))
        return fn
    return wrap


def line(x0, y0, x1, y1, length, edge_id, block_id="bX", u=None, v=None):
    from shapely.geometry import LineString
    return {"properties": {"edge_id": edge_id, "block_id": block_id,
                           "u": u or f"u{edge_id}", "v": v or f"v{edge_id}",
                           "length_m": length, "source_id": "s"},
            "line": LineString([(x0, y0), (x1, y1)])}


def point(x, y, place_id, category="shopping/x", block_id="bX"):
    from shapely.geometry import Point
    return {"properties": {"place_id": place_id, "category": category,
                           "block_id": block_id}, "point": Point(x, y)}


@check("analytic_geometry_off_along_and_cross_interface")
def analytic_geometry():
    # Two collinear 10 m segments along y=0 sharing node n1.
    walks = [line(0, 0, 10, 0, 10.0, "e1", u="n0", v="n1"),
             line(10, 0, 20, 0, 10.0, "e2", u="n1", v="n2")]
    places = [point(4, 3, "p1"), point(15, 4, "p2")]
    access, assignments, _ = block_access(walks, places, ["n0", "n2"])
    a1, a2 = assignments
    assert a1["edge_id"] == "e1" and abs(a1["off_network_access_m"] - 3.0) < 1e-12
    assert abs(a1["along_segment_m"] - 4.0) < 1e-12
    assert a2["edge_id"] == "e2" and abs(a2["off_network_access_m"] - 4.0) < 1e-12
    assert abs(a2["along_segment_m"] - 5.0) < 1e-12
    # p1 -> n2: 3 m off-network + 6 m to e1's far end + 10 m across e2 = 19
    assert abs(access["n2"][0] - 19.0) < 1e-9
    assert abs(access["n0"][0] - 7.0) < 1e-9      # p1: 3 + 4
    assert abs(access["n0"][1] - 19.0) < 1e-9     # p2: 4 + 5 + 10
    return {"p1_to_n2": access["n2"][0], "p1_to_n0": access["n0"][0]}


@check("contact_distance_closed_form_vs_numeric_integration")
def contact_closed_form():
    # e1 along y=0 (10 m), e2 turning north at n1 (8 m); one POI 2 m above e1 at x=2.
    walks = [line(0, 0, 10, 0, 10.0, "e1", u="n0", v="n1"),
             line(10, 0, 10, 8, 8.0, "e2", u="n1", v="n2")]
    places = [point(2, 2, "p1")]
    result = contact_distance(walks, attach_pois(walks, places))

    def true_distance(x, segment):
        # exact point-to-source cost along the network, source = (2, 0) + 2 m offset
        if segment == 0:  # e1, x metres from n0 (source sits on this segment)
            return 2.0 + abs(x - 2.0)
        return 10.0 + x  # e2, x metres from n1 (only path back through n1)

    total, length, maximum = 0.0, 0.0, -math.inf
    for segment, l in ((0, 10.0), (1, 8.0)):
        steps = 200000
        xs = np.linspace(0.0, l, steps + 1)
        values = np.array([true_distance(x, segment) for x in xs])
        total += float(np.trapezoid(values, xs))
        length += l
        maximum = max(maximum, float(values.max()))
    assert abs(result["mean_contact_m"] - total / length) < 1e-6, \
        (result["mean_contact_m"], total / length)
    assert abs(result["max_contact_m"] - maximum) < 1e-9, (result["max_contact_m"], maximum)
    assert abs(result["reachable_length_share"] - 1.0) < 1e-12
    return {"closed_form_mean": result["mean_contact_m"],
            "numeric_mean": total / length, "max": maximum}


@check("disconnected_stays_unknown_no_backfill")
def disconnected_unknown():
    walks = [line(0, 0, 10, 0, 10.0, "e1", u="n0", v="n1"),
             line(100, 0, 110, 0, 10.0, "e2", u="n9", v="n8")]
    places = [point(5, 0, "p1")]
    access, _, _ = block_access(walks, places, ["n9"])
    assert math.isinf(access["n9"][0])  # unreachable stays inf, never 500/1000 m
    stats = contact_distance(walks, attach_pois(walks, places))
    assert stats["mean_contact_m"] is not None
    assert abs(stats["reachable_length_share"] - 0.5) < 1e-12
    # walk without any assigned POI: nothing reachable, no fabricated distance
    stats2 = contact_distance(walks[1:], attach_pois(walks[1:], []))
    assert stats2["mean_contact_m"] is None and stats2["max_contact_m"] is None
    assert stats2["reachable_length_share"] == 0.0
    return {"half_reachable": stats["reachable_length_share"]}


@check("permutation_invariance_and_bidirectional_edges")
def permutation_invariance():
    import random as rng
    data = I.area_inputs("soho")
    block = next(b for b in data["keys"] if data["walks"].get(b))
    walks = list(data["walks"][block])
    places = list(data["places"].get(block, []))
    base = attach_pois(walks, places)
    base_stats = contact_distance(walks, base)
    rng.Random(7).shuffle(walks)
    rng.Random(8).shuffle(places)
    shuffled = attach_pois(walks, places)

    def keyed(rows):
        return {r["place_id"]: (r["edge_id"], round(r["along_segment_m"], 9),
                                round(r["off_network_access_m"], 9)) for r in rows}

    assert keyed(base) == keyed(shuffled)
    assert base_stats == contact_distance(walks, shuffled)
    seg = N.segment_features({"keys": [block], "walks": {block: walks},
                              "places": {block: places}}, {}, 0)[block]
    scalers = {name: N.fit_standardizer([row[name] for row in seg["segments"]])
               for name in N.WALK_NODE_COLS}
    graph = N.build_walk_graph(seg["segments"], seg["semantic_counts"], scalers,
                               N.fit_standardizer([1.0]), semantic=True)
    src, dst = graph.edge_index.tolist()
    lookup = {(a, b): attr for (a, b), attr in zip(zip(src, dst), graph.edge_attr.tolist())}
    assert len(lookup) == len(src)
    for (a, b), attr in lookup.items():
        assert lookup[(b, a)] == attr
    return {"block": block, "directed_edges": len(src)}


@check("degenerate_inputs_have_defined_outputs")
def degenerate_inputs():
    seg = [{"edge_id": "e1", "u": "n0", "v": "n1", "length_m": 5.0, "n_segment": 0,
            "log1p_length_m": math.log1p(5), "cos_2theta": 1.0, "sin_2theta": 0.0,
            "log1p_poi_per_length": 0.0}]
    single = N.build_walk_graph(seg, [np.zeros(1)],
                                {name: N.fit_standardizer([0.0])
                                 for name in N.WALK_NODE_COLS},
                                N.fit_standardizer([1.0]), semantic=True)
    assert single.num_nodes == 1 and single.x[0, N.W4_SEMANTIC_DIM - 1] == 1.0  # EMPTY=1
    assert N.mask_count(1, 0.3) == 0 and N.mask_count(2, 0.3) == 1
    assert N.mask_count(10, 0.3) == 3 and N.mask_count(10, 0.2) == 2
    # single-POI block still gets a POI graph (no fake neighbours added)
    poi = N.poi_graphs({"keys": ["b"], "places": {"b": [point(0, 0, "p1")]}, "walks": {}},
                       {"categories": {}, "unknown_index": 0})
    assert poi["b"] is not None and poi["b"].num_nodes == 1
    # co-located POIs: shared geometry, never deduplicated
    walks = [line(0, 0, 10, 0, 10.0, "e1", u="n0", v="n1")]
    places = [point(5, 0, "p1"), point(5, 0, "p2")]
    assignments = attach_pois(walks, places)
    assert len(assignments) == 2 and all(a["edge_id"] == "e1" for a in assignments)
    assert contact_distance(walks, assignments)["mean_contact_m"] is not None
    return {"empty_column": True, "co_point_counted": 2}


@check("w2_duplication_invariance")
def duplication_invariance():
    walks_a = [line(0, 0, 10, 0, 10.0, "e1", "a", u="i0", v="i1")]
    walks_b = [line(10, 0, 20, 0, 10.0, "e2", "b", u="i1", v="i2")]
    access_a, _, _ = block_access(walks_a, [point(5, 1, "p1")], ["i1"])
    access_b, _, _ = block_access(walks_b, [point(15, 2, "q1")], ["i1"])
    d = access_a["i1"][0] + access_b["i1"][0]
    mean_single = (1.0 / d) / (1 * 1)
    access_a2, _, _ = block_access(walks_a, [point(5, 1, "p1"), point(5, 1, "p1b")], ["i1"])
    access_b2, _, _ = block_access(walks_b, [point(15, 2, "q1"), point(15, 2, "q1b")], ["i1"])
    distances = access_a2["i1"][:, None] + access_b2["i1"][None, :]
    total = float(np.sum(1.0 / distances.flatten()))
    mean_duplicated = total / (2 * 2)
    assert abs(mean_duplicated - mean_single) < 1e-12   # W2 mean unchanged
    assert abs(total - 4.0 / d) < 1e-12                 # B3 total scales with copies
    return {"mean_before": mean_single, "mean_after": mean_duplicated}


@check("ward_only_merges_adjacent_groups_and_covers_all_atoms")
def ward_adjacency():
    keys = ["a", "b", "c", "d"]
    adjacency = [("a", "b"), ("b", "c"), ("c", "d")]
    vectors = {"a": np.array([0.0, 0.0]), "b": np.array([0.0, 0.0]),
               "c": np.array([3.0, 0.0]), "d": np.array([3.0, 1.0])}
    layers = ward_layers(keys, vectors, adjacency)
    graph = nx.Graph(adjacency)
    graph.add_nodes_from(keys)
    for layer in layers:
        assert sorted(b for g in layer for b in g) == keys
        assert all(nx.is_connected(graph.subgraph(g)) for g in layer)
    assert len(layers) == len(keys)          # 4 atoms -> 1 group: exactly 3 merges
    assert layers[-1] == (("a", "b", "c", "d"),)
    assert layers[1] == (("a", "b"), ("c",), ("d",))  # zero-cost adjacent pair first
    return {"layers": [list(map(list, l)) for l in layers]}


@check("vicreg_along_block_dimension_no_pre_normalization")
def vicreg_definition():
    z1 = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    z2 = z1 + 0.5
    loss, terms = N.vicreg_terms(z1, z2)
    var1 = torch.relu(1 - torch.sqrt(z1.var(dim=0, unbiased=True) + 1e-4)).mean()
    var2 = torch.relu(1 - torch.sqrt(z2.var(dim=0, unbiased=True) + 1e-4)).mean()
    cov = torch.cov(z1.T)
    off = cov - torch.diag(torch.diag(cov))
    expected = 25 * torch.tensor(0.25) + 25 * (0.5 * var1 + 0.5 * var2) \
        + 1 * (2 * (off ** 2).sum() / 2)
    assert torch.isclose(loss, expected, atol=1e-6), (float(loss), float(expected))
    assert terms["invariance"] == 0.25
    za = torch.randn(8, 64, requires_grad=True)
    loss_a, _ = N.vicreg_terms(za, torch.randn(8, 64))
    loss_a.backward()
    assert torch.isfinite(za.grad).all()  # every trained branch has finite gradients
    return {"loss": float(loss)}


@check("graphmae_masks_only_and_empty_target_defined")
def graphmae_masking():
    from torch_geometric.data import Data
    torch.manual_seed(1)
    model = N.GraphMAE()
    x = torch.tensor([[1.0] + [0.0] * 94,          # semantic-only node
                      [0.0] * 91 + [0.5, 0.1, -0.2, 0.3],   # numeric-only node
                      [0.0] * 90 + [1.0, 0.0, 0.0, 0.0, 0.0]])  # EMPTY node
    # 0-1 connected, node 2 isolated: masking node 0 lets us perturb node 2's
    # target - no message path, not in the loss - so the loss cannot move.
    edge_index = torch.tensor([[0, 1], [1, 0]])
    graph = Data(x=x, edge_index=edge_index, edge_attr=torch.zeros(2, 1))
    seed = next(s for s in range(50)
                if N.mask_graph(graph, 0.0, torch.Generator().manual_seed(s), 0.3)[1] == [0])
    loss, _, masked = model(graph, torch.Generator().manual_seed(seed))
    assert masked == [0] and torch.isfinite(loss)
    graph2 = Data(x=x.clone(), edge_index=edge_index, edge_attr=torch.zeros(2, 1))
    graph2.x[2, 0] += 100.0  # isolated unmasked node: input and target both change
    loss2, _, masked2 = model(graph2, torch.Generator().manual_seed(seed))
    assert masked2 == [0] and torch.isclose(loss, loss2, atol=1e-6), \
        "loss must depend only on masked nodes' targets"
    assert N.mask_count(1, 0.3) == 0  # singleton graphs never mask
    return {"generator_seed": seed, "loss": float(loss)}


@check("w5_pair_symmetry_and_probability_invariance")
def w5_symmetry():
    tops = I.top_categories(I.load_vocabulary()[0])
    counts = {"a": {"food_and_drink/x": 2, "shopping/y": 1}, "b": {"shopping/y": 4}}
    walk_rows = {"a": {"poi_segment_length_share": 0.5, "log1p_mean_contact_m": 1.2,
                       "log1p_max_contact_m": 1.9, "reachable_length_share": 0.8,
                       "total_walk_length_m": 100.0},
                 "b": {"poi_segment_length_share": 0.25, "log1p_mean_contact_m": None,
                       "log1p_max_contact_m": 2.4, "reachable_length_share": 0.6,
                       "total_walk_length_m": 200.0}}
    edge = {"poi_pairs": 15, "reachable_poi_pairs": 9,
            "harmonic_access_distance_m": 42.0, "interfaces": 2}
    left = ML.pair_features("a", "b", counts, walk_rows, edge, tops)
    right = ML.pair_features("b", "a", counts, walk_rows, edge, tops)
    assert list(left) == list(right)
    for key in left:
        lx, rx = left[key], right[key]
        if lx is None or rx is None:
            assert lx is None and rx is None, key
        else:
            assert lx == rx, key
    costs, clipped = ML.logit_costs([0.5, 1e-300, 1 - 1e-16])
    assert clipped >= 2 and math.isclose(costs[0], 0.0, abs_tol=1e-12)
    return {"features": len(left), "eps_clipped": clipped}


@check("multicut_brute_force_cross_validation")
def multicut_brute_force():
    # positive cost = merge evidence (separating pays +c); both cases have a
    # unique optimum so the MILP grouping is comparable to exhaustive search.
    nodes = ["x", "y", "z"]
    adjacency = [("x", "y"), ("y", "z"), ("x", "z")]
    costs = {("x", "y"): 3.0, ("y", "z"): -2.0, ("x", "z"): -2.0}
    result = multicut(nodes, adjacency, costs)
    best_key, best = brute_force_multicut(nodes, adjacency, costs)
    expected = I.canonical([tuple(n for n in nodes if best[n] == label)
                            for label in sorted(set(best.values()))])
    assert result["groups"] == expected, (result["groups"], expected)
    assert math.isclose(result["components"][0]["objective"], best_key[0], abs_tol=1e-9)
    assert result["components"][0]["status"] == 0
    # chain: strong merge evidence on a-b and c-d, weak split evidence on b-c
    chain_nodes = ["a", "b", "c", "d"]
    chain = [("a", "b"), ("b", "c"), ("c", "d")]
    chain_costs = {("a", "b"): 5.0, ("b", "c"): -1.0, ("c", "d"): 5.0}
    result2 = multicut(chain_nodes, chain, chain_costs)
    best_key2, best2 = brute_force_multicut(chain_nodes, chain, chain_costs)
    expected2 = I.canonical([tuple(n for n in chain_nodes if best2[n] == label)
                             for label in sorted(set(best2.values()))])
    assert result2["groups"] == expected2, (result2["groups"], expected2)
    assert math.isclose(result2["components"][0]["objective"], best_key2[0], abs_tol=1e-9)
    return {"triangle": [list(g) for g in result["groups"]],
            "chain": [list(g) for g in result2["groups"]]}


@check("final_groups_cover_once_and_walk_connected")
def coverage():
    output = Path(CHECK_OUTPUT)
    manifest = read(output / "runs_manifest.json")
    problems = []
    graphs = {}
    for area in I.DEV_AREAS:
        data = I.area_inputs(area)
        graphs[area] = (data["keys"], I.walk_graph(
            [tuple(r["blocks"]) for r in data["adjacency"]], data["keys"]))
    for run_id, meta in manifest.items():
        keys, graph = graphs[meta["area"]]
        if meta["kind"] == "tree":
            selected = read(output / "selected_partitions" /
                            f"{run_id.replace('|', '_')}.json")
            groups = [tuple(g) for g in selected["primary_groups"]]
        elif meta.get("per_seed"):
            continue
        else:
            groups = [tuple(g) for g in read(output / meta["path"])["groups"]]
        if sorted(b for g in groups for b in g) != sorted(keys):
            problems.append(f"{run_id}:coverage")
        if not all(nx.is_connected(graph.subgraph(g)) for g in groups if len(g) > 1):
            problems.append(f"{run_id}:connectivity")
    assert not problems, problems
    return {"runs_verified": len(manifest)}


@check("select_used_001_only_and_hashes_stable")
def label_hygiene():
    output = Path(CHECK_OUTPUT)
    selection = read(output / "select" / "selection.json")
    assert selection["selection_labels_used"] == "001"
    assert selection["annotators_loaded"] == ["001"]
    protocol = read(output / "protocol.json")
    changed = [name for name, expected in protocol["input_sha256"].items()
               if digest(I.ROOT / name) != expected]
    assert not changed, changed
    labels_now = {str(p.relative_to(output / "labels")): digest(p)
                  for p in sorted((output / "labels").rglob("*")) if p.is_file()}
    reference = read(I.REFERENCE / "evaluation.json")["inputs"]["labels"]
    for name, expected in reference.items():
        assert labels_now[name] == expected, name
    audit_labels = read(output / "audit" / "audit.json")["labels_sha256"]
    assert audit_labels == labels_now  # no label file changed between stages
    return {"frozen_inputs": len(protocol["input_sha256"])}


@check("scaler_zero_variance_and_missing_encoding")
def scaler_semantics():
    zero = fit_scaler([5.0, 5.0, 5.0])
    assert zero.zero_variance
    assert zero.transform([5.0, None]) == [(0.0, 0), (0.0, 1)]
    unit = fit_scaler([1.0, 3.0])
    (value, missing), = unit.transform([2.0])
    assert missing == 0 and abs(value) < 1e-12
    (value2, missing2), = unit.transform([None])
    assert missing2 == 1 and value2 == 0.0
    return {"zero_variance_recorded": True}


@check("no_forbidden_label_access_and_invalid_runs_flagged")
def hygiene_products():
    output = Path(CHECK_OUTPUT)
    failures = read(output / "failures.json")
    assert "without reading any human answer" in failures["note"]
    assert read(output / "w5" / "status.json")["status"] == "pending_task_labels"
    with (output / "representations_E.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(row["status"] in ("ok", "invalid_embedding_run") for row in rows)
    with (output / "profiles_P.csv").open() as handle:
        p_rows = list(csv.DictReader(handle))
    assert all(row["selection_labels_used"] in ("001", "none") for row in p_rows)
    return {"e_rows": len(rows), "p_rows": len(p_rows)}


def main(output):
    global CHECK_OUTPUT
    CHECK_OUTPUT = str(output)
    for name, fn in CHECKS:
        try:
            detail = fn()
            RESULTS.append({"check": name, "status": "pass",
                            "detail": detail if isinstance(detail, dict) else {}})
            print(f"[checks] PASS {name}", flush=True)
        except Exception as error:  # noqa: BLE001 - every failure is reported
            RESULTS.append({"check": name, "status": "FAIL", "error": repr(error)})
            print(f"[checks] FAIL {name}: {error!r}", flush=True)
    report = {"checks": RESULTS,
              "passed": sum(r["status"] == "pass" for r in RESULTS),
              "failed": sum(r["status"] == "FAIL" for r in RESULTS)}
    write_json(Path(output) / "checks_report.json", report)
    if report["failed"]:
        raise SystemExit(1)
    print(f"[checks] {report['passed']} passed, {report['failed']} failed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
