"""Metric walk-POI association, segment splitting and contact distances.

Mirrors experiments/infomap_walk_accessibility.py::block_access association and
distance semantics exactly (nearest in-block segment, edge_id tie break,
perpendicular offset as access proxy, infinity for unreachable). Adds the
split-graph machinery needed for the W1 walk columns 6-8.
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np
from shapely.strtree import STRtree


def _check_segments(walks):
    """Non-positive or non-finite segment length fails the run, never silently drops."""
    for walk in walks:
        length = float(walk["properties"]["length_m"])
        if length <= 0 or not math.isfinite(length) or walk["line"].length <= 0:
            raise ValueError(f"Non-positive or non-finite segment length on "
                             f"{walk['properties']['edge_id']}")
    return sorted(walks, key=lambda row: row["properties"]["edge_id"])


def attach_pois(walks, places):
    """Assign each POI to its nearest in-block walk segment (exact ties -> edge_id)."""
    if not places:
        return []
    if not walks:
        return [{"place_id": row["properties"]["place_id"], "edge_id": None,
                 "off_network_access_m": None, "along_segment_m": None} for row in places]
    walks = _check_segments(walks)
    lines = [walk["line"] for walk in walks]
    tree = STRtree(lines)
    assignments = []
    for row in places:
        point = row["point"]
        # All exact ties resolve to the smallest index, i.e. edge_id order.
        i = min(map(int, np.atleast_1d(tree.query_nearest(point, all_matches=True))))
        walk = walks[i]
        p = walk["properties"]
        offset = float(point.distance(walk["line"]))
        along = float(walk["line"].project(point) / walk["line"].length * p["length_m"])
        assignments.append({"place_id": row["properties"]["place_id"], "edge_id": p["edge_id"],
                            "block_id": p["block_id"], "off_network_access_m": offset,
                            "along_segment_m": along, "start_node": p["u"], "end_node": p["v"],
                            "segment_length_m": float(p["length_m"])})
    return assignments


def _split_graph(walks, assignments):
    """Split segments at POI projections; subsegment lengths prorate length_m.

    Original endpoint/interface node identities are preserved. POIs projecting to
    the same location share a node (counting stays per-POI in the assignment
    records, never deduplicated); a cut coinciding with an endpoint or another
    cut contracts onto that node so the line is never broken by a zero-length
    subsegment.
    """
    graph = nx.Graph()
    by_edge = defaultdict(list)
    for assignment in assignments:
        by_edge[assignment["edge_id"]].append(assignment)
    eps = 1e-9  # metres; only exact geometric coincidence contracts
    for walk in _check_segments(walks):
        p = walk["properties"]
        length = float(p["length_m"])
        cuts = sorted(by_edge.get(p["edge_id"], []), key=lambda a: a["along_segment_m"])
        chain = [(p["u"], 0.0)]
        for index, assignment in enumerate(cuts):
            position = assignment["along_segment_m"]
            if abs(position - chain[-1][1]) <= eps:
                assignment["node"] = chain[-1][0]
                continue
            node = f"proj:{p['edge_id']}:{index}"
            chain.append((node, position))
            assignment["node"] = node
        tail = (p["v"], length)
        for (a, pa), (b, pb) in zip(chain, chain[1:] + [tail]):
            segment_length = pb - pa
            if segment_length < -eps:
                raise ValueError(f"Negative subsegment on {p['edge_id']}")
            if segment_length > eps:
                if not graph.has_edge(a, b) or segment_length < graph[a][b]["length"]:
                    graph.add_edge(a, b, length=segment_length)
    return graph


def contact_distance(walks, assignments):
    """W1 walk columns 6-8 from the split graph.

    POI access points start at their perpendicular offset cost. For a subsegment
    of length l between nodes with contact costs Du, Dv the distance function is
    min(Du+x, Dv+l-x), integrated exactly on [0,l]; its maximum sits at the
    crossing point (Du+Dv+l)/2 when inside, else at an endpoint. Unreachable
    subsegments never contribute finite values; they only feed column 8.
    """
    if not walks:
        return {"mean_contact_m": None, "max_contact_m": None, "reachable_length_share": None}
    graph = _split_graph(walks, assignments)
    sources = {}
    for assignment in assignments:
        cost = assignment["off_network_access_m"]
        node = assignment.get("node")
        if node is None:
            continue
        if node not in sources or cost < sources[node]:
            sources[node] = cost
    if not sources:
        # No walk-reachable access point: nothing is reachable.
        total = sum(float(w["properties"]["length_m"]) for w in walks)
        return {"mean_contact_m": None, "max_contact_m": None,
                "reachable_length_share": 0.0 if total > 0 else None}
    # Weighted multi-source Dijkstra: each source starts at its perpendicular
    # offset cost (its POI access proxy), edges cost their prorated metres.
    import heapq
    heap = [(offset, node) for node, offset in sources.items()]
    best = {}
    while heap:
        value, node = heapq.heappop(heap)
        if node in best:
            continue
        best[node] = value
        for other, data in graph[node].items():
            if other not in best:
                heapq.heappush(heap, (value + data["length"], other))
    D = lambda node: best.get(node, math.inf)

    integral, reachable, maximum, total = 0.0, 0.0, -math.inf, 0.0
    for u, v, data in graph.edges(data=True):
        l = data["length"]
        total += l
        du, dv = D(u), D(v)
        if not math.isfinite(du) and not math.isfinite(dv):
            continue
        reachable += l
        if math.isfinite(du) and math.isfinite(dv):
            crossing = (dv + l - du) / 2.0
            if 0.0 <= crossing <= l:
                peak = (du + dv + l) / 2.0
                integral += (du * crossing + crossing * crossing / 2.0
                             + (dv + l) * (l - crossing) - (l * l - crossing * crossing) / 2.0)
            elif dv >= du + l:
                peak = du + l
                integral += du * l + l * l / 2.0
            else:
                peak = dv + l
                integral += dv * l + l * l / 2.0
        elif math.isfinite(du):
            peak = du + l
            integral += du * l + l * l / 2.0
        else:
            peak = dv + l
            integral += dv * l + l * l / 2.0
        maximum = max(maximum, peak)
    if reachable <= 0:
        return {"mean_contact_m": None, "max_contact_m": None, "reachable_length_share": 0.0}
    total_original = sum(float(w["properties"]["length_m"]) for w in walks)
    return {"mean_contact_m": integral / reachable,
            "max_contact_m": maximum,
            "reachable_length_share": reachable / total_original if total_original > 0 else None}


def block_access(walks, places, connections):
    """B3-equivalent POI access cost to each declared interface node.

    Same math as infomap_walk_accessibility.block_access: min over the two
    segment endpoints of offset+along and Dijkstra metres. Unreachable is inf.
    """
    if not places:
        return {}, [], {"pois": 0, "walk_segments": len(walks)}
    if not walks:
        return {c: np.full(len(places), np.inf) for c in connections}, [], {
            "pois": len(places), "walk_segments": 0, "unmapped_pois": len(places)}
    walks_sorted = _check_segments(walks)
    lines = [walk["line"] for walk in walks_sorted]
    tree = STRtree(lines)
    graph = nx.Graph()
    for walk in walks_sorted:
        p = walk["properties"]
        length = float(p["length_m"])
        if not graph.has_edge(p["u"], p["v"]) or length < graph[p["u"]][p["v"]]["length"]:
            graph.add_edge(p["u"], p["v"], length=length)
    starts, ends, to_start, to_end, assignments = [], [], [], [], []
    for row in places:
        i = min(map(int, np.atleast_1d(tree.query_nearest(row["point"], all_matches=True))))
        p = walks_sorted[i]["properties"]
        offset = float(row["point"].distance(walks_sorted[i]["line"]))
        along = float(walks_sorted[i]["line"].project(row["point"])
                      / walks_sorted[i]["line"].length * p["length_m"])
        starts.append(p["u"])
        ends.append(p["v"])
        to_start.append(offset + along)
        to_end.append(offset + p["length_m"] - along)
        assignments.append({"place_id": row["properties"]["place_id"], "edge_id": p["edge_id"],
                            "off_network_access_m": offset, "along_segment_m": along})
    to_start, to_end = np.asarray(to_start), np.asarray(to_end)
    access = {}
    for c in sorted(connections):
        if c not in graph:
            raise ValueError(f"Declared block interface {c} not on walking graph")
        distances = nx.single_source_dijkstra_path_length(graph, c, weight="length")
        a = np.asarray([distances.get(u, np.inf) for u in starts]) + to_start
        b = np.asarray([distances.get(v, np.inf) for v in ends]) + to_end
        access[c] = np.minimum(a, b)
    return access, assignments, {"pois": len(places), "walk_segments": len(walks_sorted)}


def accessibility_edges(inputs):
    """Per-adjacency-edge B3 weights: sum over POI pairs of 1/min-interface access."""
    rows = inputs["adjacency"]
    connections = defaultdict(set)
    for row in rows:
        for b in row["blocks"]:
            connections[b].update(row["connection_nodes"])
    access = {}
    for block_id, walks in inputs["walks"].items():
        access[block_id], _, _ = block_access(walks, inputs["places"].get(block_id, []),
                                              connections[block_id])
    edges = []
    for row in rows:
        a, b = row["blocks"]
        n, m = len(inputs["places"].get(a, [])), len(inputs["places"].get(b, []))
        if n and m:
            distances = np.full((n, m), np.inf)
            for c in sorted(set(row["connection_nodes"])):
                np.minimum(distances, access[a][c][:, None] + access[b][c][None, :],
                           out=distances)
            if np.any(distances <= 0):
                raise ValueError("Zero POI-pair distance: cannot take an inverse")
            finite = np.isfinite(distances)
            weight = float(np.sum(1.0 / distances[finite]))
            reachable = int(finite.sum())
            harmonic = float(len(distances[finite]) / np.sum(1.0 / distances[finite])) if finite.any() else None
        else:
            weight, reachable, harmonic = 0.0, 0, None
        edges.append({"blocks": [a, b], "connection_nodes": row["connection_nodes"],
                      "weight": weight, "poi_pairs": n * m, "reachable_poi_pairs": reachable,
                      "harmonic_access_distance_m": harmonic,
                      "interfaces": len(set(row["connection_nodes"]))})
    return edges
