"""Partition decoders: CL tree, adjacency-constrained Ward, Infomap, Leiden, multicut."""

import itertools
import math
from collections import defaultdict

import networkx as nx
import numpy as np

from block_boundary_benchmark import predict  # frozen CL implementation, reused unchanged
from inputs import canonical


def cl_layers(keys, vectors, adjacency):
    """Full adjacency-constrained complete-link tree as one layer per merge."""
    width = len(next(iter(vectors.values()))) if vectors else 1
    matrix = np.stack([vectors.get(k, np.zeros(width)) for k in keys])
    tree = predict(keys, matrix, [tuple(e) for e in adjacency])
    active = {(k,) for k in keys}
    lookup = {k: (k,) for k in keys}
    layers = [canonical(active)]
    for merged in tree["candidates"][len(keys):]:
        children = {lookup[k] for k in merged}
        active.difference_update(children)
        active.add(merged)
        lookup.update(dict.fromkeys(merged, merged))
        layers.append(canonical(active))
    return layers, tree["edge_scores"]


def ward_layers(keys, vectors, adjacency):
    """Adjacency-constrained Ward on the same Euclidean vectors.

    merge_cost(A,B) = |A||B|/(|A|+|B|) * ||mean(A)-mean(B)||^2, considered only
    for group pairs joined by an original walk-adjacency edge; exact ties break
    by the two group block tuples. Stops when every original walk connected
    component is a single group. Candidate pairs are re-derived from the
    original adjacency every round, which keeps the bookkeeping auditable.
    """
    adjacency_pairs = sorted({tuple(sorted(pair)) for pair in adjacency})
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    graph.add_edges_from(adjacency_pairs)
    width = len(next(iter(vectors.values())))
    groups = {(k,): {"mean": np.asarray(vectors.get(k, np.zeros(width)), dtype=np.float64),
                     "n": 1} for k in keys}
    member_of = {k: (k,) for k in keys}
    layers = [canonical(groups)]

    def mergeable_pairs():
        seen = set()
        for u, v in adjacency_pairs:
            a, b = member_of[u], member_of[v]
            if a == b:
                continue
            pair = (a, b) if a < b else (b, a)
            if pair not in seen:
                seen.add(pair)
                yield pair

    while True:
        best = None
        for a, b in sorted(mergeable_pairs()):
            ga, gb = groups[a], groups[b]
            cost = (ga["n"] * gb["n"] / (ga["n"] + gb["n"])
                    * float(np.sum((ga["mean"] - gb["mean"]) ** 2)))
            key = (cost, a, b)
            if best is None or key < best:
                best = key
        if best is None:
            break
        _, a, b = best
        ga, gb = groups.pop(a), groups.pop(b)
        merged = tuple(sorted(a + b))
        n = ga["n"] + gb["n"]
        groups[merged] = {"mean": (ga["n"] * ga["mean"] + gb["n"] * gb["mean"]) / n,
                          "n": n}
        for block in merged:
            member_of[block] = merged
        layers.append(canonical(groups))
    expected = sum(1 for _ in nx.connected_components(graph))
    if len(layers[-1]) != expected:
        raise ValueError("Ward tree did not end at one group per walk component")
    return layers


def _positive_graph(keys, edges):
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    for row in edges:
        a, b = row["blocks"]
        w = float(row["weight"])
        if not math.isfinite(w) or w < 0:
            raise ValueError("Invalid edge weight")
        if w > 0:
            graph.add_edge(a, b, weight=w)
    return graph


def infomap_partition(keys, edges, seed):
    """Undirected two-level Infomap, explicit frozen parameters, single trial."""
    from infomap import Network, Options
    graph = _positive_graph(keys, edges)
    index = {b: i for i, b in enumerate(keys)}
    network = Network()
    for i in range(len(keys)):
        network.add_node(i)
    for a, b, data in graph.edges(data=True):
        network.add_link(index[a], index[b], data["weight"])
    result = network.run(options=Options(flow_model="undirected", two_level=True,
                                         markov_time=1.0, num_trials=1, seed=seed, silent=True))
    modules = defaultdict(list)
    assigned = result.modules()
    for i, module in assigned.items():
        modules[module].append(keys[i])
    missing = set(range(len(keys))) - assigned.keys()
    if any(graph.degree(keys[i]) for i in missing):
        raise ValueError("Infomap omitted non-isolated node")
    groups = canonical([tuple(component) for group in modules.values()
                        for component in nx.connected_components(graph.subgraph(group))]
                       + [(keys[i],) for i in missing])
    assert sorted(b for g in groups for b in g) == sorted(keys)
    assert all(nx.is_connected(graph.subgraph(g)) for g in groups if len(g) > 1)
    return {"groups": groups, "codelength": result.codelength,
            "one_level_codelength": result.one_level_codelength,
            "positive_weight_edges": graph.number_of_edges()}


def leiden_partition(keys, edges, seed):
    """Leiden RBConfiguration, gamma=1, singleton start, unlimited iterations."""
    import igraph
    import leidenalg
    graph = _positive_graph(keys, edges)
    order = {b: i for i, b in enumerate(sorted(keys))}
    pairs = sorted(tuple(sorted(pair)) for pair in graph.edges())
    ig = igraph.Graph(n=len(keys), edges=[(order[a], order[b]) for a, b in pairs],
                      directed=False)
    ig.es["weight"] = [float(graph[a][b]["weight"]) for a, b in pairs]
    try:
        part = leidenalg.find_partition(
            ig, leidenalg.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=1.0, n_iterations=-1, seed=seed,
            initial_membership=list(range(len(keys))), max_comm_size=0)
    except TypeError:  # older leidenalg without max_comm_size forwarding
        part = leidenalg.find_partition(
            ig, leidenalg.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=1.0, n_iterations=-1, seed=seed,
            initial_membership=list(range(len(keys))))
    names = sorted(keys)
    groups = canonical(tuple(sorted(names[i] for i in community))
                       for community in part)
    block_graph = nx.Graph()
    block_graph.add_nodes_from(keys)
    block_graph.add_edges_from(pairs)
    assert sorted(b for g in groups for b in g) == sorted(keys)
    assert all(nx.is_connected(block_graph.subgraph(g)) for g in groups if len(g) > 1)
    return {"groups": groups, "quality": float(part.quality()), "n_communities": len(part),
            "positive_weight_edges": len(pairs)}


def multicut(keys, adjacency, costs, time_limit=120.0):
    """Correlation-clustering style multicut via scipy HiGHS, per component.

    Binary y_ij over every unordered node pair of each original walk connected
    component: 1 = separated. Only original adjacency pairs carry a cost
    c_ab = log(p/(1-p)); every distinct triple gets the three triangle
    inequalities y_ij <= y_ik + y_kj. Groups come from the connectivity of the
    y=0 ORIGINAL adjacency edges, exactly as specified.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    for a, b in adjacency:
        graph.add_edge(a, b)
    results = []
    for component in sorted(nx.connected_components(graph), key=lambda c: sorted(c)[0]):
        nodes = sorted(component)
        pairs = list(itertools.combinations(nodes, 2))
        pair_ix = {pair: i for i, pair in enumerate(pairs)}
        node_set = set(nodes)
        objective = np.zeros(len(pairs))
        for (a, b), cost in costs.items():
            if a in node_set and b in node_set:
                objective[pair_ix[(a, b)] if (a, b) in pair_ix
                          else pair_ix[(b, a)]] = cost
        original = [pair for pair in pairs if graph.has_edge(*pair)]
        rows = []
        # three triangle inequalities per distinct triple: y_ij <= y_ik + y_kj
        for i, j, k in itertools.combinations(nodes, 3):
            ij, ik, jk = pair_ix[(i, j)], pair_ix[(i, k)], pair_ix[(j, k)]
            rows += [([ij, ik, jk], [1.0, -1.0, -1.0]),
                     ([ij, ik, jk], [-1.0, 1.0, -1.0]),
                     ([ij, ik, jk], [-1.0, -1.0, 1.0])]
        matrix = lil_matrix((len(rows), len(pairs)))
        for r, (cols, coefficients) in enumerate(rows):
            for c, v in zip(cols, coefficients):
                matrix[r, c] = v
        res = milp(c=objective,
                   constraints=LinearConstraint(matrix.tocsr(), -np.inf, 0.0),
                   integrality=np.ones(len(pairs)), bounds=Bounds(0, 1),
                   options={"presolve": True, "time_limit": time_limit,
                            "mip_rel_gap": 0.0})
        if res.x is None:
            results.append({"component": nodes, "status": "failed", "message": res.message})
            continue
        y = np.round(res.x).astype(int)
        keep = nx.Graph()
        keep.add_nodes_from(nodes)
        for pair in original:  # connectivity only over original adjacency, y=0
            if y[pair_ix[pair]] == 0:
                keep.add_edge(*pair)
        groups = canonical(nx.connected_components(keep))
        objective_value = float(objective @ y)
        results.append({"component": nodes, "status": res.status, "message": res.message,
                        "objective": objective_value,
                        "mip_gap": getattr(res, "mip_gap", None),
                        "mip_dual_bound": getattr(res, "mip_dual_bound", None),
                        "groups": groups,
                        "optimality_not_proven": not bool(res.status == 0)})
    merged = canonical([group for result in results for group in result.get("groups", [])])
    ok = sorted(b for group in merged for b in group) == sorted(keys)
    for result in results:
        if "groups" in result:
            del result["groups"]
    return {"groups": merged, "components": results, "covers_once": ok}


def brute_force_multicut(nodes, adjacency, costs):
    """Exhaustive multicut for checks: minimize sum(c*separated edge) over all cuts."""
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(adjacency)
    best = None
    assignments = list(itertools.product([0, 1], repeat=len(nodes)))
    for coding in assignments[1:]:
        labels = dict(zip(nodes, coding))
        cut = []
        for a, b in adjacency:
            if labels[a] != labels[b]:
                cut.append(tuple(sorted((a, b))))
        value = sum(costs.get(tuple(sorted(pair)), 0.0) for pair in cut)
        key = (value, sorted(cut))
        if best is None or key < best[0]:
            best = (key, labels)
    return best
