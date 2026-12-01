"""W1 explicit dual-view features and W5 interpretable pair features.

All numeric scalers are fitted on training-area blocks only (population std,
ddof=0). Undefined values stay missing (None) and are encoded as 0 in
standardized space plus a same-column missing indicator that is part of the
vector; the raw missing mask is exported separately.
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np

from inputs import TRAIN_AREAS
from walk_attachment import attach_pois, contact_distance

VOCAB_SIZE = 90
POI_SCALARS = ("log1p_n_poi", "log1p_poi_per_walk_m", "category_entropy_over_log90")
WALK_COLUMNS = ("log1p_walk_length_per_area", "junction_share", "dead_end_share",
                "largest_component_length_share", "poi_segment_length_share",
                "log1p_mean_contact_m", "log1p_max_contact_m", "reachable_length_share")


def block_walk_stats(inputs):
    """W1 walk columns 1-5 plus the raw contact metrics feeding 6-8."""
    out = {}
    for block_id in inputs["keys"]:
        walks = inputs["walks"].get(block_id, [])
        places = inputs["places"].get(block_id, [])
        assignments = attach_pois(walks, places)
        total_length = sum(float(w["properties"]["length_m"]) for w in walks)
        if not walks:
            out[block_id] = {name: None for name in WALK_COLUMNS}
            out[block_id].update({"total_walk_length_m": 0.0, "contact_mean_m": None,
                                  "contact_max_m": None, "n_poi_on_walk": 0})
            continue
        degree = defaultdict(int)
        for walk in walks:
            p = walk["properties"]
            degree[p["u"]] += 1
            degree[p["v"]] += 1
        endpoints = list(degree)
        junctions = sum(1 for node in endpoints if degree[node] >= 3)
        dead_ends = sum(1 for node in endpoints if degree[node] == 1)
        graph = nx.Graph()
        for walk in walks:
            p = walk["properties"]
            length = float(p["length_m"])
            if not graph.has_edge(p["u"], p["v"]) or length < graph[p["u"]][p["v"]]["length"]:
                graph.add_edge(p["u"], p["v"], length=length)
        largest = max((sum(data["length"] for _, _, data in graph.subgraph(c).edges(data=True))
                       for c in nx.connected_components(graph)), default=0.0)
        assigned_edges = {a["edge_id"] for a in assignments if a["edge_id"] is not None}
        poi_length = sum(float(w["properties"]["length_m"]) for w in walks
                         if w["properties"]["edge_id"] in assigned_edges)
        contact = contact_distance(walks, assignments)
        area = inputs["blocks"][block_id]["area_m2"]
        row = {
            "log1p_walk_length_per_area": math.log1p(total_length / area) if area > 0 else None,
            "junction_share": junctions / len(endpoints) if endpoints else None,
            "dead_end_share": dead_ends / len(endpoints) if endpoints else None,
            "largest_component_length_share": largest / total_length if total_length > 0 else None,
            "poi_segment_length_share": poi_length / total_length if total_length > 0 else None,
            "log1p_mean_contact_m": (math.log1p(contact["mean_contact_m"])
                                     if contact["mean_contact_m"] is not None else None),
            "log1p_max_contact_m": (math.log1p(contact["max_contact_m"])
                                    if contact["max_contact_m"] is not None else None),
            "reachable_length_share": contact["reachable_length_share"],
            "total_walk_length_m": total_length,
            "contact_mean_m": contact["mean_contact_m"],
            "contact_max_m": contact["max_contact_m"],
            "n_poi_on_walk": sum(1 for a in assignments if a["edge_id"] is not None),
        }
        out[block_id] = row
    return out


def block_poi_scalars(inputs, counts):
    """POI scalar group plus raw counts feeding the category subgroup."""
    entropy_base = math.log(VOCAB_SIZE)
    out = {}
    for block_id in inputs["keys"]:
        vector = counts.get(block_id)
        n = float(vector.sum()) if vector is not None else 0.0
        walk_length = sum(float(w["properties"]["length_m"])
                          for w in inputs["walks"].get(block_id, []))
        if n <= 0:
            row = {name: None for name in POI_SCALARS}
        else:
            shares = vector / n
            nz = shares[shares > 0]
            entropy = float(-(nz * np.log(nz)).sum())
            row = {
                "log1p_n_poi": math.log1p(n),
                "log1p_poi_per_walk_m": math.log1p(n / walk_length) if walk_length > 0 else None,
                "category_entropy_over_log90": entropy / entropy_base,
            }
        row["n_poi"] = int(n)
        out[block_id] = row
    return out


class Scaler:
    """Mean / population-std fitted on finite training values only."""

    def __init__(self, mean, std, zero_variance):
        self.mean, self.std, self.zero_variance = mean, std, zero_variance

    def transform(self, values):
        out = []
        for value in values:
            if value is None or not math.isfinite(value):
                out.append((0.0, 1))  # missing: 0 in standardized space + indicator
            elif self.zero_variance:
                out.append((0.0, 0))
            else:
                out.append(((value - self.mean) / self.std, 0))
        return out

    def as_dict(self):
        return {"mean": self.mean, "std": self.std, "zero_variance": self.zero_variance}


def fit_scaler(all_values):
    finite = [v for v in all_values if v is not None and math.isfinite(v)]
    if not finite:
        return Scaler(0.0, 0.0, True)
    mean = float(np.mean(finite))
    std = float(np.std(finite))  # population std, ddof=0
    return Scaler(mean, std, std == 0.0)


def unit_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def build_w1(area_data, scalers):
    """Assemble the W1 representations from per-area raw features.

    Category subgroup is the Hellinger sqrt(share) vector (compositional, never
    standardized). Scalar/walk subgroups are standardized on training-fit scalers
    with missing encoded 0 + indicator columns. Subgroups are unit-normalized
    then equal-weight concatenated: concat(unit(g_1..g_k)) / sqrt(k) over the
    observed views.
    """
    poi_width = VOCAB_SIZE + 2 * len(POI_SCALARS)
    full_width = poi_width + 2 * len(WALK_COLUMNS)

    def unit(group):
        norm = float(np.linalg.norm(group))
        return group / norm if norm > 0 else group

    def fuse(slots):
        """Fixed slot layout per view: missing view's slot is zero and does not
        count towards k; the fused vector always has the full width."""
        observed = [unit(vector) if vector is not None else np.zeros(len(placeholders))
                    for vector, placeholders in slots]
        k = sum(vector is not None for vector, _ in slots)
        if not k:
            return None
        return np.concatenate(observed) / math.sqrt(k)

    vectors = {"W1-S": {}, "W1-P": {}, "W1-PW": {}}
    masks = {}
    for area, (counts, poi_rows, walk_rows) in area_data.items():
        for block_id in walk_rows:
            count = counts.get(block_id)
            n = float(count.sum()) if count is not None else 0.0
            category = np.sqrt(count / n) if n > 0 else None
            poi_group = None
            if n > 0:
                cols, ind = [], []
                for name in POI_SCALARS:
                    value, missing = scalers["poi"][name].transform([poi_rows[block_id][name]])[0]
                    cols.append(value)
                    ind.append(missing)
                poi_group = np.concatenate([category, cols, ind])
            walk_observed = walk_rows[block_id]["total_walk_length_m"] > 0
            walk_group = None
            if walk_observed:
                cols, ind = [], []
                for name in WALK_COLUMNS:
                    value, missing = scalers["walk"][name].transform([walk_rows[block_id][name]])[0]
                    cols.append(value)
                    ind.append(missing)
                walk_group = np.array(cols + ind, dtype=np.float64)
            key = f"{area}/{block_id}"
            vectors["W1-S"][key] = unit(category) if category is not None else np.zeros(VOCAB_SIZE)
            poi_view = fuse([(poi_group, np.zeros(poi_width))])
            vectors["W1-P"][key] = poi_view if poi_view is not None else np.zeros(poi_width)
            full = fuse([(poi_group, np.zeros(poi_width)),
                         (walk_group, np.zeros(2 * len(WALK_COLUMNS)))])
            vectors["W1-PW"][key] = full if full is not None else np.zeros(full_width)
            masks[key] = {"poi_view": poi_group is not None,
                          "walk_view": walk_group is not None,
                          "k": (1 if poi_group is not None else 0)
                               + (1 if walk_group is not None else 0)}
    return vectors, masks


# ---------------------------------------------------------------------------
# W5 pair features (symmetric by construction)
# ---------------------------------------------------------------------------

def js_divergence(counts_a, counts_b):
    """Jensen-Shannon divergence (natural log) over level-2 category count dicts.

    Undefined (None) only when neither block has any POI observation; a single
    empty side is a defined divergence of ln(2)/2 against a point mass.
    """
    a = counts_a or {}
    b = counts_b or {}
    na, nb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    if na <= 0 and nb <= 0:
        return None
    pa = {k: a.get(k, 0) / na for k in keys} if na > 0 else {k: 0.0 for k in keys}
    pb = {k: b.get(k, 0) / nb for k in keys} if nb > 0 else {k: 0.0 for k in keys}
    m = {k: 0.5 * (pa[k] + pb[k]) for k in keys}

    def kl(p, q):
        return sum(p[k] * math.log(p[k] / q[k]) for k in keys if p[k] > 0)

    return 0.5 * kl(pa, m) + 0.5 * kl(pb, m)


def top_shares(counts, tops):
    """Merge-count ratios over the 13 frozen top classes + UNK column.

    counts: {level-2 category string: n} or None (no observation -> all zeros).
    """
    width = len(tops) + 1
    out = np.zeros(width)
    if not counts:
        return out
    total = sum(counts.values())
    if total <= 0:
        return out
    index = {top: i for i, top in enumerate(tops)}
    for category, n in counts.items():
        out[index.get(category.split("/")[0], len(tops))] += n
    return out / total
