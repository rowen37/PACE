"""W3 dual-view VICReg/CE encoders and W4 GraphMAE-style reconstruction.

Fixed project configuration: width 64, 2-layer GAT with 4 heads (concat=False),
per-node LayerNorm, PReLU, residual; projector 64-128-128-64; Adam lr 2e-4,
wd 2e-5; full-batch training on the training areas; float32 CPU, single thread.
The two augmentation branches share the encoder/projector; masking replaces all
input columns of chosen nodes with one learnable scalar token. Augmentation
streams are identical between the CE and VICReg arms - only the loss differs.
"""

import math
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

WIDTH = 64
HEADS = 4
LR, WD = 2e-4, 2e-5
EPOCHS_MAIN, EPOCHS_EXTENDED = 50, 200
VICREG_COEF = (25.0, 25.0, 1.0)
VICREG_VAR_TARGET, VICREG_EPS = 1.0, 1e-4
W3_MASK_RATE = 0.2
W4_MASK_RATE = 0.3
SCE_ALPHA = 2
W4_SEMANTIC_DIM = 91
W4_INPUT_DIM = 95
WALK_NODE_COLS = ("log1p_length_m", "cos_2theta", "sin_2theta", "log1p_poi_per_length")


def deterministic_torch():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {"device": "cpu", "threads": 1, "dtype": "float32",
            "deterministic_algorithms": True, "warn_only": True,
            "torch_version": torch.__version__}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def segment_bearing(line):
    (x0, y0), (x1, y1) = list(line.coords)[0], list(line.coords)[-1]
    theta = math.atan2(y1 - y0, x1 - x0)
    return math.cos(2 * theta), math.sin(2 * theta)


def segment_features(inputs, categories, unknown_index):
    """Per-block walk segments: numeric columns, POI counts, semantic counts."""
    from walk_attachment import attach_pois
    out = {}
    for block_id in inputs["keys"]:
        walks = sorted(inputs["walks"].get(block_id, []),
                       key=lambda w: w["properties"]["edge_id"])
        assignments = attach_pois(walks, inputs["places"].get(block_id, []))
        per_segment = defaultdict(list)
        for assignment in assignments:
            if assignment["edge_id"] is not None:
                per_segment[assignment["edge_id"]].append(assignment)
        place_category = {row["properties"]["place_id"]: row["properties"]["category"]
                          for row in inputs["places"].get(block_id, [])}
        segments, semantic = [], []
        for walk in walks:
            p = walk["properties"]
            length = float(p["length_m"])
            if length <= 0 or not math.isfinite(length):
                raise ValueError(f"Non-positive segment length on {p['edge_id']}")
            pois = per_segment.get(p["edge_id"], [])
            counts = np.zeros(unknown_index + 1)
            for assignment in pois:
                category = place_category.get(assignment["place_id"])
                counts[categories.get(category, unknown_index)] += 1
            n = len(pois)  # every original POI counts, never deduplicated
            cos2, sin2 = segment_bearing(walk["line"])
            segments.append({"edge_id": p["edge_id"], "u": p["u"], "v": p["v"],
                             "length_m": length, "n_segment": n,
                             "log1p_length_m": math.log1p(length),
                             "cos_2theta": cos2, "sin_2theta": sin2,
                             "log1p_poi_per_length": math.log1p(n / length)})
            semantic.append(counts)
        out[block_id] = {"segments": segments, "semantic_counts": semantic}
    return out


def fit_standardizer(values):
    values = np.asarray(values, dtype=np.float64)
    mean, std = float(values.mean()), float(values.std())  # population std
    return {"mean": mean, "std": std, "zero_variance": std == 0.0}


def standardize(value, scaler):
    return 0.0 if scaler["zero_variance"] else (value - scaler["mean"]) / scaler["std"]


def build_walk_graph(segments, semantic_counts, node_scalers, edge_scaler, semantic):
    """Torch graph over walk segments; shared original endpoints become edges.

    Node columns: log1p(length), cos2t, sin2t, log1p(n/length), standardized on
    training segments; with semantic=True the 91 W4 semantic columns are
    prepended (sqrt(share) over the segment's POIs, or EMPTY=1). Edge attribute
    log1p((li+lj)/2) standardized on training edges, aligned to sorted directed
    edge rows so both directions carry identical attributes.
    """
    if not segments:
        return None
    rows = []
    for i, seg in enumerate(segments):
        numeric = [standardize(seg[name], node_scalers[name]) for name in WALK_NODE_COLS]
        if semantic:
            counts = semantic_counts[i]
            n = int(counts.sum())
            columns = (np.sqrt(counts / n).tolist() + [0.0] if n > 0
                       else [0.0] * (W4_SEMANTIC_DIM - 1) + [1.0])
            rows.append((columns + numeric, seg))
        else:
            rows.append((numeric, seg))
    by_endpoint = defaultdict(list)
    for i, (_, seg) in enumerate(rows):
        by_endpoint[seg["u"]].append(i)
        by_endpoint[seg["v"]].append(i)
    undirected = {(a, b) for indices in by_endpoint.values()
                  for a in indices for b in indices if a < b}
    directed = sorted(undirected | {(b, a) for a, b in undirected})
    edge_index = (torch.tensor(directed, dtype=torch.long).T.contiguous()
                  if directed else torch.zeros(2, 0, dtype=torch.long))
    edge_attr = (torch.tensor([[standardize(math.log1p(
        (rows[a][1]["length_m"] + rows[b][1]["length_m"]) / 2), edge_scaler)]
        for a, b in directed], dtype=torch.float32)
        if directed else torch.zeros(0, 1, dtype=torch.float32))
    x = torch.tensor([row[0] for row in rows], dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr.reshape(-1, 1))


def poi_graphs(inputs, vocabulary):
    """POI view graphs via the frozen fixed-GAT builder (90-d one-hot, Delaunay)."""
    from poi_encoder_ablation import build_graphs
    blocks_pois = defaultdict(lambda: {"cats": [], "coords": []})
    for block_id, rows in inputs["places"].items():
        for row in rows:
            blocks_pois[block_id]["cats"].append(row["properties"]["category"])
            blocks_pois[block_id]["coords"].append(row["point"])
    walk_lines = {block_id: [walk["line"] for walk in rows]
                  for block_id, rows in inputs["walks"].items()}
    vocab = dict(vocabulary["categories"])
    vocab[None] = vocabulary["unknown_index"]
    return build_graphs(dict(blocks_pois), walk_lines, vocab, False, True)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class ViewEncoder(nn.Module):
    """Linear->64, LayerNorm; 2 GAT layers (4 heads, concat=False); residual; LN."""

    def __init__(self, in_dim, edge_dim=1):
        super().__init__()
        self.act = nn.PReLU()
        self.fc = nn.Linear(in_dim, WIDTH)
        self.bn = nn.LayerNorm(WIDTH)
        self.bn2 = nn.LayerNorm(WIDTH)
        self.conv = nn.ModuleList(
            GATConv(WIDTH, WIDTH, heads=HEADS, concat=False, edge_dim=edge_dim)
            for _ in range(2))

    def forward(self, x, edge_index, edge_attr=None):
        x = self.act(self.fc(x))
        x = self.bn(x)
        residual = x
        kwargs = {"edge_attr": edge_attr} if edge_attr is not None else {}
        for layer in self.conv:
            x = self.act(layer(x, edge_index, **kwargs))
        return self.bn2(x + residual)


class Projector(nn.Module):
    """64-128-128-64, ReLU on the first two layers, no output normalization."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, WIDTH))

    def forward(self, x):
        return self.net(x)


def mask_count(n, rate):
    if n < 2:
        return 0  # n=1 keeps its original input
    return min(n - 1, max(1, math.floor(rate * n)))


def mask_graph(graph, token, generator, rate):
    """Clone the graph with a freshly sampled node subset fully masked."""
    k = mask_count(graph.num_nodes, rate)
    if k == 0:
        return graph, []
    order = torch.randperm(graph.num_nodes, generator=generator)[:k].sort().values
    x = graph.x.clone()
    x[order, :] = token
    return Data(x=x, edge_index=graph.edge_index, edge_attr=graph.edge_attr), order.tolist()


def pooled(encoder, graph, weights):
    """Mean pooling; uniform for POI nodes, segment-length weighted for walk."""
    kwargs = {"edge_attr": graph.edge_attr} if graph.edge_attr is not None else {}
    h = encoder(graph.x, graph.edge_index, **kwargs)
    if weights is None:
        return h.mean(dim=0)
    w = torch.as_tensor(weights, dtype=h.dtype)
    return (h * w.reshape(-1, 1)).sum(dim=0) / w.sum()


class DualView(nn.Module):
    """One independent encoder/projector/mask-token pair per view."""

    def __init__(self, poi_in_dim, walk_in_dim):
        super().__init__()
        self.poi_encoder = ViewEncoder(poi_in_dim)
        self.poi_projector = Projector()
        self.poi_mask_token = nn.Parameter(torch.zeros(1))
        self.walk_encoder = ViewEncoder(walk_in_dim)
        self.walk_projector = Projector()
        self.walk_mask_token = nn.Parameter(torch.zeros(1))

    def parts(self, view):
        if view == "poi":
            return self.poi_encoder, self.poi_projector, self.poi_mask_token
        return self.walk_encoder, self.walk_projector, self.walk_mask_token

    def embed(self, view, graph, weights=None):
        encoder, _, _ = self.parts(view)
        return pooled(encoder, graph, weights)

    def branch(self, view, graph, generator, weights=None):
        encoder, projector, token = self.parts(view)
        masked, _ = mask_graph(graph, token, generator, W3_MASK_RATE)
        return projector(pooled(encoder, masked, weights))


def vicreg_terms(z1, z2):
    """VICReg with sample variance (B-1) along the block dimension, no pre-norm."""
    invariance = ((z1 - z2) ** 2).mean()

    def var_half(z):
        std = torch.sqrt(z.var(dim=0, unbiased=True) + VICREG_EPS)
        return torch.relu(VICREG_VAR_TARGET - std).mean()

    variance = 0.5 * var_half(z1) + 0.5 * var_half(z2)

    def cov_half(z):
        cov = torch.cov(z.T)
        off = cov - torch.diag(torch.diag(cov))
        return (off ** 2).sum() / z.shape[1]

    covariance = cov_half(z1) + cov_half(z2)
    inv_c, var_c, cov_c = VICREG_COEF
    loss = inv_c * invariance + var_c * variance + cov_c * covariance
    return loss, {"invariance": float(invariance), "variance": float(variance),
                  "covariance": float(covariance)}


def paired_ce(z1, z2):
    labels = torch.arange(len(z1))
    logits = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    return loss, {"cross_entropy": float(loss)}


def train_w3(arm, epochs, seed, poi_train, walk_train):
    """Train the dual-view model; full batch, both views in every epoch.

    poi_train / walk_train: {block_key: (graph, pool_weights)} over training-area
    blocks. Returns the model plus per-epoch diagnostics. The augmentation
    generators (one stream per view) are recorded seeds, identical across arms.
    """
    assert arm in ("W3-CE", "W3-VIC")
    torch.manual_seed(seed)
    model = DualView(poi_in_dim=90, walk_in_dim=len(WALK_NODE_COLS))
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    streams = {"poi": torch.Generator().manual_seed(seed * 1000 + 1),
               "walk": torch.Generator().manual_seed(seed * 1000 + 2)}
    history = []
    support = {"poi": len(poi_train), "walk": len(walk_train)}
    if support["poi"] < 2 or support["walk"] < 2:
        return model, history, {"insufficient_support": support}
    model.train()
    for epoch in range(epochs):
        optim.zero_grad()
        total = 0.0
        row = {"arm": arm, "seed": seed, "epoch": epoch}
        for view, batch in (("poi", poi_train), ("walk", walk_train)):
            keys = sorted(batch)
            z1 = torch.stack([model.branch(view, batch[k][0], streams[view], batch[k][1])
                              for k in keys])
            z2 = torch.stack([model.branch(view, batch[k][0], streams[view], batch[k][1])
                              for k in keys])
            if arm == "W3-VIC":
                loss, terms = vicreg_terms(z1, z2)
                with torch.no_grad():
                    std = z1.std(dim=0, unbiased=True)
                    cov = torch.cov(z1.T)
                    off = cov - torch.diag(torch.diag(cov))
                    row.update({f"{view}_invariance": terms["invariance"],
                                f"{view}_variance": terms["variance"],
                                f"{view}_covariance": terms["covariance"],
                                f"{view}_mean_dim_std": float(std.mean()),
                                f"{view}_offdiag_cov_energy": float((off ** 2).sum()),
                                f"{view}_output_norm_mean": float(
                                    z1.norm(dim=1).mean())})
            else:
                loss, terms = paired_ce(z1, z2)
                row.update({f"{view}_loss": terms["cross_entropy"],
                            f"{view}_output_norm_mean": float(
                                z1.norm(dim=1).mean())})
            total = total + loss
            row[f"{view}_loss_total"] = float(loss)
        total.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite gradient in {arm} seed {seed} epoch {epoch}")
        optim.step()
        row["total_loss"] = float(total)
        history.append(row)
    return model, history, {"support": support}


def export_w3(model, poi_graphs_area, walk_graphs_area):
    """Un-augmented 64-d h per view per block; projector dropped."""
    model.eval()
    out = {"poi": {}, "walk": {}}
    with torch.no_grad():
        for block, payload in poi_graphs_area.items():
            graph, weights = payload
            out["poi"][block] = (model.embed("poi", graph).numpy().tolist()
                                 if graph is not None and graph.num_nodes else None)
        for block, payload in walk_graphs_area.items():
            graph, weights = payload
            out["walk"][block] = (model.embed("walk", graph, weights).numpy().tolist()
                                  if graph is not None and graph.num_nodes else None)
    return out


def fuse_w3(poi_vector, walk_vector):
    """Fixed 64-d slots; missing view slot stays zero and does not count in k."""
    def unit(v):
        v = np.asarray(v, dtype=np.float64)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    k = sum(v is not None for v in (poi_vector, walk_vector))
    if not k:
        return np.zeros(WIDTH * 2)
    parts = [unit(v) if v is not None else np.zeros(WIDTH)
             for v in (poi_vector, walk_vector)]
    return np.concatenate(parts) / math.sqrt(k)


# ---------------------------------------------------------------------------
# W4: GraphMAE-style masked reconstruction over walk-segment graphs
# ---------------------------------------------------------------------------

class GraphMAE(nn.Module):
    """Encoder + re-mask 1-layer GAT decoder reconstructing the 95-dim input."""

    def __init__(self):
        super().__init__()
        self.encoder = ViewEncoder(W4_INPUT_DIM)
        self.decoder_conv = GATConv(WIDTH, W4_INPUT_DIM, heads=HEADS, concat=False,
                                    edge_dim=1)
        self.decoder_act = nn.PReLU()
        self.decoder_norm = nn.LayerNorm(W4_INPUT_DIM)
        self.input_mask_token = nn.Parameter(torch.zeros(1))
        self.decoder_mask_token = nn.Parameter(torch.zeros(WIDTH))

    def encode(self, graph):
        kwargs = {"edge_attr": graph.edge_attr} if graph.edge_attr is not None else {}
        return self.encoder(graph.x, graph.edge_index, **kwargs)

    def reconstruct(self, graph, masked):
        h = self.encode(graph)
        h = h.clone()
        h[masked, :] = self.decoder_mask_token
        kwargs = {"edge_attr": graph.edge_attr} if graph.edge_attr is not None else {}
        return self.decoder_norm(self.decoder_act(
            self.decoder_conv(h, graph.edge_index, **kwargs))), h

    def forward(self, graph, generator):
        """Mask -> encode -> re-mask -> decode; loss on masked nodes only."""
        k = mask_count(graph.num_nodes, W4_MASK_RATE)
        if k == 0:
            return None, None, []
        order = torch.randperm(graph.num_nodes, generator=generator)[:k].sort().values
        masked = order.tolist()
        x = graph.x.clone()
        x[order, :] = self.input_mask_token
        masked_graph = Data(x=x, edge_index=graph.edge_index, edge_attr=graph.edge_attr)
        recon, _ = self.reconstruct(masked_graph, masked)
        target = graph.x[order, :]
        prediction = recon[order, :]
        sem_pred, sem_target = prediction[:, :W4_SEMANTIC_DIM], target[:, :W4_SEMANTIC_DIM]
        cos = F.cosine_similarity(sem_pred, sem_target, dim=1)
        sce = ((1.0 - cos) ** SCE_ALPHA).mean()
        mse = ((prediction[:, W4_SEMANTIC_DIM:] - target[:, W4_SEMANTIC_DIM:]) ** 2).mean()
        loss = 0.5 * sce + 0.5 * mse
        return loss, {"sce": float(sce), "mse": float(mse), "masked": len(masked)}, masked


def train_w4(epochs, seed, walk_train):
    """walk_train: {block_key: graph}; singleton graphs join batches but never
    contribute reconstruction loss (they have no legal mask subset)."""
    torch.manual_seed(seed)
    model = GraphMAE()
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    stream = torch.Generator().manual_seed(seed * 1000 + 3)
    keys = sorted(walk_train)
    history = []
    model.train()
    for epoch in range(epochs):
        optim.zero_grad()
        losses, parts = [], []
        for key in keys:
            graph = walk_train[key]
            loss, detail, masked = model(graph, stream)
            if loss is None:
                continue  # n=1 graph: no masking, no reconstruction target
            losses.append(loss)
            parts.append(detail)
        if not losses:
            return model, history, {"insufficient_support": {"trainable_graphs": 0}}
        total = torch.stack(losses).mean()  # per-graph mean, blocks equal weight
        total.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite gradient in W4 seed {seed} epoch {epoch}")
        optim.step()
        history.append({"arm": "W4-GNN", "seed": seed, "epoch": epoch,
                        "loss": float(total),
                        "mean_sce": float(np.mean([p["sce"] for p in parts])),
                        "mean_mse": float(np.mean([p["mse"] for p in parts])),
                        "mean_masked": float(np.mean([p["masked"] for p in parts]))})
    return model, history, {"support": {"trainable_graphs": len(
        [k for k in keys if walk_train[k].num_nodes >= 2])}}


def export_w4(model, walk_graphs_area, lengths):
    """Length-weighted encoder-h pooling per block; decoder dropped."""
    model.eval()
    out = {}
    with torch.no_grad():
        for block, graph in walk_graphs_area.items():
            if graph is None or graph.num_nodes == 0:
                out[block] = None
                continue
            h = model.encode(graph)
            w = torch.as_tensor(lengths[block], dtype=h.dtype)
            out[block] = ((h * w.reshape(-1, 1)).sum(dim=0) / w.sum()).numpy().tolist()
    return out


def w4_stat_vectors(walk_graphs_area, lengths):
    """Untrained control: length-weighted pooling of the raw 95-dim inputs."""
    out = {}
    for block, graph in walk_graphs_area.items():
        if graph is None or graph.num_nodes == 0:
            out[block] = None
            continue
        x = graph.x.numpy().astype(np.float64)
        w = np.asarray(lengths[block], dtype=np.float64)
        pooled = (x * w.reshape(-1, 1)).sum(axis=0) / w.sum()
        norm = np.linalg.norm(pooled)
        out[block] = (pooled / norm if norm > 0 else pooled).tolist()
    return out
