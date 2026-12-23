"""Halo exchange: distributed training that keeps the cut edges, for comparison with dropping them.

``nhdp_gnn.distributed`` drops the edges that the partition cuts (``cut_edges = "drop"``), so the ranks exchange only
gradients. The conventional alternative keeps them (``cut_edges = "halo"``): next to the nodes it owns, each rank
holds its *halo*, every node of another rank with an edge into one of its nodes. Before every message-passing layer
after the first, each rank sends the current states of its boundary nodes (the nodes that are in another rank's
halo) to that rank and receives the states of its own halo nodes; in the backward pass the gradients of the halo
rows go back to their owners and are added to the boundary rows. Every owned node then aggregates over its full
neighbourhood, as on one machine. The first layer reads the input features of the halo from the local copy of the
dataset, so they are not sent; each rank applies its own input dropout to them.

GCN normalisation needs the full-graph degree of every source node. A halo node has, in the local batch, no edge
into it, so the batch gives it one self-loop whose weight makes its degree equal to its full-graph degree; the halo
node's own output is overwritten by the next exchange, so the self-loop only fixes the weights of the edges that
leave it.

Supported models: ``gcn``, ``gat`` and ``gcnii``, whose message-passing layers get a forward pre-hook that performs
the exchange. n-HDP-GNN splits the graph by design and is not run with a halo.

Bytes are counted exactly: a rank's sent bytes per step are the rows it sends times the row width times 4 (float32),
in the forward and in the backward pass.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

HALO_MODELS = ("gcn", "gat", "gcnii")


@dataclass
class HaloPlan:
    """Who sends which rows to whom, from one rank's point of view (all indices local to that rank's batch)."""

    rank: int
    n_owned: int
    n_halo: int
    send: dict = field(default_factory=dict)          # peer -> local indices of owned rows that peer needs
    recv: dict = field(default_factory=dict)          # peer -> (start, stop) of the halo rows owned by that peer
    group: object = None
    ledger: object = None                             # netmodel.WireLedger that counts the exchanges, if any
    bytes_sent: int = 0
    seconds: float = 0.0
    calls: int = 0

    def reset(self) -> None:
        self.bytes_sent, self.seconds, self.calls = 0, 0.0, 0

    @property
    def boundary_rows(self) -> int:
        return int(sum(len(v) for v in self.send.values()))


def plan_halo(edge_index: np.ndarray, parts: np.ndarray, rank: int):
    """The halo of ``rank``: (owned global ids, halo global ids in the order (owner, id), local edges into owned
    nodes, the self-loop weight of every halo node, the plan without its process group).

    ``edge_index`` holds directed edges (src, dst); an undirected graph holds both directions. A halo node is a
    source of an edge whose destination ``rank`` owns; ``rank`` sends to peer q the owned sources of the edges whose
    destination q owns. Both sides derive the same sorted lists from the same partition, so no index is exchanged.
    """
    parts = np.asarray(parts)
    src, dst = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    n = parts.shape[0]
    owned = np.flatnonzero(parts == rank)
    into = parts[dst] == rank
    s_in, d_in = src[into], dst[into]
    halo = np.unique(s_in[parts[s_in] != rank])
    halo = halo[np.lexsort((halo, parts[halo]))]          # grouped by owner, ids ascending within an owner
    local = -np.ones(n, dtype=np.int64)
    local[owned] = np.arange(owned.size)
    local[halo] = owned.size + np.arange(halo.size)
    plan = HaloPlan(rank=rank, n_owned=int(owned.size), n_halo=int(halo.size))
    if halo.size:
        owners = parts[halo]
        for q in np.unique(owners):
            idx = np.flatnonzero(owners == q)
            plan.recv[int(q)] = (int(owned.size + idx[0]), int(owned.size + idx[-1] + 1))
    out = (parts[src] == rank) & (parts[dst] != rank)
    for q in np.unique(parts[dst[out]]):
        ids = np.unique(src[out][parts[dst[out]] == q])
        plan.send[int(q)] = local[ids]
    not_self = src != dst
    indeg = np.bincount(dst[not_self], minlength=n)
    loop_weight = indeg[halo].astype(np.float64) + 1.0    # the full-graph GCN degree, self-loop included
    edges = np.stack([local[s_in], local[d_in]])
    return owned, halo, edges, loop_weight, plan


def build_halo_batch(data, parts: np.ndarray, rank: int, split):
    """A ``PartBatch`` of the owned nodes followed by the halo, with the edges into the owned nodes (plus one
    weighted self-loop per halo node), and its ``HaloPlan``. Only owned rows carry a train, validation or test mask."""
    import torch

    from .pipeline import PartBatch

    owned, halo, edges, loop_weight, plan = plan_halo(np.asarray(data.edge_index), parts, rank)
    rows = np.concatenate([owned, halo])
    n_own, n_all = owned.size, rows.size
    halo_loops = np.arange(n_own, n_all)
    keep = edges[0] != edges[1]                            # GCNConv and GATConv add the owned self-loops themselves
    ei = np.concatenate([edges[:, keep], np.stack([halo_loops, halo_loops])], axis=1)
    ew = np.concatenate([np.ones(int(keep.sum())), loop_weight])
    own_loops = np.arange(n_own)
    ei_sl = np.concatenate([edges[:, keep], np.stack([own_loops, own_loops])], axis=1)   # for the edges/s metric

    def mask(m):
        out = np.zeros(n_all, dtype=bool)
        out[:n_own] = np.asarray(m)[owned]
        return torch.as_tensor(out)

    batch = PartBatch(
        x=torch.as_tensor(np.asarray(data.x[rows]), dtype=torch.float32),
        y=torch.as_tensor(np.asarray(data.y)[rows], dtype=torch.float32 if data.multilabel else torch.long),
        train_mask=mask(split[0]), val_mask=mask(split[1]), test_mask=mask(split[2]),
        edge_index=torch.as_tensor(ei, dtype=torch.long),
        edge_index_sl=torch.as_tensor(ei_sl, dtype=torch.long),
        edge_weight=torch.as_tensor(ew, dtype=torch.float32),
        node_ids=torch.as_tensor(rows, dtype=torch.long))
    batch.n_owned = int(n_own)
    return batch, plan


def _exchange(plan: HaloPlan, outgoing: dict, incoming_shapes: dict, dtype) -> dict:
    """Send ``outgoing[peer]`` to every peer and receive a tensor of ``incoming_shapes[peer]`` from every peer, at
    once (all receives are posted before the sends, so the order of the ranks cannot deadlock)."""
    import torch
    import torch.distributed as dist

    t0 = time.perf_counter()
    received, ops = {}, []
    for q, shape in incoming_shapes.items():
        received[q] = torch.empty(shape, dtype=dtype)
        ops.append(dist.irecv(received[q], src=q, group=plan.group))
    sizes = []
    for q, tensor in outgoing.items():
        tensor = tensor.contiguous()
        ops.append(dist.isend(tensor, dst=q, group=plan.group))
        sizes.append(tensor.numel() * tensor.element_size())
    plan.bytes_sent += sum(sizes)
    if plan.ledger is not None:
        plan.ledger.exchange(sizes, len(incoming_shapes))
    for op in ops:
        op.wait()
    plan.seconds += time.perf_counter() - t0
    plan.calls += 1
    return received


def _halo_function():
    import torch

    class HaloExchange(torch.autograd.Function):
        """Forward: replace the halo rows by their owners' rows. Backward: send the halo rows' gradients to their
        owners, who add them to the rows they sent; the halo rows themselves get no gradient locally."""

        @staticmethod
        def forward(ctx, x, plan):
            ctx.plan = plan
            out = x.clone()
            outgoing = {q: x[idx] for q, idx in plan.send.items()}
            shapes = {q: (b - a, x.shape[1]) for q, (a, b) in plan.recv.items()}
            for q, rows in _exchange(plan, outgoing, shapes, x.dtype).items():
                a, b = plan.recv[q]
                out[a:b] = rows
            return out

        @staticmethod
        def backward(ctx, grad):
            plan = ctx.plan
            grad_in = grad.clone()
            outgoing = {q: grad[a:b] for q, (a, b) in plan.recv.items()}
            shapes = {q: (len(idx), grad.shape[1]) for q, idx in plan.send.items()}
            for q, rows in _exchange(plan, outgoing, shapes, grad.dtype).items():
                grad_in.index_add_(0, torch.as_tensor(plan.send[q], dtype=torch.long), rows)
            if plan.n_halo:
                grad_in[plan.n_owned:] = 0
            return grad_in, None

    return HaloExchange


def attach_halo(model, plan: HaloPlan, name: str) -> int:
    """Hook every message-passing layer of ``model`` after the first so that it exchanges the halo rows of its input
    before it runs. Returns the number of hooked layers."""
    if name not in HALO_MODELS:
        raise ValueError(f"cut_edges='halo' supports {', '.join(HALO_MODELS)}, not {name!r}")
    fn = _halo_function()

    def hook(module, args):
        return (fn.apply(args[0], plan),) + tuple(args[1:])

    hooked = 0
    for i, conv in enumerate(model.convs):
        if i >= 1:
            conv.register_forward_pre_hook(hook)
            hooked += 1
    return hooked
