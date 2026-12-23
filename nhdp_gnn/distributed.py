"""Distributed data-parallel training on a CPU cluster (paper Sect. 10).

One process per worker node, gloo backend, launched with torchrun:

    torchrun --nnodes 14 --nproc-per-node 1 --rdzv-backend c10d --rdzv-endpoint MASTER:29500 \\
        -m nhdp_gnn.distributed --dataset ogbn-products --regime full --depth 10 --out_dir runs/hpc

Data     rank 0 loads (and if needed downloads and processes) the dataset first;
         the other ranks load it after a barrier.
Stage A  rank 0 computes a world_size-way edge cut and broadcasts it; every rank
         runs nested Louvain on its own part.
Stage B  every rank runs n-HDP inference on its part; the global sufficient
         statistics (stick counts, Normal-Gamma moments) are all-reduced once per
         iteration.
Stage C  every rank trains on its part's induced subgraph (cut edges are not
         propagated, node features are local); DistributedDataParallel averages
         gradients.  With ``cut_edges = "halo"`` (GCN, GAT and GCNII only) the cut
         edges are kept instead and the ranks exchange the states of their
         boundary nodes at every layer (``nhdp_gnn.halo``), for comparison.  The loss of each rank is scaled so that the averaged
         gradient equals that of the global (class-weighted, if enabled) mean loss
         over all training nodes.  Dropout masks are seeded per rank.  BatchNorm
         keeps per-rank buffers and evaluation uses each part's own statistics,
         as in single-process multi-part training.

Systems metrics written by rank 0: time per epoch, edge-updates per second
(edges incl. self-loops x depth, summed over ranks, per step), gradient bytes per
step (all-reduce payload and the ring-all-reduce wire estimate 2(p-1)/p x payload),
all-reduce wall time per step (launch to completion; it overlaps backward, so
Comms% is an upper bound of exposed communication), and the partition's
cross-partition edge ratio rho and super-graph edge reduction r_E; with a halo, the
bytes each rank sends for it per step; the peak resident memory of every rank; and,
per rank, what its network interface and TCP stack counted during training (evaluations
included): bytes and packets sent and received, segments retransmitted, retransmission
timeouts (``systems.wire``, ``nhdp_gnn.netcounters``; ranks that share a machine share
its counters, which ``ranks_per_counter_group`` tells).  Next to them ``expected`` holds
what the code itself handed to gloo in the same window, to the byte: the data of every
message this rank sent and gloo's message headers (``netmodel.WireLedger``); stages A
and B, up to the end of the n-HDP inference, have a window of their own
(``stages_per_rank``).  ``parameters`` holds the SHA-256 of the selected model's
parameters and whether every rank holds the same.

A collective that waits longer than ``--net_timeout_min`` minutes stops its rank with an
error; without it PyTorch's default applies, 30 minutes.  A rank that dies is noticed at
once, because its connections close; a cable that is pulled closes nothing and is noticed
only by this limit.
The Louvain auxiliary loss is disabled here because community ids are local to
each part.
"""
from __future__ import annotations

import copy
import hashlib
import os
import socket
import sys
import time
from dataclasses import asdict, replace
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import RunConfig, config_from_dict, parse_args
from .data import load_dataset
from .halo import HALO_MODELS, attach_halo, build_halo_batch
from .losses import supervised_loss
from .netcounters import counter_group, delta, interface_for, snapshot
from .netmodel import WireLedger
from .pipeline import build_batches, compute_partition, run_stages
from .splits import split_for
from .train import build_model, class_weights, has_batchnorm, part_statistics, score
from .utils import code_version, environment, peak_rss_mb, save_json, set_seed


class CommStats:
    def __init__(self, ledger: WireLedger | None = None):
        self.bytes, self.seconds, self.calls, self.ledger = 0, 0.0, 0, ledger

    def reset(self):
        self.bytes, self.seconds, self.calls = 0, 0.0, 0


def timed_allreduce_hook(state: CommStats, bucket):
    """DDP communication hook: average gradients and record payload size and wall time."""
    t0 = time.perf_counter()
    buf = bucket.buffer()
    state.bytes += buf.numel() * buf.element_size()
    state.calls += 1
    if state.ledger is not None:
        state.ledger.allreduce(buf.numel() * buf.element_size(), buf.element_size())
    fut = dist.all_reduce(buf.div_(dist.get_world_size()), async_op=True).get_future()

    def done(f):
        state.seconds += time.perf_counter() - t0
        return f.value()[0]

    return fut.then(done)


def np_allreduce(d: dict, ledger: WireLedger | None = None) -> dict:
    out = {}
    for k, v in d.items():
        t = torch.as_tensor(np.asarray(v, dtype=np.float64))
        dist.all_reduce(t)
        if ledger is not None:
            ledger.allreduce(t.numel() * t.element_size(), t.element_size())
        out[k] = t.numpy()
    return out


def _sum(x: float, ledger: WireLedger | None = None) -> float:
    t = torch.tensor([float(x)], dtype=torch.float64)
    dist.all_reduce(t)
    if ledger is not None:
        ledger.allreduce(t.numel() * t.element_size(), t.element_size())
    return float(t.item())


class WireWindow:
    """A stretch of a run between two barriers: what this rank's interface and TCP stack counted in it, and, under
    ``window``, what the rank's own calls must send next to what it wrote into its TCP connections
    (``WireLedger.window``). At each barrier every rank has everything that was sent before it, so no byte of the
    stretch is counted outside it."""

    def __init__(self, iface: str | None, ledger: WireLedger):
        self.iface, self.ledger = iface, ledger
        dist.barrier()
        ledger.reset()
        self.start = snapshot(iface)

    def close(self) -> dict:
        dist.barrier()
        self.ledger.barrier()
        used = delta(self.start, snapshot(self.iface))
        return {**{k: v for k, v in used.items() if not k.startswith("own_")}, "window": self.ledger.window(used)}


def parameters_digest(model) -> str:
    """SHA-256 of the names and bytes of the parameters: equal exactly when two models hold the same values."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def time_limit(cfg: RunConfig) -> dict:
    """The ``timeout`` argument of a process group. It has to be given to every group: one made without it gets
    PyTorch's default, not the limit of the group that exists already."""
    return {"timeout": timedelta(minutes=cfg.net_timeout_min)} if cfg.net_timeout_min > 0 else {}


def _global_score(model, batch, y_full: np.ndarray, mask_full: np.ndarray, multilabel: bool,
                  ledger: WireLedger | None = None) -> float:
    model.eval()
    with torch.no_grad(), part_statistics(model, dist.get_world_size() > 1 and batch.num_nodes > 1):
        logits, _, _ = model(batch)
    n_owned = getattr(batch, "n_owned", batch.num_nodes)          # a halo batch lists its halo after its own nodes
    logits, ids = logits[:n_owned], batch.node_ids.numpy()[:n_owned]
    if not multilabel:
        pred = logits.argmax(1).numpy()
        m = mask_full[ids]
        correct = _sum(float((pred[m] == y_full[ids][m]).sum()), ledger)
        total = _sum(float(m.sum()), ledger)
        return correct / total if total > 0 else float("nan")
    if ledger is not None:
        ledger.skip("the gathered logits of a multilabel evaluation")
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (ids, logits.numpy()))
    value = [float("nan")]
    if dist.get_rank() == 0:
        full = np.zeros((y_full.shape[0], logits.shape[1]), dtype=np.float32)
        for i, lo in gathered:
            full[i] = lo
        value = [score(full, y_full, mask_full, True)]
    dist.broadcast_object_list(value, src=0)
    return value[0]


def worker(cfg: RunConfig) -> dict | None:
    rank, world = dist.get_rank(), dist.get_world_size()
    if cfg.cut_edges not in ("drop", "halo"):
        raise ValueError(f"cut_edges must be 'drop' or 'halo', not {cfg.cut_edges!r}")
    if cfg.cut_edges == "halo" and cfg.model not in HALO_MODELS:
        raise ValueError(f"cut_edges='halo' supports {', '.join(HALO_MODELS)}, not {cfg.model!r}")
    if cfg.save_predictions or cfg.seed < cfg.checkpoint_seeds:
        raise ValueError("save_predictions and checkpoint_seeds are supported by single-process runs "
                         "(nhdp_gnn.train), not by distributed runs")
    set_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    cfg = replace(cfg, num_parts=world, aux_weight=0.0)
    if rank != 0:                                       # rank 0 downloads and processes first
        dist.barrier()
    data = load_dataset(cfg.dataset, cfg.root, cfg.synthetic)
    if rank == 0:
        dist.barrier()
    split = split_for(cfg, data)

    iface, ledger = interface_for(), WireLedger(rank, world)
    window = WireWindow(iface, ledger)
    t0 = time.perf_counter()
    parts = torch.zeros(data.num_nodes, dtype=torch.long)
    if rank == 0:
        parts = torch.as_tensor(compute_partition(data, cfg.pipeline()), dtype=torch.long)
    dist.broadcast(parts, src=0)
    ledger.broadcast(parts.numel() * parts.element_size())
    stages = run_stages(data, cfg.pipeline(), cache_dir=None, reduce=partial(np_allreduce, ledger=ledger),
                        only_part=rank, parts=parts.numpy())
    t_stages = time.perf_counter() - t0
    wire_stages = window.close()
    halo = None
    if cfg.cut_edges == "halo":
        batch, halo = build_halo_batch(data, parts.numpy(), rank, split)
    else:
        batch = build_batches(data, stages, split, gate=cfg.gate, parts_to_build=[rank])[0]

    model = build_model(cfg, data.x.shape[1], data.num_classes)
    if halo is not None:
        halo.group = dist.new_group(backend="gloo", **time_limit(cfg))   # its own group, apart from the gradients'
        halo.ledger = ledger
        attach_halo(model, halo, cfg.model)
    smallest = torch.tensor([batch.num_nodes], dtype=torch.long)
    dist.all_reduce(smallest, op=dist.ReduceOp.MIN)     # decided on every rank, so all ranks stop together
    if has_batchnorm(model) and int(smallest.item()) < 2:
        raise ValueError(f"a part has {int(smallest.item())} node(s); BatchNorm needs at least 2 "
                         "(use --norm layer or fewer workers)")
    ddp = DDP(model, broadcast_buffers=False)           # broadcasts rank 0's initial parameters
    torch.manual_seed(cfg.seed + rank)                  # independent dropout masks per rank
    comm = CommStats(ledger)
    ddp.register_comm_hook(comm, timed_allreduce_hook)
    opt = torch.optim.AdamW(ddp.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    weight = class_weights(data.y, split[0], data.num_classes) if cfg.class_weights and not data.multilabel else None
    y_train = batch.y[batch.train_mask]
    n_train_local = int(batch.train_mask.sum())
    n_train_global = _sum(n_train_local)
    # each rank's loss is a mean over its own training nodes (weighted by class if enabled);
    # rescaling by local/global normaliser x world makes DDP's gradient average the global mean
    norm_local = float(weight[y_train].sum()) if weight is not None else float(n_train_local)
    norm_global = _sum(norm_local)
    edges_global = _sum(batch.edge_index_sl.shape[1])
    y_np, val_mask, test_mask = np.asarray(data.y), split[1], split[2]
    best_val, best_epoch, best_state = -np.inf, 0, None
    step_times, comm_times, comm_bytes, curves = [], [], [], []
    halo_bytes, halo_times = [], []
    window = WireWindow(iface, ledger)
    for epoch in range(1, cfg.epochs + 1):
        ddp.train()
        comm.reset()
        if halo is not None:
            halo.reset()
        t_step = time.perf_counter()
        opt.zero_grad()
        logits, _, _ = ddp(batch)
        if n_train_local > 0:
            loss = supervised_loss(logits[batch.train_mask], y_train, data.multilabel, cfg.loss, cfg.focal_gamma,
                                   weight)
            loss = loss * (norm_local * world / norm_global)
        else:
            loss = logits.sum() * 0.0                   # still joins the gradient all-reduce
        loss.backward()
        opt.step()
        if epoch == 2:                                  # before this step DDP cut its buckets anew
            ledger.ddp_rebuild(sum(p.requires_grad for p in ddp.parameters()), comm.calls)
        step_times.append(time.perf_counter() - t_step)
        comm_times.append(comm.seconds)
        comm_bytes.append(comm.bytes)
        if halo is not None:
            halo_bytes.append(halo.bytes_sent)
            halo_times.append(halo.seconds)
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            val = _global_score(ddp.module, batch, y_np, val_mask, data.multilabel, ledger)
            curves.append({"epoch": epoch, "val": val})
            if val > best_val:
                best_val, best_epoch = val, epoch
                best_state = copy.deepcopy(ddp.module.state_dict())
            elif epoch - best_epoch >= cfg.patience:
                break

    wire = window.close()
    if best_state is not None:
        ddp.module.load_state_dict(best_state)
    val = _global_score(ddp.module, batch, y_np, val_mask, data.multilabel)
    test = _global_score(ddp.module, batch, y_np, test_mask, data.multilabel)

    warm = slice(1, None) if len(step_times) > 1 else slice(None)   # drop the first (warm-up) step
    step_mean = _sum(float(np.mean(step_times[warm]))) / world      # synchronous steps: ~equal on all ranks
    comm_mean = _sum(float(np.mean(comm_times[warm]))) / world
    payload = float(np.mean(comm_bytes))
    has_er = "edge_reduction" in stages.diagnostics                 # same on every rank (same assign mode)
    edge_reduction = _sum(stages.diagnostics["edge_reduction"]) / world if has_er else None
    halo_stats = None
    if halo is not None:
        sent = float(np.mean(halo_bytes)) if halo_bytes else 0.0    # this rank's bytes sent per training step
        halo_stats = {"boundary_rows": int(_sum(halo.boundary_rows)), "halo_nodes": int(_sum(halo.n_halo)),
                      "bytes_per_step_sent_total": _sum(sent), "bytes_per_step_sent_mean": _sum(sent) / world,
                      "s_per_step": _sum(float(np.mean(halo_times[warm])) if halo_times else 0.0) / world,
                      "exchanges_per_step": len(model.convs) - 1 if halo_bytes else 0}
    peaks = [None] * world
    dist.all_gather_object(peaks, peak_rss_mb())                    # every rank's peak resident memory
    wires = [None] * world
    dist.all_gather_object(wires, {**wire, "group": counter_group(), "stages": wire_stages})
    digests = [None] * world
    dist.all_gather_object(digests, parameters_digest(ddp.module))
    if rank != 0:
        return None
    result = {
        "key": cfg.key() + f"-ddp{world}", "config": asdict(cfg), "metric": data.metric, "world_size": world,
        **code_version(), "environment": environment(),
        "val": val, "test": test, "best_epoch": best_epoch, "epochs_run": len(step_times),
        "propagation_depth": int(getattr(model, "propagation_depth", cfg.depth)),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "n_train": int(n_train_global),
        "parameters": {"sha256": digests[0], "equal_on_every_rank": len(set(digests)) == 1},
        "systems": {
            "stages_s": t_stages, "time_per_epoch_s": step_mean,
            "edges_per_s": edges_global * cfg.depth / step_mean if step_mean > 0 else float("nan"),
            "allreduce_s_per_step": comm_mean,
            "comms_share": comm_mean / step_mean if step_mean > 0 else float("nan"),
            "bytes_per_step_payload": payload, "bytes_per_step_wire": payload * 2.0 * (world - 1) / world,
            "rho": stages.diagnostics.get("rho"), "edge_reduction": edge_reduction,
            "cut_edges": cfg.cut_edges, "halo": halo_stats,
            "bytes_per_step_sent_per_rank": payload * 2.0 * (world - 1) / world
            + (halo_stats["bytes_per_step_sent_mean"] if halo_stats else 0.0),
            "peak_rss_mb": {"per_rank": peaks, "max": max(peaks), "sum": float(sum(peaks))},
            "wire": {"interface": iface, "steps": len(step_times),
                     "ranks_per_counter_group": max(sum(1 for v in wires if v["group"] == w["group"]) for w in wires),
                     "per_rank": [{k: v for k, v in w.items() if k not in ("group", "stages")} for w in wires],
                     "stages_per_rank": [w["stages"] for w in wires]},
        },
        "stages": stages.diagnostics, "curves": curves,
    }
    save_json(Path(cfg.out_dir) / f"{result['key']}.json", result)
    print(f"[ddp x{world}] {cfg.dataset} depth={cfg.depth} test={test:.4f} "
          f"time/epoch={step_mean:.3f}s comms={result['systems']['comms_share']:.2%}")
    return result


def run_and_leave(cfg: RunConfig) -> None:
    """Run ``worker`` in the current process group and leave the group.

    After a successful run every rank waits at a barrier before any rank destroys the group: every rank but 0 returns
    from ``worker`` as soon as its last collective is done, while rank 0 still writes the result.  After an exception
    the barrier is skipped, because the other ranks may be waiting in a collective that this rank will never join.
    A process that gets through this successfully should end with ``leave_process``.
    """
    try:
        worker(cfg)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def leave_process(status: int = 0) -> None:
    """End this process at once, without shutting the interpreter down, after flushing the standard streams.

    A process that returns normally from a run aborts now and then at its very end ("terminate called without an
    active exception", SIGABRT), after the result is written.  Cause, from the core files of such processes: the worker
    threads of the gloo process group are still alive after ``destroy_process_group()``.  The one that has just finished
    a collective releases the tensors of that work, and for a tensor that Python has already dropped this needs the
    GIL.  If the main thread has begun to shut the interpreter down by then, Python ends the thread inside a destructor
    that must not throw, and the C++ runtime calls ``std::terminate``.  ``os._exit`` skips the interpreter shutdown and
    with it the race.  It also skips ``atexit`` handlers and finalizers; the package registers none, and the result is
    written before the barrier.  Measured with ``scripts/check_distributed_exit.py`` (CHANGELOG): 4 ranks, 400 runs of
    each way of leaving; 15 aborts without the barrier, 3 with it, none with it and ``os._exit``.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


def _local_entry(rank: int, world: int, port: int, cfg_dict: dict) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    cfg = config_from_dict(cfg_dict)
    dist.init_process_group("gloo", rank=rank, world_size=world, **time_limit(cfg))
    run_and_leave(cfg)
    leave_process()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn_local(cfg: RunConfig, world: int = 2, port: int | None = None) -> None:
    """Run ``world`` processes on this machine (tests and single-node scaling runs)."""
    import torch.multiprocessing as mp

    mp.spawn(_local_entry, args=(world, port or _free_port(), asdict(cfg)), nprocs=world, join=True)


def sweep_run(cfg: RunConfig) -> dict:
    """Runner for ``nhdp_gnn.sweep`` (a sweep file's ``runner = "nhdp_gnn.distributed:sweep_run"``): one run of
    ``cfg.num_parts`` local processes (``spawn_local``), its result stored under the sweep's key so that the sweep can
    skip it, aggregate it and report it like any other run. Set ``aux_weight = 0`` in such a sweep: the worker turns
    the auxiliary loss off, and the key must describe the run that was made."""
    world = max(1, int(cfg.num_parts))
    spawn_local(cfg, world=world)
    made = replace(cfg, num_parts=world, aux_weight=0.0)
    src = Path(cfg.out_dir) / f"{made.key()}-ddp{world}.json"
    import json

    res = json.loads(src.read_text())
    res["key"] = cfg.key()
    save_json(Path(cfg.out_dir) / f"{cfg.key()}.json", res)
    if src.name != f"{cfg.key()}.json":
        src.unlink()
    return res


def _write_partition(cfg_dict: dict, path: str) -> None:
    """Child process of ``part_footprint``: the edge cut of ``cfg``, saved to ``path`` (its memory stays out of the
    measuring process's peak)."""
    cfg = config_from_dict(cfg_dict)
    data = load_dataset(cfg.dataset, cfg.root, cfg.synthetic)
    parts = compute_partition(data, cfg.pipeline())
    tmp = f"{path}.{os.getpid()}.tmp.npy"
    np.save(tmp, parts)
    os.replace(tmp, path)


def part_footprint(cfg: RunConfig) -> dict:
    """Runner for ``nhdp_gnn.sweep``: what one rank of a ``cfg.num_parts``-rank run holds and does, measured in one
    process without the other ranks, on the largest part of the edge cut.  It loads the whole dataset (as every rank
    does), computes the part's stage outputs, builds the part's batch (with the halo when ``cut_edges = "halo"``),
    builds the model and runs ``cfg.epochs`` training steps.  The record gives the part's nodes, halo nodes and
    edges, the peak resident memory after each phase and the time per step.  No rank exchanges anything here: the
    halo rows keep their input features, no gradient is all-reduced, and DDP's gradient buckets (about one copy of
    the parameters) are not counted.  The edge cut is computed in a child process and cached in ``cfg.cache_dir``,
    so its memory is not part of the peak.  Every later phase can only raise the peak, so the phases are reported
    as the peak reached by the end of each."""
    import multiprocessing as mp

    if cfg.cut_edges not in ("drop", "halo"):
        raise ValueError(f"cut_edges must be 'drop' or 'halo', not {cfg.cut_edges!r}")
    if cfg.cut_edges == "halo" and cfg.model not in HALO_MODELS:
        raise ValueError(f"cut_edges='halo' supports {', '.join(HALO_MODELS)}, not {cfg.model!r}")
    set_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    world = max(1, int(cfg.num_parts))
    cfg = replace(cfg, num_parts=world, aux_weight=0.0)
    rss = {"start": peak_rss_mb()}
    cache = Path(cfg.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    part_file = cache / f"parts_{cfg.dataset}_{cfg.partition}_{world}_{cfg.seed}.npy"
    if world > 1 and not part_file.exists():
        child = mp.get_context("spawn").Process(target=_write_partition, args=(asdict(cfg), str(part_file)))
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f"computing the partition failed (exit code {child.exitcode})")
    data = load_dataset(cfg.dataset, cfg.root, cfg.synthetic)
    split = split_for(cfg, data)
    rss["after_load"] = peak_rss_mb()
    parts = np.load(part_file) if world > 1 else np.zeros(data.num_nodes, dtype=np.int64)
    sizes = np.bincount(parts, minlength=world)
    rank = int(sizes.argmax())
    t0 = time.perf_counter()
    stages = run_stages(data, cfg.pipeline(), cache_dir=None, only_part=rank, parts=parts)
    t_stages = time.perf_counter() - t0
    rss["after_stages"] = peak_rss_mb()
    halo = None
    if cfg.cut_edges == "halo":
        batch, halo = build_halo_batch(data, parts, rank, split)
    else:
        batch = build_batches(data, stages, split, gate=cfg.gate, parts_to_build=[rank])[0]
    rss["after_batch"] = peak_rss_mb()
    model = build_model(cfg, data.x.shape[1], data.num_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train = batch.train_mask
    times = []
    for _ in range(max(1, cfg.epochs)):
        model.train()
        t = time.perf_counter()
        opt.zero_grad()
        logits, _, _ = model(batch)
        n = int(train[: logits.shape[0]].sum())
        loss = (supervised_loss(logits[train], batch.y[train], data.multilabel, cfg.loss, cfg.focal_gamma)
                if n else logits.sum() * 0.0)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t)
    rss["after_training"] = peak_rss_mb()
    n_owned = getattr(batch, "n_owned", batch.num_nodes)
    result = {
        "key": cfg.key(), "config": asdict(cfg), **code_version(), "environment": environment(),
        "val": float("nan"), "test": float("nan"),
        "footprint": {
            "world_size": world, "part": rank, "part_nodes": int(n_owned),
            "halo_nodes": int(halo.n_halo) if halo is not None else 0,
            "part_edges": int(batch.num_edges), "graph_nodes": int(data.num_nodes),
            "graph_edges": int(data.edge_index.shape[1]),
            "part_sizes": {"min": int(sizes.min()), "max": int(sizes.max()), "mean": float(sizes.mean())},
            "peak_rss_mb": rss, "stages_s": t_stages,
            "time_per_step_s": float(np.mean(times[1:])) if len(times) > 1 else float(times[0]),
            "steps": len(times), "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        },
    }
    save_json(Path(cfg.out_dir) / f"{cfg.key()}.json", result)
    return result


def main(argv=None) -> None:
    cfg = parse_args(argv)
    dist.init_process_group(backend=os.environ.get("NHDP_DIST_BACKEND", "gloo"), **time_limit(cfg))
    run_and_leave(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
    leave_process()
