"""Time the collectives of a distributed run over the process group's network, and fit Hockney's latency-bandwidth
model ``t(n) = a + b n`` to each.

    torchrun --nnodes 14 --nproc-per-node 1 --rdzv-backend c10d --rdzv-endpoint MASTER:29500 \\
        -m nhdp_gnn.netbench --out runs/net/netbench-p14.json
    sudo python scripts/emulate_star.py run --world 14 -- python -m nhdp_gnn.netbench --out runs/net/netbench-p14.json

Operations (``--ops``), each over the sizes ``--sizes`` (bytes per rank; default the powers of two from 8 B to
16 MiB):

  pingpong    rank 0 sends n bytes to rank 1, which sends them back; the time recorded is half the round trip, the
              one-way time of Hockney's measurement. Needs at least two ranks; the others wait.
  all_reduce  the sum of n bytes of float32 over all ranks, in place: what DistributedDataParallel does once per
              gradient bucket in every training step, and stage B once per statistic in every n-HDP iteration
  broadcast   n bytes from rank 0 to every rank
  all_to_all  every rank sends n/p bytes to every rank (n rounded up to a multiple of 4p): the pattern of a halo
              exchange whose parts are equal
  barrier     no data; one size

Method. For every operation and size: three warm-up calls, then repeated calls, each after a barrier. The time of a
call is the longest time any rank spent in it (pingpong: rank 0's round trip, halved), so it covers the rank that
finished last. The warm-up sets the number of timed calls: as many as fit in ``--budget`` seconds, at least
``--min-iters`` and at most ``--max-iters``. The record holds the median and quartiles of the timed calls, the 95%
confidence interval of the median from order statistics (Le Boudec, Performance Evaluation of Computer and
Communication Systems, 2010, Thm. 2.1) and the minimum. Then a few more calls run back to back without barriers,
between two readings of every rank's interface and TCP counters (``nhdp_gnn.netcounters``): the bytes each rank put
on the wire per call, the segments retransmitted, and the share of the machine's processor time that was busy
(rank 0's machine), which tells whether the processor rather than the network set the pace. A call can return as
soon as its bytes are in the kernel's buffers, so the window closes after a barrier, when every rank has received
all; it therefore also holds that barrier's few hundred bytes.

Fit. For each operation, weighted least squares of ``t = a + b n`` over the medians, with weights 1/t^2, so that
each size counts by its relative error; and, under ``asymptotic``, a from the smallest sizes (up to 1 KiB) and b from
the largest (1 MiB and more) alone, which the middle sizes cannot bend. ``a`` is the start-up time of the operation
and ``1/b`` its asymptotic rate in bytes per second; for all_reduce the record also gives the bus bandwidth 2(p-1)/p n / t of every size, the rate
per link that a ring all-reduce needs (the convention of NVIDIA's nccl-tests), to compare with the link's goodput.

Rank 0 writes the record (``--out``); nothing is printed per call.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

OPS = ("pingpong", "all_reduce", "broadcast", "all_to_all", "barrier")


def default_sizes(max_bytes: int = 16 << 20, min_bytes: int = 8) -> list[int]:
    out, n = [], min_bytes
    while n <= max_bytes:
        out.append(n)
        n *= 2
    return out


def median_ci(x: np.ndarray, z: float = 1.96) -> tuple[float, float]:
    """Distribution-free 95% confidence interval of the median: the order statistics floor((n - z sqrt n)/2) and
    ceil(1 + (n + z sqrt n)/2), 1-based (Le Boudec 2010, Thm. 2.1); the whole range below 6 samples."""
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    if n < 6:
        return float(x[0]), float(x[-1])
    lo = max(1, math.floor((n - z * math.sqrt(n)) / 2))
    hi = min(n, math.ceil(1 + (n + z * math.sqrt(n)) / 2))
    return float(x[lo - 1]), float(x[hi - 1])


def summarize(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    lo, hi = median_ci(x)
    return {"n": int(x.size), "median_s": float(med), "q1_s": float(q1), "q3_s": float(q3), "min_s": float(x.min()),
            "mean_s": float(x.mean()), "ci95_s": [lo, hi]}


def hockney_fit(sizes, times) -> dict:
    """Weighted least squares of t = a + b n with weights 1/t^2. Returns a (s), b (s per byte), the asymptotic rate
    1/b (bytes per second) and the root mean square of the relative residuals."""
    n = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    if n.size < 2 or not np.all(t > 0):
        return {}
    w = 1.0 / t
    A = np.stack([w, w * n], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    rel = (a + b * n - t) / t
    return {"a_s": float(a), "b_s_per_byte": float(b), "rate_bytes_per_s": float(1.0 / b) if b > 0 else None,
            "rms_relative_residual": float(np.sqrt(np.mean(rel ** 2))), "sizes": [int(v) for v in n]}


def asymptotic_fit(sizes, times, small_max: int = 1024, large_min: int = 1 << 20) -> dict:
    """Hockney's two parameters from the two ends of the curve: the start-up a as the median time of the sizes up to
    ``small_max`` bytes, and the time per byte b as the least-squares slope over the sizes from ``large_min`` on.
    Unlike one fit over all sizes, neither end then depends on how the middle sizes behave (segmentation, a shaper's
    bucket)."""
    n = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    small, large = n <= small_max, n >= large_min
    if not small.any() or large.sum() < 2:
        return {}
    a = float(np.median(t[small]))
    b = float(np.polyfit(n[large], t[large], 1)[0])
    return {"a_s": a, "b_s_per_byte": b, "rate_bytes_per_s": 1.0 / b if b > 0 else None,
            "small_sizes": [int(v) for v in n[small]], "large_sizes": [int(v) for v in n[large]]}


def _ring_factor(p: int) -> float:
    return 2.0 * (p - 1) / p if p > 1 else 0.0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="record to write (rank 0)")
    ap.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    ap.add_argument("--sizes", nargs="+", type=int, default=None, help="bytes per rank [8 B to 16 MiB, powers of 2]")
    ap.add_argument("--max-bytes", type=int, default=16 << 20)
    ap.add_argument("--budget", type=float, default=0.4, help="seconds of timed calls per size [0.4]")
    ap.add_argument("--min-iters", type=int, default=10)
    ap.add_argument("--max-iters", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--counter-calls", type=int, default=5, help="back-to-back calls between counter readings [5]")
    ap.add_argument("--label", default="", help="free text stored in the record, e.g. 'emulated 1 GbE star'")
    ap.add_argument("--timeout-min", type=float, default=30.0)
    a = ap.parse_args(argv)

    import torch
    import torch.distributed as dist

    from .netcounters import busy_share, counter_group, cpu_times, delta, interface_for, snapshot
    from .netmodel import WireLedger
    from .utils import code_version

    dist.init_process_group("gloo", timeout=timedelta(minutes=a.timeout_min))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1)
    iface, ledger = interface_for(), WireLedger(rank, world)
    sizes = a.sizes or default_sizes(a.max_bytes)

    def max_over_ranks(x: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(np.asarray(x, dtype=np.float64))
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.numpy()

    def from_rank0(x: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(np.asarray(x, dtype=np.float64))
        dist.broadcast(t, src=0)
        return t.numpy()

    def make_call(op: str, n: int):
        if op == "barrier":
            return dist.barrier, 0
        if op == "all_to_all":
            n = int(math.ceil(n / (4 * world)) * 4 * world)
            src, dst = torch.zeros(n // 4), torch.zeros(n // 4)
            return (lambda: dist.all_to_all_single(dst, src)), n
        buf = torch.zeros(max(1, n // 4))
        if op == "all_reduce":
            return (lambda: dist.all_reduce(buf)), n
        if op == "broadcast":
            return (lambda: dist.broadcast(buf, src=0)), n
        if op == "pingpong":
            def pp():
                if rank == 0:
                    dist.send(buf, 1)
                    dist.recv(buf, 1)
                elif rank == 1:
                    dist.recv(buf, 0)
                    dist.send(buf, 0)
            return pp, n
        raise ValueError(op)

    def count(op: str, n: int) -> None:
        """One call of ``op``, entered in the ledger: the bytes this rank must put on the wire for it."""
        if op == "barrier":
            ledger.barrier()
        elif op == "all_to_all":
            ledger.all_to_all(n)
        elif op == "all_reduce":
            ledger.allreduce(4 * max(1, n // 4), 4)
        elif op == "broadcast":
            ledger.broadcast(4 * max(1, n // 4))
        elif rank < 2:                          # pingpong: one message each way between ranks 0 and 1
            ledger.exchange([4 * max(1, n // 4)], 1)

    def timed(fn, k: int) -> np.ndarray:
        out = np.zeros(k)
        for i in range(k):
            dist.barrier()
            t0 = time.perf_counter()
            fn()
            out[i] = time.perf_counter() - t0
        return out

    def per_call(op: str, x: np.ndarray) -> np.ndarray:
        return from_rank0(x) / 2.0 if op == "pingpong" else max_over_ranks(x)

    results, fits = {}, {}
    t_start = time.time()
    for op in a.ops:
        if op == "pingpong" and world < 2:
            continue
        rows = []
        for n in ([0] if op == "barrier" else sizes):
            fn, nb = make_call(op, n)
            warm = per_call(op, timed(fn, a.warmup))
            est = float(np.median(warm))
            iters = int(min(a.max_iters, max(a.min_iters, math.ceil(a.budget / max(est, 1e-6)))))
            samples = per_call(op, timed(fn, iters))
            row = {"bytes": nb, "iters": iters, **summarize(samples)}
            # counters around back-to-back calls
            dist.barrier()
            ledger.reset()
            c0, cpu0 = snapshot(iface), cpu_times()
            for _ in range(a.counter_calls):
                fn()
                count(op, nb)
            dist.barrier()             # a call can return before its bytes have left: wait until every rank has all
            ledger.barrier()
            c1, cpu1 = snapshot(iface), cpu_times()
            d = delta(c0, c1)
            per = {k: v / a.counter_calls for k, v in d.items() if isinstance(v, (int, float)) and k != "seconds"}
            gathered = [None] * world
            dist.all_gather_object(gathered, {"per_call": per, "seconds": d["seconds"] / a.counter_calls,
                                              "group": counter_group(), "cpu_busy": busy_share(cpu0, cpu1),
                                              "window": ledger.window(d)})
            if rank == 0:
                row["wire"] = {
                    "calls": a.counter_calls,
                    "tx_bytes_per_call": [g["per_call"].get("tx_bytes") for g in gathered],
                    "rx_bytes_per_call": [g["per_call"].get("rx_bytes") for g in gathered],
                    "tx_packets_per_call": [g["per_call"].get("tx_packets") for g in gathered],
                    "retrans_segs": sum((g["per_call"].get("tcp_retrans_segs") or 0) for g in gathered
                                        ) * a.counter_calls,
                    "timeouts": sum((g["per_call"].get("tcp_timeouts") or 0) for g in gathered) * a.counter_calls,
                    "seconds_per_call_rank0": gathered[0]["seconds"],
                    # the whole window, per rank: what its calls must write to TCP and what was written and sent
                    "window": [g["window"] for g in gathered],
                }
                row["cpu_busy"] = gathered[0]["cpu_busy"]
                if op == "all_reduce" and world > 1:
                    row["busbw_bytes_per_s"] = _ring_factor(world) * nb / row["median_s"]
            rows.append(row)
        results[op] = rows
        if op != "barrier" and rank == 0:
            sz, tm = [r["bytes"] for r in rows], [r["median_s"] for r in rows]
            fits[op] = {**hockney_fit(sz, tm), "asymptotic": asymptotic_fit(sz, tm)}

    groups = [None] * world
    dist.all_gather_object(groups, counter_group())
    if rank == 0:
        record = {
            "tool": "nhdp_gnn.netbench", "label": a.label, "world_size": world, "backend": dist.get_backend(),
            "interface": iface, "counter_groups": groups, "ranks_per_counter_group": max(groups.count(g) for g in groups),
            "settings": {"ops": a.ops, "sizes": sizes, "budget_s": a.budget, "min_iters": a.min_iters,
                         "max_iters": a.max_iters, "warmup": a.warmup, "counter_calls": a.counter_calls,
                         "dtype": "float32", "threads": 1},
            "torch": torch.__version__, **code_version(), "seconds": time.time() - t_start,
            "results": results, "fit": fits,
        }
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(a.out).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        os.replace(tmp, a.out)
    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)          # see nhdp_gnn.distributed.leave_process: gloo's threads can abort a normal shutdown


if __name__ == "__main__":
    main(sys.argv[1:])
