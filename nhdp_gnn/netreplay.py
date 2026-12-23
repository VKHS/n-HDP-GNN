"""Replay the communication of training steps without their computation: the same calls, with the same sizes, between
the same ranks, as a distributed run makes, so that what the network does with them can be measured on its own.

    python -m nhdp_gnn.netreplay --make-plan results/net_traffic/traffic.json --world 14 --out plan-p14.json
    torchrun ... -m nhdp_gnn.netreplay --plan plan-p14.json --out replay-p14.json
    sudo python scripts/emulate_star.py run --world 14 -- python -m nhdp_gnn.netreplay --plan plan-p14.json --out ...

A plan lists arms. A training arm holds the gradient buckets of a model (bytes, from DistributedDataParallel, see
``scripts/net_traffic.py``) and, for a halo arm, the matrix s[i][q] of rows rank i sends rank q in one forward
exchange (``netmodel.halo_rows``), the row width and the number of exchanges per step. One replayed step makes, in
the order of a real one: per exchange, the forward exchange (rows to their halo owners) and the backward exchange
(gradient rows back), each with ``halo._exchange``, the code the training uses, on a process group of its own; then
one all-reduce per bucket on the default group, as DistributedDataParallel's hook does. A stage B arm holds the sizes
of the float64 all-reduces of one n-HDP iteration (``netmodel.stage_b_messages``), made one by one as
``distributed.np_allreduce`` makes them, or packed into one buffer.

Measurement: as ``nhdp_gnn.netbench``: warm-up steps, then steps each after a barrier, timed on every rank and phase
by phase; a step's time is the longest of any rank. Then a few steps back to back, between readings of every rank's
interface and TCP counters, phase by phase: the bytes and packets each rank put on the wire per step for the halo and
for the gradients, and the retransmitted segments; the window closes after a barrier, once every rank has received
all, and so holds that barrier's few hundred bytes too. Every rank also records the payload its code handed to the
network, so that the record holds both.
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


def make_plan(traffic_path: str, world: int, seed: int = 0, datasets=None, partitions=None, models=None,
              stage_b: tuple[int, int] = (64, 32)) -> dict:
    """Arms for every graph of ``traffic.json`` at ``world`` ranks: each model with its cut edges dropped (gradients
    only), each halo model with each partition, and the two forms of stage B's all-reduces."""
    from .netmodel import stage_b_messages

    t = json.loads(Path(traffic_path).read_text())
    arms = []
    for ds, g in t["graphs"].items():
        if datasets and ds not in datasets:
            continue
        for m, info in g["models"].items():
            if models and m not in models:
                continue
            arms.append({"name": f"{ds}/{m}-drop", "dataset": ds, "model": m, "cut_edges": "drop",
                         "buckets": info["bucket_bytes"]})
        for part in t["meta"]["partitions"]:
            if partitions and part not in partitions:
                continue
            split = g["splits"].get(f"{part}/{world}/{seed}")
            if split is None:
                continue
            for m in ("gcn", "gat", "gcnii"):
                if models and m not in models:
                    continue
                info = g["models"][m]
                arms.append({"name": f"{ds}/{m}-halo/{part}", "dataset": ds, "model": m, "cut_edges": "halo",
                             "partition": part, "seed": seed, "buckets": info["bucket_bytes"],
                             "rows": split["rows"], "width": int(info["hidden"]), "exchanges": int(info["depth"]) - 1})
    msgs = stage_b_messages(*stage_b)
    arms.append({"name": "stage-b/separate", "allreduces_f64": msgs, "K": stage_b[0], "d": stage_b[1]})
    arms.append({"name": "stage-b/packed", "allreduces_f64": [sum(msgs)], "K": stage_b[0], "d": stage_b[1]})
    return {"world": world, "seed": seed, "traffic": traffic_path, "arms": arms}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", help="plan to replay (JSON)")
    ap.add_argument("--plan-from", metavar="TRAFFIC_JSON",
                    help="make the plan on every rank from traffic.json, for the group's world size")
    ap.add_argument("--out", required=True)
    ap.add_argument("--make-plan", metavar="TRAFFIC_JSON", help="write a plan from traffic.json instead of replaying")
    ap.add_argument("--world", type=int, help="world size of the plan to make")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--steps", type=int, default=20, help="timed steps per arm [20]")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--counter-steps", type=int, default=5)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    if a.make_plan:
        if not a.world:
            sys.exit("--make-plan needs --world")
        plan = make_plan(a.make_plan, a.world, a.seed, a.datasets)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(plan) + "\n")
        print(f"{len(plan['arms'])} arms for {a.world} ranks -> {a.out}")
        return
    if not a.plan and not a.plan_from:
        sys.exit("give --plan or --plan-from (or --make-plan)")
    replay(a)


def replay(a) -> None:
    import torch
    import torch.distributed as dist

    from .halo import HaloPlan, _exchange
    from .netcounters import busy_share, counter_group, cpu_times, delta, interface_for, snapshot
    from .netmodel import WireLedger
    from .utils import code_version

    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    plan = make_plan(a.plan_from, world, a.seed, a.datasets) if a.plan_from else json.loads(Path(a.plan).read_text())
    if world != plan["world"]:
        raise SystemExit(f"the plan is for {plan['world']} ranks, this group has {world}")
    torch.set_num_threads(1)
    group = dist.new_group(backend="gloo")           # the halo's own group, as in nhdp_gnn.distributed
    iface, ledger = interface_for(), WireLedger(rank, world)

    def all_reduce(b) -> None:
        dist.all_reduce(b)
        ledger.allreduce(b.numel() * b.element_size(), b.element_size())

    def max_over_ranks(x) -> np.ndarray:
        t = torch.as_tensor(np.asarray(x, dtype=np.float64))
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.numpy()

    def build(arm: dict):
        """Callables of the phases of one step on this rank, and the payload each hands to the network."""
        phases, payload = [], {}
        rows = arm.get("rows")
        if rows is not None and arm.get("exchanges", 0) > 0 and world > 1:
            s = np.asarray(rows, dtype=np.int64)
            width = int(arm["width"])
            hp = HaloPlan(rank=rank, n_owned=0, n_halo=0, group=group, ledger=ledger)
            fwd_out = {q: torch.zeros(int(s[rank, q]), width) for q in range(world) if q != rank and s[rank, q]}
            fwd_in = {q: (int(s[q, rank]), width) for q in range(world) if q != rank and s[q, rank]}
            bwd_out = {q: torch.zeros(int(s[q, rank]), width) for q in range(world) if q != rank and s[q, rank]}
            bwd_in = {q: (int(s[rank, q]), width) for q in range(world) if q != rank and s[rank, q]}
            ex = int(arm["exchanges"])

            def halo():
                for _ in range(ex):
                    _exchange(hp, fwd_out, fwd_in, torch.float32)
                    _exchange(hp, bwd_out, bwd_in, torch.float32)
            phases.append(("halo", halo))
            payload["halo"] = ex * 4 * width * int(s[rank].sum() + s[:, rank].sum())
        if arm.get("buckets"):
            bufs = [torch.zeros(max(1, int(b) // 4)) for b in arm["buckets"]]

            def grad():
                for b in bufs:
                    all_reduce(b)
            phases.append(("gradient", grad))
            payload["gradient"] = sum(2.0 * (world - 1) / world * int(b) for b in arm["buckets"]) if world > 1 else 0.0
        if arm.get("allreduces_f64"):
            bufs = [torch.zeros(max(1, int(n) // 8), dtype=torch.float64) for n in arm["allreduces_f64"]]

            def stage_b():
                for b in bufs:
                    all_reduce(b)
            phases.append(("stage_b", stage_b))
            payload["stage_b"] = sum(2.0 * (world - 1) / world * int(n) for n in arm["allreduces_f64"]) \
                if world > 1 else 0.0
        return phases, payload

    out_arms = []
    t_start = time.time()
    for arm in plan["arms"]:
        phases, payload = build(arm)
        if not phases:
            continue
        for _ in range(a.warmup):
            for _, fn in phases:
                fn()
        times = np.zeros((a.steps, len(phases)))
        for i in range(a.steps):
            dist.barrier()
            for j, (_, fn) in enumerate(phases):
                t0 = time.perf_counter()
                fn()
                times[i, j] = time.perf_counter() - t0
        step_max = max_over_ranks(times.sum(1))
        phase_max = max_over_ranks(times)
        wire = {}
        for j, (name, fn) in enumerate(phases):
            dist.barrier()
            ledger.reset()
            c0, cpu0 = snapshot(iface), cpu_times()
            for _ in range(a.counter_steps):
                fn()
            dist.barrier()             # a send can return before its bytes have left: wait until every rank has all
            ledger.barrier()
            c1, cpu1 = snapshot(iface), cpu_times()
            d = delta(c0, c1)
            wire[name] = {"tx_bytes": d.get("tx_bytes", 0) / a.counter_steps,
                          "tx_packets": d.get("tx_packets", 0) / a.counter_steps,
                          "retrans_segs": d.get("tcp_retrans_segs", 0), "timeouts": d.get("tcp_timeouts", 0),
                          "cpu_busy": busy_share(cpu0, cpu1), "payload": payload.get(name, 0.0),
                          "window": ledger.window(d)}
        gathered = [None] * world
        dist.all_gather_object(gathered, wire)
        if rank == 0:
            rec = {k: v for k, v in arm.items() if k not in ("rows",)}
            rec["step_s"] = {"median": float(np.median(step_max)), "q1": float(np.percentile(step_max, 25)),
                             "q3": float(np.percentile(step_max, 75)), "min": float(step_max.min())}
            rec["phase_median_s"] = {name: float(np.median(phase_max[:, j])) for j, (name, _) in enumerate(phases)}
            rec["wire"] = {name: {"tx_bytes_per_rank": [g[name]["tx_bytes"] for g in gathered],
                                  "tx_packets_per_rank": [g[name]["tx_packets"] for g in gathered],
                                  "payload_per_rank": [g[name]["payload"] for g in gathered],
                                  "retrans_segs": int(sum(g[name]["retrans_segs"] for g in gathered)),
                                  "timeouts": int(sum(g[name]["timeouts"] for g in gathered)),
                                  "cpu_busy_rank0": gathered[0][name]["cpu_busy"],
                                  # the whole window of counter_steps steps, per rank
                                  "window": [g[name]["window"] for g in gathered]}
                           for name, _ in phases}
            out_arms.append(rec)
    groups = [None] * world
    dist.all_gather_object(groups, counter_group())
    if rank == 0:
        record = {"tool": "nhdp_gnn.netreplay", "label": a.label, "world_size": world, "interface": iface,
                  "ranks_per_counter_group": max(groups.count(g) for g in groups), "plan": a.plan or a.plan_from,
                  "settings": {"steps": a.steps, "warmup": a.warmup, "counter_steps": a.counter_steps},
                  "torch": torch.__version__, **code_version(), "seconds": time.time() - t_start, "arms": out_arms}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(a.out).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        os.replace(tmp, a.out)
    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
