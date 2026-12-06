#!/usr/bin/env python
"""Check that the halo exchange reproduces one-machine message passing exactly (needs PyTorch and PyG).

    python scripts/check_halo.py --world 3

On a random graph split into ``--world`` parts, every rank builds its halo batch (``nhdp_gnn.halo``) and runs the
same model (same initial weights, no dropout) with the halo exchange, while computing the one-machine forward pass
on the whole graph next to it. For each model it reports the largest difference between the two in the logits of
the nodes a rank owns, and in the parameter gradients of a fixed loss summed over the ranks. Both should be at the
level of float32 rounding. The exit status is 1 if a difference exceeds ``--tol``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("nhdp_gnn") is None:            # a checkout that was not pip-installed
    sys.path.insert(0, str(ROOT))

MODELS = ("gcn", "gat", "gcnii")


def random_graph(n: int, avg_degree: float, dim: int, classes: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    m = int(n * avg_degree / 2)
    a, b = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = a != b
    pairs = np.unique(np.sort(np.stack([a[keep], b[keep]]), axis=0), axis=1)
    edge_index = np.concatenate([pairs, pairs[::-1]], axis=1)

    class Data:
        pass

    data = Data()
    data.edge_index, data.num_nodes = edge_index, n
    data.x = rng.normal(size=(n, dim)).astype(np.float32)
    data.y = rng.integers(0, classes, n)
    data.multilabel, data.num_classes = False, classes
    return data


def _entry(rank: int, world: int, port: int, args: dict) -> None:
    import numpy as np
    import torch
    import torch.distributed as dist

    from nhdp_gnn.baselines import build_baseline
    from nhdp_gnn.halo import attach_halo, build_halo_batch
    from nhdp_gnn.pipeline import PartBatch

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    data = random_graph(args["nodes"], args["degree"], args["dim"], args["classes"], args["seed"])
    rng = np.random.default_rng(args["seed"] + 1)
    parts = rng.integers(0, world, data.num_nodes)
    parts[:world] = np.arange(world)                         # every part owns at least one node
    split = [np.ones(data.num_nodes, bool)] * 3
    full = PartBatch(x=torch.as_tensor(data.x), edge_index=torch.as_tensor(data.edge_index, dtype=torch.long))
    batch, plan = build_halo_batch(data, parts, rank, split)
    plan.group = dist.new_group(backend="gloo")
    weight = torch.as_tensor(rng.normal(size=(data.num_nodes, data.num_classes)), dtype=torch.float32)
    owned = batch.node_ids[:batch.n_owned]
    report = {}
    for name in args["models"]:
        torch.manual_seed(0)
        ref = build_baseline(name, data.x.shape[1], args["hidden"], data.num_classes, args["depth"], heads=2,
                             dropout=0.0)
        torch.manual_seed(0)                                  # the same initial weights as the reference
        model = build_baseline(name, data.x.shape[1], args["hidden"], data.num_classes, args["depth"], heads=2,
                               dropout=0.0)
        attach_halo(model, plan, name)
        ref.eval(), model.eval()
        logits_ref, _, _ = ref(full)
        (logits_ref * weight).sum().backward()                # the one-machine gradient of the whole loss
        logits, _, _ = model(batch)
        mine = logits[:batch.n_owned]
        (mine * weight[owned]).sum().backward()               # this rank's share of the same loss
        d_logits = float((mine - logits_ref[owned]).detach().abs().max()) if batch.n_owned else 0.0
        d_grad = 0.0
        for p_ref, p in zip(ref.parameters(), model.parameters()):
            if p.grad is None:
                continue
            g = p.grad.clone()
            dist.all_reduce(g)                                # the shares of all ranks add up to the whole loss
            d_grad = max(d_grad, float((g - p_ref.grad).abs().max()))
        out = torch.tensor([d_logits, d_grad], dtype=torch.float64)
        dist.all_reduce(out, op=dist.ReduceOp.MAX)
        report[name] = {"logits": float(out[0]), "gradients": float(out[1])}
    if rank == 0:
        Path(args["out"]).write_text(json.dumps({"world": world, "halo_rows": plan.n_halo, "report": report}))
    dist.barrier()
    dist.destroy_process_group()


def run(world: int = 3, models=MODELS, nodes: int = 120, degree: float = 6.0, depth: int = 3, hidden: int = 16,
        seed: int = 0) -> dict:
    import tempfile

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        args = {"nodes": nodes, "degree": degree, "dim": 8, "classes": 3, "seed": seed, "depth": depth,
                "hidden": hidden, "models": list(models), "out": str(out)}
        mp.spawn(_entry, args=(world, port, args), nprocs=world, join=True)
        return json.loads(out.read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--nodes", type=int, default=120)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args(argv)
    result = run(world=args.world, depth=args.depth, nodes=args.nodes)
    worst = 0.0
    for name, d in result["report"].items():
        print(f"{name:6s} largest difference: logits {d['logits']:.2e}, gradients {d['gradients']:.2e}")
        worst = max(worst, d["logits"], d["gradients"])
    print(f"{args.world} ranks; tolerance {args.tol:.0e}: {'ok' if worst <= args.tol else 'FAILED'}")
    return 0 if worst <= args.tol else 1


if __name__ == "__main__":
    sys.exit(main())
