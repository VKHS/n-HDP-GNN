"""Who sends how many bytes to whom in one training step of the communication study, from the partitions themselves,
checked against what the study's runs recorded.

    python scripts/net_traffic.py --out results/net_traffic            # every graph, partition, world size, seed
    python scripts/net_traffic.py --out /tmp/t --datasets cora --parts 14 --seeds 0

For every graph, way of splitting (random, METIS, community) and world size of ``configs/comm_study.toml``, and every
seed, it computes the run's partition with the pipeline's own function (``pipeline.compute_partition``, the edge cut
that rank 0 broadcasts), and from it ``netmodel.halo_rows``: the rows each rank sends each other rank in one halo
exchange. It builds every model of the study once and reads, from DistributedDataParallel itself, the gradient
buckets it all-reduces in every step.

Check. A halo run of the study recorded how many boundary rows all ranks send together, how many halo nodes they hold
and how many bytes they sent per step (``systems.halo`` in ``results/comm_study/runs.jsonl.gz``); a run of every arm
recorded its gradient payload. Every one of these numbers is recomputed here and compared, run by run; the output
lists every run whose numbers differ (none should).

Output (``--out``): ``traffic.json`` with, per graph, the models' buckets, and per (partition, world size, seed) the
matrix s[i][q] and its per-rank sums, and the summary of the comparison; ``checks.jsonl.gz`` with the comparison of
every run, one per line.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

os.environ.setdefault("NHDP_LOUVAIN", "networkx")   # as in the committed results; igraph, if installed, finds other communities

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASETS = ["cora", "citeseer", "pubmed", "photo", "computers"]
PARTITIONS = ["random", "metis", "community"]
PARTS = [2, 4, 8, 14]
SEEDS = [0, 1, 2]
MODELS = ["gcn", "gat", "gcnii", "nhdp"]


def run_config(record: dict):
    """The configuration a recorded run was made with."""
    from nhdp_gnn.config import config_from_dict

    return config_from_dict(record["config"])


def bucket_sizes(cfg, in_dim: int, classes: int) -> list[int]:
    """The gradient buckets DistributedDataParallel builds for this model (a one-rank process group is enough)."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from nhdp_gnn.train import build_model

    model = build_model(cfg, in_dim, classes)
    ddp = DDP(model, broadcast_buffers=False)
    raw = ddp._get_ddp_logging_data().get("bucket_sizes")
    sizes = [int(x) for x in str(raw).replace(" ", "").split(",") if x]
    total = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    assert sum(sizes) == total, (sizes, total)
    return sizes


def recorded_runs(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="results/net_traffic")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--partitions", nargs="+", default=PARTITIONS)
    ap.add_argument("--parts", nargs="+", type=int, default=PARTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--runs", default=str(ROOT / "results" / "comm_study" / "runs.jsonl.gz"))
    a = ap.parse_args(argv)

    import torch.distributed as dist

    from nhdp_gnn.data import load_dataset
    from nhdp_gnn.netmodel import halo_rows
    from nhdp_gnn.pipeline import compute_partition
    from nhdp_gnn.utils import code_version

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29400 + os.getpid() % 500))
    dist.init_process_group("gloo", rank=0, world_size=1)

    runs = recorded_runs(Path(a.runs))
    by_key: dict = {}
    for r in runs:
        c = r["config"]
        by_key.setdefault((c["dataset"], c["partition"], c["num_parts"], c["seed"]), []).append(r)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    traffic, checks, mismatches = {}, [], []
    t0 = time.time()
    for ds in a.datasets:
        mine = [r for r in runs if r["config"]["dataset"] == ds]
        cfg0 = run_config(mine[0])
        data = load_dataset(cfg0.dataset, cfg0.root, cfg0.synthetic, cfg0.seed)
        ei = np.asarray(data.edge_index)
        entry = {"nodes": int(data.num_nodes), "directed_edges": int(ei.shape[1]), "features": int(data.x.shape[1]),
                 "classes": int(data.num_classes), "models": {}, "splits": {}}
        for m in MODELS:
            cfg = run_config(next(r for r in mine if r["config"]["model"] == m))
            entry["models"][m] = {"bucket_bytes": bucket_sizes(cfg, int(data.x.shape[1]), int(data.num_classes)),
                                  "hidden": cfg.hidden, "heads": cfg.heads, "depth": cfg.depth}
        for part in a.partitions:
            for p in a.parts:
                for seed in a.seeds:
                    recs = by_key.get((ds, part, p, seed), [])
                    if not recs:
                        print(f"no recorded run for {ds}/{part}/{p}/{seed}; skipped", file=sys.stderr)
                        continue
                    cfg = run_config(recs[0])
                    parts = np.asarray(compute_partition(data, cfg.pipeline()), dtype=np.int64)
                    s = halo_rows(ei, parts, p)
                    sizes = np.bincount(parts, minlength=p)
                    entry["splits"][f"{part}/{p}/{seed}"] = {
                        "rows": s.tolist(), "part_sizes": sizes.tolist(),
                        "rows_sent_per_rank": s.sum(1).tolist(), "rows_received_per_rank": s.sum(0).tolist()}
                    for r in recs:
                        c, sy = r["config"], r["systems"]
                        rec = {"dataset": ds, "partition": part, "parts": p, "seed": seed, "tag": c.get("tag"),
                               "model": c["model"]}
                        want_payload = sum(entry["models"][c["model"]]["bucket_bytes"])
                        rec["payload_recorded"], rec["payload_computed"] = sy["bytes_per_step_payload"], want_payload
                        ok = abs(sy["bytes_per_step_payload"] - want_payload) < 0.5
                        h = sy.get("halo")
                        if h:
                            ex = int(h["exchanges_per_step"])
                            width = h["bytes_per_step_sent_total"] / (2 * ex * 4 * h["boundary_rows"]) \
                                if h["boundary_rows"] else 0
                            total = 2 * ex * 4 * width * int(s.sum())
                            rec.update(boundary_rows_recorded=h["boundary_rows"], boundary_rows_computed=int(s.sum()),
                                       halo_nodes_recorded=h["halo_nodes"], bytes_total_recorded=h["bytes_per_step_sent_total"],
                                       bytes_total_computed=total, width=width, exchanges=ex)
                            ok = ok and h["boundary_rows"] == int(s.sum()) and h["halo_nodes"] == int(s.sum()) \
                                and abs(h["bytes_per_step_sent_total"] - total) < 0.5
                        rec["match"] = bool(ok)
                        checks.append(rec)
                        if not ok:
                            mismatches.append(rec)
        traffic[ds] = entry
        print(f"{ds}: done ({time.time() - t0:.0f} s)", flush=True)
    dist.destroy_process_group()

    halo_checked = [c for c in checks if "boundary_rows_recorded" in c]
    summary = {"runs_checked": len(checks), "halo_runs_checked": len(halo_checked),
               "mismatches": len(mismatches), "seconds": time.time() - t0}
    import networkx
    import scipy
    import torch

    versions = {"torch": torch.__version__, "networkx": networkx.__version__, "scipy": scipy.__version__,
                "numpy": np.__version__}
    try:
        from importlib.metadata import version

        versions["pymetis"] = version("pymetis")
    except Exception:          # noqa: BLE001 - METIS is optional
        versions["pymetis"] = None
    meta = {**code_version(), "versions": versions, "datasets": a.datasets, "partitions": a.partitions,
            "parts": a.parts, "seeds": a.seeds, "study": "configs/comm_study.toml",
            "recorded": os.path.relpath(a.runs, ROOT)}
    (out_dir / "traffic.json").write_text(json.dumps({"meta": meta, "check": {**summary, "mismatched": mismatches},
                                                      "graphs": traffic}) + "\n")
    with gzip.open(out_dir / "checks.jsonl.gz", "wt") as fh:
        for c in checks:
            fh.write(json.dumps(c) + "\n")
    print(json.dumps(summary))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())
