#!/usr/bin/env python
"""Every number that docs/NETWORK.md and the README quote from the network study, computed from the committed records.

    python scripts/net_numbers.py                 # print them as JSON
    python scripts/net_numbers.py --markdown      # print the two tables of docs/NETWORK.md

``tests/test_network_results.py`` recomputes them with the same functions and checks that the documents quote them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_net_figures import NAMES, SPLITS, alpha_pair, jload, one_process_times, wire_ratio  # noqa: E402
from nhdp_gnn import netmodel as nm  # noqa: E402

TRAFFIC = ROOT / "results" / "net_traffic"
EMULATED = ROOT / "results" / "net_emulated"
REFERENCE = ROOT / "results" / "comm_reference"
PARTS = ("random", "metis", "community")


def inputs(traffic=TRAFFIC, emulated=EMULATED, reference=REFERENCE) -> dict:
    nb = {p: jload(emulated / f"netbench-p{p}.json") for p in (2, 4, 8, 14)}
    rp = {p: jload(emulated / f"replay-p{p}.json") for p in (2, 4, 8, 14)}
    return {"traffic": jload(traffic / "traffic.json"), "nb": {k: v for k, v in nb.items() if v},
            "rp": {k: v for k, v in rp.items() if v}, "t1": one_process_times(reference / "runs.jsonl.gz"),
            "matrix": jload(emulated / "matrix-p14.json"), "star": jload(emulated / "star.json"),
            "calib": {b: jload(emulated / f"calibration-b{b}.json") for b in (8, 16, 32, 64)},
            "incast": {L: jload(emulated / f"incast-limit{L}.json") for L in (16, 64, 256, 1000)},
            "connections": jload(emulated / "connections-p14.json")}


def traffic_numbers(t: dict, p: int = 14, model: str = "gcn") -> dict:
    g = t["graphs"]
    out = {"check": {k: t["check"][k] for k in ("runs_checked", "halo_runs_checked", "mismatches")}}
    buckets = [len(m["bucket_bytes"]) for d in g for m in g[d]["models"].values()]
    sizes = [b for d in g for m in g[d]["models"].values() for b in m["bucket_bytes"]]
    out["buckets_per_step"] = sorted(set(buckets))
    out["payload_bytes"] = [min(sizes), max(sizes)]
    fan, busiest, total = {}, {}, {}
    for d in g:
        info = g[d]["models"][model]
        ring = nm.ring_matrix(p, info["bucket_bytes"])
        busiest[(d, "drop")] = ring.sum(1).max() / 2 ** 20
        for part in PARTS:
            rows = np.asarray(g[d]["splits"][f"{part}/{p}/0"]["rows"])
            m = nm.step_matrix(p, info["bucket_bytes"], rows, int(info["hidden"]), int(info["depth"]) - 1)
            busiest[(d, part)] = max(m.sum(1).max(), m.sum(0).max()) / 2 ** 20
            total[(d, part)] = m.sum() / 2 ** 20
            fan[(d, part)] = float((((rows > 0) | (rows.T > 0)).sum(1)).mean() / (p - 1))
    out["fan_out_share"] = {part: [min(fan[(d, part)] for d in g), max(fan[(d, part)] for d in g)] for part in PARTS}
    out["busiest_mib"] = {f"{d}/{k}": v for (d, k), v in busiest.items()}
    out["total_mib"] = {f"{d}/{k}": v for (d, k), v in total.items()}
    halo = [r * 64 * 4 for d in g for k, s in g[d]["splits"].items() if k.endswith(f"/{p}/0")
            for row in s["rows"] for r in row if r > 0]
    out["halo_message_bytes"] = {"median": float(np.median(halo)), "min": int(min(halo)), "max": int(max(halo))}
    return out


def wire_numbers(rp14: dict) -> dict:
    arms = rp14["arms"]
    out = {"gradient": float(np.median([wire_ratio(a["wire"]["gradient"]) for a in arms if a.get("cut_edges") == "drop"]))}
    for part in PARTS:
        out[f"halo/{part}"] = float(np.median([wire_ratio(a["wire"]["halo"]) for a in arms
                                               if a.get("partition") == part]))
    for name in ("stage-b/separate", "stage-b/packed"):
        a = next(x for x in arms if x["name"] == name)
        out[name] = wire_ratio(a["wire"]["stage_b"])
    out["frame"] = nm.wire_bytes(nm.mss()) / nm.mss()
    return out


def collective_numbers(nb: dict) -> dict:
    out = {}
    for op, f in nb[2]["fit"].items():
        a = f["asymptotic"]
        out[op] = {"a_us": a["a_s"] * 1e6, "mbps": 8.0 / a["b_s_per_byte"] / 1e6}
    per = {}
    for p, rec in nb.items():
        for op in ("all_reduce", "broadcast", "all_to_all"):
            rows = [r for r in rec["results"].get(op, []) if r["bytes"] >= (4 << 20)]
            if rows:
                tx = np.array(rows[0]["wire"]["tx_bytes_per_call"], float) / rows[0]["bytes"]
                per[(p, op)] = {"rank0": float(tx[0]), "max_other": float(tx[1:].max()), "min": float(tx.min()),
                                "max": float(tx.max())}
    out["bytes_per_call"] = {f"{p}/{op}": v for (p, op), v in sorted(per.items())}
    return out


def ceiling_numbers(t: dict, t1: dict, alpha: float, p: int = 14) -> dict:
    g = t["graphs"]
    beta = nm.beta_wire()
    out = {}
    for model, part in (("nhdp", None), ("gcn", "metis"), ("gcn", "random"), ("gcn", None)):
        for d in g:
            info = g[d]["models"][model]
            rows = None if part is None else np.asarray(g[d]["splits"][f"{part}/{p}/0"]["rows"])
            ex = 0 if part is None else int(info["depth"]) - 1
            for a_val, tag in ((0.0, "bytes"), (alpha, "alpha")):
                tt = nm.step_time(p, info["bucket_bytes"], a_val, beta, rows, int(info["hidden"]), ex)["total_s"]
                out[f"{model}/{part or 'drop'}/{d}/{tag}"] = {"net_ms": tt * 1e3, "t1_ms": t1[(d, model)] * 1e3,
                                                              "ceiling": t1[(d, model)] / tt}
    return out


def stage_b_numbers(rp: dict, alpha: float, K: int = 64, d: int = 32) -> dict:
    msgs = nm.stage_b_messages(K, d)
    beta = nm.beta_wire()
    out = {"messages": msgs, "model_p14_ms": {
        "separate": sum(nm.ring_allreduce(n, 14, alpha, beta) for n in msgs) * 1e3,
        "packed": nm.ring_allreduce(sum(msgs), 14, alpha, beta) * 1e3,
        "packed_recursive_doubling": nm.recursive_doubling_allreduce(sum(msgs), 14, alpha, beta) * 1e3,
        "bytes_alone": nm.ring_allreduce(sum(msgs), 14, 0.0, beta) * 1e3}}
    if 2 in rp:
        for name in ("stage-b/separate", "stage-b/packed"):
            a = next(x for x in rp[2]["arms"] if x["name"] == name)
            out[f"pair/{name}"] = {k: a["step_s"][k] * 1e3 for k in ("median", "q1", "q3")}
    for p, rec in rp.items():
        for name in ("stage-b/separate", "stage-b/packed"):
            a = next(x for x in rec["arms"] if x["name"] == name)
            w = a["wire"]["stage_b"]
            tx = np.array(w["tx_bytes_per_rank"]) + nm.LINE_OVERHEAD * np.array(w["tx_packets_per_rank"])
            out[f"wire/{p}/{name}"] = {"kib_per_rank": float(tx.mean() / 1024),
                                       "payload_kib": float(np.mean(w["payload_per_rank"]) / 1024)}
    return out


def emulator_numbers(x: dict) -> dict:
    out = {"calibration_mbps": {b: [f["received_bps"] / 1e6 for f in c["pairs"]["flows"]]
                                for b, c in x["calib"].items() if c}}
    m = x["matrix"]
    if m:
        out["ping"] = m["ping"]["summary"]
        out["pairs"] = m["pairs"]["summary"]
        out["ring"] = m["ring"]["summary"]
    inc = {L: v["incast"] for L, v in x["incast"].items() if v}
    if inc:
        out["incast"] = {L: {**{k: v["summary"][k] for k in ("basis", "median_mbps", "min_mbps", "max_mbps",
                                                              "sum_mbps", "jain_index")},
                             "retransmits_per_s": v["summary"]["retransmits"] / v["seconds"],
                             "start_spread_ms": v["start_spread_ms"], "senders": v["senders"]}
                         for L, v in sorted(inc.items())}
    if x["connections"]:
        c = x["connections"]["max_established_tcp_per_node"]
        out["connections"] = {"rank0": c[0], "others": sorted(set(c[1:]))}
    if x["star"]:
        out["star"] = {k: x["star"][k] for k in ("rate", "overhead_bytes", "limit_frames", "burst_frames", "cpus",
                                                  "kernel")}
        out["star"]["congestion"] = x["star"]["tcp"]["tcp_congestion_control"]
    return out


def numbers(x: dict | None = None) -> dict:
    x = x or inputs()
    alpha = alpha_pair(x["nb"].get(2))
    out = {"alpha_pair_us": alpha * 1e6 if alpha else None,
           "wire_model": {"mss": nm.mss(), "frame": nm.wire_bytes(nm.mss()), "goodput_mbps": nm.goodput_bps() / 1e6,
                          "beta_ns": nm.beta_wire() * 1e9}}
    if x["traffic"]:
        out["traffic"] = traffic_numbers(x["traffic"])
        if x["t1"] and alpha:
            out["ceiling"] = ceiling_numbers(x["traffic"], x["t1"], alpha)
    if 14 in x["rp"]:
        out["wire"] = wire_numbers(x["rp"][14])
    if 2 in x["nb"]:
        out["collectives"] = collective_numbers(x["nb"])
    if x["rp"] and alpha:
        out["stage_b"] = stage_b_numbers(x["rp"], alpha)
    out["emulator"] = emulator_numbers(x)
    return out


def busiest_table(n: dict) -> list[str]:
    """docs/NETWORK.md, section 2: MiB through the busiest port per GCN step at 14 ranks."""
    b = n["traffic"]["busiest_mib"]
    out = ["| Graph | cut edges dropped | halo, random split | halo, METIS | halo, community-aware |",
           "|---|---|---|---|---|"]
    for d, name in NAMES.items():
        out.append(f"| {name} | " + " | ".join(f"{b[f'{d}/{k}']:.3f}" for k in ("drop", *PARTS)) + " |")
    return out


def ceiling_table(n: dict) -> list[str]:
    """docs/NETWORK.md, section 5: the speed-up the network allows at 14 ranks, bytes alone / with the pair's
    start-up, and the one-process step time."""
    c = n["ceiling"]
    out = ["| Graph | n-HDP-GNN, cut edges dropped | GCN, halo, METIS | GCN, halo, random split |", "|---|---|---|---|"]
    for d, name in NAMES.items():
        cells = []
        for key in ("nhdp/drop", "gcn/metis", "gcn/random"):
            b, a = c[f"{key}/{d}/bytes"], c[f"{key}/{d}/alpha"]
            cells.append(f"{b['ceiling']:.1f} / {a['ceiling']:.1f} ({b['t1_ms']:.1f} ms)")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traffic", type=Path, default=TRAFFIC)
    ap.add_argument("--emulated", type=Path, default=EMULATED)
    ap.add_argument("--markdown", action="store_true", help="print the tables of docs/NETWORK.md instead")
    a = ap.parse_args(argv)
    n = numbers(inputs(a.traffic, a.emulated))
    if a.markdown:
        print("\n".join(busiest_table(n)) + "\n\n" + "\n".join(ceiling_table(n)))
    else:
        print(json.dumps(n, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
