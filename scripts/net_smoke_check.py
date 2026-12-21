"""The checks of the network smoke test (scripts/net_smoke.sh): each step's records against what a working network
stack, emulator and code must give, and at the end the report.

    python scripts/net_smoke_check.py star --out runs/net/smoke --nodes 4     # check one step
    python scripts/net_smoke_check.py report --out runs/net/smoke             # report.md and report.json

Every check appends one line to OUT/checks.jsonl: the step, what is checked, PASS, FAIL or SKIP, the value found and
the criterion. The criteria are those of a smoke test: they catch a step that does not work (no traffic, wrong
algorithm, a shaper that does not shape, counts that do not add up, a run that hangs), not small differences in
speed between machines. Times on the emulated star are those of the machine's processors once more ranks run than it
has processors (docs/NETWORK.md, "The emulated star"), so no criterion compares a time with the testbed's.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

LINE_MBPS = 1448 / 1538 * 1000.0          # TCP goodput of an ideal 1000BASE-T link, Mbit/s (docs/NETWORK.md)
PREFIX = "nhdp"


class Checks:
    def __init__(self, out: Path, step: str):
        self.out, self.step, self.failed = out, step, 0

    def add(self, check: str, ok: bool | None, value, criterion: str) -> None:
        result = "SKIP" if ok is None else "PASS" if ok else "FAIL"
        self.failed += result == "FAIL"
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": self.step, "check": check,
                "result": result, "value": value, "criterion": criterion}
        with open(self.out / "checks.jsonl", "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        print(f"{result} {self.step}: {check}: {fmt(value)} ({criterion})")


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    return str(v)


def jload(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def missing(c: Checks, what: str, path: Path) -> None:
    c.add(what, False, f"no record at {path}", "the step writes its record")


# --- the star ------------------------------------------------------------------------------------------------------
def check_star(c: Checks, out: Path, nodes: int) -> None:
    spaces = sorted(int(m) for m in re.findall(rf"^{PREFIX}n(\d+)\b", sh(["ip", "netns", "list"]), flags=re.M))
    c.add("one network namespace per node", spaces == list(range(nodes)), spaces, f"nhdpn0 to nhdpn{nodes - 1}")
    addrs = []
    for i in range(nodes):
        text = sh(["ip", "netns", "exec", f"{PREFIX}n{i}", "ip", "-4", "-o", "addr", "show", "dev", f"{PREFIX}e{i}"])
        m = re.search(r"inet (\S+)", text)
        addrs.append(m.group(1) if m else None)
    want = [f"192.168.100.{11 + i}/24" for i in range(nodes)]
    c.add("addresses of the plan", addrs == want, addrs, "node i at 192.168.100.(11+i)/24")
    shaped = []
    for i in range(nodes):
        sw = sh(["tc", "-d", "qdisc", "show", "dev", f"{PREFIX}v{i}"])
        nd = sh(["ip", "netns", "exec", f"{PREFIX}n{i}", "tc", "-d", "qdisc", "show", "dev", f"{PREFIX}e{i}"])
        shaped.append(all("tbf" in t and "1Gbit" in t and "overhead 24" in t for t in (sw, nd)))
    c.add("1 Gbit/s token bucket with 24 bytes per frame on both ends of every link", all(shaped), shaped,
          "tbf 1Gbit, size table overhead 24")
    spec = jload(out / "star.json") or {}
    offl = spec.get("offloads", {})
    flat = {f"{side}.{k}": v for side, d in offl.items() for k, v in d.items()}
    c.add("segmentation and receive offloads off", bool(flat) and all(v == "off" for v in flat.values()), flat,
          "tso, gso, gro off on both ends")


# --- net_matrix ----------------------------------------------------------------------------------------------------
def check_ping(c: Checks, out: Path, nodes: int) -> None:
    rec = jload(out / "ping.json")
    if not rec:
        return missing(c, "ping between every pair", out / "ping.json")
    s = rec["ping"]["summary"]
    c.add("every pair answers", s["pairs"] == nodes * (nodes - 1) // 2 and s["lossy_pairs"] == 0,
          {"pairs": s["pairs"], "lossy": s["lossy_pairs"]}, f"{nodes * (nodes - 1) // 2} pairs, no loss")
    c.add("round trip below 1 ms", s["median_avg_ms"] is not None and s["median_avg_ms"] < 1.0, s["median_avg_ms"],
          "median of the pairs' mean round trips < 1 ms")


def check_links(c: Checks, out: Path, nodes: int) -> None:
    rec = jload(out / "links.json")
    if not rec:
        return missing(c, "every link alone", out / "links.json")
    v = [f["received_bps"] / 1e6 for f in rec["pairs"]["flows"] if f.get("received_bps")]
    c.add("every link alone carries traffic", len(v) == nodes and min(v) >= 0.8 * LINE_MBPS, v,
          f"{nodes} links, each >= 80% of {LINE_MBPS:.1f} Mbit/s")
    c.add("no link exceeds 1 Gbit/s Ethernet", bool(v) and max(v) <= 1.01 * LINE_MBPS, max(v) if v else None,
          f"<= {1.01 * LINE_MBPS:.1f} Mbit/s (the shaper holds the rate)")


def check_incast(c: Checks, out: Path, nodes: int) -> None:
    rec = jload(out / "incast.json")
    if not rec:
        return missing(c, "incast", out / "incast.json")
    i = rec["incast"]
    s = i["summary"]
    c.add("every sender counted by the receiver", s.get("basis") == "receiver window" and i["senders"] == nodes - 1,
          {"basis": s.get("basis"), "senders": i["senders"]}, f"receiver window, {nodes - 1} senders")
    c.add("the receiving port carries no more than its line", s["sum_mbps"] <= LINE_MBPS * 1.01, s["sum_mbps"],
          f"sum <= {1.01 * LINE_MBPS:.1f} Mbit/s")
    c.add("the receiving port stays busy", s["sum_mbps"] >= 0.85 * LINE_MBPS, s["sum_mbps"],
          f"sum >= 85% of {LINE_MBPS:.1f} Mbit/s")
    c.add("the senders share the port", s["jain_index"] is not None and s["jain_index"] >= 0.8, s["jain_index"],
          "Jain's fairness index >= 0.8")
    c.add("the senders start together", i["start_spread_ms"] is not None and i["start_spread_ms"] < 1000,
          i["start_spread_ms"], "spread of their starts < 1000 ms")


# --- nhdp_gnn.netbench ---------------------------------------------------------------------------------------------
THEORY = {"all_reduce": lambda p: 2 * (p - 1) / p, "broadcast": lambda p: math.ceil(math.log2(p)),
          "all_to_all": lambda p: (p - 1) / p}


def per_call_ratios(rec: dict, op: str, size: int) -> list[float]:
    rows = [r for r in rec["results"].get(op, []) if r["bytes"] == size]
    if not rows:
        return []
    return [t / size for t in rows[0]["wire"]["tx_bytes_per_call"]]


def check_netbench(c: Checks, out: Path, p: int, name: str) -> None:
    rec = jload(out / f"{name}.json")
    if not rec:
        return missing(c, f"collectives at {p} ranks", out / f"{name}.json")
    c.add("one counter group per rank", rec.get("ranks_per_counter_group") == 1, rec.get("ranks_per_counter_group"),
          "each rank in its own network namespace")
    size = 4 << 20
    for op in ("all_reduce", "broadcast", "all_to_all"):
        r = per_call_ratios(rec, op, size)
        if not r:
            continue
        theory = THEORY[op](p)
        got = r[0] if op == "broadcast" else max(r)
        lo = min(r) if op != "broadcast" else r[0]
        ok = 1.02 <= got / theory <= 1.09 and (op == "broadcast" or 1.02 <= lo / theory <= 1.09)
        algo = {"all_reduce": "a ring: 2(p-1)/p", "broadcast": "a binomial tree: the root sends ceil(log2 p)",
                "all_to_all": "pairwise: (p-1)/p"}[op]
        c.add(f"{op}: bytes on the wire per call, 4 MiB", ok, [round(x / theory, 4) for x in r],
              f"{algo} of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements")
    meds = [(op, row) for op, rows in rec["results"].items() for row in rows]
    inside = all(row["ci95_s"][0] <= row["median_s"] <= row["ci95_s"][1] for _, row in meds if row.get("ci95_s"))
    c.add("every median inside its confidence interval", inside, len(meds), "order-statistics interval of the median")
    fit = rec.get("fit", {}).get("pingpong", {}).get("asymptotic")
    if fit:
        a_us, mbps = fit["a_s"] * 1e6, fit["rate_bytes_per_s"] * 8e-6
        c.add("ping-pong start-up", 5 <= a_us <= 2000, a_us, "5 µs to 2 ms one way")
        c.add("ping-pong rate", 0.7 * LINE_MBPS <= mbps <= 1.01 * LINE_MBPS, mbps,
              f"70% to 101% of {LINE_MBPS:.1f} Mbit/s")


def check_netreplay(c: Checks, out: Path, p: int) -> None:
    rec = jload(out / f"replay-p{p}.json")
    if not rec:
        return missing(c, f"replay at {p} ranks", out / f"replay-p{p}.json")
    arms = rec["arms"]
    c.add("every arm replayed", len(arms) >= 10 and all(a.get("wire") for a in arms), len(arms),
          ">= 10 arms of the study for one graph, each with its counters")
    bad, worst = [], 0.0
    for a in arms:
        if a["name"].startswith("stage-b"):
            continue
        for phase, w in a["wire"].items():
            ratios = [t / q for t, q in zip(w["tx_bytes_per_rank"], w["payload_per_rank"]) if q]
            if ratios and not all(1.0 <= x <= 1.35 for x in ratios):
                bad.append((a["name"], phase, [round(x, 3) for x in ratios]))
            worst = max([worst, *ratios])
    c.add("wire bytes per payload byte, gradients and halos", not bad, bad or round(worst, 3),
          "1.00 to 1.35 on every rank: the code's count plus headers")
    sb = {a["name"]: a for a in arms if a["name"].startswith("stage-b")}
    if {"stage-b/separate", "stage-b/packed"} <= set(sb):
        def ratio(a):
            w = next(iter(a["wire"].values()))
            return sum(w["tx_bytes_per_rank"]) / sum(w["payload_per_rank"])
        rs, rp = ratio(sb["stage-b/separate"]), ratio(sb["stage-b/packed"])
        c.add("stage B: five small all-reduces cost more wire per byte than one packed", rs > rp,
              {"separate": round(rs, 3), "packed": round(rp, 3)}, "separate > packed")


# --- nhdp_gnn.distributed ------------------------------------------------------------------------------------------
def check_training(c: Checks, out: Path, p: int, name: str) -> None:
    files = sorted((out / name).glob("*.json"))
    rec = jload(files[0]) if files else None
    if not rec:
        return missing(c, f"distributed training ({name})", out / name)
    test = rec.get("test")
    c.add("the run finishes and scores the test set", isinstance(test, (int, float)) and 0 < test <= 1, test,
          "test score in (0, 1]")
    s = rec["systems"]
    w = s.get("wire", {})
    per = w.get("per_rank", [])
    c.add("every rank's interface counted", len(per) == p and str(w.get("interface", "")).startswith(f"{PREFIX}e")
          and w.get("ranks_per_counter_group") == 1,
          {"ranks": len(per), "interface": w.get("interface"), "ranks_per_group": w.get("ranks_per_counter_group")},
          f"{p} ranks, each on its own emulated interface")
    if per and all("tx_bytes" in x for x in per):
        sent = sum(x["tx_bytes"] for x in per)
        counted = w["steps"] * p * s["bytes_per_step_sent_per_rank"]
        c.add("the wire carries at least what the code counts", counted > 0 and counted <= sent <= 3.0 * counted,
              {"wire_bytes": sent, "counted_bytes": round(counted), "ratio": round(sent / counted, 3) if counted else None},
              "code-counted bytes of the training steps <= interface bytes <= 3 times as many (evaluations, headers)")
        retr = sum(x.get("tcp_retrans_segs", 0) or 0 for x in per)
        c.add("TCP retransmissions during training", True, retr, "reported, not judged")
    if s.get("cut_edges") == "halo":
        h = s.get("halo") or {}
        c.add("halo rows exchanged", h.get("halo_nodes", 0) > 0 and h.get("bytes_per_step_sent_total", 0) > 0,
              {"halo_nodes": h.get("halo_nodes"), "bytes_per_step": h.get("bytes_per_step_sent_total")},
              "halo nodes and bytes > 0")


# --- faults --------------------------------------------------------------------------------------------------------
def check_slow(c: Checks, out: Path, p: int) -> None:
    fast, slow = jload(out / f"netbench-p{p}.json"), jload(out / f"netbench-p{p}-slow.json")
    if not fast or not slow:
        return missing(c, "one slow link", out / f"netbench-p{p}-slow.json")
    n = 4 << 20

    def median(rec):
        rows = [r for r in rec["results"]["all_reduce"] if r["bytes"] == n]
        return rows[0]["median_s"] if rows else None
    tf, ts = median(fast), median(slow)
    # a ring all-reduce sends 2(p-1)/p of the buffer through every link, the slow one included
    floor = 2 * (p - 1) / p * n * (1538 / 1448) * 8 / 100e6
    c.add("one link at 100 Mbit/s sets the pace of the ring all-reduce", ts is not None and ts >= 0.9 * floor,
          {"one_100mbit_ms": round(ts * 1e3, 1) if ts else None, "its_bytes_at_100mbit_ms": round(floor * 1e3, 1)},
          "at least 90% of the time the slow link needs for the 2(p-1)/p of the 4 MiB buffer that crosses it")
    c.add("slower than with every link at 1 Gbit/s", tf is not None and ts is not None and ts >= 2 * tf,
          {"1gbit_ms": round(tf * 1e3, 1) if tf else None, "ratio": round(ts / tf, 2) if tf and ts else None},
          "at least twice the time")


def check_fault(c: Checks, out: Path, p: int, name: str, limit_s: float) -> None:
    ev = jload(out / f"{name}.json")
    if not ev:
        return missing(c, name, out / f"{name}.json")
    codes = ev.get("exit_codes", [])
    victim = ev.get("victim")
    others = [code for r, code in enumerate(codes) if r != victim]
    c.add("every other rank stops with an error", len(codes) == p and all(code not in (0, 124) for code in others),
          codes, "non-zero exit, not killed by the launcher's time limit (124)")
    after = ev.get("seconds_after_fault")
    c.add("they stop soon after the fault", after is not None and after <= limit_s, after, f"<= {limit_s:.0f} s")
    msgs = ev.get("errors", {})
    c.add("what the ranks reported", True, msgs, "reported, not judged")


def check_delay(c: Checks, out: Path, delay_us: float) -> None:
    rec = jload(out / "delay.json")
    if rec is None:
        why = (out / "delay.skip").read_text().strip() if (out / "delay.skip").exists() else "not run"
        return c.add(f"a fixed delay of {delay_us:.0f} µs per hop", None, why, "needs the kernel's netem qdisc")
    base, slow = jload(out / "ping.json"), rec
    b = base["ping"]["summary"]["median_avg_ms"] if base else None
    d = slow["ping"]["summary"]["median_avg_ms"]
    want = 4 * delay_us / 1000
    ok = b is not None and 0.7 * want <= d - b <= 1.3 * want
    c.add(f"a fixed delay of {delay_us:.0f} µs per hop adds four hops to a round trip", ok,
          {"round_trip_ms": d, "without_ms": b, "added_ms": round(d - b, 3) if b is not None else None},
          f"{want:.2f} ms more, within 30%")


def check_teardown(c: Checks, out: Path) -> None:
    left = re.findall(rf"^{PREFIX}n\d+", sh(["ip", "netns", "list"]), flags=re.M)
    links = [d for d in sh(["ip", "-o", "link", "show"]).split("\n") if re.search(rf": {PREFIX}(v\d+|br)[@:]", d)]
    c.add("nothing of the star is left", not left and not links, {"namespaces": left, "links": len(links)},
          "no nhdp namespace, veth or bridge")


# --- report --------------------------------------------------------------------------------------------------------
def report(out: Path) -> int:
    lines = [json.loads(x) for x in (out / "checks.jsonl").read_text().splitlines() if x.strip()]
    meta = jload(out / "meta.json") or {}
    counts = {k: sum(1 for x in lines if x["result"] == k) for k in ("PASS", "FAIL", "SKIP")}
    md = [f"# Network smoke test", "",
          f"{meta.get('started', '')}, code `{meta.get('code', 'unknown')}`"
          f"{' with uncommitted changes' if meta.get('code_dirty') else ''}, {meta.get('nodes', '?')} emulated nodes, "
          f"{meta.get('cpus', '?')} processors, Linux {meta.get('kernel', '?')}, torch {meta.get('torch', '?')}.", "",
          f"**{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped.**", "",
          "| Step | Check | Result | Found | Criterion |", "|---|---|---|---|---|"]
    for x in lines:
        found = fmt(x["value"]) if not isinstance(x["value"], dict) else ", ".join(f"{k} {fmt(v)}" for k, v in x["value"].items())
        md.append(f"| {x['step']} | {x['check']} | {x['result']} | {found.replace('|', '/')} | {x['criterion']} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "report.json").write_text(json.dumps({"meta": meta, "counts": counts, "checks": lines}, indent=1,
                                                default=str) + "\n")
    print("\n".join(md[:5]))
    return 1 if counts["FAIL"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["star", "ping", "links", "incast", "netbench-p2", "netbench-pN", "replay",
                                     "train-halo", "train-nhdp", "slow-link", "killed-rank", "link-down", "delay",
                                     "teardown", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--delay-us", type=float, default=250.0)
    ap.add_argument("--fault-limit", type=float, default=60.0, help="seconds within which the ranks must stop [60]")
    a = ap.parse_args(argv)
    if a.what == "report":
        return report(a.out)
    c = Checks(a.out, a.what)
    n = a.nodes
    {"star": lambda: check_star(c, a.out, n), "ping": lambda: check_ping(c, a.out, n),
     "links": lambda: check_links(c, a.out, n), "incast": lambda: check_incast(c, a.out, n),
     "netbench-p2": lambda: check_netbench(c, a.out, 2, "netbench-p2"),
     "netbench-pN": lambda: check_netbench(c, a.out, n, f"netbench-p{n}"),
     "replay": lambda: check_netreplay(c, a.out, n),
     "train-halo": lambda: check_training(c, a.out, n, "train-halo"),
     "train-nhdp": lambda: check_training(c, a.out, n, "train-nhdp"),
     "slow-link": lambda: check_slow(c, a.out, n),
     "killed-rank": lambda: check_fault(c, a.out, n, "killed-rank", a.fault_limit),
     "link-down": lambda: check_fault(c, a.out, n, "link-down", a.fault_limit),
     "delay": lambda: check_delay(c, a.out, a.delay_us),
     "teardown": lambda: check_teardown(c, a.out)}[a.what]()
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main())
