"""The checks of the network smoke test (scripts/net_smoke.sh): the records of each step against what a working network,
emulator and code must give, and the report.

    python scripts/net_smoke_check.py links --out runs/net/smoke --nodes 4 --status 0     # one step
    python scripts/net_smoke_check.py report --out runs/net/smoke                         # report.md, report.json
    python scripts/net_smoke_check.py repeat --out runs/net/smoke                         # over run1, run2, ...

Every check appends one line to OUT/checks.jsonl: the step, what is checked, the result, the value found and the
criterion. There are four results:

  PASS, FAIL  a verdict. Every check that gives one can fail, and the ``control-*`` steps show it on a network that is
              broken on purpose: a check that does not catch its fault fails the smoke test;
  SKIP        the machine cannot run the step; the value says why. Not a pass;
  INFO        a value that is reported and not judged. Not a pass either, and not counted as one.

Where the criteria come from:

- **bytes** are exact, without a tolerance. The kernel's record of every TCP connection gives the bytes a rank wrote
  into its connections, each byte once, whatever was sent again (``netcounters.own_tcp``); the rank's own calls and
  gloo's algorithms give the bytes it must write (``netmodel.WireLedger``). The packets that the interface sent are
  compared with the segments of the same connections, which shows whether anything else was on the link;
- **rates** are bounded above by the line, 1448 data bytes per 1538 byte times, and below by what makes the emulation
  usable. A machine that cannot reach the lower bounds is too slow to emulate the links;
- **results** are exact: training over the emulated network must give the same weights, bit for bit, as over the
  loopback interface of the same machine;
- **times** are judged only against a bound that physics or a set time limit gives. With more ranks than processors
  they measure the processors (docs/NETWORK.md, "The emulated star").
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from emulate_star import (BRIDGE, PREFIX, SWITCH, address, existing_nodes, in_ns, inner, leftovers,  # noqa: E402
                          namespaces, outer)

from nhdp_gnn.netmodel import FRAME_OVERHEAD, goodput_bps, segments  # noqa: E402

LINE_MBPS = goodput_bps() / 1e6          # TCP goodput of an ideal 1000BASE-T link, 941.5 Mbit/s
# Packets per peer that an interface may send in a window beyond the segments of its rank's own connections, or miss of
# them: an ARP request and an ARP reply, and at each end of the window one acknowledgement between the two readings.
PACKETS_PER_PEER = 4
STEPS = ("star", "ping", "links", "incast", "netbench-p2", "netbench-pN", "replay", "train-halo", "train-nhdp",
         "slow-link", "killed-rank", "link-down", "delay", "control-half-rate", "control-pulled-cable",
         "control-stray-traffic", "control-dead-job", "teardown")


# What a failure most likely means and what to do about it: (step, beginning of the check, hint), the first that fits
HINTS = [
    ("", "the step runs", "The step's own program failed; its log has the reason."),
    ("", "the record is complete", "The step's own program failed half-way; its log has the reason."),
    ("star", "", "This machine could not build the emulated network. It needs Linux with network namespaces, veth and "
                 "the tbf qdisc; in a container it needs the container's privileged mode."),
    ("ping", "", "Packets between the machine's own network namespaces were lost or late: the machine is very busy, or a "
                 "security program filters new network namespaces."),
    ("links", "TCP with CUBIC", "The kernel used other TCP settings than Ubuntu's defaults; see tcp in star.json."),
    ("links", "no link exceeds", "The shaper does not hold 1 Gbit/s: a defect of the emulator on this kernel."),
    ("links", "", "This machine did not carry 1 Gbit/s on one link: too slow or too busy. Close other programs and run it "
                  "again: ONLY=links ./scripts/net_smoke.sh"),
    ("incast", "", "As for a slow link: close other programs and run it again: ONLY=incast ./scripts/net_smoke.sh. If the "
                   "port carried more than its line, the shaper does not hold the rate."),
    ("netbench-p2", "a small message", "The processors were late: close other programs and run it again."),
    ("netbench-p2", "large messages", "The processors were late: close other programs and run it again."),
    ("", "each rank alone", "Ranks shared a network namespace: a defect of the launcher (scripts/emulate_star.py run)."),
    ("", "every arm", "The replay left out a part of the study: see results/net_traffic and nhdp_gnn/netreplay.py."),
    ("slow-link", "one link at", "Faster than possible: the slow link was not shaped. Slower: the machine was busy."),
    ("slow-link", "the link is back", "The link was left at 100 Mbit/s: a defect of scripts/emulate_star.py link."),
    ("train-", "the run trains", "The training stopped early; the ranks' logs have the reason."),
    ("train-", "every rank ends", "The ranks' models drifted apart: a defect, or a processor that computes differently on "
                                  "different cores."),
    ("train-", "the network changes", "The same training gave another result without the emulated network: a defect, or a "
                                      "library that does not compute the same twice on this machine."),
    ("train-", "bytes per step", "The code sends other bytes than the communication study counted."),
    ("killed-rank", "", "The ranks' logs show what each of them did after the fault."),
    ("link-down", "", "The ranks' logs show what each of them did after the fault."),
    ("delay", "", "The kernel's timers were late, or netem did not delay the packets: run it again."),
    ("control-", "", "The test itself is at fault: a check passed on a network that was broken on purpose."),
    ("teardown", "", "Something of the star is left: sudo NHDP_STAR=nhdps python3 scripts/emulate_star.py down"),
]
BYTE_HINTS = {": to the byte": "A rank sent something that nhdp_gnn/netmodel.py does not count: a PyTorch whose gloo works "
                               "in another way, or a defect.",
              ": nothing else on the links": "Another program sent packets through an emulated node, or a rank sent them "
                                             "outside its own connections."}


def hint(step: str, check: str) -> str:
    for end, text in BYTE_HINTS.items():
        if check.endswith(end):
            return text
    return next((h for s, c, h in HINTS if step.startswith(s) and check.startswith(c)), "")


class Checks:
    def __init__(self, out: Path, step: str):
        self.out, self.step, self.failed = out, step, 0

    def add(self, check: str, ok: bool | None, value, criterion: str, result: str | None = None) -> bool:
        result = result or ("PASS" if ok else "FAIL")
        self.failed += result == "FAIL"
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": self.step, "check": check,
                "result": result, "value": value, "criterion": criterion}
        with open(self.out / "checks.jsonl", "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        print(f"{result} {self.step}: {check}: {show(value)} ({criterion})")
        if result == "FAIL":
            print(f"     what it means: {hint(self.step, check)}")
        return result == "PASS"

    def skip(self, check: str, why: str, criterion: str) -> None:
        self.add(check, None, why, criterion, "SKIP")

    def info(self, what: str, value, note: str = "reported, not judged") -> None:
        self.add(what, None, value, note, "INFO")


def show(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.5g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(show(x) for x in v) + "]"
    if isinstance(v, dict):
        return ", ".join(f"{k.replace('_', ' ')} {show(x)}" for k, x in v.items())
    return str(v)


def jload(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def last_words(path: Path | None) -> str:
    """The last line of a step's log that names an error, else its last line."""
    try:
        lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    except (OSError, AttributeError):
        return "no log"
    hits = [x for x in lines if re.search(r"\w*(?:Error|Exception)\b\s*:|not found|failed|could not", x)]
    return (hits or lines or ["the log is empty"])[-1][:300]


# --- exact accounting ----------------------------------------------------------------------------------------------
def check_windows(c: Checks, what: str, sets: list[tuple[str, list[dict | None]]]) -> None:
    """Two verdicts over every (label, windows) pair, ``windows`` holding one ``WireLedger.window`` per rank: each rank
    wrote exactly the bytes its calls must send, and each interface sent its rank's segments and nothing else."""
    megabytes, resent, off, other, blind = 0.0, 0, [], [], []
    largest = 0
    for label, windows in sets:
        if not windows or any(w is None or None in (w["expected_bytes"], w["written_bytes"], w["segments"],
                                                    w["interface_packets"]) for w in windows):
            blind.append(label)
            continue
        megabytes += sum(w["expected_bytes"] for w in windows) / 1e6
        resent += sum(w["resent_segments"] for w in windows)
        diff = [w["written_bytes"] - w["expected_bytes"] for w in windows]
        extra = [w["interface_packets"] - w["segments"] for w in windows]
        largest = max(largest, *map(abs, extra))
        if any(diff):
            off.append([label, diff])
        if any(abs(x) > PACKETS_PER_PEER * (len(windows) - 1) for x in extra):
            other.append([label, extra])
    counted = len(sets) - len(blind)
    value = {"windows": counted, "megabytes": round(megabytes, 3), "bytes_off": off[:5] or 0}
    if blind:
        value["not_counted"] = blind[:5]
    c.add(f"{what}: to the byte", counted > 0 and not off and not blind, value,
          "every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls")
    c.add(f"{what}: nothing else on the links", counted > 0 and not other and not blind,
          {"largest_difference_packets": largest, "resent_segments": resent, **({"other_traffic": other[:5]} if other else {})},
          f"packets each interface sent = its rank's own TCP segments, within {PACKETS_PER_PEER} per peer (address "
          f"resolution, acknowledgements between the two readings)")


# --- the star ------------------------------------------------------------------------------------------------------
def shaped(node: int | None, dev: str, mbit: int) -> bool:
    """Is ``dev`` shaped to ``mbit`` Mbit/s by a token bucket that adds 24 bytes to every frame?"""
    text = sh(in_ns(node, ["tc", "-d", "qdisc", "show", "dev", dev]))
    m = re.search(r"\brate (\d+(?:\.\d+)?)([KMG]?)bit\b", text)
    rate = float(m.group(1)) * {"": 1e-6, "K": 1e-3, "M": 1.0, "G": 1e3}[m.group(2)] if m else None
    return "qdisc tbf" in text and "overhead 24" in text and rate == mbit


def check_star(c: Checks, a) -> None:
    n, nodes = a.nodes, existing_nodes()
    c.add("one network namespace per node and one for the switch", nodes == list(range(n)) and SWITCH in namespaces(),
          {"nodes": nodes, "switch": SWITCH in namespaces()}, f"nodes 0 to {n - 1}, the switch")
    c.add("nothing of the star in the machine's own network", not leftovers(), leftovers() or "no interface",
          "every interface of the star is inside its own namespaces")
    found = []
    for i in range(n):
        m = re.search(r"inet (\S+)", sh(in_ns(i, ["ip", "-4", "-o", "addr", "show", "dev", inner(i)])))
        found.append(m.group(1) if m else None)
    c.add("addresses of the plan", found == [f"{address(i)}/24" for i in range(n)], found,
          "node i at 192.168.100.(11+i)/24")
    ends = [(node, dev) for i in range(n) for node, dev in ((None, outer(i)), (i, inner(i)))]
    bad = [dev for node, dev in ends if not shaped(node, dev, 1000)]
    c.add("both directions of every link shaped to 1 Gbit/s Ethernet", not bad, bad or f"{len(ends)} of {len(ends)}",
          "token bucket at 1 Gbit/s, 24 bytes of framing added to every frame")
    left, seen = [], 0
    for node, dev in ends:
        text = sh(in_ns(node, ["ethtool", "-k", dev]))
        for k in ("tcp-segmentation-offload", "generic-segmentation-offload", "generic-receive-offload"):
            seen += 1
            if not re.search(rf"^{k}: off", text, flags=re.M):
                left.append(f"{dev} {k}")
    c.add("segmentation and receive offloads off on every link", not left, left or f"{seen} of {seen} settings",
          "one packet in the counters is one packet on the wire")
    up = len(re.findall(r"state UP", sh(in_ns(None, ["ip", "-o", "link", "show", "master", BRIDGE]))))
    c.add("every link connected to the switch", up == n, up, f"{n} ports up")


# --- net_matrix ----------------------------------------------------------------------------------------------------
def check_ping(c: Checks, a) -> None:
    ping, pairs = a.rec["ping"], a.nodes * (a.nodes - 1) // 2
    answered = sum(1 for p in ping["pairs"] if p.get("received") == ping["count"])
    c.add("every pair answers every ping", answered == pairs,
          {"pairs": answered, "of": pairs, "pings_each": ping["count"]}, "all pairs, no loss")
    ms = ping["summary"]["median_avg_ms"]
    c.add("round trip", ms is not None and ms < 1.0, ms, "median over the pairs below 1 ms")


def check_links(c: Checks, a) -> None:
    flows = a.rec["pairs"]["flows"]
    v = [round(f["received_bps"] / 1e6, 1) for f in flows if f.get("received_bps")]
    c.add("every link alone carries 1 Gbit/s Ethernet's goodput", len(v) == a.nodes and min(v) >= 0.95 * LINE_MBPS, v,
          f"{a.nodes} links, each at least 95% of {LINE_MBPS:.1f} Mbit/s")
    c.add("no link exceeds it", bool(v) and max(v) <= 1.002 * LINE_MBPS, max(v) if v else None,
          f"at most {LINE_MBPS:.1f} Mbit/s (+0.2% for the clock): the shaper holds the rate")
    used, mss = sorted({str(f.get("congestion")) for f in flows}), sorted({str(f.get("mss")) for f in flows})
    c.add("TCP with CUBIC and 1448 data bytes per packet", used == ["cubic"] and mss == ["1448"],
          {"congestion_control": used, "data_per_packet": mss}, "Ubuntu's defaults on Ethernet")


def check_incast(c: Checks, a) -> None:
    i, senders = a.rec["incast"], a.nodes - 1
    s, flows, late = i["summary"], i["flows"], i["start_spread_ms"]
    c.add("every sender sends during the whole count", s.get("basis") == "receiver window" and len(flows) == senders
          and late is not None and late < 1e3 * i["omit_s"],
          {"senders": len(flows), "counted_by": s.get("basis"), "started_within_ms": late},
          f"{senders} senders, counted by the receiver, all started within the {i['omit_s']} s that are left out")
    c.add("the receiving port carries no more than its line", s["sum_mbps"] <= 1.005 * LINE_MBPS, s["sum_mbps"],
          f"at most {LINE_MBPS:.1f} Mbit/s (+0.5% for the moments of the two readings)")
    c.add("the receiving port stays full", s["sum_mbps"] >= 0.95 * LINE_MBPS, s["sum_mbps"],
          f"at least 95% of {LINE_MBPS:.1f} Mbit/s")
    fair = LINE_MBPS / senders
    c.add("no sender starves", s["min_mbps"] >= 0.1 * fair, s["min_mbps"],
          f"every sender gets at least a tenth of its fair share of {fair:.1f} Mbit/s")
    c.info("how evenly the senders share the port (Jain's index)", s["jain_index"],
           "reported, not judged: within a few seconds TCP flows need not share evenly")
    c.info("segments the senders resent", s["retransmits"])


# --- nhdp_gnn.netbench and netreplay -------------------------------------------------------------------------------
def bench_windows(rec: dict) -> list:
    return [(f"{op} {r['bytes']} B", r["wire"].get("window")) for op, rows in rec["results"].items() for r in rows]


def check_netbench(c: Checks, a) -> None:
    rec, p = a.rec, a.rec["world_size"]
    c.add("each rank alone on its node", rec.get("ranks_per_counter_group") == 1, rec.get("ranks_per_counter_group"),
          "one rank per set of counters")
    check_windows(c, ", ".join(op.replace("_", "-") for op in rec["results"]), bench_windows(rec))
    fit = (rec.get("fit", {}).get("pingpong") or {}).get("asymptotic")
    if p == 2 and fit:
        ping, links = jload(a.out / "ping.json"), jload(a.out / "links.json")
        us, mbps = fit["a_s"] * 1e6, fit["rate_bytes_per_s"] * 8e-6
        floor = ping["ping"]["summary"]["min_ms"] * 500 if ping else 0.0
        c.add("a small message takes at least half a ping, and less than 2 ms", floor <= us <= 2000,
              {"message_us": us, "half_the_shortest_ping_us": floor}, "start-up of the ping-pong, one way")
        slowest = min(f["received_bps"] / 1e6 for f in links["pairs"]["flows"]) if links else LINE_MBPS
        c.add("large messages move at the link's rate", 0.9 * slowest <= mbps <= 1.01 * LINE_MBPS,
              {"ping_pong_mbps": mbps, "slowest_link_mbps": slowest},
              f"at least 90% of what one connection reached alone, at most {LINE_MBPS:.1f} Mbit/s (+1% for the fit)")


def check_replay(c: Checks, a) -> None:
    arms = a.rec["arms"]
    names = {x["name"] for x in arms}
    splits = [k.split("/") for k in study()["graphs"]["cora"]["splits"]]
    cuts = {method for method, p, _ in splits if p == str(a.nodes)}          # halos were counted for some p only
    want = {f"cora/{m}-drop" for m in ("gcn", "gat", "gcnii", "nhdp")} | {"stage-b/separate", "stage-b/packed"} \
        | {f"cora/{m}-halo/{s}" for m in ("gcn", "gat", "gcnii") for s in cuts}
    c.add("every arm of the communication study replayed", want == names,
          {"arms": len(names), "missing": sorted(want - names)},
          f"the {len(want)} arms that results/net_traffic holds for Cora on {a.nodes} ranks and for stage B")
    check_windows(c, "gradients, halos and stage B",
                  [(f"{x['name']} {phase}", w.get("window")) for x in arms for phase, w in x["wire"].items()])
    ratio = {}
    for x in arms:
        if x["name"].startswith("stage-b"):
            w = next(iter(x["wire"].values()))
            ratio[x["name"].split("/")[1]] = round(sum(w["tx_bytes_per_rank"]) / sum(w["payload_per_rank"]), 3)
    c.info("stage B: wire bytes per byte of data, five all-reduces or one packed", ratio)


def study() -> dict:
    """The bytes per training step that the communication study counted (docs/NETWORK.md, "Who sends what to whom")."""
    return json.loads((ROOT / "results" / "net_traffic" / "traffic.json").read_text())


# --- nhdp_gnn.distributed ------------------------------------------------------------------------------------------
def study_traffic(rec: dict) -> dict | None:
    """Bytes per training step that results/net_traffic/traffic.json counts for this run's configuration, or None when
    it holds no such run."""
    cfg = rec["config"]
    g = study()["graphs"].get(cfg["dataset"])
    if not g:
        return None
    model = g["models"].get(cfg["model"])
    split = g["splits"].get(f"{cfg['partition']}/{rec['world_size']}/{cfg['seed']}")
    if not model or not split or (model["hidden"], model["depth"]) != (cfg["hidden"], cfg["depth"]):
        return None
    out = {"gradient": sum(model["bucket_bytes"])}
    if cfg["cut_edges"] == "halo":
        out["halo"] = 2 * (model["depth"] - 1) * 4 * model["hidden"] * sum(map(sum, split["rows"]))
    return out


def check_training(c: Checks, a) -> None:
    rec, w, ref = a.rec, a.rec["systems"]["wire"], a.reference
    per, epochs = w["per_rank"], rec["config"]["epochs"]
    c.add("the run trains to its last epoch on every node", rec["epochs_run"] == epochs and len(per) == a.nodes
          and str(w["interface"]).startswith(f"{PREFIX}e") and w["ranks_per_counter_group"] == 1,
          {"epochs": rec["epochs_run"], "ranks": len(per), "interface": w["interface"]},
          f"{epochs} epochs, {a.nodes} ranks, each on its own emulated node")
    check_windows(c, "all traffic of the run (stages A and B, training, evaluations)",
                  [("stages A and B", [x["window"] for x in w["stages_per_rank"]]),
                   ("training and evaluations", [x["window"] for x in per])])
    c.add("every rank ends with the same model", rec["parameters"]["equal_on_every_rank"] is True,
          rec["parameters"]["equal_on_every_rank"], "SHA-256 of the parameters equal on every rank")
    if ref is None:
        c.add("the network changes nothing in the result", False, "no record of the run over loopback", "bit for bit")
    else:
        same = {k: rec[k] == ref[k] for k in ("parameters", "curves", "val", "test", "best_epoch")}
        c.add("the network changes nothing in the result", all(same.values()),
              {"parameters_sha256": rec["parameters"]["sha256"][:12], "over_loopback": ref["parameters"]["sha256"][:12],
               "equal": same}, "weights, validation curve and scores equal, bit for bit, to the run over loopback")
    want = study_traffic(rec)
    if want is None:
        c.skip("bytes per step as counted for the study", "results/net_traffic holds no run of this configuration",
               "equal to results/net_traffic")
    else:
        got = {"gradient": round(rec["systems"]["bytes_per_step_payload"])}
        if "halo" in want:
            got["halo"] = round(rec["systems"]["halo"]["bytes_per_step_sent_total"])
        c.add("bytes per step as counted for the study", got == want, {"run": got, "study": want},
              "equal to results/net_traffic")
    c.info("test score after these few epochs", rec["test"])


# --- faults --------------------------------------------------------------------------------------------------------
def check_slow(c: Checks, a) -> None:
    p, n = a.nodes, 4 << 20
    row = next(r for r in a.rec["results"]["all_reduce"] if r["bytes"] == n)
    # a ring all-reduce sends 2(p-1)/p of the buffer over every link, the slow one included
    sent = 2 * (p - 1) * (n // p)
    floor = 8 * (sent + segments(sent) * FRAME_OVERHEAD) / 100e6
    c.add("one link at 100 Mbit/s sets the pace of the ring all-reduce", 0.98 * floor <= row["median_s"] <= 1.3 * floor,
          {"measured_ms": row["median_s"] * 1e3, "least_possible_ms": floor * 1e3},
          "between 98% and 130% of the time that link needs for its share of the 4 MiB")
    check_windows(c, "all-reduce over the slow link", bench_windows(a.rec))
    back = [shaped(node, dev, 1000) for node, dev in ((None, outer(1)), (1, inner(1)))]
    c.add("the link is back at 1 Gbit/s", all(back), back, "both directions")


def gist(line: str) -> str:
    """The cause in a rank's last error line, without gloo's file names and advice."""
    return re.split(r"\. This is typically|\. This may", re.split(r"\.cc:\d+\] ", line)[-1])[0] or "none, it was killed"


def check_fault(c: Checks, a) -> None:
    ev = a.rec
    if not c.add("struck while the training was at work", ev["struck"] is True and ev["victim_link_mb_per_s_at_fault"] > 0,
                 {"action": ev["action"], "link_carried_mb": ev["victim_link_mb_before_fault"],
                  "mb_per_s_at_the_fault": ev["victim_link_mb_per_s_at_fault"]},
                 "the struck node's link carried traffic during the second before the fault"):
        return                                                        # without a fault the rest would show nothing
    world, victim, codes = ev["world"], ev["victim"], ev["exit_codes"] or [None] * ev["world"]
    after = ev["stopped_after_fault_s"] or [None] * world
    kinds = [ev["errors"][str(r)]["kind"] for r in range(world)]
    others = [r for r in range(world) if r != victim]
    if ev["fault"] == "kill":
        c.add("every other rank notices and stops with an error", codes[victim] == -9
              and all(codes[r] == 1 and kinds[r] == "connection closed" for r in others),
              {"exit_codes": codes, "errors": kinds}, "exit code 1 with a closed connection; the killed rank -9")
        times = [after[r] for r in others]
        c.add("they stop at once", None not in times and max(times) <= 10, times, "within 10 s of the fault")
    else:
        limit = a.time_limit
        c.add("every rank notices and stops with an error", all(x == 1 for x in codes) and kinds[victim] == "time limit"
              and any(kinds[r] == "time limit" for r in others)
              and all(kinds[r] in ("time limit", "connection closed") for r in others),
              {"exit_codes": codes, "errors": kinds},
              "exit code 1; the cut-off rank and at least one other by the time limit, the rest when that one stops")
        c.add("they stop when the time limit runs out", None not in after and limit - 2 <= min(after)
              and max(after) <= limit + 15, after, f"{limit - 2:g} to {limit + 15:g} s after the fault, limit {limit:g} s")
        c.add("the node is back when its cable is", ev["answers_again_after_s"] is not None, ev["answers_again_after_s"],
              "answers a ping within 15 s")
    c.info("the words each rank stopped with, as it should", {f"rank {r}": gist(ev["errors"][str(r)]["line"])
                                                              for r in range(world)})


def check_delay(c: Checks, a) -> None:
    want = 4 * a.delay_us / 1000
    name = f"a delay of {a.delay_us:.0f} µs per hop adds four hops to a round trip"
    if (a.out / "delay.skip").exists():
        return c.skip(name, (a.out / "delay.skip").read_text().strip(), "needs the kernel's netem qdisc")
    base = jload(a.out / "ping.json")
    b, d = base["ping"]["summary"]["median_avg_ms"] if base else None, a.rec["ping"]["summary"]["median_avg_ms"]
    c.add(name, b is not None and d is not None and 0.99 * want <= d - b <= 1.35 * want,
          {"round_trip_ms": d, "without_ms": b, "added_ms": round(d - b, 3) if None not in (b, d) else None},
          f"{want:.2f} ms more, not less, and at most 35% above it (the kernel's timers)")


# --- controls: the checks must catch a network that is broken on purpose -------------------------------------------
CONTROLS = {
    "control-half-rate": ("links", "every link alone carries 1 Gbit/s Ethernet's goodput", "one link at 500 Mbit/s"),
    "control-pulled-cable": ("ping", "every pair answers every ping", "one cable pulled"),
    "control-stray-traffic": ("netbench-p2", "all-reduce: nothing else on the links", "another program sends on node 0"),
    "control-dead-job": ("killed-rank", "struck while the training was at work", "a job that dies before it starts"),
}


def check_control(c: Checks, a) -> None:
    step, check, broken = CONTROLS[a.what]
    path = a.out / "controls" / a.what / "checks.jsonl"
    seen = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    hit = [x for x in seen if x["step"] == step and x["check"].startswith(check)]
    found = hit[-1]["value"] if hit else "the check did not run"
    if isinstance(found, dict) and "other_traffic" in found:
        found = {"other_traffic": found["other_traffic"][:1]}
    noticed = bool(hit) and hit[-1]["result"] == "FAIL"
    c.add(f"{broken}: noticed", noticed, {"noticed": noticed, "found": found},
          f"the check \u201c{check}\u201d of {step} must not pass on this network")


def check_teardown(c: Checks, a) -> None:
    left = [n for n in namespaces() if n == SWITCH or re.fullmatch(rf"{PREFIX}n\d+", n)]
    c.add("nothing of the star is left", not left and not leftovers(), {"namespaces": left, "interfaces": leftovers()},
          "no namespace and no interface")
    pids = [p.name for p in Path("/tmp").glob(f"{PREFIX}-iperf3-*.pid")]
    c.add("no measuring program is left", not pids, pids or "none", "every iperf3 server stopped")


# --- report --------------------------------------------------------------------------------------------------------
def counts_of(lines: list[dict]) -> dict:
    return {k: sum(1 for x in lines if x["result"] == k) for k in ("PASS", "FAIL", "SKIP", "INFO")}


def headline(n: dict) -> str:
    return (f"**{n['PASS'] + n['FAIL']} checks: {n['PASS']} passed, {n['FAIL']} failed.** {n['SKIP']} skipped; "
            f"{n['INFO']} values reported without a verdict.")


def cell(x) -> str:
    return show(x).replace("|", "/").replace("\n", " ")


def report(out: Path) -> int:
    path = out / "checks.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    meta, n = jload(out / "meta.json") or {}, counts_of(lines)
    md = ["# Network smoke test", "",
          f"{meta.get('started', '')}, code `{meta.get('code', 'unknown')}`"
          f"{' with uncommitted changes' if meta.get('code_dirty') else ''}, {meta.get('nodes', '?')} emulated nodes, "
          f"{meta.get('cpus', '?')} processors, Linux {meta.get('kernel', '?')}, Python {meta.get('python', '?')}, torch "
          f"{meta.get('torch', '?')}, PyTorch Geometric {meta.get('pyg', '?')}.", "", headline(n), ""]
    bad = [x for x in lines if x["result"] == "FAIL"]
    if bad:
        md += ["Failed:", ""]
        for x in bad:
            md += [f"- **{x['step']}**, {x['check']}: {cell(x['value'])} (must be: {x['criterion']})",
                   f"  {hint(x['step'], x['check'])}"]
        md += [""]
    table = ["| Step | Check | Result | Found | Criterion |", "|---|---|---|---|---|"]
    table += [f"| {x['step']} | {cell(x['check'])} | {x['result']} | {cell(x['value'])} | {cell(x['criterion'])} |"
              for x in lines]
    (out / "report.md").write_text("\n".join(md + table) + "\n")
    (out / "report.json").write_text(json.dumps({"meta": meta, "counts": n, "checks": lines}, indent=1, default=str)
                                     + "\n")
    print("\n".join(md[2:]).strip())
    return 1 if n["FAIL"] or not n["PASS"] else 0


def numbers(v, key: str = "") -> dict:
    """The numbers in a check's value, by name, for the range over repeated runs."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return {}
    if isinstance(v, (int, float)):
        return {key: [v]}
    out: dict = {}
    for k, x in (v.items() if isinstance(v, dict) else [("", x) for x in v]):
        for name, xs in numbers(x, f"{key} {k}".strip().replace("_", " ")).items():
            out.setdefault(name, []).extend(xs)
    return out


def repeat(out: Path) -> int:
    """repeat.md and repeat.json: every check over the runs OUT/run<k>: how often it passed and the range it found; the
    JSON file holds the value of every single run."""
    paths = sorted(out.glob("run*/report.json"), key=lambda p: int(re.sub(r"\D", "", p.parent.name) or 0))
    reps, rows = [json.loads(p.read_text()) for p in paths], {}
    for r in reps:
        for x in r["checks"]:
            row = rows.setdefault((x["step"], x["check"]),
                                  {"results": [], "values": [], "numbers": {}, "criterion": x["criterion"]})
            row["results"].append(x["result"])
            row["values"].append(x["value"])
            for k, v in numbers(x["value"]).items():
                row["numbers"].setdefault(k, []).extend(v)
    total = {k: sum(r["counts"][k] for r in reps) for k in ("PASS", "FAIL", "SKIP", "INFO")}
    md = [f"# Network smoke test, {len(reps)} runs", "",
          f"Code `{reps[0]['meta'].get('code') if reps else '?'}`. {headline(total)}", "",
          "| Step | Check | Passed | Range found |", "|---|---|---|---|"]
    table = []
    for (step, check), row in rows.items():
        judged = [x for x in row["results"] if x in ("PASS", "FAIL")]
        span = "; ".join(f"{k} " * bool(k) + (show(min(v)) if min(v) == max(v) else f"{show(min(v))} to {show(max(v))}")
                         for k, v in row["numbers"].items())
        passed = f"{judged.count('PASS')} of {len(judged)}" if judged else "/".join(sorted(set(row["results"])))
        md.append(f"| {step} | {cell(check)} | {passed} | {cell(span)} |")
        table.append({"step": step, "check": check, "criterion": row["criterion"], "results": row["results"],
                      "values": row["values"]})
    (out / "repeat.md").write_text("\n".join(md) + "\n")
    (out / "repeat.json").write_text(json.dumps({"runs": len(reps), "meta": [r["meta"] for r in reps],
                                                 "counts": [r["counts"] for r in reps], "checks": table}, indent=1) + "\n")
    print(f"{len(reps)} runs. {headline(total)}")
    return 1 if total["FAIL"] or not reps else 0


# --- one step ------------------------------------------------------------------------------------------------------
RECORD = {"ping": "ping.json", "links": "links.json", "incast": "incast.json", "netbench-p2": "netbench-p2.json",
          "netbench-pN": "netbench-p{n}.json", "replay": "replay-p{n}.json", "train-halo": "train-halo",
          "train-nhdp": "train-nhdp", "slow-link": "slow-link.json", "killed-rank": "killed-rank.json",
          "link-down": "link-down.json", "delay": "delay.json"}
CHECK = {"star": check_star, "ping": check_ping, "links": check_links, "incast": check_incast,
         "netbench-p2": check_netbench, "netbench-pN": check_netbench, "replay": check_replay,
         "train-halo": check_training, "train-nhdp": check_training, "slow-link": check_slow,
         "killed-rank": check_fault, "link-down": check_fault, "delay": check_delay, "teardown": check_teardown,
         **{k: check_control for k in CONTROLS}}


def run_record(folder: Path) -> dict | None:
    """The one result file that a training run leaves in its folder."""
    files = sorted(folder.glob("*.json"))
    return jload(files[0]) if len(files) == 1 else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=[*STEPS, "report", "repeat"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--status", type=int, default=0, help="exit status of the step's command")
    ap.add_argument("--log", type=Path, help="the step's error log, quoted when its command failed")
    ap.add_argument("--delay-us", type=float, default=250.0)
    ap.add_argument("--time-limit", type=float, default=30.0, help="gloo's time limit in the fault steps, seconds [30]")
    a = ap.parse_args(argv)
    if a.what == "report":
        return report(a.out)
    if a.what == "repeat":
        return repeat(a.out)
    c = Checks(a.out, a.what)
    a.rec = a.reference = None
    skipped = a.what == "delay" and (a.out / "delay.skip").exists()
    if a.what in RECORD and not skipped:
        path, training = a.out / RECORD[a.what].format(n=a.nodes), a.what.startswith("train")
        a.rec = run_record(path) if training else jload(path)
        a.reference = run_record(a.out / f"{a.what}-loopback") if training else None
        # the fault injector ends with 1 when it could not strike; its record says so and is judged below
        judged_by_record = a.what in ("killed-rank", "link-down") and a.rec is not None
        if a.rec is None or (a.status != 0 and not judged_by_record):
            c.add("the step runs and leaves its record", False,
                  f"exit status {a.status}, {'no record' if a.rec is None else 'a record'}: {last_words(a.log)}",
                  "exit status 0 and a complete record")
            return 1
    elif a.status != 0:
        c.add("the step runs", False, f"exit status {a.status}: {last_words(a.log)}", "exit status 0")
        return 1
    try:
        CHECK[a.what](c, a)
    except (KeyError, IndexError, TypeError, ValueError, StopIteration) as exc:   # a record without what a check needs
        c.add("the record is complete", False, f"{type(exc).__name__}: {exc}", "every value the checks need")
    return 1 if c.failed else 0


if __name__ == "__main__":
    os.environ["PATH"] = os.environ.get("PATH", "") + ":/usr/sbin:/sbin"
    sys.exit(main())
