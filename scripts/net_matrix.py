"""Measure the cluster's network pair by pair and under load: round-trip times, TCP throughput between pairs, all
links at once, and many senders into one receiver.

    python scripts/net_matrix.py --hosts hosts.txt --out runs/net/matrix.json          # the cluster, over ssh
    sudo python scripts/net_matrix.py --emulated 14 --out runs/net/emulated/matrix.json  # scripts/emulate_star.py

Tests (``--tests``, all by default):

  ping    round-trip time between every pair of nodes (``ping -c 20``): minimum, mean, maximum, deviation, loss
  pairs   TCP throughput of one connection, ``iperf3`` for ``--seconds`` seconds, from every node to the next one
          in rank order (``--pairs ring``) or between every ordered pair (``--pairs all``), one pair at a time:
          what one link carries when nothing else runs
  ring    every node sends to the next one at the same time, as the ring all-reduce does: each link carries one
          flow per direction, so with a switch that forwards all its ports at line rate every flow keeps the
          single-pair rate; less means the switch (or the emulator) cannot carry the load
  incast  every other node sends to node ``--incast-to`` (0) at the same time, one connection each, as when many
          ranks send their halo rows to one rank: the receiving port is shared, so each flow gets about 1/(N-1)
          of it, and when the switch's buffer for that port overflows, TCP retransmits
          (Phanishayee et al., FAST 2008, measured throughput collapse in this pattern)

In ``ring`` and ``incast`` every client waits on its node until one common moment and then starts iperf3, which
leaves out its first ``--omit`` second(s) (connection set-up and slow start); the record keeps when each one started
(``start_offset_ms``, ``start_spread_ms``). A flow can still start late, when its handshake waits for a lost SYN
(one second or more). So every receiving node also reads, with ``ss``, how many data bytes its TCP stack has
received on each test port at two moments, the start and the end of the measured seconds, and the summaries use
these counts (``window_bps``): every flow is then measured over the same window, on the receiver, and the rates of
the flows into one port add up to at most what the port carried. iperf3's own figures stay in every row
(``received_bps``). Over ssh the moments are read from each node's clock, so the nodes' clocks should be
synchronized by an NTP client, which Ubuntu runs by default.

The record (``--out``) names nodes by their index in the host list only: no host names and no addresses, unless
``--record-addresses``. It holds the raw values and, per test, a summary. Throughput is the receiver's count of data
bytes per second (iperf3's ``sum_received``), the TCP goodput, which on a 1 Gbit/s link with 1500-byte packets and
TCP timestamps cannot exceed 941.5 Mbit/s (``nhdp_gnn.netmodel.goodput_bps``).

Needs ``ping`` and ``iperf3`` on every node; over ssh, password-less ssh from this machine to every host. iperf3
servers are started in the background on the nodes that receive, with a pid file under /tmp, and stopped at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

# ip, tc and ethtool live in /usr/sbin, which a shell that is not a login shell may leave out of PATH
_path = os.environ.get("PATH", "").split(os.pathsep)
os.environ["PATH"] = os.pathsep.join(_path + [d for d in ("/usr/sbin", "/sbin") if d not in _path])

sys.path.insert(0, str(Path(__file__).resolve().parent))      # emulate_star, for the emulated addresses
PORT0 = 5301


# --- parsing (pure functions, tested) ----------------------------------------------------------------------------
def parse_ping(text: str) -> dict:
    """The summary lines of iputils ping: transmitted, received, loss and rtt min/avg/max/mdev in milliseconds."""
    out: dict = {}
    m = re.search(r"(\d+) packets transmitted, (\d+) (?:packets )?received.*?([\d.]+)% packet loss", text)
    if m:
        out.update(transmitted=int(m.group(1)), received=int(m.group(2)), loss_pct=float(m.group(3)))
    m = re.search(r"(?:rtt|round-trip) min/avg/max/(?:mdev|stddev) = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", text)
    if m:
        out.update(zip(("min_ms", "avg_ms", "max_ms", "mdev_ms"), map(float, m.groups())))
    return out


def parse_iperf3(text: str) -> dict:
    """Goodput and retransmissions of one iperf3 client run (``-J`` output)."""
    try:
        d = json.loads(text)
    except ValueError:
        return {"error": "no JSON from iperf3"}
    if "error" in d and "end" not in d:
        return {"error": str(d["error"])}
    end = d.get("end", {})
    recv, sent = end.get("sum_received", {}), end.get("sum_sent", {})
    start = d.get("start", {})
    return {"received_bps": recv.get("bits_per_second"), "sent_bps": sent.get("bits_per_second"),
            "received_bytes": recv.get("bytes"), "seconds": recv.get("seconds"),
            "retransmits": sent.get("retransmits"), "mss": start.get("tcp_mss_default"),
            "congestion": end.get("sender_tcp_congestion"), "error": d.get("error")}


def summarize_bps(values) -> dict:
    v = sorted(x for x in values if isinstance(x, (int, float)))
    if not v:
        return {}
    return {"n": len(v), "min_mbps": v[0] / 1e6, "median_mbps": v[len(v) // 2] / 1e6, "max_mbps": v[-1] / 1e6,
            "sum_mbps": sum(v) / 1e6}


# --- running commands on nodes -----------------------------------------------------------------------------------
class Nodes:
    """Where node i is and how to run a shell command on it."""

    def __init__(self, hosts: list[str] | None = None, emulated: int = 0, ssh_opts: str = "-o BatchMode=yes"):
        self.hosts, self.emulated, self.ssh_opts = hosts or [], emulated, shlex.split(ssh_opts)
        self.n = emulated if emulated else len(self.hosts)

    def address(self, i: int) -> str:
        if self.emulated:
            from emulate_star import address        # the same plan as the emulator

            return address(i)
        return self.hosts[i]

    def argv(self, i: int, cmd: str) -> list[str]:
        cmd = f"export LC_ALL=C; {cmd}"             # numbers with a point and English messages, whatever the node's locale
        if self.emulated:
            from emulate_star import in_ns

            return in_ns(i, ["sh", "-c", cmd])
        return ["ssh", *self.ssh_opts, self.hosts[i], cmd]

    def run(self, i: int, cmd: str, timeout: float = 120) -> subprocess.CompletedProcess:
        return subprocess.run(self.argv(i, cmd), capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)

    def start(self, i: int, cmd: str) -> subprocess.Popen:
        return subprocess.Popen(self.argv(i, cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                stdin=subprocess.DEVNULL)


def _pidfile(node: int, port: int) -> str:
    star = os.environ.get("NHDP_STAR") or "nhdp"      # the star and the node in the name: emulated nodes share one /tmp
    return f"/tmp/{star}-iperf3-n{node}-{port}.pid"


def start_servers(nodes: Nodes, node: int, ports: list[int]) -> None:
    for port in ports:
        nodes.run(node, f"iperf3 -s -D -p {port} -I {_pidfile(node, port)}")
    time.sleep(0.5)


def stop_servers(nodes: Nodes, node: int, ports: list[int]) -> None:
    for port in ports:
        f = _pidfile(node, port)
        nodes.run(node, f"test -f {f} && kill $(cat {f}); rm -f {f}", timeout=30)


# Waits until the moment in argv[1] (seconds since the epoch, the node's clock), writes when it starts to stderr and
# replaces itself with the command in argv[2:].
_START_AT = ("import os,sys,time;t=float(sys.argv[1]);time.sleep(max(0.0,t-time.time()));"
             "sys.stderr.write('started %.6f\\n'%time.time());sys.stderr.flush();os.execvp(sys.argv[2],sys.argv[2:])")


def client_cmd(addr: str, port: int, seconds: float, omit: int = 0, start_at: float | None = None) -> str:
    cmd = f"iperf3 -c {shlex.quote(addr)} -p {port} -t {seconds} -J" + (f" -O {omit}" if omit else "")
    if start_at is None:
        return cmd
    return f"python3 -c {shlex.quote(_START_AT)} {start_at:.6f} {cmd}"


# Runs on a receiving node: at the moments argv[1] and argv[2] it adds up ``bytes_received`` of the established TCP
# connections whose local port is in argv[3] (comma-separated), per port, and prints the differences as JSON.
_WINDOW = r"""
import json, re, subprocess, sys, time
t1, t2 = float(sys.argv[1]), float(sys.argv[2])
ports = {int(p) for p in sys.argv[3].split(",")}
def snap():
    before = time.time()
    out = subprocess.run(["ss", "-Htin", "state", "established"], capture_output=True, text=True).stdout
    read_at = (before + time.time()) / 2
    got, port = {}, None
    for line in out.splitlines():
        if line[:1] not in (" ", "\t"):
            f = line.split()
            port = None
            if len(f) >= 4 and ":" in f[2]:
                lp = f[2].rsplit(":", 1)[1]
                port = int(lp) if lp.isdigit() and int(lp) in ports else None
        elif port is not None:
            m = re.search(r"bytes_received:(\d+)", line)
            if m:
                got[port] = got.get(port, 0) + int(m.group(1))
    return got, read_at
time.sleep(max(0.0, t1 - time.time())); a, s1 = snap()
time.sleep(max(0.0, t2 - time.time())); b, s2 = snap()
print(json.dumps({"t1": s1, "t2": s2, "bytes": {str(p): b.get(p, 0) - a.get(p, 0) for p in sorted(ports)}}))
"""


def window_cmd(t1: float, t2: float, ports: list[int]) -> str:
    return f"python3 -c {shlex.quote(_WINDOW)} {t1:.6f} {t2:.6f} {','.join(map(str, ports))}"


def jain_index(values) -> float | None:
    """Jain's fairness index (sum x)^2 / (n sum x^2): 1 when all flows get the same, 1/n when one gets everything."""
    v = [float(x) for x in values if isinstance(x, (int, float))]
    return sum(v) ** 2 / (len(v) * sum(x * x for x in v)) if v and any(v) else None


def code_state() -> dict:
    """Git commit of this checkout and whether this tool or the emulator differ from it."""
    here = Path(__file__).resolve().parent

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no", "--", "net_matrix.py", "emulate_star.py")
    return {"code_commit": git("rev-parse", "HEAD"), "code_dirty": None if status is None else bool(status)}


# --- the tests ---------------------------------------------------------------------------------------------------
def test_ping(nodes: Nodes, count: int, interval: float) -> dict:
    pairs = []
    for i in range(nodes.n):
        for j in range(i + 1, nodes.n):
            res = nodes.run(i, f"ping -n -q -c {count} -i {interval} {shlex.quote(nodes.address(j))}")
            pairs.append({"from": i, "to": j, **parse_ping(res.stdout)})
    avg = sorted(p["avg_ms"] for p in pairs if "avg_ms" in p)
    return {"count": count, "interval_s": interval, "pairs": pairs,
            "summary": {"pairs": len(pairs), "median_avg_ms": avg[len(avg) // 2] if avg else None,
                        "min_ms": min((p["min_ms"] for p in pairs if "min_ms" in p), default=None),
                        "max_avg_ms": avg[-1] if avg else None,
                        "lossy_pairs": sum(1 for p in pairs if p.get("loss_pct", 0) > 0)}}


def test_pairs(nodes: Nodes, seconds: float, which: str) -> dict:
    if which == "ring":
        order = [(i, (i + 1) % nodes.n) for i in range(nodes.n)]
    else:
        order = [(i, j) for i in range(nodes.n) for j in range(nodes.n) if i != j]
    rows = []
    for i, j in order:
        start_servers(nodes, j, [PORT0])
        try:
            res = nodes.run(i, client_cmd(nodes.address(j), PORT0, seconds), timeout=seconds + 60)
            rows.append({"from": i, "to": j, **parse_iperf3(res.stdout)})
        finally:
            stop_servers(nodes, j, [PORT0])
    return {"seconds": seconds, "order": which, "flows": rows,
            "summary": summarize_bps(r.get("received_bps") for r in rows)}


def start_spread(rows: list[dict]) -> float | None:
    """Milliseconds between the first and the last flow to start, from the times the nodes wrote."""
    offsets = [r["start_offset_ms"] for r in rows if r.get("start_offset_ms") is not None]
    return max(offsets) - min(offsets) if len(offsets) == len(rows) and rows else None


def run_concurrent(nodes: Nodes, flows: list[tuple[int, int, int]], seconds: float, omit: int = 1,
                   lead: float | None = None) -> list[dict]:
    """Start every (sender, receiver, port) client at one common moment, ``lead`` seconds from now (time to start
    every process, or every ssh connection, before it), and count on every receiver the bytes of each flow between
    the end of the omitted second(s) and 0.1 s before the end of the test; servers must be up."""
    if lead is None:
        lead = (1.0 if nodes.emulated else 4.0) + 0.1 * len(flows)
    t0 = time.time() + lead
    t1, t2 = t0 + omit, t0 + omit + seconds - 0.1
    by_receiver: dict[int, list[int]] = {}
    for _, j, port in flows:
        by_receiver.setdefault(j, []).append(port)
    windows = {j: nodes.start(j, window_cmd(t1, t2, ports)) for j, ports in by_receiver.items()}
    procs = [(i, j, port, nodes.start(i, client_cmd(nodes.address(j), port, seconds, omit, t0)))
             for i, j, port in flows]
    rows = []
    for i, j, port, p in procs:
        out, err = p.communicate(timeout=lead + omit + seconds + 120)
        m = re.search(r"started ([\d.]+)", err or "")
        rows.append({"from": i, "to": j, "port": port,
                     "start_offset_ms": (float(m.group(1)) - t0) * 1e3 if m else None, **parse_iperf3(out)})
    counted = {}
    for j, p in windows.items():
        out, _ = p.communicate(timeout=lead + omit + seconds + 60)
        try:
            counted[j] = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            counted[j] = None
    for r in rows:
        w = counted.get(r["to"])
        if w and str(r["port"]) in w["bytes"] and w["t2"] > w["t1"]:
            r["window_bytes"] = w["bytes"][str(r["port"])]
            r["window_s"] = w["t2"] - w["t1"]
            r["window_bps"] = 8.0 * r["window_bytes"] / r["window_s"]
    return rows


def concurrent_summary(rows: list[dict]) -> dict:
    """Throughput per flow over the receivers' common window (``window_bps``) when every flow has it, with the
    retransmissions and Jain's fairness index; else iperf3's own figures (``received_bps``)."""
    key = "window_bps" if rows and all(r.get("window_bps") is not None for r in rows) else "received_bps"
    vals = [r.get(key) for r in rows]
    return {"basis": "receiver window" if key == "window_bps" else "iperf3", **summarize_bps(vals),
            "jain_index": jain_index(vals), "retransmits": sum(r.get("retransmits") or 0 for r in rows)}


def test_ring(nodes: Nodes, seconds: float, omit: int = 1) -> dict:
    flows = [(i, (i + 1) % nodes.n, PORT0) for i in range(nodes.n)]
    for _, j, port in flows:
        start_servers(nodes, j, [port])
    try:
        rows = run_concurrent(nodes, flows, seconds, omit)
    finally:
        for _, j, port in flows:
            stop_servers(nodes, j, [port])
    return {"seconds": seconds, "omit_s": omit, "start_spread_ms": start_spread(rows), "flows": rows,
            "summary": concurrent_summary(rows)}


def test_incast(nodes: Nodes, seconds: float, receiver: int, senders: int, omit: int = 1) -> dict:
    others = [i for i in range(nodes.n) if i != receiver][:senders]
    ports = [PORT0 + k for k in range(len(others))]
    start_servers(nodes, receiver, ports)
    try:
        rows = run_concurrent(nodes, [(i, receiver, port) for i, port in zip(others, ports)], seconds, omit)
    finally:
        stop_servers(nodes, receiver, ports)
    return {"seconds": seconds, "omit_s": omit, "receiver": receiver, "senders": len(others),
            "start_spread_ms": start_spread(rows), "flows": rows, "summary": concurrent_summary(rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hosts", help="file with one host per line, in rank order (as for launch_cluster.sh)")
    src.add_argument("--emulated", type=int, metavar="N", help="the first N nodes of scripts/emulate_star.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", nargs="+", default=["ping", "pairs", "ring", "incast"],
                    choices=["ping", "pairs", "ring", "incast"])
    ap.add_argument("--pairs", choices=["ring", "all"], default="ring")
    ap.add_argument("--seconds", type=float, default=3.0, help="iperf3 duration per test [3]")
    ap.add_argument("--omit", type=int, default=1,
                    help="seconds that ring and incast leave out at their start (iperf3 -O) [1]")
    ap.add_argument("--ping-count", type=int, default=20)
    ap.add_argument("--ping-interval", type=float, default=0.2, help="seconds; below 0.2 ping needs root [0.2]")
    ap.add_argument("--incast-to", type=int, default=0)
    ap.add_argument("--incast-senders", type=int, default=0, help="0: every other node")
    ap.add_argument("--ssh-opts", default="-o BatchMode=yes")
    ap.add_argument("--record-addresses", action="store_true", help="also store the host list (private: off)")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)

    hosts = None
    if a.hosts:
        lines = [ln.strip() for ln in Path(a.hosts).read_text().splitlines()]
        hosts = [ln for ln in lines if ln and not ln.startswith("#")]
    nodes = Nodes(hosts, a.emulated or 0, a.ssh_opts)
    if nodes.n < 2:
        sys.exit("need at least two nodes")
    record = {"tool": "scripts/net_matrix.py", "label": a.label, "nodes": nodes.n,
              "mode": "emulated" if a.emulated else "ssh", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "launcher": {"python": platform.python_version(), "system": platform.system()}, **code_state()}
    ver = nodes.run(0, "iperf3 --version | head -1; uname -r")
    record["node0"] = {"iperf3_and_kernel": ver.stdout.strip().splitlines()}
    if a.record_addresses:
        record["addresses"] = [nodes.address(i) for i in range(nodes.n)]
    t0 = time.time()
    if "ping" in a.tests:
        record["ping"] = test_ping(nodes, a.ping_count, a.ping_interval)
    if "pairs" in a.tests:
        record["pairs"] = test_pairs(nodes, a.seconds, a.pairs)
    if "ring" in a.tests:
        record["ring"] = test_ring(nodes, a.seconds, a.omit)
    if "incast" in a.tests:
        record["incast"] = test_incast(nodes, a.seconds, a.incast_to, a.incast_senders or nodes.n - 1, a.omit)
    record["seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(record, indent=1) + "\n")
    for k in ("ping", "pairs", "ring", "incast"):
        if k in record:
            print(k, json.dumps(record[k]["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
