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
        if self.emulated:
            return ["ip", "netns", "exec", f"nhdpn{i}", "sh", "-c", cmd]
        return ["ssh", *self.ssh_opts, self.hosts[i], cmd]

    def run(self, i: int, cmd: str, timeout: float = 120) -> subprocess.CompletedProcess:
        return subprocess.run(self.argv(i, cmd), capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)

    def start(self, i: int, cmd: str) -> subprocess.Popen:
        return subprocess.Popen(self.argv(i, cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                stdin=subprocess.DEVNULL)


def _pidfile(node: int, port: int) -> str:
    return f"/tmp/nhdp-iperf3-n{node}-{port}.pid"      # the node in the name: emulated nodes share one /tmp


def start_servers(nodes: Nodes, node: int, ports: list[int]) -> None:
    for port in ports:
        nodes.run(node, f"iperf3 -s -D -p {port} -I {_pidfile(node, port)}")
    time.sleep(0.5)


def stop_servers(nodes: Nodes, node: int, ports: list[int]) -> None:
    for port in ports:
        f = _pidfile(node, port)
        nodes.run(node, f"test -f {f} && kill $(cat {f}); rm -f {f}", timeout=30)


def client_cmd(addr: str, port: int, seconds: float) -> str:
    return f"iperf3 -c {shlex.quote(addr)} -p {port} -t {seconds} -J"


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


def run_concurrent(nodes: Nodes, flows: list[tuple[int, int, int]], seconds: float) -> list[dict]:
    """Start every (sender, receiver, port) client at once; servers must be up."""
    procs = [(i, j, port, nodes.start(i, client_cmd(nodes.address(j), port, seconds))) for i, j, port in flows]
    rows = []
    for i, j, port, p in procs:
        out, _ = p.communicate(timeout=seconds + 120)
        rows.append({"from": i, "to": j, "port": port, **parse_iperf3(out)})
    return rows


def test_ring(nodes: Nodes, seconds: float) -> dict:
    flows = [(i, (i + 1) % nodes.n, PORT0) for i in range(nodes.n)]
    for _, j, port in flows:
        start_servers(nodes, j, [port])
    try:
        rows = run_concurrent(nodes, flows, seconds)
    finally:
        for _, j, port in flows:
            stop_servers(nodes, j, [port])
    return {"seconds": seconds, "flows": rows, "summary": summarize_bps(r.get("received_bps") for r in rows)}


def test_incast(nodes: Nodes, seconds: float, receiver: int, senders: int) -> dict:
    others = [i for i in range(nodes.n) if i != receiver][:senders]
    ports = [PORT0 + k for k in range(len(others))]
    start_servers(nodes, receiver, ports)
    try:
        rows = run_concurrent(nodes, [(i, receiver, port) for i, port in zip(others, ports)], seconds)
    finally:
        stop_servers(nodes, receiver, ports)
    return {"seconds": seconds, "receiver": receiver, "senders": len(others), "flows": rows,
            "summary": {**summarize_bps(r.get("received_bps") for r in rows),
                        "retransmits": sum(r.get("retransmits") or 0 for r in rows)}}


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
              "launcher": {"python": platform.python_version(), "system": platform.system()}}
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
        record["ring"] = test_ring(nodes, a.seconds)
    if "incast" in a.tests:
        record["incast"] = test_incast(nodes, a.seconds, a.incast_to, a.incast_senders or nodes.n - 1)
    record["seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(record, indent=1) + "\n")
    for k in ("ping", "pairs", "ring", "incast"):
        if k in record:
            print(k, json.dumps(record[k]["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
