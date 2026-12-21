"""An emulated copy of the testbed's network on one Linux machine: N nodes, each with its own network stack and its own
link to one switch, every link shaped to a chosen rate with the real Ethernet framing overhead.

    sudo python scripts/emulate_star.py up --nodes 14                  # 14 nodes on 1 Gbit/s links (the default)
    sudo python scripts/emulate_star.py run --world 4 --out-dir runs/net/emulated/p4 -- \\
        python -m nhdp_gnn.netbench --out runs/net/emulated/netbench-p4.json
    sudo python scripts/emulate_star.py status                         # links, shaping, drops per port
    sudo python scripts/emulate_star.py link --node 3 --rate 100mbit   # one slow link (both directions)
    sudo python scripts/emulate_star.py link --node 3 --down           # node 3's cable pulled; --up restores it
    sudo python scripts/emulate_star.py down                           # remove everything it made

What it builds (every name starts with ``nhdp``, and nothing else on the machine is touched):

- one Linux bridge, ``nhdpbr``, in the machine's own network namespace: the switch;
- for node i (0 <= i < N) a network namespace ``nhdpn<i>`` with a veth pair: ``nhdpe<i>`` inside the namespace, with
  the address of worker nhdp-w<i+1> in the repository's addressing plan (docs/CLUSTER.md), 192.168.100.<11+i>/24,
  and ``nhdpv<i>`` on the bridge. Node i runs rank i; rank 0's node holds the rendezvous. The namespaces are
  isolated from the machine's own network and the bridge has no address, so the plan's addresses cannot clash with
  the machine's LAN, whatever it uses;
- on both ends of every veth pair a token-bucket shaper (tbf) at ``rate``, the link's bit rate, with a size table
  that adds 24 bytes to every packet (preamble 7, start-of-frame delimiter 1, frame check sequence 4, inter-frame
  gap 12) on top of the 14-byte Ethernet header that the kernel already counts, so that a full 1500-byte packet
  occupies 1538 byte times, as on a real 1000BASE-T link. The shaper on ``nhdpe<i>`` is the node's transmitter, the
  one on ``nhdpv<i>`` the switch's output port towards node i, where traffic from several senders to one receiver
  queues (up to ``--limit`` frames of 1538 bytes). Its bucket (``--burst``, 32 frames by default) lets up to 32 full
  frames (49 kB, 0.39 ms at 1 Gbit/s) pass at once after the link has been idle; beyond that the rate holds. A
  smaller bucket holds the rate more tightly but needs the kernel's timers to fire every few tens of microseconds,
  and a virtual machine's do not: on the machine this was written on, one TCP flow reached 894, 924, 928 and
  936 Mbit/s with buckets of 8, 16, 32 and 64 frames, against 941.5 Mbit/s for an ideal link;
- segmentation and receive offloads (TSO, GSO, GRO) off on every veth, so that the qdiscs see wire-sized packets and
  the overhead is counted per frame;
- receive packet steering on every veth over all processors: it hashes each flow to one processor, which keeps the
  packets of a TCP connection in order. Without it the packets of one connection can be handled by two processors
  and overtake each other, and TCP retransmits them although none was lost, which a switch does not cause.

What it does not model: the latency of a real network card (interrupt moderation, the PHY) and of the switch's
lookup, unless ``--delay-us`` adds a fixed one-way delay per hop (this needs the kernel's netem qdisc); the switch's
buffer size, which ``--limit`` replaces with a per-port queue; and the nodes' own processors: every rank runs on this machine's CPUs, so a
run of many ranks on few cores is limited by the processor as soon as the ranks compute. Collectives and replayed
traffic (``nhdp_gnn.netbench``, ``nhdp_gnn.netreplay``) compute little and are suited to it; full training runs are
not, and none is reported from it.

``run`` starts one process per node, inside its namespace, with the environment of ``torch.distributed``'s ``env://``
initialisation (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE, LOCAL_RANK) and GLOO_SOCKET_IFNAME set to the node's
interface; ``{rank}`` and ``{world}`` in the command are replaced. Each rank's output goes to
``<out-dir>/rank<r>.out`` and ``.err``; the qdisc counters of every port before and after the run go to
``<out-dir>/qdisc.json``.

Needs root (CAP_NET_ADMIN and CAP_SYS_ADMIN), iproute2 (``ip``, ``tc``), the kernel's tbf qdisc (and netem for
``--delay-us``), and ethtool.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ip, tc and ethtool live in /usr/sbin, which a shell that is not a login shell may leave out of PATH
_path = os.environ.get("PATH", "").split(os.pathsep)
os.environ["PATH"] = os.pathsep.join(_path + [d for d in ("/usr/sbin", "/sbin") if d not in _path])

PREFIX = "nhdp"
BRIDGE = f"{PREFIX}br"
SUBNET = "192.168.100"           # the addressing plan of docs/CLUSTER.md: node i is nhdp-w<i+1>, 192.168.100.<11+i>
FIRST_HOST = 11
WIRE_OVERHEAD = 24               # preamble 7 + SFD 1 + FCS 4 + inter-frame gap 12, beyond the 14-byte header


def ns(i: int) -> str:
    return f"{PREFIX}n{i}"


def inner(i: int) -> str:
    return f"{PREFIX}e{i}"


def outer(i: int) -> str:
    return f"{PREFIX}v{i}"


def address(i: int) -> str:
    return f"{SUBNET}.{FIRST_HOST + i}"


def sh(cmd: list[str], check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({res.returncode}): {res.stderr.strip()}")
    if not quiet and res.returncode != 0:
        print(f"note: {' '.join(cmd)}: {res.stderr.strip()}", file=sys.stderr)
    return res


def in_ns(i: int, cmd: list[str]) -> list[str]:
    return ["ip", "netns", "exec", ns(i), *cmd]


def existing_nodes() -> list[int]:
    out = sh(["ip", "netns", "list"], check=False, quiet=True).stdout
    ids = [int(m.group(1)) for m in re.finditer(rf"^{PREFIX}n(\d+)\b", out, flags=re.M)]
    return sorted(ids)


def require_root() -> None:
    if os.geteuid() != 0:
        sys.exit("emulate_star.py needs root (it creates network namespaces, veth pairs, a bridge and qdiscs)")
    for tool in ("ip", "tc", "ethtool"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found (Ubuntu: apt install iproute2 ethtool)")


def shaper(dev: str, a, node: int | None = None) -> None:
    """Root qdisc of ``dev``: tbf at the link rate with the per-frame overhead in a size table; netem below it when a
    delay is asked for."""
    frame = a.mtu + 14 + a.overhead
    cmd = ["tc", "qdisc", "replace", "dev", dev, "root", "handle", "1:", "stab", "overhead", str(a.overhead),
           "linklayer", "ethernet", "tbf", "rate", a.rate, "burst", str(a.burst * frame), "limit", str(a.limit * frame)]
    sh(cmd if node is None else in_ns(node, cmd))
    if a.delay_us > 0:
        child = ["tc", "qdisc", "replace", "dev", dev, "parent", "1:1", "handle", "10:", "netem", "delay",
                 f"{a.delay_us}us", "limit", str(a.limit)]
        res = sh(child if node is None else in_ns(node, child), check=False, quiet=True)
        if res.returncode != 0:
            raise RuntimeError(f"--delay-us needs the netem qdisc, which this kernel lacks: {res.stderr.strip()}")


def up(a) -> dict:
    require_root()
    if existing_nodes() or Path(f"/sys/class/net/{BRIDGE}").exists():
        if not a.replace:
            sys.exit("an emulated star exists already: run `down` first, or pass --replace")
        down(a)
    if not 2 <= a.nodes <= 200:
        sys.exit("--nodes must be between 2 and 200")
    sh(["ip", "link", "add", BRIDGE, "type", "bridge"])
    sh(["ip", "link", "set", BRIDGE, "mtu", str(a.mtu), "up"])
    for i in range(a.nodes):
        sh(["ip", "netns", "add", ns(i)])
        sh(["ip", "link", "add", outer(i), "mtu", str(a.mtu), "type", "veth", "peer", "name", inner(i), "mtu", str(a.mtu)])
        sh(["ip", "link", "set", inner(i), "netns", ns(i)])
        sh(["ip", "link", "set", outer(i), "master", BRIDGE])
        sh(["ip", "link", "set", outer(i), "up"])
        sh(in_ns(i, ["ip", "link", "set", "lo", "up"]))
        sh(in_ns(i, ["ip", "addr", "add", f"{address(i)}/24", "dev", inner(i)]))
        sh(in_ns(i, ["ip", "link", "set", inner(i), "up"]))
        for cmd in (["ethtool", "-K", outer(i), "tso", "off", "gso", "off", "gro", "off"],
                    in_ns(i, ["ethtool", "-K", inner(i), "tso", "off", "gso", "off", "gro", "off"])):
            sh(cmd, check=False)
        shaper(outer(i), a)
        shaper(inner(i), a, node=i)
        mask = format((1 << (os.cpu_count() or 1)) - 1, "x")
        for path, node in ((f"/sys/class/net/{outer(i)}/queues/rx-0/rps_cpus", None),
                           (f"/sys/class/net/{inner(i)}/queues/rx-0/rps_cpus", i)):
            sh(["sh", "-c", f"echo {mask} > {path}"] if node is None else in_ns(node, ["sh", "-c", f"echo {mask} > {path}"]))
        if a.congestion:
            sh(in_ns(i, ["sysctl", "-q", "-w", f"net.ipv4.tcp_congestion_control={a.congestion}"]))
    spec = {"nodes": a.nodes, "rate": a.rate, "overhead_bytes": a.overhead, "delay_us": a.delay_us,
            "limit_frames": a.limit, "burst_frames": a.burst, "mtu": a.mtu, "shaper": "tbf with a size table",
            "receive_packet_steering": "all processors", "bridge": BRIDGE, "subnet": f"{SUBNET}.0/24",
            "addresses": {str(i): address(i) for i in range(a.nodes)},
            "tcp": {k: sh(in_ns(0, ["sysctl", "-n", f"net.ipv4.{k}"]), check=False, quiet=True).stdout.strip()
                    for k in ("tcp_congestion_control", "tcp_timestamps", "tcp_sack", "tcp_rmem", "tcp_wmem")},
            "offloads": {"node_side": offloads(inner(0), 0), "switch_side": offloads(outer(0))},
            "kernel": platform.release(), "cpus": os.cpu_count(), "bridge_netfilter": bridge_netfilter()}
    if spec["bridge_netfilter"] == "1":
        print("note: br_netfilter is loaded with bridge-nf-call-iptables = 1 (Docker does this), so the frames between "
              "the emulated nodes pass this machine's iptables FORWARD chain; if its policy drops them (Docker sets "
              "DROP), the nodes cannot reach each other. `sysctl -w net.bridge.bridge-nf-call-iptables=0`, or a "
              f"rule that accepts -i {BRIDGE} -o {BRIDGE}, lets them through", file=sys.stderr)
    Path(a.state).parent.mkdir(parents=True, exist_ok=True)
    Path(a.state).write_text(json.dumps(spec, indent=1) + "\n")
    print(f"emulated star up: {a.nodes} nodes, {a.rate} links (+{a.overhead} B per frame), delay {a.delay_us} us, "
          f"queue {a.limit} frames per port, bucket {a.burst} frames; state in {a.state}")
    return spec


def bridge_netfilter() -> str:
    """bridge-nf-call-iptables of this machine: "1" when bridged frames pass iptables, "0" when not, "absent" when
    br_netfilter is not loaded."""
    path = Path("/proc/sys/net/bridge/bridge-nf-call-iptables")
    return path.read_text().strip() if path.exists() else "absent"


def down(a) -> None:
    require_root()
    for i in existing_nodes():
        sh(["ip", "netns", "del", ns(i)], check=False, quiet=True)        # also removes the inner veth end
    for dev in sorted(os.listdir("/sys/class/net")):
        if re.fullmatch(rf"{PREFIX}v\d+", dev):
            sh(["ip", "link", "del", dev], check=False, quiet=True)
    if Path(f"/sys/class/net/{BRIDGE}").exists():
        sh(["ip", "link", "del", BRIDGE], check=False, quiet=True)
    print("emulated star removed")


def offloads(dev: str, i: int | None = None) -> dict:
    cmd = ["ethtool", "-k", dev] if i is None else in_ns(i, ["ethtool", "-k", dev])
    out = sh(cmd, check=False, quiet=True).stdout
    keys = {"tcp-segmentation-offload": "tso", "generic-segmentation-offload": "gso",
            "generic-receive-offload": "gro"}
    res = {}
    for line in out.splitlines():
        k, _, v = line.partition(":")
        if k.strip() in keys:
            res[keys[k.strip()]] = v.strip().split()[0] if v.strip() else ""
    return res


def qdisc_stats() -> dict:
    """Sent bytes, packets, drops, overlimits and requeues of the root qdisc of every port, both directions."""
    def parse(text: str) -> dict:
        m = re.search(r"Sent (\d+) bytes (\d+) pkt \(dropped (\d+), overlimits (\d+) requeues (\d+)\)", text)
        if not m:
            return {}
        return dict(zip(("bytes", "packets", "dropped", "overlimits", "requeues"), map(int, m.groups())))

    out = {}
    for i in existing_nodes():
        out[str(i)] = {
            "node_to_switch": parse(sh(in_ns(i, ["tc", "-s", "qdisc", "show", "dev", inner(i)]), check=False,
                                       quiet=True).stdout),
            "switch_to_node": parse(sh(["tc", "-s", "qdisc", "show", "dev", outer(i)], check=False,
                                       quiet=True).stdout)}
    return out


def status(a) -> None:
    require_root()
    nodes = existing_nodes()
    if not nodes:
        print("no emulated star")
        return
    spec = json.loads(Path(a.state).read_text()) if Path(a.state).exists() else {}
    print(json.dumps({"spec": spec, "offloads_node0": {"inner": offloads(inner(nodes[0]), nodes[0]),
                                                        "outer": offloads(outer(nodes[0]))},
                      "qdisc": qdisc_stats()}, indent=1))


def run(a) -> int:
    require_root()
    nodes = existing_nodes()
    if a.world < 1 or a.world > len(nodes):
        sys.exit(f"--world must be between 1 and the {len(nodes)} nodes of the emulated star")
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        sys.exit("give the command to run after --")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpus = os.cpu_count() or 1
    if a.world > cpus:
        print(f"note: {a.world} ranks on {cpus} processors: times measure the processors as much as the emulated "
              f"network; byte and packet counts are not affected", file=sys.stderr)
    before = qdisc_stats()
    procs, files = [], []
    t0 = time.time()
    for r in range(a.world):
        env = {"MASTER_ADDR": address(0), "MASTER_PORT": str(a.port), "RANK": str(r), "WORLD_SIZE": str(a.world),
               "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "GLOO_SOCKET_IFNAME": inner(r),
               "OMP_NUM_THREADS": str(a.threads), "NHDP_NET_NODE": str(r)}
        argv = [c.replace("{rank}", str(r)).replace("{world}", str(a.world)) for c in cmd]
        full = in_ns(r, ["env", *[f"{k}={v}" for k, v in env.items()], *argv])
        fo, fe = open(out_dir / f"rank{r}.out", "w"), open(out_dir / f"rank{r}.err", "w")
        files += [fo, fe]
        procs.append(subprocess.Popen(full, stdout=fo, stderr=fe, cwd=a.cwd))
    codes = []
    deadline = t0 + a.timeout if a.timeout > 0 else None           # one limit for the whole run, not per rank
    for p in procs:
        try:
            codes.append(p.wait(timeout=None if deadline is None else max(0.0, deadline - time.time())))
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            codes.append(124)
    for f in files:
        f.close()
    after = qdisc_stats()
    delta = {}
    for k, ports in after.items():
        delta[k] = {d: {f: v - before.get(k, {}).get(d, {}).get(f, 0) for f, v in vals.items()}
                    for d, vals in ports.items()}
    (out_dir / "qdisc.json").write_text(json.dumps({"world": a.world, "command": shlex.join(cmd), "exit_codes": codes,
                                                    "seconds": time.time() - t0, "delta": delta}, indent=1) + "\n")
    bad = [r for r, c in enumerate(codes) if c != 0]
    if bad:
        print(f"ranks {bad} failed (exit codes {[codes[r] for r in bad]}); see {out_dir}/rank<r>.err", file=sys.stderr)
        return 1
    return 0


def link(a) -> int:
    """Change one node's link: both shapers to a new rate (the build's other settings kept), or the switch's end of the
    cable down or up. The change is recorded in the state file under ``changed_links``."""
    require_root()
    if a.node not in existing_nodes():
        sys.exit(f"node {a.node} is not part of the emulated star")
    state = Path(a.state)
    spec = json.loads(state.read_text()) if state.exists() else {}
    if a.rate:
        s = argparse.Namespace(rate=a.rate, overhead=spec.get("overhead_bytes", WIRE_OVERHEAD),
                               burst=spec.get("burst_frames", 32), limit=spec.get("limit_frames", 1000),
                               mtu=spec.get("mtu", 1500), delay_us=spec.get("delay_us", 0.0))
        shaper(outer(a.node), s)
        shaper(inner(a.node), s, node=a.node)
    if a.down or a.up:
        sh(["ip", "link", "set", outer(a.node), "down" if a.down else "up"])
    if spec:
        entry = spec.setdefault("changed_links", {}).setdefault(str(a.node), {})
        if a.rate:
            entry["rate"] = a.rate
        if a.down or a.up:
            entry["state"] = "down" if a.down else "up"
        state.write_text(json.dumps(spec, indent=1) + "\n")
    what = [f"rate {a.rate}"] * bool(a.rate) + (["down"] if a.down else ["up"] if a.up else [])
    print(f"node {a.node} ({address(a.node)}): link {', '.join(what) or 'unchanged'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="runs/net/emulated/star.json", help="where `up` records the emulation's settings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up", help="build the emulated star")
    u.add_argument("--nodes", type=int, default=14)
    u.add_argument("--rate", default="1gbit", help="link bit rate, in tc's units [1gbit]")
    u.add_argument("--overhead", type=int, default=WIRE_OVERHEAD, help="bytes per frame beyond the Ethernet header [24]")
    u.add_argument("--delay-us", type=float, default=0.0, help="fixed one-way delay per hop, microseconds [0]")
    u.add_argument("--limit", type=int, default=1000,
                   help="queue of each port, in full frames [1000, Linux's default transmit queue]")
    u.add_argument("--burst", type=int, default=32, help="token bucket of each shaper, in full frames [32]")
    u.add_argument("--congestion", default="",
                   help="TCP congestion control of every node, e.g. cubic (Ubuntu's default) [the system's default]")
    u.add_argument("--mtu", type=int, default=1500)
    u.add_argument("--replace", action="store_true", help="remove an existing emulated star first")
    sub.add_parser("down", help="remove the emulated star")
    sub.add_parser("status", help="print the settings, the offloads and the qdisc counters")
    r = sub.add_parser("run", help="run one process per node: rank r in namespace r")
    r.add_argument("--world", type=int, required=True)
    r.add_argument("--port", type=int, default=29500)
    r.add_argument("--threads", type=int, default=1, help="OMP_NUM_THREADS of every rank [1]")
    r.add_argument("--out-dir", default="runs/net/emulated/last")
    r.add_argument("--cwd", default=os.getcwd())
    r.add_argument("--timeout", type=float, default=0, help="seconds, 0 for none")
    r.add_argument("command", nargs=argparse.REMAINDER)
    k = sub.add_parser("link", help="change one node's link: its rate, or pull its cable (down) and plug it back (up)")
    k.add_argument("--node", type=int, required=True)
    k.add_argument("--rate", help="new bit rate of both directions, in tc's units (e.g. 100mbit, 1gbit)")
    updown = k.add_mutually_exclusive_group()
    updown.add_argument("--down", action="store_true", help="take the switch's end of the node's link down")
    updown.add_argument("--up", action="store_true", help="bring it up again")
    a = ap.parse_args(argv)
    if a.cmd == "up":
        up(a)
    elif a.cmd == "down":
        down(a)
    elif a.cmd == "status":
        status(a)
    elif a.cmd == "link":
        return link(a)
    else:
        return run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
