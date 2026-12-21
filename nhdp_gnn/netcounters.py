"""Counters of a network interface and of the TCP stack, read before and after a piece of work.

A distributed run counts the bytes its own code hands to the process group (``nhdp_gnn.distributed``: the gradient
payload and the halo rows). These counters give what the operating system then put on the wire for the whole
machine: every byte of every frame through the interface, the TCP segments sent and retransmitted, and the
retransmission timeouts. On a node that runs one rank and nothing else, the difference between the two is the
protocol overhead (TCP/IP and Ethernet headers, acknowledgements) and the traffic of the collectives that the code
does not count, such as barriers. Several ranks on one machine (a rehearsal on one host, ``LAUNCHER=local``) share
the counters of its interface: ``counter_group`` tells which ranks do.

    from nhdp_gnn.netcounters import interface_for, snapshot, delta
    iface = interface_for()                  # GLOO_SOCKET_IFNAME, else the interface that reaches MASTER_ADDR
    before = snapshot(iface)
    ...                                      # the work
    used = delta(before, snapshot(iface))    # {"tx_bytes": ..., "tcp_retrans_segs": ..., "seconds": ...}

Only Linux exposes these files (``/sys/class/net/<iface>/statistics``, ``/proc/net/snmp``, ``/proc/net/netstat``);
elsewhere every value is missing and ``snapshot`` returns the time alone.
"""
from __future__ import annotations

import hashlib
import os
import socket
import struct
import time
from pathlib import Path

IFACE_FIELDS = ("tx_bytes", "rx_bytes", "tx_packets", "rx_packets", "tx_dropped", "rx_dropped", "tx_errors",
                "rx_errors")
# (file, section, field) -> name in a snapshot
TCP_FIELDS = {("snmp", "Tcp", "OutSegs"): "tcp_out_segs", ("snmp", "Tcp", "InSegs"): "tcp_in_segs",
              ("snmp", "Tcp", "RetransSegs"): "tcp_retrans_segs",
              ("netstat", "TcpExt", "TCPTimeouts"): "tcp_timeouts",
              ("netstat", "TcpExt", "TCPSpuriousRTOs"): "tcp_spurious_rtos",
              ("netstat", "TcpExt", "TCPDSACKRecv"): "tcp_dsack_recv"}


def _ipv4_of(name: str) -> str | None:
    """The IPv4 address of interface ``name`` (SIOCGIFADDR), or None."""
    try:
        import fcntl

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))
        return socket.inet_ntoa(packed[20:24])
    except (OSError, ImportError):
        return None


def interface_for(master_addr: str | None = None) -> str | None:
    """The interface a rank talks through: the first name in GLOO_SOCKET_IFNAME when it is set, else the interface
    whose address this machine uses to reach ``master_addr`` (default: MASTER_ADDR); None when neither is known."""
    name = os.environ.get("GLOO_SOCKET_IFNAME", "").split(",")[0].strip()
    if name:
        return name
    addr = master_addr or os.environ.get("MASTER_ADDR")
    if not addr:
        return None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((socket.gethostbyname(addr), 9))           # no packet is sent: this only picks a route
            local = s.getsockname()[0]
    except OSError:
        return None
    for _, name in socket.if_nameindex():
        if _ipv4_of(name) == local:
            return name
    return None


def _proc_table(path: str) -> dict:
    """``/proc/net/snmp`` and ``/proc/net/netstat`` hold pairs of lines, a header and its values, per section."""
    out: dict = {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return out
    for head, vals in zip(lines[0::2], lines[1::2]):
        sec, _, keys = head.partition(":")
        sec2, _, values = vals.partition(":")
        if sec != sec2:
            continue
        for k, v in zip(keys.split(), values.split()):
            try:
                out[(sec, k)] = int(v)
            except ValueError:
                pass
    return out


def snapshot(iface: str | None) -> dict:
    """The interface's counters and the machine's TCP counters now, with ``time.perf_counter()``."""
    snap: dict = {"time": time.perf_counter(), "interface": iface}
    if iface:
        base = Path("/sys/class/net") / iface / "statistics"
        for f in IFACE_FIELDS:
            try:
                snap[f] = int((base / f).read_text())
            except (OSError, ValueError):
                pass
    tables = {"snmp": _proc_table("/proc/net/snmp"), "netstat": _proc_table("/proc/net/netstat")}
    for (fname, sec, key), name in TCP_FIELDS.items():
        v = tables[fname].get((sec, key))
        if v is not None:
            snap[name] = v
    return snap


def delta(before: dict, after: dict) -> dict:
    """``after - before`` for every counter both hold, and ``seconds`` between them."""
    out = {"interface": after.get("interface"), "seconds": after["time"] - before["time"]}
    for k, v in after.items():
        if k in ("time", "interface"):
            continue
        if isinstance(v, int) and isinstance(before.get(k), int):
            out[k] = v - before[k]
    return out


def counter_group() -> str:
    """A short opaque key that is equal for ranks reading the same counters: the same boot of the same machine and
    the same network namespace. It is a hash, so it does not reveal the machine."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = socket.gethostname()
    try:
        netns = str(os.stat("/proc/self/ns/net").st_ino)
    except OSError:
        netns = ""
    return hashlib.sha256(f"{boot}/{netns}".encode()).hexdigest()[:12]


def cpu_times() -> tuple[int, int] | None:
    """(busy, total) jiffies of all processors from ``/proc/stat``, for the busy share over an interval."""
    try:
        fields = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    except (OSError, ValueError, IndexError):
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields) - idle, sum(fields)


def busy_share(before: tuple[int, int] | None, after: tuple[int, int] | None) -> float | None:
    if before is None or after is None or after[1] <= before[1]:
        return None
    return (after[0] - before[0]) / (after[1] - before[1])
