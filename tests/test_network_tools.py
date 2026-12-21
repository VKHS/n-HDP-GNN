"""The network tools: the cost model, the traffic of a step, the benchmark's statistics, the parsers of ping and
iperf3, and short real runs of the benchmark and the replay over loopback."""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn import netmodel as nm
from nhdp_gnn.netbench import default_sizes, hockney_fit, median_ci, summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


# --- the wire ------------------------------------------------------------------------------------------------------
def test_wire_constants():
    assert nm.mss() == 1448
    assert nm.mss(timestamps=False) == 1460
    assert nm.mss(9000) == 8948
    assert nm.frame_overhead() == 90 and nm.FRAME_OVERHEAD == 90 and nm.ACK_FRAME == 90
    assert nm.wire_bytes(1448) == 1538                       # one full frame: 1500 + 14 + 4 + 8 + 12
    assert nm.wire_bytes(1449) == 1449 + 2 * 90
    assert nm.wire_bytes(0) == 0
    assert nm.goodput_bps(1e9) == pytest.approx(941.482e6, rel=1e-5)
    assert nm.beta_wire(1e9) == pytest.approx(8 * 1538 / 1448 / 1e9)
    assert nm.LINE_OVERHEAD == 24


def test_collective_formulas():
    a, b, n = 50e-6, 8.5e-9, 1 << 20
    assert nm.ring_allreduce(n, 1, a, b) == 0.0
    assert nm.ring_allreduce(n, 14, a, b) == pytest.approx(26 * a + 26 / 14 * n * b)
    assert nm.recursive_doubling_allreduce(n, 8, a, b) == pytest.approx(3 * (a + n * b))
    assert nm.recursive_doubling_allreduce(n, 14, a, b) == pytest.approx(5 * (a + n * b))   # 8 + 2 extra steps
    assert nm.rabenseifner_allreduce(n, 8, a, b) == pytest.approx(6 * a + 2 * 7 / 8 * n * b)
    assert nm.rabenseifner_allreduce(n, 14, a, b) == pytest.approx(9 * a + 4 * n * b)
    assert nm.binomial_broadcast(n, 14, a, b) == pytest.approx(4 * (a + n * b))
    assert nm.flat_broadcast(n, 14, a, b) == pytest.approx(13 * (a + n * b))
    assert nm.pairwise_alltoall(n, 4, a, b) == pytest.approx(3 * (a + n / 4 * b))
    assert nm.crossover_bytes(14, a, b) == pytest.approx(14 * a / b)
    # at the crossover size the ring's start-ups and bytes cost the same
    nx = nm.crossover_bytes(14, a, b)
    assert 26 * a == pytest.approx(26 / 14 * nx * b)


def test_exchange_time_is_set_by_the_busiest_port():
    m = np.array([[0, 100, 0], [0, 0, 300], [50, 0, 0]], dtype=float)
    # rank 1 sends 300, rank 2 receives 300: the busiest port carries 300 bytes
    assert nm.exchange_time(m, 1e-5, 1e-8) == pytest.approx(1e-5 + 300 * 1e-8)
    assert nm.exchange_time(np.zeros((3, 3)), 1e-5, 1e-8) == 0.0


def _random_graph(n=60, m=300, seed=0):
    rng = np.random.default_rng(seed)
    s, d = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = s != d
    s, d = s[keep], d[keep]
    return np.stack([np.concatenate([s, d]), np.concatenate([d, s])])


def test_halo_rows_matches_plan_halo():
    from nhdp_gnn.halo import plan_halo

    ei = _random_graph()
    parts = np.random.default_rng(1).integers(0, 4, 60)
    s = nm.halo_rows(ei, parts, 4)
    for r in range(4):
        *_, plan = plan_halo(ei, parts, r)
        for q in range(4):
            assert s[r, q] == (len(plan.send[q]) if q in plan.send else 0)
            if q != r:
                a, b = plan.recv.get(q, (0, 0))
                assert s[q, r] == b - a
    assert np.all(np.diag(s) == 0)


def test_step_matrix_and_time():
    p, buckets = 4, [1000, 3000]
    ring = nm.ring_matrix(p, buckets)
    per = 2 * 3 / 4 * 4000
    for r in range(p):
        assert ring[r, (r - 1) % p] == pytest.approx(per)      # gloo's ring sends to rank - 1
        assert ring[r].sum() == pytest.approx(per)
    rows = np.array([[0, 2, 0, 1], [3, 0, 0, 0], [0, 0, 0, 4], [1, 0, 2, 0]])
    m = nm.step_matrix(p, buckets, rows, width=8, exchanges=2)
    halo = 2 * 8 * 4 * (rows + rows.T)
    assert np.allclose(m - ring, halo)
    t = nm.step_time(p, buckets, 1e-5, 1e-8, rows, 8, 2)
    assert t["gradient_s"] == pytest.approx(sum(nm.ring_allreduce(b, p, 1e-5, 1e-8) for b in buckets))
    fwd = rows * 8 * 4
    want = 2 * (nm.exchange_time(fwd, 1e-5, 1e-8) + nm.exchange_time(fwd.T, 1e-5, 1e-8))
    assert t["halo_s"] == pytest.approx(want)
    assert t["total_s"] == pytest.approx(t["gradient_s"] + t["halo_s"])


def test_stage_b_messages():
    msgs = nm.stage_b_messages(64, 32)
    assert msgs == [8, 512, 16384, 16384, 512]
    assert sum(msgs) - 8 == 33792                              # the statistics: 2K + 2Kd numbers of 8 bytes


# --- the benchmark's statistics --------------------------------------------------------------------------------------
def test_default_sizes():
    s = default_sizes(1 << 10)
    assert s[0] == 8 and s[-1] == 1024 and all(b == 2 * a for a, b in zip(s, s[1:]))


def test_median_ci():
    assert median_ci(np.array([3.0, 1.0, 2.0])) == (1.0, 3.0)
    x = np.arange(1, 101, dtype=float)                          # n = 100: ranks 40 and 61
    assert median_ci(x) == (40.0, 61.0)
    s = summarize(x)
    assert s["median_s"] == pytest.approx(50.5) and s["n"] == 100


def test_asymptotic_fit_reads_the_two_ends():
    from nhdp_gnn.netbench import asymptotic_fit

    n = np.array(default_sizes(1 << 24), dtype=float)
    t = 100e-6 + 8.5e-9 * n
    t[(n > 1024) & (n < (1 << 20))] *= 0.5            # whatever the middle sizes do
    f = asymptotic_fit(n, t)
    assert f["a_s"] == pytest.approx(np.median(100e-6 + 8.5e-9 * n[n <= 1024]))
    assert f["b_s_per_byte"] == pytest.approx(8.5e-9, rel=1e-9)
    assert asymptotic_fit([8, 16], [1.0, 1.0]) == {}


def test_emulated_addresses_follow_the_plan():
    from emulate_star import address, inner, ns
    from net_matrix import Nodes

    assert [address(0), address(13)] == ["192.168.100.11", "192.168.100.24"]
    nodes = Nodes(emulated=14)
    assert nodes.address(5) == address(5) and nodes.argv(5, "true")[:4] == ["ip", "netns", "exec", ns(5)]
    assert inner(3) == "nhdpe3"


def test_hockney_fit_recovers_alpha_and_beta():
    n = np.array(default_sizes(1 << 22), dtype=float)
    t = 40e-6 + 8.5e-9 * n
    f = hockney_fit(n, t)
    assert f["a_s"] == pytest.approx(40e-6, rel=1e-6)
    assert f["b_s_per_byte"] == pytest.approx(8.5e-9, rel=1e-6)
    assert f["rms_relative_residual"] < 1e-9


# --- parsers ---------------------------------------------------------------------------------------------------------
PING = """PING 192.168.100.12 (192.168.100.12) 56(84) bytes of data.

--- 192.168.100.12 ping statistics ---
20 packets transmitted, 20 received, 0% packet loss, time 3806ms
rtt min/avg/max/mdev = 0.048/0.071/0.133/0.020 ms
"""


def test_parse_ping():
    from net_matrix import parse_ping

    p = parse_ping(PING)
    assert p == {"transmitted": 20, "received": 20, "loss_pct": 0.0, "min_ms": 0.048, "avg_ms": 0.071,
                 "max_ms": 0.133, "mdev_ms": 0.02}
    assert parse_ping("garbage") == {}


def test_concurrent_clients_start_at_one_moment_and_their_spread_is_kept():
    import shlex
    import subprocess
    import sys
    import time

    sys.path.insert(0, str(ROOT / "scripts"))
    import net_matrix as nmx

    plain = nmx.client_cmd("192.168.100.11", 5301, 5)
    assert plain == "iperf3 -c 192.168.100.11 -p 5301 -t 5 -J"
    assert nmx.client_cmd("192.168.100.11", 5301, 5, omit=1).endswith(" -J -O 1")
    t0 = time.time() + 0.3
    cmd = nmx.client_cmd("192.168.100.11", 5301, 5, 1, t0)
    argv = shlex.split(cmd)
    assert argv[0] == "python3" and float(argv[3]) == pytest.approx(t0, abs=1e-6) and argv[4:6] == ["iperf3", "-c"]
    # the waiting part, with a harmless command in place of iperf3: it starts at the moment, not before
    waited = cmd.split(" iperf3 ")[0] + " echo ok"
    res = subprocess.run(["sh", "-c", waited], capture_output=True, text=True, timeout=30)
    started = float(res.stderr.split()[1])
    assert res.stdout.strip() == "ok" and started >= t0 - 1e-3
    rows = [{"start_offset_ms": 0.4}, {"start_offset_ms": 12.9}, {"start_offset_ms": 3.0}]
    assert nmx.start_spread(rows) == pytest.approx(12.5)
    assert nmx.start_spread(rows + [{"start_offset_ms": None}]) is None


def test_the_receiver_counts_each_flow_over_one_window():
    """The sampler that every receiving node runs: bytes_received of the connections on the test ports, at two
    moments, against what the receiving program itself read in between."""
    import shutil
    import socket
    import subprocess
    import sys
    import threading
    import time

    if shutil.which("ss") is None:
        pytest.skip("needs ss (iproute2)")
    sys.path.insert(0, str(ROOT / "scripts"))
    import net_matrix as nmx

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    log, stop = [], threading.Event()

    def receive():
        conn, _ = srv.accept()
        total = 0
        while not stop.is_set():
            chunk = conn.recv(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            log.append((time.time(), total))
        conn.close()

    def send():
        c = socket.create_connection(("127.0.0.1", port))
        block = b"x" * (64 << 10)
        end = time.time() + 2.6
        while time.time() < end:
            c.sendall(block)
            time.sleep(0.002)
        c.close()

    threads = [threading.Thread(target=receive), threading.Thread(target=send)]
    for t in threads:
        t.start()
    t1 = time.time() + 0.8
    out = subprocess.run(["sh", "-c", nmx.window_cmd(t1, t1 + 1.0, [port])], capture_output=True, text=True,
                         timeout=30).stdout
    for t in threads[::-1]:
        t.join(timeout=10)
    stop.set()
    srv.close()
    w = __import__("json").loads(out.strip().splitlines()[-1])
    counted = w["bytes"][str(port)]

    def read_by(t):
        return max([b for (s, b) in log if s <= t], default=0)

    read = read_by(w["t2"]) - read_by(w["t1"])
    assert w["t2"] - w["t1"] == pytest.approx(1.0, abs=0.2)
    assert counted > 1 << 20                                  # data flowed through the window
    assert abs(counted - read) <= 4 << 20                     # what TCP received ~ what the program read


def test_concurrent_summaries_use_the_common_window_and_say_so():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import net_matrix as nmx

    assert nmx.jain_index([5, 5, 5, 5]) == pytest.approx(1.0)
    assert nmx.jain_index([4, 0, 0, 0]) == pytest.approx(0.25)
    rows = [{"window_bps": 60e6, "received_bps": 80e6, "retransmits": 3},
            {"window_bps": 70e6, "received_bps": 70e6, "retransmits": 4}]
    s = nmx.concurrent_summary(rows)
    assert s["basis"] == "receiver window" and s["sum_mbps"] == pytest.approx(130) and s["retransmits"] == 7
    assert s["jain_index"] == pytest.approx(130 ** 2 / (2 * (60 ** 2 + 70 ** 2)))
    s = nmx.concurrent_summary([{"received_bps": 80e6}, {"window_bps": 1e6, "received_bps": 70e6}])
    assert s["basis"] == "iperf3" and s["sum_mbps"] == pytest.approx(150)


def test_parse_iperf3():
    from net_matrix import parse_iperf3, summarize_bps

    doc = {"start": {"tcp_mss_default": 1448},
           "end": {"sum_sent": {"bits_per_second": 9.5e8, "retransmits": 3},
                   "sum_received": {"bits_per_second": 9.3e8, "bytes": 3.5e8, "seconds": 3.0},
                   "sender_tcp_congestion": "cubic"}}
    r = parse_iperf3(json.dumps(doc))
    assert r["received_bps"] == 9.3e8 and r["retransmits"] == 3 and r["mss"] == 1448 and r["congestion"] == "cubic"
    assert parse_iperf3("not json")["error"]
    assert parse_iperf3(json.dumps({"error": "unable to connect"}))["error"] == "unable to connect"
    s = summarize_bps([9e8, None, 5e8, 7e8])
    assert s["n"] == 3 and s["median_mbps"] == pytest.approx(700) and s["sum_mbps"] == pytest.approx(2100)


# --- counters --------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not Path("/sys/class/net/lo/statistics/tx_bytes").exists(), reason="Linux interface counters")
def test_counters_on_loopback(monkeypatch):
    from nhdp_gnn.netcounters import counter_group, delta, interface_for, snapshot

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    assert interface_for() == "lo"
    a = snapshot("lo")
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        c = socket.create_connection(srv.getsockname())
        s, _ = srv.accept()
        c.sendall(b"x" * 100_000)
        got = 0
        while got < 100_000:
            got += len(s.recv(65536))
        c.close()
        s.close()
    d = delta(a, snapshot("lo"))
    assert d["tx_bytes"] >= 100_000 and d["tx_packets"] > 0 and d["seconds"] >= 0
    assert counter_group() == counter_group() and len(counter_group()) == 12


# --- replay plans ------------------------------------------------------------------------------------------------------
def _traffic(tmp_path: Path) -> Path:
    rows4 = [[0, 2, 0, 1], [3, 0, 0, 0], [0, 0, 0, 4], [1, 0, 2, 0]]
    g = {"models": {m: {"bucket_bytes": [4000 + i], "hidden": 8, "heads": 1, "depth": 2}
                    for i, m in enumerate(("gcn", "gat", "gcnii", "nhdp"))},
         "splits": {"random/4/0": {"rows": rows4}, "metis/4/0": {"rows": rows4}}}
    t = {"meta": {"partitions": ["random", "metis"]}, "graphs": {"toy": g}}
    path = tmp_path / "traffic.json"
    path.write_text(json.dumps(t))
    return path


def test_make_plan(tmp_path):
    from nhdp_gnn.netreplay import make_plan

    plan = make_plan(str(_traffic(tmp_path)), 4)
    names = [a["name"] for a in plan["arms"]]
    assert "toy/nhdp-drop" in names and "toy/gcn-halo/metis" in names and "stage-b/packed" in names
    halo = next(a for a in plan["arms"] if a["name"] == "toy/gat-halo/random")
    assert halo["exchanges"] == 1 and halo["width"] == 8 and halo["buckets"] == [4001]
    packed = next(a for a in plan["arms"] if a["name"] == "stage-b/packed")
    assert packed["allreduces_f64"] == [33800]


def _torchrun(args: list[str], tmp_path: Path, timeout: int = 240) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc-per-node", "2",
           "--master-addr", "127.0.0.1", "--master-port", str(port), *args]
    return subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.mark.skipif(sys.platform != "linux", reason="gloo over loopback, Linux")
def test_netbench_two_ranks(tmp_path):
    out = tmp_path / "nb.json"
    res = _torchrun(["-m", "nhdp_gnn.netbench", "--out", str(out), "--sizes", "8", "4096", "65536",
                     "--budget", "0.02", "--min-iters", "3", "--max-iters", "5", "--counter-calls", "2"], tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    d = json.loads(out.read_text())
    assert d["world_size"] == 2 and d["interface"] == "lo"
    assert set(d["results"]) == {"pingpong", "all_reduce", "broadcast", "all_to_all", "barrier"}
    for op in ("pingpong", "all_reduce", "broadcast", "all_to_all"):
        assert [r["bytes"] for r in d["results"][op]][:1] == [8]
        assert all(r["median_s"] > 0 and r["ci95_s"][0] <= r["median_s"] <= r["ci95_s"][1] for r in d["results"][op])
        assert set(d["fit"][op]) >= {"a_s", "b_s_per_byte"}
    big = d["results"]["all_reduce"][-1]
    assert big["busbw_bytes_per_s"] == pytest.approx(65536 / big["median_s"])        # 2(p-1)/p = 1 at p = 2
    # both ranks share loopback's counters: together they put at least the two payloads on it
    assert sum(big["wire"]["tx_bytes_per_call"]) / 2 >= 65536


@pytest.mark.skipif(sys.platform != "linux", reason="gloo over loopback, Linux")
def test_netreplay_two_ranks(tmp_path):
    traffic = _traffic(tmp_path)
    rows2 = [[0, 5], [7, 0]]
    t = json.loads(traffic.read_text())
    for g in t["graphs"].values():
        g["splits"] = {"random/2/0": {"rows": rows2}}
    t["meta"]["partitions"] = ["random"]
    traffic.write_text(json.dumps(t))
    out = tmp_path / "rp.json"
    res = _torchrun(["-m", "nhdp_gnn.netreplay", "--plan-from", str(traffic), "--out", str(out), "--steps", "3",
                     "--warmup", "1", "--counter-steps", "2"], tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    d = json.loads(out.read_text())
    arms = {a["name"]: a for a in d["arms"]}
    halo = arms["toy/gcn-halo/random"]["wire"]["halo"]
    # rank 0 sends 5 rows forward and 7 gradient rows back, rank 1 the opposite: 12 rows of 8 float32 each
    assert halo["payload_per_rank"] == [12 * 8 * 4, 12 * 8 * 4]
    grad = arms["toy/gcn-drop"]["wire"]["gradient"]
    assert grad["payload_per_rank"] == [4000.0, 4000.0]                 # 2(p-1)/p = 1 at p = 2
    assert arms["stage-b/separate"]["wire"]["stage_b"]["payload_per_rank"] == [33800.0, 33800.0]
    assert all(a["step_s"]["median"] > 0 for a in d["arms"])
