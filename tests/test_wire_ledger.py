"""Every byte a distributed run writes into its TCP connections, against the bytes its own calls must send.

``netcounters.own_tcp`` reads what the kernel recorded for the connections of one process (TCP_INFO), and
``netmodel.WireLedger`` works out what gloo's algorithms make of that process's calls. The two must be equal, byte for
byte. Both hold for one process, so this needs no emulated network and no root: the ranks talk over loopback.
"""
import json
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from nhdp_gnn import netcounters
from nhdp_gnn.netmodel import WireLedger, gloo_barrier, gloo_broadcast, gloo_ring_allreduce

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not hasattr(socket, "TCP_INFO"),
                                reason="needs Linux's record of a TCP connection (TCP_INFO)")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- the kernel's record of this process's connections ----------------------------------------------------------------
def test_own_tcp_counts_what_this_process_wrote_and_nothing_else():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()                                      # a listening socket sends nothing and is not counted
        start = netcounters.own_tcp("127.0.0.1")
        with socket.create_connection(server.getsockname()) as a:
            b, _ = server.accept()
            with b:
                before = netcounters.own_tcp("127.0.0.1")
                assert before["own_connections"] == start["own_connections"] + 2           # both ends are ours
                a.sendall(b"x" * 100_000)
                got = 0
                while got < 100_000:
                    got += len(b.recv(65536))
                b.sendall(b"y" * 7)
                a.recv(7)
                after = netcounters.own_tcp("127.0.0.1")
    assert after["own_written_bytes"] - before["own_written_bytes"] == 100_007
    assert after["own_segments"] > before["own_segments"]
    assert netcounters.own_tcp("127.0.0.1")["own_connections"] == start["own_connections"]           # closed again
    assert netcounters.own_tcp("192.0.2.1")["own_connections"] == 0 and netcounters.own_tcp(None) == {}


def test_reading_the_connections_leaves_no_file_open():
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(20):
        netcounters.own_tcp("127.0.0.1")
    assert len(os.listdir("/proc/self/fd")) == before


# --- gloo's algorithms by hand ----------------------------------------------------------------------------------------
def test_the_ring_all_reduce_in_small_cases():
    # 4 ranks, 32 bytes of 4-byte elements: 8 segments of 4 bytes, 2 per chunk. Each rank sends 3 chunks in the
    # reduce-scatter and 3 in the all-gather, 12 segments of 4 bytes
    assert [gloo_ring_allreduce(32, 4, 4, r) for r in range(4)] == [(48, 12, 12)] * 4
    # one 8-byte element on 4 ranks: one segment holds it, so only the ranks that pass it on send anything
    sent = [gloo_ring_allreduce(8, 8, 4, r)[1] for r in range(4)]
    assert sorted(sent) == [1, 1, 2, 2] and sum(sent) == 6 == 2 * (4 - 1)
    assert gloo_ring_allreduce(64, 4, 1, 0) == (0, 0, 0) and gloo_ring_allreduce(0, 4, 4, 0) == (0, 0, 0)
    for p in (2, 3, 5, 14):                                   # over all ranks: 2 (p - 1) times the buffer, always
        for n in (4, 8, 60, 4096, 3 << 20, (5 << 20) + 4):
            assert sum(gloo_ring_allreduce(n, 4, p, r)[0] for r in range(p)) == 2 * (p - 1) * n


def test_the_broadcast_tree_the_barrier_and_what_ddp_sends_by_itself():
    assert [gloo_broadcast(100, 4, r) for r in range(4)] == [(200, 2, 0), (100, 1, 1), (0, 0, 1), (0, 0, 1)]
    assert gloo_barrier(4) == (0, 2, 2) and gloo_barrier(5) == (0, 3, 3) and gloo_barrier(1) == (0, 0, 0)
    got = []
    for rank in range(4):                                     # 30 gradient tensors in one bucket: 31 + 1 integers
        ledger = WireLedger(rank, 4)
        ledger.ddp_rebuild(tensors=30, buckets=1)
        got.append(ledger.payload + ledger.headers)
    assert got == [640, 416, 96, 96]


def test_a_call_the_ledger_cannot_count_leaves_no_expected_bytes():
    ledger = WireLedger(0, 2)
    ledger.barrier()
    used = {"own_written_bytes": 144, "own_segments": 3, "own_resent_segments": 0, "tx_packets": 3, "tx_bytes": 342}
    assert ledger.window(used)["expected_bytes"] == 144 == ledger.window(used)["written_bytes"]
    ledger.skip("a pickled object")
    assert ledger.window(used)["expected_bytes"] is None and ledger.window(used)["uncounted"] == ["a pickled object"]
    ledger.reset()
    assert ledger.window({})["expected_bytes"] == 0 and ledger.window({})["written_bytes"] is None


# --- gloo itself ------------------------------------------------------------------------------------------------------
def _collectives(rank: int, world: int, port: int, out: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), GLOO_SOCKET_IFNAME="lo")
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(minutes=2))
    ledger, rows = WireLedger(rank, world), []

    def window(name, fn, count):
        dist.barrier()
        ledger.reset()
        a = netcounters.snapshot("lo")
        fn()
        count()
        dist.barrier()
        ledger.barrier()
        w = ledger.window(netcounters.delta(a, netcounters.snapshot("lo")))
        rows.append((name, w["written_bytes"], w["expected_bytes"]))

    for dtype in (torch.float32, torch.float64):
        for n in (1, 2, 3, world, 2 * world + 1, 1000, 262_144 + 3, 700_001):
            t = torch.zeros(n, dtype=dtype)
            nb, el = n * t.element_size(), t.element_size()
            window(f"all_reduce {n} x {el} B", lambda: dist.all_reduce(t), lambda: ledger.allreduce(nb, el))
            window(f"broadcast {n} x {el} B", lambda: dist.broadcast(t, src=0), lambda: ledger.broadcast(nb))
    for n in (world, 1000 * world):
        x, y = torch.zeros(n), torch.zeros(n)
        window(f"all_to_all {4 * n} B", lambda: dist.all_to_all_single(y, x), lambda: ledger.all_to_all(4 * n))
    Path(out, f"rank{rank}.json").write_text(json.dumps(rows))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_gloo_sends_exactly_the_bytes_of_its_algorithms(tmp_path, world):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("this PyTorch has no gloo")
    torch.multiprocessing.spawn(_collectives, args=(world, _free_port(), str(tmp_path)), nprocs=world)
    for r in range(world):
        rows = json.loads((tmp_path / f"rank{r}.json").read_text())
        assert len(rows) == 34 and [x for x in rows if x[1] != x[2]] == []


# --- whole training runs ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model, cut, world, size, one_bucket", [
    ("nhdp", "drop", 2, ["--hidden", "64"], True), ("gcn", "halo", 3, ["--hidden", "64"], True),
    ("gcn", "drop", 2, ["--hidden", "512", "--depth", "5"], False)])            # over 1 MiB: several gradient buckets
def test_a_training_run_sends_exactly_what_its_own_calls_must_send(tmp_path, monkeypatch, model, cut, world, size,
                                                                  one_bucket):
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.config import parse_args
    from nhdp_gnn.distributed import spawn_local

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    cfg = parse_args(["--dataset", "synthetic", "--num_parts", str(world), "--partition", "random", "--norm", "layer",
                      "--model", model, "--cut_edges", cut, "--epochs", "5", "--eval_every", "2", "--threads", "1",
                      *size, "--nhdp_max_iter", "5", "--diagnostics", "false", "--layer_profile", "false", "--save_curves",
                      "false", "--out_dir", str(tmp_path)])
    spawn_local(cfg, world=world, port=_free_port())
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert rec["parameters"]["equal_on_every_rank"] is True and len(rec["parameters"]["sha256"]) == 64
    wire = rec["systems"]["wire"]
    for ranks in (wire["stages_per_rank"], wire["per_rank"]):
        windows = [x["window"] for x in ranks]
        assert len(windows) == world and all(w["uncounted"] == [] for w in windows)
        assert [w["written_bytes"] - w["expected_bytes"] for w in windows] == [0] * world
    calls = wire["per_rank"][0]["window"]["calls"]
    assert calls["broadcast"] == 2                            # DDP's own two, after the first step
    of_gradients = calls["all_reduce"] - 2 * 3                # two sums in each evaluation: epochs 2, 4 and 5
    assert of_gradients == 5 if one_bucket else of_gradients > 5
    assert ("exchange" in calls) is (cut == "halo")
