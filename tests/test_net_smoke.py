"""The checks of the network smoke test (scripts/net_smoke_check.py) on records written here: they pass on records of
a working network and fail on records of a broken one, and the report counts them. The smoke test itself needs root
and runs in the net-smoke workflow (scripts/net_smoke.sh)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import net_smoke_check as nsc  # noqa: E402

LINE = nsc.LINE_MBPS
MiB4 = 4 << 20


def write(out: Path, name: str, rec: dict) -> None:
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(rec))


def results(out: Path) -> list[tuple[str, str]]:
    return [(x["check"], x["result"]) for x in map(json.loads, (out / "checks.jsonl").read_text().splitlines())]


def run(out: Path, what: str, **kw) -> int:
    args = [what, "--out", str(out), "--nodes", str(kw.pop("nodes", 4))]
    for k, v in kw.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    return nsc.main(args)


def incast(total: float, shares: list[float], basis="receiver window") -> dict:
    flows = [{"window_bps": total * s / sum(shares) * 1e6} for s in shares]
    v = [f["window_bps"] / 1e6 for f in flows]
    return {"incast": {"senders": len(shares), "start_spread_ms": 3.0, "flows": flows,
                       "summary": {"basis": basis, "sum_mbps": sum(v), "median_mbps": sorted(v)[len(v) // 2],
                                   "jain_index": sum(v) ** 2 / (len(v) * sum(x * x for x in v))}}}


def netbench(p: int, ratio: dict, a_us=90.0, mbps=930.0, median_s=0.1) -> dict:
    res = {}
    for op, per_rank in ratio.items():
        res[op] = [{"bytes": MiB4, "median_s": median_s, "ci95_s": [median_s * 0.9, median_s * 1.1],
                    "wire": {"tx_bytes_per_call": [r * MiB4 for r in per_rank]}}]
    return {"ranks_per_counter_group": 1, "results": res,
            "fit": {"pingpong": {"asymptotic": {"a_s": a_us * 1e-6, "rate_bytes_per_s": mbps / 8e-6}}}}


def test_incast_passes_when_the_port_is_full_and_shared_and_fails_above_the_line(tmp_path):
    write(tmp_path, "incast.json", incast(0.99 * LINE, [1, 1.1, 0.9]))
    assert run(tmp_path, "incast") == 0
    bad = tmp_path / "bad"
    bad.mkdir()
    write(bad, "incast.json", incast(1.2 * LINE, [1, 1, 1]))          # more than the port can carry
    assert run(bad, "incast") == 1
    assert ("the receiving port carries no more than its line", "FAIL") in results(bad)
    unfair = tmp_path / "unfair"
    unfair.mkdir()
    write(unfair, "incast.json", incast(0.95 * LINE, [10, 1, 1]))     # one sender takes the port
    assert run(unfair, "incast") == 1
    assert ("the senders share the port", "FAIL") in results(unfair)


def test_netbench_recognises_gloos_algorithms_from_the_bytes_per_call(tmp_path):
    p, o = 4, 1.047
    ok = {"all_reduce": [1.5 * o] * 4, "broadcast": [2 * o, 1 * o, 0.0, 0.0], "all_to_all": [0.75 * o] * 4}
    write(tmp_path, "netbench-p4.json", netbench(p, ok))
    assert run(tmp_path, "netbench-pN", nodes=p) == 0
    wrong = tmp_path / "wrong"
    wrong.mkdir()                                                     # a tree all-reduce: 2 log2(p) sizes per rank
    write(wrong, "netbench-p4.json", netbench(p, {**ok, "all_reduce": [4 * o] * 4}))
    assert run(wrong, "netbench-pN", nodes=p) == 1
    assert ("all_reduce: bytes on the wire per call, 4 MiB", "FAIL") in results(wrong)


def test_training_needs_the_wire_to_carry_at_least_what_the_code_counts(tmp_path):
    def rec(tx):
        return {"test": 0.7, "systems": {"cut_edges": "halo", "bytes_per_step_sent_per_rank": 1000.0,
                                         "halo": {"halo_nodes": 50, "bytes_per_step_sent_total": 400.0},
                                         "wire": {"interface": "nhdpe0", "steps": 10, "ranks_per_counter_group": 1,
                                                  "per_rank": [{"tx_bytes": tx, "tcp_retrans_segs": 0}] * 4}}}
    write(tmp_path, "train-halo/run.json", rec(11000))                # 10 steps x 1000 B, plus headers
    assert run(tmp_path, "train-halo") == 0
    short = tmp_path / "short"
    short.mkdir()
    write(short, "train-halo/run.json", rec(5000))                    # less on the wire than the code sent
    assert run(short, "train-halo") == 1
    assert ("the wire carries at least what the code counts", "FAIL") in results(short)


def test_a_slow_link_must_set_the_pace_of_the_ring(tmp_path):
    p = 4
    floor = 2 * (p - 1) / p * MiB4 * (1538 / 1448) * 8 / 100e6
    write(tmp_path, "netbench-p4.json", netbench(p, {"all_reduce": [1.57] * 4}, median_s=0.06))
    write(tmp_path, "netbench-p4-slow.json", netbench(p, {"all_reduce": [1.57] * 4}, median_s=1.05 * floor))
    assert run(tmp_path, "slow-link") == 0
    fast = tmp_path / "fast"
    fast.mkdir()                                                      # faster than the slow link allows: not shaped
    write(fast, "netbench-p4.json", netbench(p, {"all_reduce": [1.57] * 4}, median_s=0.06))
    write(fast, "netbench-p4-slow.json", netbench(p, {"all_reduce": [1.57] * 4}, median_s=0.3 * floor))
    assert run(fast, "slow-link") == 1


@pytest.mark.parametrize("codes, after, ok", [([1, 1, 1, -9], 2.0, True), ([1, 0, 1, -9], 2.0, False),
                                              ([124, 124, 124, 124], 300.0, False), ([1, 1, 1, 1], 31.0, True)])
def test_a_fault_must_stop_every_other_rank_with_an_error_and_soon(tmp_path, codes, after, ok):
    write(tmp_path, "killed-rank.json", {"victim": 3, "exit_codes": codes, "seconds_after_fault": after, "errors": {}})
    assert (run(tmp_path, "killed-rank", fault_limit=60) == 0) is ok


def test_a_missing_record_fails_a_missing_netem_skips_and_the_report_counts(tmp_path):
    assert run(tmp_path, "replay") == 1                               # no record: the step did not work
    (tmp_path / "delay.skip").write_text("RuntimeError: --delay-us needs the netem qdisc\n")
    assert run(tmp_path, "delay") == 0
    write(tmp_path, "meta.json", {"code": "abc1234", "nodes": 4})
    assert nsc.main(["report", "--out", str(tmp_path)]) == 1
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["counts"] == {"PASS": 0, "FAIL": 1, "SKIP": 1}
    md = (tmp_path / "report.md").read_text()
    assert "**0 passed, 1 failed, 1 skipped.**" in md and "| delay |" in md


def test_the_emulators_link_command_takes_down_or_up_not_both():
    import emulate_star

    with pytest.raises(SystemExit) as e:
        emulate_star.main(["link", "--node", "1", "--down", "--up"])
    assert e.value.code == 2


def test_the_committed_smoke_run_and_what_the_documents_say_of_it():
    rep = json.loads((ROOT / "results" / "net_smoke" / "report.json").read_text())
    assert rep["meta"]["code_dirty"] is False and rep["meta"]["nodes"] == 4
    assert rep["counts"] == {"PASS": 45, "FAIL": 0, "SKIP": 1}
    skipped = [c for c in rep["checks"] if c["result"] == "SKIP"]
    assert [c["step"] for c in skipped] == ["delay"] and "netem" in skipped[0]["value"]
    by = {(c["step"], c["check"]): c["value"] for c in rep["checks"]}
    links = by[("links", "every link alone carries traffic")]
    slow = by[("slow-link", "one link at 100 Mbit/s sets the pace of the ring all-reduce")]
    fast = by[("slow-link", "slower than with every link at 1 Gbit/s")]
    killed = by[("killed-rank", "they stop soon after the fault")]
    down = by[("link-down", "they stop soon after the fault")]
    halo = by[("train-halo", "the wire carries at least what the code counts")]
    nhdp = by[("train-nhdp", "the wire carries at least what the code counts")]
    text = " ".join((ROOT / "results" / "net_smoke" / "README.md").read_text().split())
    for quote in (f"each link alone {min(links):.0f} to {max(links):.0f} Mbit/s",
                  f"took {slow['one_100mbit_ms']:.0f} ms, against the {slow['its_bytes_at_100mbit_ms']:.0f} ms",
                  f"and {fast['1gbit_ms']:.0f} ms with every link at 1 Gbit/s",
                  f"stops the others within {killed:.1f} s", f"{down:.0f} s after the fault",
                  f"{halo['ratio']:.3f} times the bytes the code counted", f"{nhdp['ratio']:.3f} times for n-HDP-GNN",
                  "45 checks passed, none failed, one was skipped"):
        assert quote in text, quote
    page = " ".join((ROOT / "docs" / "NETWORK.md").read_text().split())
    assert "45 checks passed and one was skipped" in page and f"{down:.0f} s after the fault" in page
