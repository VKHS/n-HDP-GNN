"""The network smoke test (scripts/net_smoke.sh) without its network, which needs root and runs in the net-smoke workflow:

- every check of scripts/net_smoke_check.py passes on the record of a working network and fails on the record of a
  broken one, so that no check is there only for show;
- the script starts only when everything it needs is there, and says what is missing;
- the committed run (results/net_smoke), and what the documents say of it.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import net_fault  # noqa: E402
import net_smoke_check as nsc  # noqa: E402

SMOKE = ROOT / "scripts" / "net_smoke.sh"
CAMPAIGN = ROOT / "scripts" / "emulated_campaign.sh"
COMMON = ROOT / "scripts" / "net_common.sh"
LINE = nsc.LINE_MBPS


# --- records of a working network -------------------------------------------------------------------------------------
def window(expected=1000, written=None, other=0, segments=50, resent=0) -> dict:
    return {"expected_bytes": expected, "written_bytes": expected if written is None else written,
            "segments": segments, "interface_packets": segments + other, "resent_segments": resent}


def ping_record(pairs=6, received=20, ms=0.06) -> dict:
    return {"ping": {"count": 20, "pairs": [{"received": received}] + [{"received": 20}] * (pairs - 1),
                     "summary": {"median_avg_ms": ms, "min_ms": 0.03}}}


def links_record(rates=(930, 931, 932, 933), congestion="cubic", mss=1448) -> dict:
    return {"pairs": {"flows": [{"received_bps": r * 1e6, "congestion": congestion, "mss": mss} for r in rates]}}


def incast_record(rates=(310, 312, 314), spread=2.0, basis="receiver window") -> dict:
    v = [float(x) for x in rates]
    return {"incast": {"omit_s": 1.0, "start_spread_ms": spread, "flows": [{}] * len(v),
                       "summary": {"basis": basis, "sum_mbps": sum(v), "min_mbps": min(v), "retransmits": 0,
                                   "jain_index": sum(v) ** 2 / (len(v) * sum(x * x for x in v))}}}


def bench_record(p=2, op="all_reduce", windows=None, us=80.0, mbps=930.0, group=1, size=1024, median_s=0.001) -> dict:
    return {"world_size": p, "ranks_per_counter_group": group,
            "results": {op: [{"bytes": size, "median_s": median_s, "wire": {"window": windows or [window()] * p}}]},
            "fit": {"pingpong": {"asymptotic": {"a_s": us * 1e-6, "rate_bytes_per_s": mbps / 8e-6}}}}


def replay_record(drop=()) -> dict:
    names = [f"cora/{m}-drop" for m in ("gcn", "gat", "gcnii", "nhdp")] + ["stage-b/separate", "stage-b/packed"]
    names += [f"cora/{m}-halo/{s}" for m in ("gcn", "gat", "gcnii") for s in ("random", "metis", "community")]
    wire = {"gradient": {"window": [window()] * 4, "tx_bytes_per_rank": [1100] * 4, "payload_per_rank": [1000] * 4}}
    return {"arms": [{"name": n, "wire": wire} for n in names if n not in drop]}


def training_record(p=4, sha="a" * 64, equal=True, last=None, stages=None, epochs=20) -> dict:
    config = {"dataset": "synthetic", "model": "gcn", "cut_edges": "halo", "epochs": 20}
    per = [{"window": window()} for _ in range(p - 1)] + [{"window": last or window()}]
    return {"config": config, "world_size": p, "epochs_run": epochs, "best_epoch": 20, "val": 0.7, "test": 0.7,
            "curves": [{"epoch": 20, "val": 0.7}], "parameters": {"sha256": sha, "equal_on_every_rank": equal},
            "systems": {"wire": {"interface": f"{nsc.PREFIX}e0", "ranks_per_counter_group": 1, "per_rank": per,
                                 "stages_per_rank": stages or [{"window": window()}] * p}}}


def fault_record(fault="kill", struck=True, codes=(1, 1, 1, -9), after=(1.0, 1.2, 1.0, 0.0), kinds=None, back=0.4) -> dict:
    kinds = kinds or ["connection closed"] * 3 + ["none"]
    return {"fault": fault, "struck": struck, "action": "struck" if struck else "not struck: the job was not at work",
            "world": 4, "victim": 3, "victim_link_mb_before_fault": 30.0 if struck else 0.0,
            "victim_link_mb_per_s_at_fault": 20.0 if struck else 0.0, "exit_codes": list(codes),
            "stopped_after_fault_s": list(after), "answers_again_after_s": back if fault == "link-down" else None,
            "errors": {str(i): {"kind": k, "line": "" if k == "none" else f"RuntimeError: [x.cc:1] {k}. This is typically"}
                       for i, k in enumerate(kinds)}}


CUT = dict(fault="link-down", codes=(1, 1, 1, 1), after=(31.0, 31.0, 31.0, 31.0), kinds=["time limit"] * 4)


def check(out: Path, step: str, records: dict, **options) -> dict:
    """Run the checks of ``step`` on ``records`` (file name -> content); returns {check: result} and tests that the
    exit status says whether one failed."""
    out.mkdir(parents=True, exist_ok=True)
    for name, rec in records.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(json.dumps(rec))
    args = [step, "--out", str(out), "--nodes", str(options.pop("nodes", 4))]
    for k, v in options.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    status = nsc.main(args)
    lines = [json.loads(x) for x in (out / "checks.jsonl").read_text().splitlines()]
    seen = {x["check"]: x["result"] for x in lines if x["step"] == step}
    assert status == (1 if "FAIL" in seen.values() else 0)
    return seen


def failed(seen: dict) -> list[str]:
    return [k for k, v in seen.items() if v == "FAIL"]


# --- each check catches its fault -------------------------------------------------------------------------------------
PING = {"ping.json": ping_record(), "links.json": links_record()}
SLOW_S = 2 * 3 * (1 << 20) * 1538 / 1448 * 8 / 100e6           # what a 100 Mbit/s link needs for its share of 4 MiB
BROKEN = [
    # step, records of a working network, the same with one thing broken, the check that must catch it
    ("ping", {"ping.json": ping_record()}, {"ping.json": ping_record(received=19)}, "every pair answers every ping"),
    ("ping", {"ping.json": ping_record()}, {"ping.json": ping_record(pairs=5)}, "every pair answers every ping"),
    ("ping", {"ping.json": ping_record()}, {"ping.json": ping_record(ms=1.5)}, "round trip"),
    ("links", {"links.json": links_record()}, {"links.json": links_record((930, 500, 932, 933))},
     "every link alone carries 1 Gbit/s Ethernet's goodput"),
    ("links", {"links.json": links_record()}, {"links.json": links_record((930, 931, 932))},
     "every link alone carries 1 Gbit/s Ethernet's goodput"),
    ("links", {"links.json": links_record()}, {"links.json": links_record((930, 931, 932, 960))}, "no link exceeds it"),
    ("links", {"links.json": links_record()}, {"links.json": links_record(congestion="bbr")},
     "TCP with CUBIC and 1448 data bytes per packet"),
    ("incast", {"incast.json": incast_record()}, {"incast.json": incast_record((400, 400, 400))},
     "the receiving port carries no more than its line"),
    ("incast", {"incast.json": incast_record()}, {"incast.json": incast_record((200, 200, 200))},
     "the receiving port stays full"),
    ("incast", {"incast.json": incast_record()}, {"incast.json": incast_record((480, 450, 5))}, "no sender starves"),
    ("incast", {"incast.json": incast_record()}, {"incast.json": incast_record(spread=1500)},
     "every sender sends during the whole count"),
    ("incast", {"incast.json": incast_record()}, {"incast.json": incast_record(basis="iperf3")},
     "every sender sends during the whole count"),
    ("netbench-p2", {**PING, "netbench-p2.json": bench_record()},
     {**PING, "netbench-p2.json": bench_record(windows=[window(), window(written=1048)])}, "all-reduce: to the byte"),
    ("netbench-p2", {**PING, "netbench-p2.json": bench_record()},
     {**PING, "netbench-p2.json": bench_record(windows=[window(), window(other=5)])},
     "all-reduce: nothing else on the links"),
    ("netbench-p2", {**PING, "netbench-p2.json": bench_record()}, {**PING, "netbench-p2.json": bench_record(group=2)},
     "each rank alone on its node"),
    ("netbench-p2", {**PING, "netbench-p2.json": bench_record()}, {**PING, "netbench-p2.json": bench_record(us=5)},
     "a small message takes at least half a ping, and less than 2 ms"),
    ("netbench-p2", {**PING, "netbench-p2.json": bench_record()}, {**PING, "netbench-p2.json": bench_record(mbps=700)},
     "large messages move at the link's rate"),
    ("netbench-pN", {"netbench-p4.json": bench_record(4)},
     {"netbench-p4.json": bench_record(4, windows=[window()] * 3 + [window(written=999)])}, "all-reduce: to the byte"),
    ("replay", {"replay-p4.json": replay_record()}, {"replay-p4.json": replay_record(drop=["cora/gat-halo/metis"])},
     "every arm of the communication study replayed"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record(epochs=7), "train-halo-loopback/a.json": training_record(epochs=7)},
     "the run trains to its last epoch on every node"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record(last=window(written=996)), "train-halo-loopback/a.json": training_record()},
     "all traffic of the run (stages A and B, training, evaluations): to the byte"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record(stages=[{"window": window(written=1)}] * 4),
      "train-halo-loopback/a.json": training_record()},
     "all traffic of the run (stages A and B, training, evaluations): to the byte"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record(equal=False), "train-halo-loopback/a.json": training_record(equal=False)},
     "every rank ends with the same model"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record(sha="b" * 64)},
     "the network changes nothing in the result"),
    ("train-halo", {"train-halo/a.json": training_record(), "train-halo-loopback/a.json": training_record()},
     {"train-halo/a.json": training_record()}, "the network changes nothing in the result"),
    ("killed-rank", {"killed-rank.json": fault_record()}, {"killed-rank.json": fault_record(struck=False)},
     "struck while the training was at work"),
    ("killed-rank", {"killed-rank.json": fault_record()}, {"killed-rank.json": fault_record(codes=(1, 0, 1, -9))},
     "every other rank notices and stops with an error"),
    ("killed-rank", {"killed-rank.json": fault_record()},
     {"killed-rank.json": fault_record(kinds=["connection closed", "other", "connection closed", "none"])},
     "every other rank notices and stops with an error"),
    ("killed-rank", {"killed-rank.json": fault_record()}, {"killed-rank.json": fault_record(after=(1, 31, 1, 0))},
     "they stop at once"),
    ("link-down", {"link-down.json": fault_record(**CUT)},
     {"link-down.json": fault_record(**{**CUT, "kinds": ["connection closed"] * 4})},
     "every rank notices and stops with an error"),
    ("link-down", {"link-down.json": fault_record(**CUT)},
     {"link-down.json": fault_record(**{**CUT, "codes": (1, 1, 1, 124)})}, "every rank notices and stops with an error"),
    ("link-down", {"link-down.json": fault_record(**CUT)},
     {"link-down.json": fault_record(**{**CUT, "after": (31, 31, 31, 240)})}, "they stop when the time limit runs out"),
    ("link-down", {"link-down.json": fault_record(**CUT)},
     {"link-down.json": fault_record(**{**CUT, "after": (2, 31, 31, 31)})}, "they stop when the time limit runs out"),
    ("link-down", {"link-down.json": fault_record(**CUT)}, {"link-down.json": fault_record(**CUT, back=None)},
     "the node is back when its cable is"),
    ("delay", {"ping.json": ping_record(ms=0.1), "delay.json": ping_record(ms=1.2)},
     {"ping.json": ping_record(ms=0.1), "delay.json": ping_record(ms=0.6)},
     "a delay of 250 µs per hop adds four hops to a round trip"),
]


@pytest.mark.parametrize("step, good, bad, caught_by", BROKEN, ids=[f"{b[0]}: {b[3]}" for b in BROKEN])
def test_a_check_passes_on_a_working_network_and_fails_on_a_broken_one(tmp_path, step, good, bad, caught_by):
    seen = check(tmp_path / "good", step, good)
    assert failed(seen) == [] and seen[caught_by] == "PASS"
    assert failed(check(tmp_path / "bad", step, bad)) == [caught_by]


def test_a_slow_link_sets_the_pace_and_no_more(tmp_path, monkeypatch):
    monkeypatch.setattr(nsc, "shaped", lambda node, dev, mbit: mbit == 1000)     # the links are back: needs a star
    pace = "one link at 100 Mbit/s sets the pace of the ring all-reduce"
    for name, factor, wrong in (("good", 1.05, []), ("fast", 0.3, [pace]), ("stalls", 2.0, [pace])):
        rec = bench_record(4, size=4 << 20, median_s=factor * SLOW_S)
        assert failed(check(tmp_path / name, "slow-link", {"slow-link.json": rec})) == wrong
    monkeypatch.setattr(nsc, "shaped", lambda node, dev, mbit: False)
    rec = bench_record(4, size=4 << 20, median_s=1.05 * SLOW_S)
    assert failed(check(tmp_path / "left", "slow-link", {"slow-link.json": rec})) == ["the link is back at 1 Gbit/s"]


def test_a_job_that_was_not_struck_shows_nothing_about_the_fault(tmp_path):
    seen = check(tmp_path, "killed-rank", {"killed-rank.json": fault_record(struck=False)}, status=1)
    assert seen == {"struck while the training was at work": "FAIL"}


def test_bytes_that_were_not_counted_are_a_failure_not_a_pass(tmp_path):
    blind = [window(), {**window(), "written_bytes": None}]
    seen = check(tmp_path / "a", "netbench-p2", {**PING, "netbench-p2.json": bench_record(windows=blind)})
    assert failed(seen) == ["all-reduce: to the byte", "all-reduce: nothing else on the links"]
    uncounted = training_record(last={**window(), "expected_bytes": None})
    seen = check(tmp_path / "b", "train-halo", {"train-halo/a.json": uncounted, "train-halo-loopback/a.json": training_record()})
    assert [x for x in failed(seen) if x.endswith("to the byte")]


def test_a_step_without_a_record_or_with_a_failed_command_fails_with_the_reason(tmp_path, capsys):
    log = tmp_path / "step.err"
    log.write_text("Traceback (most recent call last):\n  ...\nRuntimeError: no route\nsome later note\n")
    assert check(tmp_path / "a", "replay", {}, log=log) == {"the step runs and leaves its record": "FAIL"}
    assert "RuntimeError: no route" in capsys.readouterr().out
    assert failed(check(tmp_path / "b", "ping", {"ping.json": ping_record()}, status=3)) == \
        ["the step runs and leaves its record"]
    assert failed(check(tmp_path / "c", "ping", {"ping.json": {"ping": {}}})) == ["the record is complete"]


def test_the_replay_asks_for_the_arms_the_study_holds_for_that_many_ranks(tmp_path):
    halo = [n["name"] for n in replay_record()["arms"] if "halo" in n["name"]]
    rec = {"replay-p6.json": replay_record(drop=halo)}                # the study counted halos on 2, 4, 8 and 14 ranks
    assert failed(check(tmp_path, "replay", rec, nodes=6)) == []


# --- skips, controls, reports -----------------------------------------------------------------------------------------
def test_a_kernel_without_netem_skips_the_delay(tmp_path):
    (tmp_path / "delay.skip").write_text("--delay-us needs the netem qdisc\n")
    assert list(check(tmp_path, "delay", {}).values()) == ["SKIP"]


@pytest.mark.parametrize("name", sorted(nsc.CONTROLS))
def test_a_control_passes_only_when_the_check_in_question_failed(tmp_path, name):
    step, wanted, _ = nsc.CONTROLS[name]
    for case, results, ok in (("caught", ["FAIL"], True), ("missed", ["PASS"], False), ("did-not-run", [], False)):
        folder = tmp_path / case / "controls" / name
        folder.mkdir(parents=True)
        lines = [{"step": step, "check": "another check", "result": "FAIL", "value": 0}]
        lines += [{"step": step, "check": wanted, "result": r, "value": 1} for r in results]
        (folder / "checks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        seen = check(tmp_path / case, name, {})
        assert (failed(seen) == []) is ok and len(seen) == 1 and "FAIL" not in next(iter(seen))


def test_every_failure_says_what_it_means(tmp_path, capsys):
    for step in nsc.STEPS:
        assert nsc.hint(step, "the step runs and leaves its record"), step
    for step, _, _, caught_by in BROKEN:
        assert nsc.hint(step, caught_by), (step, caught_by)
    assert "nhdp_gnn/netmodel.py does not count" in nsc.hint("replay", "gradients, halos and stage B: to the byte")
    check(tmp_path, "links", {"links.json": links_record((1, 1, 1, 1))})
    assert "what it means: This machine did not carry 1 Gbit/s on one link" in capsys.readouterr().out
    nsc.main(["report", "--out", str(tmp_path)])
    assert "  This machine did not carry 1 Gbit/s on one link" in (tmp_path / "report.md").read_text()


def test_every_control_names_a_check_that_exists():
    source = (ROOT / "scripts" / "net_smoke_check.py").read_text()
    for step, wanted, _ in nsc.CONTROLS.values():
        assert step in nsc.STEPS
        assert wanted in source or wanted.split(": ", 1)[1] in source, wanted


def test_the_report_counts_only_verdicts_as_checks(tmp_path):
    check(tmp_path, "ping", {"ping.json": ping_record(), "meta.json": {"code": "abc1234", "nodes": 4}})
    check(tmp_path, "incast", {"incast.json": incast_record()})
    assert nsc.main(["report", "--out", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["counts"] == {"PASS": 6, "FAIL": 0, "SKIP": 0, "INFO": 2}
    assert "**6 checks: 6 passed, 0 failed.** 0 skipped; 2 values reported" in (tmp_path / "report.md").read_text()
    check(tmp_path, "links", {"links.json": links_record((1, 1, 1, 1))})
    assert nsc.main(["report", "--out", str(tmp_path)]) == 1
    assert "- **links**, every link alone carries" in (tmp_path / "report.md").read_text()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert nsc.main(["report", "--out", str(empty)]) == 1             # nothing checked is no success


def test_repeated_runs_give_the_passes_and_the_range_of_every_check(tmp_path):
    for k, ms in enumerate((0.05, 0.07, 1.4), start=1):
        check(tmp_path / f"run{k}", "ping", {"ping.json": ping_record(ms=ms)})
        nsc.main(["report", "--out", str(tmp_path / f"run{k}")])
    assert nsc.main(["repeat", "--out", str(tmp_path)]) == 1
    text = (tmp_path / "repeat.md").read_text()
    assert "# Network smoke test, 3 runs" in text and "| ping | round trip | 2 of 3 | 0.05 to 1.4 |" in text
    assert "| ping | every pair answers every ping | 3 of 3 |" in text


# --- the fault injector -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line, kind", [
    ("[rank0]: RuntimeError: [unbound_buffer.cc:78] Timed out waiting 30000ms for recv operation to complete", "time limit"),
    ("[rank1]: RuntimeError: [pair.cc:545] Read error [192.168.100.13]:678: No route to host.", "TCP gave up"),
    ("[rank1]: RuntimeError: [pair.cc:545] Read error [192.168.100.13]:678: Connection timed out.", "TCP gave up"),
    ("[rank2]: RuntimeError: [pair.cc:545] Read error [192.168.100.14]:5: Connection reset by peer.", "connection closed"),
    ("[rank2]: RuntimeError: Connection closed by peer [192.168.100.14]:1", "connection closed"),
    ("ModuleNotFoundError: No module named 'torch'", "other"),
    ("a line that names no exception", "none")])
def test_the_kind_of_a_ranks_last_error(tmp_path, line, kind):
    log = tmp_path / "rank.err"
    log.write_text(f"ValueError: an earlier one\n{line}\n" if kind != "none" else line + "\n")
    assert net_fault.error_of(log)["kind"] == kind
    assert net_fault.error_of(tmp_path / "missing")["kind"] == "no log"


def test_what_a_rank_said_is_quoted_without_gloos_file_names():
    line = ("[rank0]: RuntimeError: Got the following error when running the callback: RuntimeError: "
            "[/build/gloo/transport/tcp/pair.cc:545] Read error [192.168.100.14]:16: Connection reset by peer. This is "
            "typically caused by a remote worker hanging")
    assert nsc.gist(line) == "Read error [192.168.100.14]:16: Connection reset by peer"


# --- the emulator and the script --------------------------------------------------------------------------------------
def test_the_emulators_link_command_takes_down_or_up_not_both():
    import emulate_star

    with pytest.raises(SystemExit) as e:
        emulate_star.main(["link", "--node", "1", "--down", "--up"])
    assert e.value.code == 2


def test_a_second_star_gets_names_of_its_own():
    code = "import sys; sys.path.insert(0, 'scripts'); import emulate_star as e; print(e.ns(3), e.inner(3), e.outer(3), e.SWITCH, e.BRIDGE)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "NHDP_STAR": "abc"}, text=True,
                         capture_output=True)
    assert out.stdout.split() == ["abcn3", "abce3", "abcv3", "abcsw", "abcbr"]
    bad = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "NHDP_STAR": "a;b"}, text=True,
                         capture_output=True)
    assert bad.returncode == 1 and "NHDP_STAR must be" in bad.stderr


def smoke(tmp_path: Path, script: Path = SMOKE, **env) -> subprocess.CompletedProcess:
    """The script with ``env``, which must stop it before it asks for root or builds anything."""
    base = {k: v for k, v in os.environ.items() if k not in ("NODES", "RUNS", "ONLY", "OUT", "LOGS", "OUTPUTS", "PYTHON")}
    dirs = {"OUT": str(tmp_path / "out"), "LOGS": str(tmp_path / "logs"), "OUTPUTS": str(tmp_path / "zips")}
    return subprocess.run(["bash", str(script)], env={**base, **dirs, **env}, capture_output=True, text=True, timeout=120)


def common(commands: str, **env) -> str:
    """What ``commands`` print after scripts/net_common.sh was sourced as the two scripts source it."""
    r = subprocess.run(["bash", "-uo", "pipefail", "-c", f'TITLE=T REPO="$PWD" SELF="$PWD/scripts/x.sh"; source "{COMMON}"; '
                        + commands], cwd=ROOT, env={**os.environ, **env}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


linux = pytest.mark.skipif(sys.platform != "linux", reason="the script needs Linux")


@linux
@pytest.mark.parametrize("env, says", [({"NODES": "2"}, "NODES must be 3 or more"), ({"NODES": "x"}, "NODES must be"),
                                       ({"RUNS": "0"}, "RUNS must be 1 or more"),
                                       ({"ONLY": "pong"}, "ONLY=pong names no step. The steps are:"),
                                       ({"NHDP_STAR": "Not/ok"}, "NHDP_STAR must be 1 to 8 lower-case letters")])
def test_the_script_refuses_nonsense(tmp_path, env, says):
    r = smoke(tmp_path, **env)
    assert r.returncode == 2 and says in r.stderr and list(tmp_path.iterdir()) == []


@linux
@pytest.mark.parametrize("script, title", [(SMOKE, "The network smoke test"), (CAMPAIGN, "The emulated campaign")])
def test_the_scripts_say_which_python_lacks_what_and_build_nothing(tmp_path, script, title):
    bare = tmp_path / "python"
    bare.write_text("#!/bin/sh\necho 'lacks torch (ModuleNotFoundError: No module named torch)' >&2\nexit 1\n")
    bare.chmod(0o755)
    r = smoke(tmp_path, script, PYTHON=str(bare))
    assert r.returncode == 2 and f"{title} did not start." in r.stderr
    assert "No Python that can run this repository was found" in r.stderr
    assert f"{bare} lacks torch" in r.stderr and "Activate the environment" in r.stderr
    assert not (tmp_path / "out").exists()


@linux
def test_a_pytorch_too_new_for_pytorch_geometric_is_named_with_the_remedy(tmp_path):
    # PyTorch 2.16 without torch.jit.script, and a PyTorch Geometric that calls it when it is imported
    for name, text in (("torch", "__version__ = '2.16.0'\nimport torch.jit"), ("torch/jit", ""),
                       ("torch_geometric", "import torch\ntorch.jit.script")):
        (tmp_path / "stubs" / name).mkdir(parents=True)
        (tmp_path / "stubs" / name / "__init__.py").write_text(text + "\n")
    r = smoke(tmp_path, PYTHON=sys.executable, PYTHONPATH=str(tmp_path / "stubs"))
    assert r.returncode == 2 and "module 'torch.jit' has no attribute 'script'" in r.stderr
    assert 'a PyTorch before 2.16, which this PyTorch Geometric needs: pip install "torch<2.16"' in r.stderr


@linux
def test_a_machine_without_the_memory_for_the_ranks_is_told_so(tmp_path):
    r = smoke(tmp_path, NODES="100000", PYTHON="/bin/false")
    assert r.returncode == 2 and "100000 ranks need about 50000000 MB of free memory" in r.stderr
    assert "MB of free memory" not in smoke(tmp_path, NODES="100000", ONLY="ping", PYTHON="/bin/false").stderr


@linux
def test_numbers_have_a_point_whatever_the_language_of_the_machine():
    # a Swedish or German locale prints 0,5, which no program here can read back
    assert common('awk "BEGIN {print 30 / 60}"; printf "%.1f\\n" 0.5', LC_ALL="sv_SE.UTF-8", LC_NUMERIC="sv_SE.UTF-8") \
        .split() == ["0.5", "0.5"]


@linux
def test_options_in_front_of_sudo_reach_the_script_and_its_own_win():
    # what the sudo process still has of the calling shell, against what was given to the script itself
    assert common('unset NODES ONLY; USER_ENV=(NODES=6 RUNS=2 "ONLY=a b" OTHER=x); RUNS=1; caller_options NODES RUNS ONLY; '
                  'echo "$NODES/$RUNS/$ONLY/${OTHER:-not taken}"') == "6/1/a b/not taken"


@linux
def test_the_python_that_can_run_the_repository_is_found_and_named():
    pytest.importorskip("torch_geometric")
    out = common('find_python; echo "$PYTHON"; echo "$META"', PYTHON=sys.executable).splitlines()
    assert Path(out[0]).exists() and os.path.samefile(out[0], sys.executable)
    meta = json.loads(out[1])
    assert {"code", "python", "torch", "pyg", "kernel"} <= set(meta) and "interpreter" not in meta
    assert str(Path(sys.executable).parent) not in out[1]              # no path of the machine in a record


@linux
def test_the_script_does_not_delete_a_folder_it_did_not_make(tmp_path):
    thesis = tmp_path / "out" / "thesis.tex"
    thesis.parent.mkdir()
    thesis.write_text("four years\n")
    r = smoke(tmp_path, PYTHON="/bin/false")                          # stops here in any case
    assert r.returncode == 2 and "was not made by this script" in r.stderr and thesis.read_text() == "four years\n"


@linux
def test_the_script_is_valid_and_its_steps_are_the_checkers():
    assert subprocess.run(["bash", "-n", str(SMOKE)]).returncode == 0
    text = SMOKE.read_text()
    listed = " ".join(re.findall(r'^STEPS\+?="([^"]*)"', text, flags=re.M)).split()
    assert listed == list(nsc.STEPS)
    for step in nsc.STEPS:
        assert re.search(rf"^\s*(?:if ! )?(?:step|control) {step}\b", text, flags=re.M), step
    for script in (SMOKE, CAMPAIGN):
        assert "source scripts/net_common.sh" in script.read_text()
        assert "python3 " not in re.sub(r"^#.*$|#.*$", "", script.read_text(), flags=re.M)   # root's python3 has no torch
        if shutil.which("shellcheck"):
            r = subprocess.run(["shellcheck", "-x", "-S", "error", str(script)], cwd=ROOT, capture_output=True, text=True)
            assert r.returncode == 0, r.stdout


# --- the committed runs, and what the documents say of them -----------------------------------------------------------
STORED = ROOT / "results" / "net_smoke"
WORDS = {1: "one", 2: "two", 5: "five", 6: "six", 10: "ten"}


def squeezed(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def runs():
    rep = json.loads((STORED / "repeat.json").read_text())
    return rep, {(c["step"], c["check"]): c["values"] for c in rep["checks"]}


def test_every_committed_run_passed_every_check_at_one_clean_commit(runs):
    rep, _ = runs
    assert rep["runs"] == 10 and {m["code"] for m in rep["meta"]} == {rep["meta"][0]["code"]}
    assert all(m["code_dirty"] is False and m["nodes"] == 4 for m in rep["meta"])
    assert all(c == {"PASS": 55, "FAIL": 0, "SKIP": 1, "INFO": 7} for c in rep["counts"])
    for c in rep["checks"]:
        assert len(c["results"]) == len(c["values"]) == 10 and len(set(c["results"])) == 1, c["check"]
        assert nsc.hint(c["step"], c["check"]) or c["results"][0] in ("INFO", "SKIP"), c["check"]
    first = json.loads((STORED / "run1" / "report.json").read_text())
    assert first["counts"] == rep["counts"][0] and [c["value"] for c in first["checks"]] == [c["values"][0] for c in rep["checks"]]
    assert "no netem qdisc" in (STORED / "run1" / "delay.skip").read_text()


def of_github(pattern: str) -> list[float]:
    """Every number in the group of ``pattern`` over the lines of the six runs on GitHub."""
    found = []
    for system in json.loads((STORED / "github.json").read_text())["systems"]:
        for c in system["checks"]:
            if m := re.search(pattern, c["line"]):
                found += [float(x) for x in re.findall(r"[\d.]+", m.group(1))]
    return found


def test_the_runs_on_github():
    rec = json.loads((STORED / "github.json").read_text())
    assert [s["image"] for s in rec["systems"]] == ["ubuntu-26.04", "ubuntu-24.04"]
    for s in rec["systems"]:
        assert s["counts"] == {"PASS": 168, "FAIL": 0, "SKIP": 0, "INFO": 21} and s["code"] == "6243373"
        assert s["firewall"] == {"forward_policy": "DROP", "bridged_frames_pass_iptables": "1"}
        for run in (1, 2, 3):                                 # the same checks in every run, and every step of the test
            assert {c["step"] for c in s["checks"] if c["run"] == run} == set(nsc.STEPS)
    readme = squeezed(STORED / "README.md")
    assert rec["run"] in readme and f"**{sum(s['counts']['PASS'] for s in rec['systems'])} of 336 checks passed**" in readme


def test_the_documents_quote_the_committed_runs(runs):
    rep, v = runs
    n, page, readme = rep["runs"], squeezed(ROOT / "docs" / "NETWORK.md"), squeezed(STORED / "README.md")

    def of(step, start):
        return next(x for (s, c), x in v.items() if s == step and c.startswith(start))

    def flat(xs):
        return [y for x in xs for y in x]

    def span(xs, digits=1, scale=1.0):
        return f"{scale * min(xs):.{digits}f} to {scale * max(xs):.{digits}f}"

    links, port = flat(of("links", "every link alone")), of("incast", "the receiving port stays full")
    slow = of("slow-link", "one link at 100")
    floor = slow[0]["least_possible_ms"]
    exact = [x for (_, c), xs in v.items() if c.endswith(": to the byte") for x in xs]
    other = [x for (_, c), xs in v.items() if c.endswith(": nothing else on the links") for x in xs]
    windows, gb = sum(x["windows"] for x in exact), sum(x["megabytes"] for x in exact) / 1e3
    resent = sum(x["resent_segments"] for x in other)
    assert all(x["bytes_off"] == 0 and "not_counted" not in x for x in exact) and set(of_github(r"bytes off (\d+)")) == {0}
    killed = flat(of("killed-rank", "they stop at once"))
    pulled = flat(of("link-down", "they stop when the time limit runs out"))
    g_windows = int(sum(of_github(r"to the byte: windows (\d+)")))
    g_gb = sum(of_github(r"to the byte: windows \d+, megabytes ([\d.]+)")) / 1e3
    g_links, g_delay = of_github(r"goodput: \[([^\]]*)\]"), of_github(r"added ms ([\d.]+)")
    same = [s for s in json.loads((STORED / "github.json").read_text())["systems"] for c in s["checks"]
            if c["line"].startswith("the network changes nothing in the result") and c["result"] == "PASS"]
    for quote in (f"Mbit/s | {span(links)} | {span(g_links)} | {0.95 * LINE:.1f} to {1.002 * LINE:.1f} |",
                  f"Mbit/s | {span(port)} | {span(of_github('the receiving port stays full: ([0-9.]+)'))} | "
                  f"{0.95 * LINE:.1f} to {1.005 * LINE:.1f} |",
                  f"Mbit/s | {span(of('incast', 'no sender starves'))} | {span(of_github('no sender starves: ([0-9.]+)'))} | "
                  f"at least {0.1 * LINE / 3:.1f} |",
                  f"µs | {span(of('ping', 'round trip'), 0, 1e3)} | {span(of_github('^round trip: ([0-9.]+)'), 0, 1e3)} | below 1000 |",
                  f"Mbit/s | {span([x['ping_pong_mbps'] for x in of('netbench-p2', 'large messages')])} | "
                  f"{span(of_github('ping pong mbps ([0-9.]+)'))} | at least 90% of one flow |",
                  f"ms | {span([x['measured_ms'] for x in slow])} | {span(of_github('measured ms ([0-9.]+)'))} | "
                  f"{0.98 * floor:.1f} to {1.3 * floor:.1f} |",
                  f"ms | skipped | {span(g_delay, 2)} | 0.99 to 1.35 |",
                  f"| **0** in {windows} windows, {gb:.1f} GB | **0** in {g_windows} windows, {g_gb:.1f} GB | 0 |",
                  f"| **0** of {2 * n} | **0** of {len(same)} | 0 |",
                  f"TCP sent {resent + int(sum(of_github(r'resent segments ([0-9]+)'))):,} segments again",
                  f"a check that fails in more than {100 * (1 - 0.05 ** (1 / (n + 6))):.0f}% of runs",
                  f"In all, {550 + 336} of {550 + 336}.",
                  f"after {span(killed, 2)} s", f"after {span(pulled)} s"):
        assert quote in page, quote
    total = sum(c["PASS"] for c in rep["counts"])
    for quote in (f"at code `{rep['meta'][0]['code']}`", f"**{total} of {total} checks passed",
                  f"In {windows} windows ({windows // n} per run, {gb:.1f} GB in all)",
                  f"at most {max(x['largest_difference_packets'] for x in other)} packets more or fewer",
                  f"TCP sent {resent:,} segments again", f"on a link: {span(links, 0)} Mbit/s",
                  f"into one port: {span(port, 0)} Mbit/s", f"after {span(killed, 2)} s", f"after {span(pulled)} s",
                  f"in all {2 * n} trainings", f"added {span(g_delay, 2)} ms to a round trip",
                  f"The links carried {span(g_links)} Mbit/s, and in {g_windows} windows ({g_gb:.1f} GB) not one byte was off"):
        assert quote in readme, quote


def test_the_default_time_limit_as_measured():
    recs = [json.loads(p.read_text()) for p in sorted(STORED.glob("link-down-default-*.json"))]
    assert len(recs) == 2 and all(r["struck"] and r["exit_codes"] == [1, 1, 1] for r in recs)
    assert all("--net_timeout_min" not in r["command"] for r in recs)
    ends = [(r["errors"][str(i)]["kind"], r["stopped_after_fault_s"][i]) for r in recs for i in range(r["world"])]
    tcp, limit = ([t for k, t in ends if k == kind] for kind in ("TCP gave up", "time limit"))
    assert len(tcp) + len(limit) == len(ends) and min(tcp) >= 924.6 and all(1800 <= t < 1802 for t in limit)
    page, readme = squeezed(ROOT / "docs" / "NETWORK.md"), squeezed(STORED / "README.md")
    assert (f"{WORDS[len(tcp)]} of {WORDS[len(ends)]} ranks after {min(tcp) / 60:.1f} to {max(tcp) / 60:.1f} min; "
            f"{WORDS[len(limit)]} after {limit[0] / 60:.1f} min") in page
    assert (f"{WORDS[len(tcp)]} of {WORDS[len(ends)]} ranks stopped after {min(tcp) / 60:.1f} to {max(tcp) / 60:.1f} "
            "minutes") in readme


def test_how_ranks_ended_after_101_kills():
    from math import comb

    rec = json.loads((STORED / "killed-ranks.json").read_text())
    before, after = rec["interpreter_shuts_down"], rec["run_program"]
    for x in (before, after):
        ends = [c for k in x["every_kill"] for c in k["exit_codes"]]
        assert len(x["every_kill"]) == x["kills"] and len(ends) == x["surviving_ranks"] == 3 * x["kills"]
        assert (ends.count(1), ends.count(-6)) == (x["ended_with_status_1"], x["aborted"]) and set(ends) <= {1, -6}
        assert all(e == "connection closed" for k in x["every_kill"] for e in k["errors"])
    a, n, b, m = before["aborted"], before["surviving_ranks"], after["aborted"], after["surviving_ranks"]
    p = sum(comb(m, i) * comb(n, a + b - i) for i in range(b + 1)) / comb(n + m, a + b)       # one-sided Fisher test
    for path in (STORED / "README.md", ROOT / "CHANGELOG.md", ROOT / "nhdp_gnn" / "utils.py"):
        assert f"{a} of {n}" in squeezed(path) and f"none of {m}" in squeezed(path), path
    assert f"{before['kills']} further kills {a} of {n} surviving ranks" in squeezed(STORED / "README.md")
    assert f"in {after['kills']} kills none of {m} did (one-sided Fisher test, p = {p:.3f}" in squeezed(STORED / "README.md")


def test_no_record_holds_a_path_of_the_machine():
    for path in STORED.rglob("*"):
        if path.is_file():
            assert not re.search(r"/home/|/root\b|/tmp/|/usr/", path.read_text(encoding="utf-8")), path
