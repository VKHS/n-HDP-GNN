"""nhdp_gnn.repeat: repeating published runs and judging the comparison."""
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from nhdp_gnn import repeat as R

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"dataset": "tag+nodes=400+community_size=40", "model": "sgc", "regime": "semi", "semi_per_class": 5, "depth": 2, "epochs": 5,
          "patience": 5, "out_dir": "runs/tiny", "seed": 0}


def _write(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "runs.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in records)
    return folder


def _record(key, seconds=60.0, test=0.8, cpu="A", simd=("avx2", "avx512f"), **config):
    return {"key": key, "config": {**CONFIG, **config}, "val": 0.7, "test": test, "best_epoch": 3, "timings": {"train_s": seconds, "stages_s": 0.0},
            "environment": {"cpu_model": cpu, "cpu_simd": simd and list(simd), "python": "3.12", "packages": {"numpy": "2.5"}}, "source": "x", "sweep": "tiny"}


# ----------------------------------------------------------------------------- the draw
def test_a_sample_is_drawn_by_its_seed_and_takes_the_folders_in_turn(tmp_path):
    a = _write(tmp_path / "a", [_record(f"a{i:03d}") for i in range(200)])
    b = _write(tmp_path / "b", [_record(f"b{i:03d}") for i in range(5)])
    files = R.record_files([a, b])
    draw = lambda seed, n=8: [r["key"] for r in R.pick(files, sample=n, seed=seed)[0]]  # noqa: E731
    assert draw(1) == draw(1) != draw(2) and len(set(draw(1))) == 8
    assert Counter(k[0] for k in draw(1)) == {"a": 4, "b": 4}           # 200 runs do not crowd out 5
    assert Counter(k[0] for k in draw(1, 20)) == {"a": 15, "b": 5}      # a small folder is used up, nothing twice


def test_the_scatter_of_the_seeds_stands_next_to_a_difference(tmp_path):
    rows = [_record(f"k{i}", seed=i, test=0.8 + i / 100) for i in range(3)] + [_record("alone", seed=0, depth=9)]
    got = {r["key"]: r["seed_sd"] for r in R.read(_write(tmp_path / "a", rows) / "runs.jsonl.gz")}
    assert got["k0"] == got["k2"] == pytest.approx(1.0) and got["alone"] is None
    row = R.compare({**rows[0], "seed_sd": got["k0"]}, _record("k0", test=0.79, cpu="B"))
    text = R.report([row], [], R.judge([row], []), Counter())
    assert "| 80.00 | 79.00 | -1.00 | 1.0 | other score; another CPU model |" in text


def test_what_does_not_fit_is_left_out_of_a_draw_with_its_reason_but_not_when_asked_for(tmp_path):
    long, big = _record("long", seconds=3600), {**_record("big"), "peak_rss_mb": 40_000}
    wide, plain, bare = {**_record("wide"), "world_size": 64}, _record("plain"), {k: v for k, v in _record("bare").items() if k != "timings"}
    f = R.record_files([_write(tmp_path / "a", [long, big, wide, plain, bare])])
    got, left = R.pick(f, sample=10, max_minutes=10, memory_gb=16, cores=4)
    assert [r["key"] for r in got] == ["plain"] and sum(left.values()) == 4
    assert set(left) == {"longer than 10 minutes", "for more memory than this machine has",
                         "for more processes than this machine has cores", "without a recorded time"}
    assert [r["key"] for r in R.pick(f, keys=["long"])[0]] == ["long"]  # asked for by name: no filter


def test_filters_read_the_configuration(tmp_path):
    f = R.record_files([_write(tmp_path / "a", [_record("k1", model="sgc", seed=1), _record("k2", model="gcn", seed=2), _record("k3", model="gcn", seed=3)])])
    assert [r["key"] for r in R.pick(f, only={"model": "gcn", "seed": "1|2"})[0]] == ["k2"]
    with pytest.raises(SystemExit, match="does not exist"):
        R.record_files([tmp_path / "nowhere"])


# ----------------------------------------------------------------------------- the judgement
def test_the_same_machine_must_give_the_same_digits():
    old = _record("k")
    same = R.compare(old, _record("k"))
    assert same["identical"] and same["same_score"] and same["verdict"] == "identical in every digit"
    other = R.compare(old, _record("k", test=0.8000001))
    assert not other["identical"] and other["same_machine"] and "although CPU, instruction sets and versions are the same" in other["verdict"]
    assert not R.judge([other], [])["reproduced"] and "1 runs differ" in R.judge([other], [])["problems"][0]


def test_one_cpu_model_can_be_two_machines():
    """GitHub's AMD EPYC 9V74 comes with and without AVX-512, and OpenBLAS then takes another kernel: the last digits differ."""
    old, fewer, unknown = _record("k"), _record("k", test=0.8000001, simd=("avx2",)), _record("k", test=0.8000001, simd=None)
    r = R.compare(old, fewer)
    assert r["same_machine"] is False and r["same_instructions"] is False
    assert r["verdict"] == "other score; the same CPU model with other instruction sets" and R.judge([r], [])["reproduced"]
    r = R.compare(unknown, old)                                     # an earlier record, which does not name them
    assert r["same_machine"] is None and r["same_instructions"] is None
    assert r["verdict"] == "other score; the record does not name the instruction sets of its CPU" and R.judge([r], [])["reproduced"]


def test_another_machine_may_round_differently_but_not_shift_the_mean():
    pair = lambda i, d: R.compare(_record(f"k{i}", cpu="A"), _record(f"k{i}", test=0.8 + d / 100, cpu="B"))  # noqa: E731
    noisy = [pair(i, d) for i, d in enumerate((1.0, -1.2, 0.4, -0.3, 0.0, 0.1))]
    assert noisy[4]["same_score"] and noisy[0]["verdict"] == "other score; another CPU model"
    assert R.judge(noisy, [])["reproduced"]
    shifted = R.judge([pair(i, 2.0 + 0.1 * i) for i in range(6)], [])
    assert not shifted["reproduced"] and "clearly away from zero" in shifted["problems"][0]
    small = R.judge([pair(i, 0.2 + 0.001 * i) for i in range(6)], [])
    assert small["reproduced"] and small["mean"] == pytest.approx(0.2, abs=0.01)       # below half a point


def test_a_missing_result_is_never_a_success():
    ok = R.compare(_record("k"), _record("k"))
    s = R.judge([ok], [{"source": "x", "key": "z", "run": "r", "reason": "ValueError: no"}])
    assert not s["reproduced"] and "1 of 2 runs gave no result" in s["problems"]
    assert not R.judge([], [])["reproduced"]
    text = R.report([ok], [{"source": "x", "key": "z", "run": "r", "reason": "ValueError: no"}], s, Counter({"without a recorded time": 3}))
    assert "Not reproduced: 1 of 2 runs gave no result" in text and "ValueError: no" in text and "Not in the draw: 3 runs without a recorded time." in text


def test_reports_of_several_machines_are_judged_together(tmp_path, capsys):
    pair = lambda i, d: R.compare(_record(f"k{i}", cpu="A"), _record(f"k{i}", test=0.8 + d / 100, cpu="B"))  # noqa: E731
    for part in (0, 1):
        R.conclude([pair(4 * part + i, 1.5 + 0.1 * i) for i in range(4)], [], Counter(), tmp_path / str(part))
    capsys.readouterr()
    code = R.main(["--combine", str(tmp_path / "0/report.json"), str(tmp_path / "1/report.json"), "--out", str(tmp_path / "all")])
    done = json.loads((tmp_path / "all" / "report.json").read_text())
    assert code == 1 and done["runs"] == 8 and len(done["comparisons"]) == 8 and "clearly away from zero" in capsys.readouterr().out


def test_runs_that_exist_already_are_compared_without_training(tmp_path, capsys):
    published = _write(tmp_path / "published", [_record("k1"), _record("k2", seed=1), _record("k3", seed=2), {**_record("traffic"), "test": None}])
    mine = tmp_path / "runs" / "tiny"                                   # as nhdp_gnn.sweep leaves them
    mine.mkdir(parents=True)
    (mine / "k1.json").write_text(json.dumps(_record("k1", cpu="B")))
    (mine / "k2.json").write_text(json.dumps(_record("k2", seed=1, test=0.79, cpu="B")))
    (mine / "k3.failed.json").write_text(json.dumps({"key": "k3", "config": CONFIG, "failure": {"reason": "memory", "detail": "too big"}}))
    out = tmp_path / "report"
    assert R.main([str(published), "--against", str(tmp_path / "runs"), "--out", str(out)]) == 0
    said, done = capsys.readouterr().out, json.loads((out / "report.json").read_text())
    assert "2 of 3 published runs are in" in said and done["runs"] == 2 and done["identical"] == 1 and list(done["not_drawn"].values()) == [1]
    # the same from a packed file; the same machine must give the same digits
    packed = _write(tmp_path / "packed", [_record("k2", seed=1, test=0.79)]) / "runs.jsonl.gz"
    assert R.main([str(published), "--against", str(packed)]) == 1 and "although CPU, instruction sets and versions are the same" in capsys.readouterr().out
    # nothing in common is no success
    assert R.main([str(published), "--against", str(_write(tmp_path / "other", [_record("z")]))]) == 1
    assert "no run was repeated" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="does not exist"):
        R.main([str(published), "--against", str(tmp_path / "nowhere")])


def test_what_was_not_drawn_is_counted_once_per_draw(tmp_path, capsys):
    pair = lambda i: R.compare(_record(f"k{i}"), _record(f"k{i}"))  # noqa: E731
    long, bare = Counter({"longer than 10 minutes": 5}), Counter({"longer than 10 minutes": 2, "without a recorded time": 1})
    for name, left, places in (("a0", long, ["results"]), ("a1", long, ["results"]), ("b0", bare, ["artifacts"])):
        R.conclude([pair(0)], [], left, tmp_path / name, places)
    assert R.main(["--combine", *(str(tmp_path / n / "report.json") for n in ("a0", "a1", "b0")), "--out", str(tmp_path / "all")]) == 0
    done = json.loads((tmp_path / "all" / "report.json").read_text())
    assert done["not_drawn"] == {"longer than 10 minutes": 7, "without a recorded time": 1} and done["drawn_from"] == ["artifacts", "results"]
    assert "Not in the draw: 7 runs longer than 10 minutes, 1 run without a recorded time." in capsys.readouterr().out


# ----------------------------------------------------------------------------- the whole way, with a real run
def test_a_recorded_run_comes_back_to_the_last_digit(tmp_path, capsys):
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.config import config_from_dict
    from nhdp_gnn.train import run

    cfg = config_from_dict({**CONFIG, "out_dir": str(tmp_path / "runs"), "cache_dir": str(tmp_path / "cache"), "threads": 1})
    record = json.loads(json.dumps(run(cfg)))
    record["config"]["out_dir"] = "runs/tiny"
    folder = _write(tmp_path / "published", [record])
    out = tmp_path / "again"
    assert R.main([str(folder), "--out", str(out), "--workers", "1"]) == 0
    done = json.loads((out / "report.json").read_text())
    assert done["reproduced"] and done["identical"] == done["same_machine"] == 1
    assert "identical in every digit" in (out / "report.md").read_text()
    # a record that does not belong to its configuration's results is caught
    wrong = _write(tmp_path / "wrong", [{**record, "test": record["test"] + 0.01}])
    assert R.main([str(wrong), "--workers", "1"]) == 1
    assert "1 runs differ although CPU, instruction sets and versions are the same" in capsys.readouterr().out
    # and so is one whose key is not that of its configuration
    foreign = _write(tmp_path / "foreign", [{**record, "key": "0" * 12}])
    assert R.main([str(foreign), "--workers", "1"]) == 1
    assert "in this version its configuration is another run" in capsys.readouterr().out


def test_published_records_can_be_drawn_and_know_their_runner(capsys):
    assert R.main([str(ROOT / "results"), "--sample", "12", "--seed", "3", "--dry-run"]) == 0
    assert "12 runs" in capsys.readouterr().out
    assert R.runner_of("table3_semi") == "nhdp_gnn.train:run" and R.runner_of("comm_study").startswith("nhdp_gnn.distributed")
    assert R.runner_of("tag_probe") == "nhdp_gnn.tagprobe:run"
