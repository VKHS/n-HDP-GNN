#!/usr/bin/env python
"""Reproduce what this repository publishes.

    python scripts/reproduce.py tables      # every table and quoted number again from the run records: a minute, no download
    python scripts/reproduce.py runs        # 8 random published runs again, next to their records: about 10 minutes
    python scripts/reproduce.py figures     # every chart drawn again from the records: seconds
    python scripts/reproduce.py studies     # the studies that train nothing, measured again, value by value: about 15 minutes
    python scripts/reproduce.py list        # every result: its runs, what they cost, and the command that repeats all of them

``tables`` proves that the published tables follow from the published records.  For every sweep in results/ it builds the
tables again with scripts/make_tables.py and compares every file with the committed one; for artifacts/tag it does the
same with scripts/tag_artifacts.py; and it runs the tests that work out again every number quoted in the documents.
``runs`` proves that the records follow from the code: it trains published runs again (``python -m nhdp_gnn.repeat``, whose
options it takes) and compares the scores.  ``studies`` measures again what needs no training: the statistical study
(examples/bnp), stages A and B on Cora and CiteSeer (artifacts) and the traffic of a training step (results/net_traffic).
A check that cannot run is reported as skipped, never as passed.  docs/REPRODUCING.md says what may differ on another
machine, and why.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import importlib.util
import io
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RESULTS = ROOT / "results"
# the tests that compute the numbers quoted in the documents again from the committed records
QUOTED = ("test_comm_study", "test_network_results", "test_bnp_study", "test_tuned_comparison", "test_cpu_comparison",
          "test_committed_outputs", "test_tag_artifacts", "test_reproduce")
# written by another step than make_tables.py: (file, by what)
OTHER_FILES = {("tuned_search", "choices.json"): "scripts/tune.py select"}
# results without a sweep: (folder, content, command, time, needs)
STUDIES = (
    ("examples/bnp", "the statistical study: DP, HDP and nested HDP", "python examples/bnp_demo.py --out runs/bnp", "9 min", "2 MB download"),
    ("artifacts", "stages A and B, the partitions and propagation without training on five real graphs",
     "python -m nhdp_gnn.artifacts --out runs/artifacts", "15 min", "57 MB download"),
    ("results/net_traffic", "what a training step sends, counted from the partitions", "python scripts/net_traffic.py --out runs/net_traffic",
     "2 min", "57 MB download, pymetis"),
    ("examples/output", "the demonstration on a planted graph", "python examples/demo.py --train yes --out runs/demo", "10 min", "PyTorch"),
    ("results/net_emulated", "the 14-machine network, emulated on one computer", "./scripts/emulated_campaign.sh", "20 min", "Linux, sudo"),
    ("results/net_smoke", "the smoke test of the network code", "./scripts/net_smoke.sh", "4 min", "Linux, sudo"),
)
# charts drawn from committed records: (script, its arguments with {out} and {copy}, folder of the committed pictures)
CHARTS = (
    ("scripts/make_net_figures.py", ("--out", "{out}"), "docs/images"),
    ("scripts/make_comm_figures.py", ("--out", "{out}"), "docs/images"),
    ("scripts/make_figures.py", ("--artifacts", "{copy}", "--out", "{out}"), "artifacts/figures"),      # also writes a table there
    ("scripts/make_testbed_figures.py", ("--out", "{out}"), "docs/images"),
    ("scripts/make_tag_figures.py", ("--out", "{out}"), "."),
)
DOCUMENT = ROOT / "docs" / "REPRODUCING.md"
MARKS = {"costs": ("<!-- costs, written by scripts/reproduce.py list --write -->", "<!-- end of costs -->"),
         "studies": ("<!-- studies, written by scripts/reproduce.py list --write -->", "<!-- end of studies -->"),
         "repeated": ("<!-- repeated runs, written by scripts/reproduce.py list --write -->", "<!-- end of repeated runs -->")}


# ----------------------------------------------------------------------------- tables
def sweeps() -> list[str]:
    """The sweeps in results/ whose records and sweep file are here."""
    return [d.name for d in sorted(RESULTS.iterdir()) if (d / "summary.json").exists() and (d / "runs.jsonl.gz").exists()
            and (ROOT / "configs" / f"{d.name}.toml").exists()]


def content(path: Path) -> bytes:
    """What a file says: a gzip file is compared by its text, because its bytes depend on the zlib version."""
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def rebuild(name: str, out: Path) -> None:
    """The tables of one sweep, from its committed records alone."""
    import make_tables
    import unpack_results

    only = json.loads((RESULTS / name / "summary.json").read_text(encoding="utf-8")).get("only") or {}
    unpack_results.unpack(RESULTS / name, out / "runs")
    argv = [f"configs/{name}.toml", "--runs", str(out / "runs"), "--out", str(out / "tables")]
    if only:
        argv += ["--only", ",".join(f"{k}={v}" for k, v in only.items())]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.chdir(ROOT):
        make_tables.main(argv)


def differences(name: str) -> tuple[int, list[str]]:
    """(files compared, files that are not what the records give) for one folder in results/."""
    with tempfile.TemporaryDirectory(prefix="nhdp-tables-") as tmp:
        rebuild(name, Path(tmp))
        new = {p.name: content(p) for p in (Path(tmp) / "tables").iterdir()}
    old = {p.name: content(p) for p in (RESULTS / name).iterdir() if p.is_file() and (name, p.name) not in OTHER_FILES}
    return len(old), sorted(f for f in set(old) | set(new) if old.get(f) != new.get(f))


def tag_study_differences() -> tuple[int, list[str]] | None:
    """The same for artifacts/tag and the sections of README.md and docs/TAG.md that are written from it."""
    import tag_artifacts as ta
    import tag_study

    if not (ta.OUT / "README.md").exists():
        return None
    p, chosen = tag_study.protocol(), json.loads(tag_study.CHOSEN.read_text(encoding="utf-8"))["arms"]
    want = {ta.OUT / k: v for k, v in ta.files(p, chosen).items()} | {ROOT / k: v for k, v in ta.documents(p, chosen).items()}
    return len(want), [str(k.relative_to(ROOT)) for k, v in want.items() if not k.exists() or k.read_text(encoding="utf-8") != v]


def quoted_numbers() -> tuple[str, str]:
    """Runs the tests of QUOTED; ("ok" | "failed" | "skipped", what pytest says)."""
    if importlib.util.find_spec("pytest") is None:
        return "skipped", "needs pytest (pip install pytest)"
    files = [f"tests/{t}.py" for t in QUOTED if (ROOT / "tests" / f"{t}.py").exists()]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files], cwd=ROOT, capture_output=True, text=True)
    last = next((x for x in reversed(r.stdout.splitlines()) if re.search(r"passed|failed|error", x)), r.stdout[-200:] + r.stderr[-200:])
    return ("ok" if r.returncode == 0 else "failed"), re.sub(r"\s*in [\d.]+s.*", "", last).strip("= ")


def tables(names=()) -> int:
    rows, bad, skipped = [], 0, 0
    for name in names or sweeps():
        n, diff = differences(name)
        bad += bool(diff)
        rows.append((f"results/{name}", f"{n} files", "same as committed" if not diff else "DIFFERENT: " + ", ".join(diff)))
        print("  ".join((rows[-1][0].ljust(30), rows[-1][1].ljust(10), rows[-1][2])), flush=True)
    if not names:
        tag = tag_study_differences()
        status = "skipped: not built yet" if tag is None else "same as committed" if not tag[1] else "DIFFERENT: " + ", ".join(tag[1])
        bad, skipped = bad + bool(tag and tag[1]), skipped + (tag is None)
        rows.append(("artifacts/tag", f"{tag[0]} files" if tag else "", status))
        print("  ".join((rows[-1][0].ljust(30), rows[-1][1].ljust(10), rows[-1][2])), flush=True)
        state, said = quoted_numbers()
        bad, skipped = bad + (state == "failed"), skipped + (state == "skipped")
        rows.append(("numbers quoted in the documents", "", f"{state}: {said}"))
        print("  ".join((rows[-1][0].ljust(30), rows[-1][1].ljust(10), rows[-1][2])), flush=True)
    print(f"\n{'Everything that was checked follows from the records' if not bad else f'{bad} parts differ from the records'}"
          + (f"; {skipped} skipped." if skipped else "."))
    return 1 if bad else 0


# ----------------------------------------------------------------------------- studies
def _script(*argv, cwd=ROOT) -> None:
    r = subprocess.run([sys.executable, *map(str, argv)], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1])


def _values(old: dict, new: dict, leave_out=()) -> tuple[int, int, list]:
    """(values, equal in every digit, [(name, committed, now)] that differ beyond nine digits)."""
    from nhdp_gnn.artifacts import _agree, _flat, _is_time

    a, b = _flat(old), _flat(new)
    keys = [k for k in a if not any(k.startswith(x) for x in leave_out) and not _is_time(k)]
    return (len(keys), sum(k in b and (a[k] == b[k] or a[k] != a[k]) for k in keys),
            [(k, a[k], b.get(k)) for k in keys if k not in b or not _agree(k, a[k], b[k])])


def pictures(old: Path, new: Path) -> tuple[int, list[str]]:
    """(pictures drawn, names of those that are not pixel for pixel the committed ones)."""
    from PIL import Image, ImageChops

    names, other = sorted(p.relative_to(new) for p in new.rglob("*.png")), []
    for n in names:
        if not (old / n).exists():
            other.append(f"{n} (not committed)")
            continue
        x, y = (Image.open(d / n).convert("RGB") for d in (old, new))
        if x.size != y.size or ImageChops.difference(x, y).getbbox() is not None:
            other.append(str(n))
    return len(names), other


def figures() -> int:
    """Every chart again from the records.  Where fonts and library builds are the same, the pictures are the committed ones
    pixel for pixel; elsewhere text sits a pixel further left or right.  So other pixels are no failure; a script that
    stops or draws nothing is one.  The numbers behind the charts are what ``tables`` compares."""
    if importlib.util.find_spec("matplotlib") is None:
        print("skipped: needs matplotlib")
        return 0
    bad = drawn = same = 0
    for script, argv, committed in CHARTS:
        with tempfile.TemporaryDirectory(prefix="nhdp-figures-") as tmp:
            out, copy = Path(tmp) / "out", Path(tmp) / "copy"
            out.mkdir()
            if "{copy}" in argv:
                shutil.copytree(ROOT / "artifacts", copy, ignore=shutil.ignore_patterns("tag"))
            try:
                _script(script, *(a.format(out=out, copy=copy) for a in argv))
                n, other = pictures(ROOT / committed, out)
            except Exception as e:                       # noqa: BLE001 -- reported, the other scripts go on
                n, other = 0, [f"{type(e).__name__}: {e}"]
        bad, drawn, same = bad + (n == 0), drawn + n, same + n - (len(other) if n else 0)
        print(f"{script:32} " + (f"{n} drawn, {n - len(other)} pixel for pixel as committed" if n else f"nothing drawn: {other[0]}"), flush=True)
    print(f"\n{drawn} pictures drawn, {same} pixel for pixel the committed ones."
          + ("" if same == drawn else " Other fonts or library builds place text a little differently; the numbers behind the charts\n"
                                      "are what `tables` compares."))
    return 1 if bad else 0


def study_statistics(tmp: Path) -> tuple[int, int, list, str]:
    _script("examples/bnp_demo.py", "--out", tmp, "--seeds", 10)
    old = ROOT / "examples" / "bnp"
    return (*_values(json.loads((old / "results.json").read_text()), json.loads((tmp / "results.json").read_text()), ("provenance",)),
            "{1} of {0} figures pixel for pixel as committed".format(*(lambda n, other: (n, n - len(other)))(*pictures(old, tmp))))


def study_stages(tmp: Path) -> tuple[int, int, list, str]:
    from nhdp_gnn import artifacts

    graphs, old = ["cora", "citeseer"], ROOT / "artifacts"
    recorded = json.loads((old / "manifest.json").read_text())["louvain_backend"]
    _script("-m", "nhdp_gnn.artifacts", "--datasets", *graphs, "--louvain-backend", recorded, "--out", tmp)
    parts = artifacts.compare(old, tmp, graphs).values()
    return (sum(p["values"] for p in parts), sum(p["equal"] for p in parts), [d for p in parts for d in p["different"]],
            f"MADGap moves by at most {max(p['madgap_moves_by'] for p in parts):.3f}")


def study_traffic(tmp: Path) -> tuple[int, int, list, str]:
    _script("scripts/net_traffic.py", "--out", tmp)
    old = ROOT / "results" / "net_traffic"
    n, same, diff = _values(json.loads((old / "traffic.json").read_text()), json.loads((tmp / "traffic.json").read_text()), ("meta.code_", "check.seconds"))
    lines = content(old / "checks.jsonl.gz") == content(tmp / "checks.jsonl.gz")
    return n, same, diff + ([] if lines else [("checks.jsonl.gz", "", "another text")]), "the check of all 1,617 runs of the communication study " + ("is the same" if lines else "differs")


REPEATED = {"statistics": ("examples/bnp", study_statistics, ("matplotlib", "PIL")), "stages": ("artifacts", study_stages, ()),
            "traffic": ("results/net_traffic", study_traffic, ("pymetis", "torch"))}


def studies(names=()) -> int:
    bad = skipped = 0
    for name in names or REPEATED:
        folder, measure, needs = REPEATED[name]
        missing = [m for m in needs if importlib.util.find_spec(m) is None]
        if missing:
            skipped += 1
            print(f"{folder:22} skipped: needs {' and '.join(missing)}", flush=True)
            continue
        print(f"{folder:22} measuring ...", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix="nhdp-study-") as tmp:
                n, same, diff, note = measure(Path(tmp))
        except Exception as e:                           # noqa: BLE001 -- reported, the other studies go on
            bad += 1
            print(f"{folder:22} no result: {type(e).__name__}: {e}", flush=True)
            continue
        bad += bool(diff)
        print(f"{folder:22} {n:,} values: {same:,} equal in every digit, {n - same - len(diff):,} within the tolerance, {len(diff):,} different; {note}", flush=True)
        for k, x, y in diff[:5]:
            print(f"{'':22}   {k}: {x} committed, {y} now")
    print(f"\n{'The studies come back' if not bad else f'{bad} studies differ or gave no result'}" + (f"; {skipped} skipped." if skipped else "."))
    return 1 if bad else 0


# ----------------------------------------------------------------------------- list
def cost(folder: Path) -> dict:
    """Runs, failures, hours, longest run and memory of a folder's records, and the data they need."""
    from nhdp_gnn.repeat import minutes, read

    rows = read(folder / "runs.jsonl.gz")
    t = [m for m in map(minutes, rows) if m is not None]
    failures = folder / "failures.jsonl.gz"
    n_failed = sum(1 for line in gzip.open(failures, "rt") if line.strip()) if failures.exists() else 0
    data = sorted({str(r["config"]["dataset"]).split("+")[0] for r in rows})
    return {"runs": len(rows), "failed": n_failed, "hours": sum(t) / 60, "timed": len(t), "longest": max(t, default=0.0),
            "memory": max(((r.get("peak_rss_mb") or 0) / 1024 for r in rows), default=0.0),
            "download": "OGB" if any(d.startswith("ogbn") for d in data) else "" if all(d in ("tag", "synthetic") for d in data) else "57 MB",
            "sweeps": sorted({r["sweep"] for r in rows})}


def listed() -> list[dict]:
    out = [{"folder": f"results/{n}", "command": f"python -m nhdp_gnn.sweep configs/{n}.toml --workers 4", **cost(RESULTS / n)} for n in sweeps()]
    tag = ROOT / "artifacts" / "tag"
    for d in sorted(tag.iterdir()) if tag.exists() else ():
        if (d / "runs.jsonl.gz").exists():
            c = cost(d)
            out.append({"folder": f"artifacts/tag/{d.name}", "command": f"python -m nhdp_gnn.sweep configs/{c['sweeps'][0]}.toml --workers 4", **c})
    return out


def cost_table() -> str:
    """The tables of docs/REPRODUCING.md: what every sweep cost on the machines that made the records."""
    rows = listed()
    hours = lambda c: "not recorded" if not c["timed"] else f"{c['hours']:,.0f}" if c["hours"] >= 10 else f"{c['hours']:.1f}"  # noqa: E731
    lines = ["| result | runs | hours | longest run | largest run | download | sweep file |", "|---|---|---|---|---|---|---|"]
    for c in rows:
        files = "<br>".join(f"`{x}`" for x in c["sweeps"])
        lines.append(f"| [{c['folder']}](../{c['folder']}/README.md) | {c['runs']:,}" + (f" and {c['failed']} failed" if c["failed"] else "")
                     + f" | {hours(c)} | {f'{c['longest']:.0f} min' if c['timed'] else 'not recorded'} | "
                     f"{f'{c['memory']:.1f} GB' if c['memory'] else 'not recorded'} | {c['download'] or 'none'} | {files} |")
    lines.append(f"| **together** | **{sum(c['runs'] for c in rows):,}** | **{sum(c['hours'] for c in rows):,.0f}** | | | | |")
    return "\n".join(lines) + "\n"


def study_table() -> str:
    lines = ["| result | content | command | time | needs |", "|---|---|---|---|---|"]
    lines += [f"| [{f}](../{f}/{'demo.md' if f == 'examples/output' else 'README.md'}) | {what} | `{command}` | {time} | {needs} |" for f, what, command, time, needs in STUDIES]
    return "\n".join(lines) + "\n"


def repetitions() -> list[dict]:
    """The stored comparisons of results/repeated, oldest first: reports of the reproducibility workflow."""
    from nhdp_gnn.repeat import judge, with_scatter

    out = []
    for path in sorted((RESULTS / "repeated").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = with_scatter(d["comparisons"])
        out.append({**d, **judge(rows, d["failed"]), "comparisons": rows, "file": path.name})
    return out


def _groups(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    ours = lambda r: re.search(r"\bnhdp\b", r["run"]) is not None  # noqa: E731
    same = lambda r: (r["cpu_recorded"] is not None and r["cpu_recorded"] == r["cpu_repeated"]  # noqa: E731
                      and r.get("same_instructions") is not False)
    return [("n-HDP-GNN", [r for r in rows if ours(r)]), ("the other models", [r for r in rows if not ours(r)]),
            ("runs on the CPU of their record", [r for r in rows if same(r)])]


def _signed(x: float) -> str:
    text = f"{x:+.2f}"
    return "0.00" if float(text) == 0 else text.replace("-", "−")


def repeated_table(d: dict) -> str:
    lines = ["| | runs | exactly the recorded score | every digit of everything | median distance, points | mean difference, points | largest |",
             "|---|---|---|---|---|---|---|"]
    for name, rows in [("all", d["comparisons"]), *_groups(d["comparisons"])]:
        if rows:
            x = [r["points"] for r in rows]
            lines.append(f"| {name} | {len(rows)} | {sum(r['same_score'] for r in rows)} | {sum(r['identical'] for r in rows)} | "
                         f"{statistics.median(map(abs, x)):.2f} | {_signed(statistics.mean(x))} | {_signed(max(x, key=abs))} |")
    return "\n".join(lines) + "\n"


def _workflow(d: dict) -> str:
    runs = d["workflow_run"] if isinstance(d["workflow_run"], list) else [d["workflow_run"]]
    return f"[workflow run]({runs[0]})" if len(runs) == 1 else "workflow runs " + ", ".join(f"[{i}]({u})" for i, u in enumerate(runs, 1))


def repeated_text() -> str:
    """What docs/REPRODUCING.md says about the repetitions so far."""
    out = []
    for d in repetitions():
        worst = max(d["comparisons"], key=lambda r: abs(r["points"]))
        which = (f"{d['which']}, trained again {d['after']}" if "which" in d else f"{d['runs']} published runs, drawn at random, trained again on GitHub's machines")
        out += [f"**Measured on {d['date']}** ([all runs](../results/repeated/README.md), {_workflow(d)}): {which}. "
                f"The mean difference is {_signed(d['mean'])} ± {d['ci95']:.2f} points (95% interval).", "",
                repeated_table(d),
                f"The largest difference, {_signed(worst['points'])} points, belongs to a configuration whose own seeds scatter by {worst['seed_sd']:.1f} "
                f"points ({worst['run']}, {worst['source']})." if worst.get("seed_sd") else "", ""]
    return "\n".join(out).rstrip("\n") + "\n"


def repeated_page() -> str:
    """results/repeated/README.md."""
    from collections import Counter

    from nhdp_gnn.repeat import report

    lines = ["# Published runs, repeated on GitHub", "",
             "Reports of the [reproducibility workflow](../../.github/workflows/reproducibility.yml): published runs, drawn at random, were trained again "
             "from their recorded configuration and compared with their records (`python -m nhdp_gnn.repeat`). The workflow repeats another sample every "
             "Monday; its newest result is in the [Actions tab](https://github.com/VKHS/n-HDP-GNN/actions/workflows/reproducibility.yml), and this folder "
             "keeps the ones that the documents quote. [docs/REPRODUCING.md](../../docs/REPRODUCING.md#what-may-differ-on-another-machine-and-why) says why "
             "runs differ between machines.", ""]
    for d in reversed(repetitions()):
        body = report(d["comparisons"], d["failed"], d, Counter(d.get("not_drawn") or {})).split("\n", 2)[2]
        commits = sorted({r["commit_repeated"][:7] for r in d["comparisons"]})
        link = _workflow(d)
        lines += [f"## {d['date']}" + (f": {d['title']}" if "title" in d else ""), "",
                  f"{link[0].upper() + link[1:] if link[0] != '[' else '[W' + link[2:]}, commit{'s' if len(commits) > 1 else ''} "
                  f"{', '.join(f'`{c}`' for c in commits)}, data in [{d['file']}]({d['file']}).", "",
                  *([f"Not a random draw: {d['which']}, trained again {d['after']}. {d['why']}", ""] if "which" in d else []),
                  *([d["note"], ""] if "note" in d else []), repeated_table(d), body]
    return "\n".join(lines).rstrip("\n") + "\n"


def written(document: str) -> str:
    """docs/REPRODUCING.md with its generated parts."""
    for name, text in (("costs", cost_table()), ("studies", study_table()), ("repeated", repeated_text())):
        start, end = MARKS[name]
        a, b = document.index(start) + len(start), document.index(end)
        document = document[:a] + "\n" + text + document[b:]
    return document


def show_list() -> int:
    rows = listed()
    print(f"{'result':34} {'runs':>6} {'CPU hours':>10} {'longest':>9} {'memory':>8}  command")
    for c in rows:
        print(f"{c['folder']:34} {c['runs']:6,} {c['hours']:10,.1f} {c['longest']:5.0f} min {c['memory']:5.1f} GB  {c['command']}")
    print(f"{'together':34} {sum(c['runs'] for c in rows):6,} {sum(c['hours'] for c in rows):10,.1f}")
    print("\nOne core, on the machines that made the records.  Any part of a sweep: --only \"dataset=cora,seed=0|1|2\"; on several\n"
          "machines: --shard 0/8 ... 7/8; on GitHub's machines: gh workflow run reproduce.yml -f config=configs/<sweep>.toml\n")
    for folder, what, command, time, needs in STUDIES:
        print(f"{folder:24} {what}\n{'':24} {command}    {time}, needs {needs}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("tables", help="build every published table again from the records and compare")
    t.add_argument("sweep", nargs="*", help="only these folders of results/ (default: everything, and the quoted numbers)")
    sub.add_parser("runs", help="train random published runs again and compare; takes the options of python -m nhdp_gnn.repeat", add_help=False)
    sub.add_parser("figures", help="draw every chart again from the records and compare the pictures")
    d = sub.add_parser("studies", help="measure again what needs no training, and compare value by value")
    d.add_argument("study", nargs="*", choices=[[], *REPEATED], help="only these (default: all three)")
    w = sub.add_parser("list", help="every result with its cost and its command")
    w.add_argument("--write", action="store_true", help="write the tables of docs/REPRODUCING.md and results/repeated/README.md")
    args, rest = ap.parse_known_args(argv)
    if args.what == "runs":
        from nhdp_gnn import repeat

        places = [] if any(not a.startswith("-") for a in rest[:1]) else [str(p) for p in (RESULTS, ROOT / "artifacts", ROOT / "examples" / "output") if any(p.rglob("runs.jsonl.gz"))]
        return repeat.main([*places, *([] if "--sample" in rest or "--key" in rest or "--only" in rest else ["--sample", "8", "--max-minutes", "5"]), *rest])
    if rest:
        ap.error(f"unknown arguments: {' '.join(rest)}")
    if args.what == "tables":
        return tables([Path(s).name for s in args.sweep])
    if args.what == "figures":
        return figures()
    if args.what == "studies":
        return studies(args.study)
    if args.write:
        DOCUMENT.write_text(written(DOCUMENT.read_text(encoding="utf-8")), encoding="utf-8")
        (RESULTS / "repeated" / "README.md").write_text(repeated_page(), encoding="utf-8")
        print(f"wrote the tables of {DOCUMENT.relative_to(ROOT)} and results/repeated/README.md")
        return 0
    return show_list()


if __name__ == "__main__":
    sys.exit(main())
