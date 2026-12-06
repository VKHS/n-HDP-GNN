"""Aggregate run results into tables: mean +- 95% CI over seeds, paired tests, scaling.

    python -m nhdp_gnn.report runs/table2_full --by dataset --rows model --cols depth --value test
    python -m nhdp_gnn.report runs/table2_full --value embedding.centroid_gap --reference nhdp
    python -m nhdp_gnn.report runs/hpc --scaling

``--rows/--cols/--by`` name RunConfig fields (or ``tag``); ``--value`` is a dotted
path into the result JSON.  ``--reference ROW`` compares every row with ROW over the
seeds both completed: the paired difference with its 95% t-interval, Cohen's d_z, the
seeds above, equal and below, the paired t-test p-value Holm-adjusted over all
comparisons of the table, and the raw Wilcoxon signed-rank p-value.  Seeds that one of
the two rows lost to a failed or missing run are left out of the pair and listed, with
how much leaving them out moves each row's mean.  ``--variance`` splits the variance of
runs that vary ``split_seed`` and ``seed`` (see ``variance_table``).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import holm, mean_ci, paired_difference, variance_components


def _records(path):
    for f in sorted(Path(path).rglob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(d, dict) and "config" in d:
            yield d


def load_results(path) -> list[dict]:
    """Run results under ``path`` (failure records are left out)."""
    return [d for d in _records(path) if "failure" not in d]


def load_failures(path) -> list[dict]:
    """Failure records (``<key>.failed.json``, written by ``nhdp_gnn.sweep``) under ``path``."""
    return [d for d in _records(path) if "failure" in d]


def field_of(result: dict, name: str):
    if name in result.get("config", {}):
        return result["config"][name]
    return result.get(name)


def value_of(result: dict, dotted: str):
    cur = result
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _key(result, names):
    return tuple(field_of(result, n) for n in names) if names else ()


def aggregate(results, rows, cols, by, value):
    """{by_key: {(row_key, col_key): {seed: value}}}"""
    table = defaultdict(lambda: defaultdict(dict))
    for r in results:
        v = value_of(r, value)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        table[_key(r, by)][(_key(r, rows), _key(r, cols))][field_of(r, "seed")] = float(v)
    return table


def aggregate_failures(failures, rows, cols, by):
    """{by_key: {(row_key, col_key): {reason: count}}}"""
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in failures:
        table[_key(r, by)][(_key(r, rows), _key(r, cols))][r["failure"]["reason"]] += 1
    return table


def _failed_text(counts) -> str:
    return ", ".join(f"{n} {reason}" for reason, n in sorted(counts.items()))


def _fmt_key(k):
    return " / ".join(str(x) for x in k) if k else "-"


def _natural(text: str):
    """Sort key that orders "heads-2" before "heads-10"."""
    return tuple((0, int(t)) if t.isdigit() else (1, t) for t in re.split(r"(\d+)", text) if t)


def _order(k):
    return tuple((0, x) if isinstance(x, (int, float)) else (1, _natural(str(x))) for x in k)


def _sort(keys):
    return sorted(keys, key=_order)


def markdown_tables(table, rows, cols, by, value, reference=None, scale=1.0, failures=None) -> str:
    """Mean ± 95% CI (n) per cell; ``failures`` (from ``aggregate_failures``) adds failed runs by reason."""
    failures = failures or {}
    lines = []
    for bk in _sort(set(table) | set(failures)):
        cells, failed = table.get(bk, {}), failures.get(bk, {})
        row_keys = _sort({rk for rk, _ in cells} | {rk for rk, _ in failed})
        col_keys = _sort({ck for _, ck in cells} | {ck for _, ck in failed})
        title = f"**{_fmt_key(bk)}** -- {value}" if by else f"**{value}**"
        lines += [title, "", "| " + " / ".join(rows) + " | " + " | ".join(_fmt_key(c) for c in col_keys) + " |",
                  "|---" * (len(col_keys) + 1) + "|"]
        for rk in row_keys:
            out = []
            for ck in col_keys:
                seeds, bad = cells.get((rk, ck), {}), failed.get((rk, ck), {})
                if not seeds:
                    out.append(f"failed: {_failed_text(bad)}" if bad else "")
                    continue
                m, h = mean_ci(list(seeds.values()))
                ci = "" if np.isnan(h) else f" ± {h * scale:.2f}"
                extra = f"; failed: {_failed_text(bad)}" if bad else ""
                out.append(f"{m * scale:.2f}{ci} (n={len(seeds)}{extra})")
            lines.append(f"| {_fmt_key(rk)} | " + " | ".join(out) + " |")
        lines.append("")
    if reference is not None:
        lines.append(paired_markdown(paired_comparisons(table, reference, scale, failures), rows, cols, reference,
                                     value, scale))
    return "\n".join(lines)


def _ref(reference) -> tuple:
    return reference if isinstance(reference, tuple) else (reference,)


def paired_comparisons(table, reference, scale: float = 1.0, failures=None) -> list[dict]:
    """Every row of ``table`` (from ``aggregate``) against the ``reference`` row, in every column and ``by`` group,
    paired by seed: ``paired_difference`` of row minus reference (mean and interval times ``scale``), the paired
    t-test p-value Holm-adjusted over all comparisons returned, the failed runs of both cells, the seeds only one of
    the two completed, and how far the means over the paired seeds lie from the means over all completed seeds of
    each row (``shift_row``, ``shift_ref``; what leaving the unpaired seeds out does, not a correction)."""
    failures, ref = failures or {}, _ref(reference)
    out = []
    for bk in _sort(table):
        cells = table[bk]
        for rk, ck in sorted({cell for cell in cells if cell[0] != ref}, key=lambda c: (_order(c[0]), _order(c[1]))):
            a, b = cells.get((rk, ck), {}), cells.get((ref, ck), {})
            if not b:
                continue
            common = sorted(set(a) & set(b), key=str)
            st = paired_difference([a[k] for k in common], [b[k] for k in common])
            st["mean"] *= scale
            st["ci95"] *= scale

            def shift(values):
                if not common or len(common) == len(values):
                    return 0.0
                return (float(np.mean([values[k] for k in common])) - float(np.mean(list(values.values())))) * scale

            bad = failures.get(bk, {})
            out.append({"by": bk, "row": rk, "col": ck, **st,
                        "failed_row": dict(bad.get((rk, ck), {})), "failed_ref": dict(bad.get((ref, ck), {})),
                        "only_row": len(set(a) - set(b)), "only_ref": len(set(b) - set(a)),
                        "shift_row": shift(a), "shift_ref": shift(b)})
    for r, p in zip(out, holm([r["p_t"] for r in out])):
        r["p_holm"] = p
    return out


def _signed(x: float, digits: int = 2) -> str:
    return "" if np.isnan(x) else f"{x:+.{digits}f}"


def paired_markdown(comparisons, rows, cols, reference, value, scale: float = 1.0) -> str:
    """Two grids per ``by`` group (differences; p-values) and the list of comparisons that lost seeds."""
    ref = _ref(reference)
    m = sum(1 for r in comparisons if not np.isnan(r["p_t"]))
    n_max = max((r["n"] for r in comparisons), default=0)
    unit = ", in points" if scale == 100.0 else ""
    head = " / ".join(rows) + " | "
    lines = [f"**Paired comparison with {_fmt_key(ref)}** -- {value}", "",
             f"Row minus {_fmt_key(ref)}{unit}, over the seeds both completed: mean difference [95% t-interval], "
             f"Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the {m} "
             f"comparisons of this table, and the raw two-sided Wilcoxon signed-rank test."
             + (f" With {n_max} pairs the smallest possible Wilcoxon p-value is {2.0 ** (1 - n_max):.2g}."
                if n_max >= 2 else ""), ""]
    groups = {}
    for r in comparisons:
        groups.setdefault(r["by"], []).append(r)
    for bk, group in groups.items():
        col_keys = _sort({r["col"] for r in group})
        row_keys = _sort({r["row"] for r in group})
        cell = {(r["row"], r["col"]): r for r in group}
        title = f"*{_fmt_key(bk)}*" if bk else ""
        for kind in ("difference", "p"):
            lines += ([title, ""] if title and kind == "difference" else []) + [
                f"| {head}" + " | ".join(_fmt_key(c) for c in col_keys) + " |", "|---" * (len(col_keys) + 1) + "|"]
            for rk in row_keys:
                out = []
                for ck in col_keys:
                    r = cell.get((rk, ck))
                    if r is None or r["n"] == 0:
                        out.append("no pairs" if r is not None else "")
                        continue
                    mark = " ‡" if r["only_row"] or r["only_ref"] else ""
                    if kind == "difference":
                        ci = "" if np.isnan(r["ci95"]) else f" [{_signed(r['mean'] - r['ci95'])}, {_signed(r['mean'] + r['ci95'])}]"
                        dz = "" if np.isnan(r["dz"]) else f", d {r['dz']:+.2f}"
                        out.append(f"{_signed(r['mean'])}{ci}{dz}, {r['wins']}/{r['ties']}/{r['losses']}{mark}")
                    else:
                        pt = "-" if np.isnan(r["p_holm"]) else f"{r['p_holm']:.3g}"
                        pw = "-" if np.isnan(r["p_wilcoxon"]) else f"{r['p_wilcoxon']:.3g}"
                        out.append(f"{pt} / {pw}{mark}")
                lines.append(f"| {_fmt_key(rk)} | " + " | ".join(out) + " |")
            lines.append("")
    lost = [r for r in comparisons if r["only_row"] or r["only_ref"]]
    if lost:
        lines += [f"‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean "
                  f"over the paired seeds minus the mean over all completed seeds, for the row and for "
                  f"{_fmt_key(ref)}; a large shift means the comparison rests on unrepresentative seeds.", "",
                  "| group | row | column | pairs | seeds only the row has | seeds only the reference has | "
                  "failed (row; reference) | shift of the row | shift of the reference |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in lost:
            fails = f"{_failed_text(r['failed_row']) or '-'}; {_failed_text(r['failed_ref']) or '-'}"
            lines.append(f"| {_fmt_key(r['by'])} | {_fmt_key(r['row'])} | {_fmt_key(r['col'])} | {r['n']} | "
                         f"{r['only_row']} | {r['only_ref']} | {fails} | {_signed(r['shift_row'])} | "
                         f"{_signed(r['shift_ref'])} |")
        lines.append("")
    return "\n".join(lines)


def write_paired_csv(comparisons, rows, cols, by, path) -> None:
    """One line per comparison with every quantity of ``paired_comparisons``."""
    fields = ["n", "mean", "ci95", "dz", "wins", "ties", "losses", "p_t", "p_holm", "p_wilcoxon", "only_row",
              "only_ref", "shift_row", "shift_ref"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(by) + list(rows) + list(cols) + fields + ["failed_row", "failed_ref"])
        for r in comparisons:
            w.writerow(list(r["by"]) + list(r["row"]) + list(r["col"]) + [r[f] for f in fields]
                       + [json.dumps(r["failed_row"]) if r["failed_row"] else "",
                          json.dumps(r["failed_ref"]) if r["failed_ref"] else ""])


def variance_table(results, value: str = "test", by=("dataset", "model", "depth"), scale: float = 100.0) -> str:
    """For every group of runs that vary ``split_seed`` and ``seed``: the variance split into the part between split
    seeds, the part between initialisation seeds (which also drive the stage-B and training randomness) and the
    residual (``variance_components``), and the share of the residual that lines up with the CPU model of the run
    (one-way ANOVA on the residuals; ``environment.cpu_model``)."""
    from scipy import stats

    groups = defaultdict(dict)
    cpu = {}
    for r in results:
        v = value_of(r, value)
        c = r.get("config", {})
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        split = c.get("split_seed", -1)
        split = c.get("seed") if split is None or split < 0 else split
        g = tuple(field_of(r, b) for b in by)
        groups[g][(split, c.get("seed"))] = float(v) * scale
        cpu[(g, split, c.get("seed"))] = (r.get("environment") or {}).get("cpu_model")
    lines = [f"**Variance of {value}** (x{scale:g}): ANOVA estimates of a two-way crossed random-effects model, split "
             "seed x initialisation seed, one run per pair. *Residual* holds the interaction and everything else "
             "that one run per pair cannot separate; *CPU share* is the part of the residual variance that lines up "
             "with the CPU model of the run (eta squared, F-test p-value).", "",
             "| " + " / ".join(by) + " | split seeds x init seeds | sd | split | init | residual | CPU models | "
             "CPU share of the residual |", "|---|---|---|---|---|---|---|---|"]
    for g in _sort(groups):
        vc = variance_components(groups[g])
        if np.isnan(vc.get("split", np.nan)):
            continue
        sh = vc["shares"]
        trunc = "".join(f" ({name} < 0, set to 0)" for name in vc["truncated"])
        res = vc["residuals"]
        labels = [cpu.get((g,) + k) or "unknown" for k in res]
        models = sorted(set(labels))
        share = ""
        if len(models) > 1:
            y = np.array(list(res.values()))
            means = {mdl: y[[lab == mdl for lab in labels]].mean() for mdl in models}
            ss_b = sum(sum(lab == mdl for lab in labels) * means[mdl] ** 2 for mdl in models)
            ss_t = float((y ** 2).sum())
            pval = stats.f_oneway(*[y[[lab == mdl for lab in labels]] for mdl in models]).pvalue
            share = f"{ss_b / ss_t:.2f} (p {pval:.2g})" if ss_t > 0 else ""
        lines.append(f"| {_fmt_key(g)} | {vc['n_split']} x {vc['n_init']} | {vc['total_sd']:.2f} | "
                     f"{100 * sh['split']:.0f}% | {100 * sh['init']:.0f}% | {100 * sh['residual']:.0f}%{trunc} | "
                     f"{len(models)} | {share} |")
    lines.append("")
    return "\n".join(lines)


def scaling_table(results) -> str:
    """Speedup S(p) = T1/Tp and efficiency E(p) = S(p)/p from distributed runs."""
    groups = defaultdict(dict)
    for r in results:
        if "systems" not in r:
            continue
        c = r["config"]
        groups[(c["dataset"], c["model"], c["depth"], c.get("tag", ""))][r["world_size"]] = r
    lines = []
    for g in sorted(groups, key=str):
        runs = groups[g]
        t1 = runs[1]["systems"]["time_per_epoch_s"] if 1 in runs else None
        lines += [f"**{g[0]} -- {g[1]} depth {g[2]} {g[3]}**", "",
                  "| p | time/epoch (s) | S(p) | E(p) | edges/s | Comms% | all-reduce (ms) | bytes/step | rho | r_E | test |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(runs):
            s, r = runs[p]["systems"], runs[p]
            sp = t1 / s["time_per_epoch_s"] if t1 else float("nan")
            er = s.get("edge_reduction")
            lines.append(
                f"| {p} | {s['time_per_epoch_s']:.3f} | {sp:.2f} | {sp / p:.2f} | {s['edges_per_s']:.3g} | "
                f"{100 * s['comms_share']:.1f} | {1000 * s['allreduce_s_per_step']:.1f} | "
                f"{s['bytes_per_step_payload']:.3g} | {s['rho']:.3f} | "
                f"{'' if er is None else f'{er:.3f}'} | {r['test']:.4f} |")
        lines.append("")
    return "\n".join(lines)


def write_csv(table, rows, cols, by, path, failures=None) -> None:
    """One row per cell: mean, CI half-width, n, per-seed values and failed runs by reason (JSON)."""
    failures = failures or {}
    keys = {(bk, cell) for bk, cells in table.items() for cell in cells}
    keys |= {(bk, cell) for bk, cells in failures.items() for cell in cells}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(by) + list(rows) + list(cols) + ["mean", "ci95", "n", "seeds", "failed"])
        for bk, (rk, ck) in sorted(keys, key=lambda k: _order(k[0] + k[1][0] + k[1][1])):
            seeds = table.get(bk, {}).get((rk, ck), {})
            m, h = mean_ci(list(seeds.values())) if seeds else (float("nan"), float("nan"))
            bad = dict(failures.get(bk, {}).get((rk, ck), {}))
            w.writerow(list(bk) + list(rk) + list(ck) + [m, h, len(seeds), json.dumps(dict(sorted(seeds.items()))),
                                                         json.dumps(bad) if bad else ""])


def _reference_key(reference, rows):
    """The reference row as a key of ``aggregate``'s table: a value per row field, comma-separated; numbers parsed."""
    if reference is None:
        return None
    parts = reference.split(",")
    if len(parts) != len(rows):
        raise SystemExit(f"--reference needs one value per --rows field ({', '.join(rows)})")
    return tuple(int(x) if re.fullmatch(r"-?\d+", x) else x for x in parts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--rows", default="model")
    ap.add_argument("--cols", default="depth")
    ap.add_argument("--by", default="dataset")
    ap.add_argument("--value", default="test")
    ap.add_argument("--scale", type=float, default=100.0, help="multiply values (100 for percentages)")
    ap.add_argument("--reference", default=None, help="row value to test the others against")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--scaling", action="store_true")
    ap.add_argument("--variance", action="store_true", help="split the variance (runs that vary split_seed and seed)")
    args = ap.parse_args(argv)
    results = load_results(args.path)
    if args.scaling:
        print(scaling_table(results))
        return
    if args.variance:
        print(variance_table(results, args.value, tuple(x for x in args.by.split(",") if x) + tuple(
            x for x in args.rows.split(",") if x) + tuple(x for x in args.cols.split(",") if x), args.scale))
        return
    rows = [x for x in args.rows.split(",") if x]
    cols = [x for x in args.cols.split(",") if x]
    by = [x for x in args.by.split(",") if x]
    table = aggregate(results, rows, cols, by, args.value)
    failures = aggregate_failures(load_failures(args.path), rows, cols, by)
    reference = _reference_key(args.reference, rows)
    print(markdown_tables(table, rows, cols, by, args.value, reference, args.scale, failures))
    if args.csv:
        write_csv(table, rows, cols, by, args.csv, failures)
        if reference is not None:
            write_paired_csv(paired_comparisons(table, reference, args.scale, failures), rows, cols, by,
                             Path(args.csv).with_name("paired_" + Path(args.csv).name))


if __name__ == "__main__":
    main(sys.argv[1:])
