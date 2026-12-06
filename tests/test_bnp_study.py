"""examples/bnp: the statistical-model study's committed results, its figures, and the numbers the READMEs quote."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BNP = ROOT / "examples" / "bnp"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("bnp_demo", ROOT / "examples" / "bnp_demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bnp_demo"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("bnp_demo", None)


@pytest.fixture(scope="module")
def res():
    return json.loads((BNP / "results.json").read_text())


@pytest.fixture(scope="module")
def readmes():
    return (ROOT / "README.md").read_text(encoding="utf-8"), (BNP / "README.md").read_text(encoding="utf-8")


def pm(c) -> str:
    return f"{c['mean']:.2f} ± {c['ci95']:.2f}"


def tables(demo, res) -> dict:
    """Every table row the READMEs quote, formatted from results.json."""
    out = {}
    rc, p, rs, rl = res["recovery"], res["planted"], res["restarts"], res["real"]["graphs"]
    for g, name in (("dp", "DP prior"), ("hdp", "HDP prior"), ("nhdp", "three-level HDP prior")):
        c = rc["cells"]
        out[f"recovery {g}"] = (f"| {name} | " + " | ".join(pm(c[f"{g}|{m}"]["nmi"]) for m in demo.MODELS) +
                                f" | {c[f'{g}|DP']['true_atoms']['mean']:.1f} | " +
                                " / ".join(f"{c[f'{g}|{m}']['effective_k']['mean']:.1f}" for m in demo.MODELS) + " |")
    for m in demo.MODELS:
        c = p["cells"]
        out[f"planted {m}"] = (f"| {m} | " + " | ".join(pm(c[f"{n}|{m}"]["nmi"]) for n in demo.SIZES) + " | " +
                               " / ".join(f"{c[f'{n}|{m}']['atoms_per_class']['mean']:.2f}" for n in demo.SIZES) + " |")
    c = rs["cells"]
    label = {"k-means": "k-means start", "DP fit": "start from the DP fit",
             "planted classes": "start from the planted classes"}
    for st in demo.START_COLOUR:
        out[f"restart nmi {st}"] = (f"| NMI, {label[st]} | " +
                                    " | ".join(pm(c[f"{n}|{st}"]["nmi"]) for n in demo.SIZES) + " |")
    for st in ("k-means", "DP fit"):
        out[f"restart apc {st}"] = (f"| atoms per class, {label[st]} | " +
                                    " | ".join(f"{c[f'{n}|{st}']['atoms_per_class']['mean']:.2f}" for n in demo.SIZES) +
                                    " |")
    for st in ("DP fit", "planted classes"):
        out[f"restart gain {st}"] = (f"| ELBO per node gained, {label[st]} | " +
                                     " | ".join(pm(c[f"{n}|{st}"]["elbo_gain_over_kmeans"]) for n in demo.SIZES) + " |")
    for d in demo.GRAPHS:
        r, pa = rl[d], rl[d]["prior_atoms_nhdp"]
        out[f"real {d}"] = (f"| {demo.GRAPH_NAME[d]} | {r['nodes']:,} | {r['communities']:,} | {r['super_communities']:,} "
                            f"| {r['effective_k']} of {r['K']} | {pa['mean']:.1f} ({pa['q05']:.0f}-{pa['q95']:.0f}) "
                            f"| {r['iterations']} | {r['purity']['louvain_super_communities']:.2f} "
                            f"| {r['purity']['nhdp_hard_clusters']:.2f} "
                            f"| {r['gates']['mean_same']:.2f} / {r['gates']['mean_cross']:.2f} |")
    return out


def test_results_hold_every_part_and_their_provenance(demo, res):
    assert set(demo.PARTS) <= set(res) and res["seeds"] == 10
    prov = res["provenance"]
    assert len(prov["code_commit"]) == 40 and prov["uncommitted_changes"] is False
    assert res["planted"]["all_converged"] and res["planted"]["all_elbo_monotone"]
    assert res["restarts"]["all_converged"] and res["recovery"]["converged_share"] == 1.0
    assert all(res["real"]["graphs"][d]["elbo_monotone"] for d in demo.GRAPHS)


def test_every_figure_is_committed(demo):
    for name in demo.FIGURES:
        assert (BNP / name).stat().st_size > 10_000, name


def test_the_readmes_quote_the_measured_tables(demo, res, readmes):
    main, local = readmes
    rows = tables(demo, res)
    missing_local = [k for k, row in rows.items() if row not in local]
    missing_main = [k for k, row in rows.items() if row not in main and k != "restart nmi planted classes"]
    assert not missing_local, f"examples/bnp/README.md lacks or misquotes: {missing_local}"
    assert not missing_main, f"README.md lacks or misquotes: {missing_main}"


def test_the_readmes_quote_the_measured_numbers_in_their_text(demo, res, readmes):
    main, local = readmes
    f2 = "{:.2f}".format
    pri, sh, dp, s = res["priors"], res["sharing"], res["depth"], res["sensitivity"]
    sizes = pri["prior_clusters_at_graph_sizes_alpha1"]
    wb = sh["within_between"]
    lo, hi = sh["alpha1_curve"][0], sh["alpha1_curve"][-1]
    g = dp["gates"]
    probe = {k: v["probe_test"] for k, v in dp["probe"].items()}
    cell = lambda knob, v, key: s["cells"][f"{knob}|{v:g}"][key]["mean"]  # noqa: E731
    gamma_k = [cell("gamma", v, "effective_k") for v in s["grids"]["gamma"]]
    gamma_nmi = [cell("gamma", v, "nmi") for v in s["grids"]["gamma"]]
    tied = [res["planted"]["cells"][f"{n}|n-HDP"]["atoms_tied_to_one_super"]["mean"] for n in demo.SIZES]
    limit = res["planted"]["default_iteration_limit"]
    it = res["iterations"]["fits"]
    nhdp_first = len(set(it["n-HDP"]["snapshots"]["1"]))
    phrases = [
        f"from {f2(sizes['cora'])} (Cora) to {f2(sizes['pubmed'])} (PubMed)",
        f"{pri['mass_beyond_64']['1.0']:.1e} at", f"{pri['mass_beyond_64']['5.0']:.1e} at α = 5",
        f"{pri['mass_beyond_64']['25.0']:.1e} at α = 25",
        f"({f2(wb['hdp']['within'])} and {f2(wb['hdp']['between'])})",
        f"{f2(wb['nhdp']['within'])} within a super-community and {f2(wb['nhdp']['between'])} between",
        f"{f2(lo['within'])} and {f2(lo['between'])}", f"{f2(hi['within'])} and {f2(hi['between'])}",
        f"{2 * 64 + 2 * 64 * 32:,} numbers ({8 * (2 * 64 + 2 * 64 * 32):,} bytes in float64)",
        f"{f2(g['DP']['mean_cross_class'])} and {f2(g['HDP']['mean_cross_class'])} against "
        f"{f2(g['DP']['mean_same_class'])} and {f2(g['HDP']['mean_same_class'])}",
        f"{f2(g['n-HDP']['mean_cross_class'])} against {f2(g['n-HDP']['mean_same_class'])}",
        f"all operators start at {f2(probe['no gate'][0])}",
        f"{f2(probe['no gate'][-1])} without a gate", f"{f2(probe['DP'][-1])} with the DP gate",
        f"{f2(probe['HDP'][-1])} with the HDP gate", f"{f2(probe['n-HDP'][-1])} with the three-level gate",
        f"NMI falls from {f2(cell('K', 4, 'nmi'))} at K = 4 to {f2(cell('K', 64, 'nmi'))} at K = 64",
        f"between {min(gamma_k):.1f} and {max(gamma_k):.1f}", f"between {f2(min(gamma_nmi))} and {f2(max(gamma_nmi))}",
        f"{cell('signal', 0.25, 'effective_k'):.1f} at signal 0.25, {cell('signal', 4.0, 'effective_k'):.1f} at 4",
        f"{f2(cell('signal', 0.25, 'nmi'))} to {f2(cell('signal', 4.0, 'nmi'))}",
        f"{round(100 * min(tied))} to {round(100 * max(tied))} %",
        f"{round(100 * res['planted']['cells']['8|DP']['atoms_tied_to_one_super']['mean'])} % for the DP",
        f"{round(10 * limit['DP']['converged_share'])} of 10 DP fits, {round(10 * limit['HDP']['converged_share'])} "
        f"of 10 HDP fits and {round(10 * limit['n-HDP']['converged_share'])} of 10 three-level fits",
        f"from {nhdp_first} atoms after its first iteration to {it['n-HDP']['effective_k']} at convergence",
        f"{round(res['provenance']['seconds'])} s of computation on two cores",
    ]
    flat = " ".join(main.split())
    missing = [ph for ph in phrases if " ".join(ph.split()) not in flat]
    assert not missing, f"README.md lacks or misquotes: {missing}"


def test_the_figures_redraw_from_the_committed_results(demo, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    (tmp_path / "results.json").write_bytes((BNP / "results.json").read_bytes())
    assert demo.main(["--out", str(tmp_path), "--figures-only"]) == 0
    assert sorted(p.name for p in tmp_path.glob("*.png")) == sorted(demo.FIGURES)
