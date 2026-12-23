"""The numbers that docs/NETWORK.md, the README's network section and the READMEs of results/net_traffic and
results/net_emulated quote, recomputed from the committed records by scripts/net_numbers.py; and the network figures,
drawn again from the same records.

Every check formats the recomputed value as the document prints it and looks for that text, so a document that
quotes a number the records do not give fails here.
"""
import gzip
import json
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
EMULATED = ROOT / "results" / "net_emulated"

DOCS = {
    "network": ROOT / "docs" / "NETWORK.md",
    "readme": ROOT / "README.md",
    "traffic": ROOT / "results" / "net_traffic" / "README.md",
    "emulated": ROOT / "results" / "net_emulated" / "README.md",
}
NAMES = ("cora", "citeseer", "pubmed", "photo", "computers")


def text(doc: str) -> str:
    """The document with every run of white space made one space, so that wrapped lines do not matter."""
    return " ".join(DOCS[doc].read_text(encoding="utf-8").split())


def quotes(doc: str, *snippets: str) -> None:
    t = text(doc)
    for s in snippets:
        s = " ".join(s.split())
        assert s in t, f"{DOCS[doc].relative_to(ROOT)} does not quote {s!r}"


@pytest.fixture(scope="module")
def N():
    import net_numbers

    return net_numbers.numbers()


def jload(path: Path) -> dict:
    return json.loads(path.read_text())


# --- counted: the traffic of a step ------------------------------------------------------------------------------
def test_the_traffic_check_is_complete_and_quoted(N):
    c = N["traffic"]["check"]
    assert c["mismatches"] == 0 and c["runs_checked"] == 1617 and c["halo_runs_checked"] == 540
    with gzip.open(ROOT / "results" / "net_traffic" / "checks.jsonl.gz", "rt") as f:
        lines = [json.loads(x) for x in f]
    assert len(lines) == 1617 and all(x["match"] for x in lines)
    quotes("network", "all 1,617 runs, 540 of them with a halo")
    quotes("readme", "all 1,617 runs of the communication study")
    quotes("traffic", "1,617 runs compared (540 of them with a halo), 0 mismatches")


def test_the_gradient_payloads(N):
    lo, hi = N["traffic"]["payload_bytes"]
    assert N["traffic"]["buckets_per_step"] == [1]
    g = jload(ROOT / "results" / "net_traffic" / "traffic.json")["graphs"]
    sizes = sorted((sum(m["bucket_bytes"]), d, name) for d in g for name, m in g[d]["models"].items())
    assert (sizes[0][0], sizes[0][1:]) == (lo, ("pubmed", "gcn"))
    assert (sizes[-1][0], sizes[-1][1:]) == (hi, ("citeseer", "nhdp"))
    quotes("network", f"from {lo:,} bytes (GCN on PubMed) to {hi:,} bytes (n-HDP-GNN on CiteSeer)",
           f"gradient buffers ({lo / 1024:.0f} KiB to {hi / 2 ** 20:.0f} MiB)")
    quotes("readme", f"{lo:,} to {hi:,} bytes per model")
    quotes("traffic", f"of {lo:,} to {hi:,} bytes")
    ring = 26 / 14 * sum(g["cora"]["models"]["gcn"]["bucket_bytes"]) / 1024
    quotes("network", f"each rank sends 26/14 of it, {ring:.1f} KiB per step for GCN on Cora")


def test_the_busiest_port_table_and_the_halo_findings(N):
    import net_numbers

    for row in net_numbers.busiest_table(N):
        quotes("network", row)
    t = N["traffic"]
    b, tot = t["busiest_mib"], t["total_mib"]
    quotes("network", f"{tot['computers/random']:.1f} MiB in all under a random split, "
                      f"{tot['computers/metis']:.1f} MiB under METIS and {tot['computers/community']:.1f} MiB")
    ratio = b["computers/random"] / b["computers/drop"]
    assert ratio == max(b[f"{d}/random"] / b[f"{d}/drop"] for d in NAMES)
    quotes("network", f"the busiest port carries {ratio:.1f} times the gradient-only load")
    quotes("readme", f"up to {ratio:.1f} times as much (GCN on Computers, random split)")
    drop = [b[f"{d}/drop"] for d in NAMES]
    quotes("traffic", f"carries {min(drop):.2f} to {max(drop):.2f} MiB per step",
           f"up to {b['computers/random']:.2f} MiB", f"{ratio:.1f} times its {b['computers/drop']:.2f} MiB")
    fan = t["fan_out_share"]
    assert fan["random"] == [1.0, 1.0]
    quotes("network", f"under METIS with {100 * fan['metis'][0]:.0f}% (CiteSeer) to {100 * fan['metis'][1]:.0f}%",
           f"community-aware split with {100 * fan['community'][0]:.0f}% (CiteSeer) to 100%",
           f"on average {13 * fan['metis'][0]:.1f} (CiteSeer, METIS) to 13")
    h = t["halo_message_bytes"]
    quotes("network", f"{h['median'] / 1024:.0f} KiB ({h['median']:,.0f} bytes; from {h['min']} bytes to "
                      f"{h['max'] / 1024:.1f} KiB)")


# --- counted: the wire -----------------------------------------------------------------------------------------
def test_the_wire_model(N):
    w = N["wire_model"]
    assert (w["mss"], w["frame"]) == (1448, 1538)
    quotes("network", f"a full frame occupies {w['frame']} byte times", f"carries {w['mss']} bytes of data",
           f"{w['goodput_mbps']:.1f} Mbit/s of data, {w['beta_ns']:.3f} ns per byte")
    quotes("readme", f"a full frame carries {w['mss']} data bytes in {w['frame']} byte times, "
                     f"{w['goodput_mbps']:.1f} Mbit/s of data at most")
    small = 64 + (w["frame"] - w["mss"])
    quotes("network", f"64 bytes take {small} byte times in one segment, {100 * 64 / small:.0f}% data")
    beta = w["beta_ns"] * 1e-9
    quotes("network", f"32 bytes per node of the graph, {32 * beta * 1e6:.2f} µs per node")


def test_the_wire_ratios_measured_on_the_emulated_star(N):
    w = N["wire"]
    assert f"{w['halo/metis']:.2f}" == f"{w['halo/community']:.2f}"
    quotes("network", f"the gradient all-reduce costs {w['gradient']:.2f} wire byte times per byte of data, the halo "
                      f"{w['halo/random']:.2f} (random split) to {w['halo/metis']:.2f} (METIS and community-aware), "
                      f"one packed stage B all-reduce {w['stage-b/packed']:.2f} and stage B's five separate "
                      f"all-reduces {w['stage-b/separate']:.2f}",
           f"full frames ({w['frame']:.3f})")
    quotes("readme", f"stage B's five all-reduces cost {w['stage-b/separate']:.2f} wire byte times per data byte")


# --- emulated: the collectives ---------------------------------------------------------------------------------
def test_the_collectives_between_two_emulated_nodes(N):
    c = N["collectives"]
    pp, ar, bc, aa = c["pingpong"], c["all_reduce"], c["broadcast"], c["all_to_all"]
    assert N["alpha_pair_us"] == pytest.approx(pp["a_us"])
    quotes("network", f"a message starts in {pp['a_us']:.0f} µs one way and then moves at {pp['mbps']:.1f} Mbit/s",
           f"Broadcast ({bc['a_us']:.0f} µs, {bc['mbps']:.1f} Mbit/s)",
           f"all-to-all ({aa['a_us']:.0f} µs, {aa['mbps']:.1f} Mbit/s)",
           f"the all-reduce starts in {ar['a_us']:.0f} µs and reaches {ar['mbps']:.1f} Mbit/s")
    quotes("emulated", f"a start-up of {pp['a_us']:.1f} µs per message and {pp['mbps']:.1f} Mbit/s for ping-pong")
    quotes("readme", f"start-up of {pp['a_us']:.0f} µs per message")


def test_what_gloo_sends_per_call(N):
    b = N["collectives"]["bytes_per_call"]
    ps = (2, 4, 8, 14)

    def listed(op, key="rank0"):
        v = [f"{b[f'{p}/{op}'][key]:.3f}" for p in ps]
        return f"{v[0]}, {v[1]}, {v[2]} and {v[3]}"

    def spread(op):
        return max(max(abs(b[f"{p}/{op}"][k] - b[f"{p}/{op}"]["rank0"]) for k in ("min", "max")) for p in ps)

    assert round(spread("all_reduce"), 3) <= 0.001 and round(spread("all_to_all"), 3) <= 0.002
    for p in ps:      # the algorithms: a ring, a binomial tree, pairwise exchange
        assert b[f"{p}/all_reduce"]["rank0"] / (2 * (p - 1) / p) == pytest.approx(1.0475, abs=0.0012)
        assert b[f"{p}/broadcast"]["rank0"] / math.ceil(math.log2(p)) == pytest.approx(1.046, abs=0.002)
        assert b[f"{p}/all_to_all"]["rank0"] / ((p - 1) / p) == pytest.approx(1.048, abs=0.002)
    quotes("network", f"rank 0 sends {listed('all_reduce')} message sizes at 2, 4, 8 and 14 ranks, and every other "
                      "rank within 0.001 of it",
           f"rank 0 sends {listed('broadcast')} message sizes",
           f"(up to {b['14/broadcast']['max_other']:.3f} at 14 ranks)",
           f"rank 0 sends {listed('all_to_all')}, every other rank within 0.002 of it")
    busy = []
    for op in ("all_reduce", "broadcast", "all_to_all"):
        rows = [r for r in jload(EMULATED / "netbench-p14.json")["results"][op] if r["bytes"] >= 4 << 20]
        busy.append(rows[0]["cpu_busy"])
    quotes("network", f"busy {100 * min(busy):.0f}% to {100 * max(busy):.0f}% of the time")


def test_the_latency_bound_below_the_crossover(N):
    a = N["alpha_pair_us"] * 1e-6
    beta = N["wire_model"]["beta_ns"] * 1e-9
    quotes("network", f"at n = pα/β, about {14 * a / beta / 1024:.0f} KiB")


# --- projected: what the network allows --------------------------------------------------------------------------
def test_the_ceiling_table_and_its_reading(N):
    import net_numbers

    for row in net_numbers.ceiling_table(N):
        quotes("network", row)
    c = N["ceiling"]

    def ceiling(key, d, tag="alpha"):
        return c[f"{key}/{d}/{tag}"]["ceiling"]

    room = {d for d in NAMES if ceiling("nhdp/drop", d) >= 14}
    assert room == {"pubmed", "photo", "computers"}
    assert all(ceiling("nhdp/drop", d, "bytes") < 14 for d in ("cora", "citeseer"))
    assert all(ceiling("gcn/random", d, tag) < 14 for d in NAMES for tag in ("bytes", "alpha"))
    assert {d for d in NAMES if ceiling("gcn/metis", d) > 14} == {"pubmed", "photo", "computers"}
    quotes("network", "the network leaves room for 14 ranks on PubMed, Photo and Computers; on Cora and CiteSeer",
           "With a halo under a random split no graph reaches 14; METIS keeps PubMed, Photo and Computers above 14")
    quotes("readme", "the network leaves room for 14 ranks on PubMed, Photo and Computers, not on Cora and CiteSeer; "
                     "with a halo under a random split, on no graph")


def test_stage_b(N):
    s = N["stage_b"]
    assert s["messages"] == [8, 512, 16384, 16384, 512] and sum(s["messages"]) == 33800
    m = s["model_p14_ms"]
    quotes("network", "five all-reduces of 8, 512, 16,384, 16,384 and 512 bytes",
           f"{m['separate']:.1f} ms per iteration for the five all-reduces, {m['packed']:.2f} ms for one packed ring "
           f"all-reduce and {m['packed_recursive_doubling']:.2f} ms for one packed all-reduce by recursive doubling; "
           f"the bytes alone take {m['bytes_alone']:.2f} ms")
    sep, pk = s["pair/stage-b/separate"], s["pair/stage-b/packed"]
    quotes("network", f"{sep['median']:.2f} ms per iteration (interquartile {sep['q1']:.2f} to {sep['q3']:.2f} ms) for "
                      f"the five, {pk['median']:.2f} ms ({pk['q1']:.2f} to {pk['q3']:.2f} ms) for one packed")
    w, wp = s["wire/14/stage-b/separate"], s["wire/14/stage-b/packed"]
    assert w["payload_kib"] == pytest.approx(wp["payload_kib"])
    quotes("network", f"{w['kib_per_rank']:.1f} KiB on the wire per rank and iteration for the five, "
                      f"{wp['kib_per_rank']:.1f} KiB packed, for {w['payload_kib']:.1f} KiB of data")
    quotes("readme", "carry the same 33,800 bytes", f"{m['separate']:.1f} ms against {m['packed']:.2f} ms per iteration",
           f"{sep['median']:.2f} ms against {pk['median']:.2f} ms between two emulated nodes")


# --- emulated: the star itself ---------------------------------------------------------------------------------
def test_the_emulated_links(N):
    e = N["emulator"]
    cal = e["calibration_mbps"]
    quotes("network", f"one connection reaches {cal[8][0]:.0f} and {cal[8][1]:.0f} Mbit/s with a bucket of 8 frames, "
                      f"{cal[16][0]:.0f} and {cal[16][1]:.0f} with 16, {cal[32][0]:.0f} and {cal[32][1]:.0f} with 32, "
                      f"{cal[64][0]:.0f} and {cal[64][1]:.0f} with 64")
    line = N["wire_model"]["goodput_mbps"]
    share = 100 * min(cal[32]) / line
    quotes("network", f"32 frames is the default, {share:.0f}% of the {line:.1f} Mbit/s")
    lo, hi = sorted(cal[32])
    quotes("emulated", f"{share:.0f}% of the {line:.1f} Mbit/s a cable allows with the default bucket of 32 frames "
                       f"({lo:.0f} and {hi:.0f} Mbit/s)")
    p = e["ping"]
    assert p["pairs"] == 91 and p["lossy_pairs"] == 0
    quotes("network", f"{p['median_avg_ms']:.3f} ms round trip (median of the 91 pairs' means; {p['min_ms']:.3f} ms the "
                      f"least; {p['max_avg_ms']:.3f} ms the worst pair's mean; no loss)")
    pa, ri = e["pairs"], e["ring"]
    assert ri["basis"] == "receiver window"
    quotes("network", f"each link alone carries {pa['min_mbps']:.0f} to {pa['max_mbps']:.0f} Mbit/s, "
                      f"{pa['sum_mbps'] / 1000:.2f} Gbit/s over the 14; all 14 at once carry {ri['min_mbps']:.0f} to "
                      f"{ri['max_mbps']:.0f} Mbit/s each, {ri['sum_mbps'] / 1000:.2f} Gbit/s in all")
    quotes("emulated", f"all 14 links at once carry {ri['sum_mbps'] / 1000:.2f} Gbit/s in all, against "
                       f"{pa['sum_mbps'] / 1000:.2f} Gbit/s for the links one at a time")
    windows = [f["window_s"] for f in jload(EMULATED / "matrix-p14.json")["ring"]["flows"]]
    quotes("network", f"over {min(windows):.1f} to {max(windows):.1f} s in (b)")
    c = e["connections"]
    assert (c["rank0"], c["others"]) == (41, [27])
    quotes("network", "every rank but rank 0 held 27 established TCP connections", "rank 0 held 41")
    quotes("readme", "rank 0 holds 41 TCP connections and every other rank 27")
    quotes("emulated", "rank 0 holds 41 TCP connections at 14 ranks, every other rank 27")


def test_incast_on_the_emulated_star(N):
    inc = N["emulator"]["incast"]
    assert sorted(inc) == [16, 64, 256, 1000]
    line = N["wire_model"]["goodput_mbps"]
    for L, v in inc.items():
        assert v["basis"] == "receiver window" and v["senders"] == 13
        assert v["sum_mbps"] <= line * (1 + v["start_spread_ms"] / 4900)     # one window: never above the port
        rec = jload(EMULATED / f"incast-limit{L}.json")
        assert len({round(f["window_s"], 6) for f in rec["incast"]["flows"]}) == 1
        assert rec["code_dirty"] is False
    sums = [v["sum_mbps"] for v in inc.values()]
    jain = [v["jain_index"] for v in inc.values()]
    med = [v["median_mbps"] for v in inc.values()]
    retx = {L: v["retransmits_per_s"] for L, v in inc.items()}
    assert retx[16] > retx[64] > retx[256] > retx[1000]
    window = jload(EMULATED / "incast-limit16.json")["incast"]["flows"][0]["window_s"]
    quotes("network", f"{min(sums):.0f} to {max(sums):.0f} of the {line:.1f} Mbit/s it can carry",
           f"Jain's fairness index (Jain et al. 1984) is {min(jain):.2f} to {max(jain):.2f}",
           f"the median sender gets {min(med):.0f} to {max(med):.0f} Mbit/s against a fair share of {line / 13:.1f}",
           f"{retx[16]:,.0f} retransmitted segments per second with a queue of 16 frames, {retx[1000]:,.0f} with 1000",
           f"counts each flow's bytes over the next {window:.1f} s in (c)")
    quotes("emulated", f"13 senders keep the port full ({min(sums):.0f} to {max(sums):.0f} Mbit/s) and share it with "
                       f"Jain's fairness index {min(jain):.2f} to {max(jain):.2f}",
           f"they resend {retx[16]:,.0f} segments per second with ports of 16 frames and {retx[1000]:,.0f} with 1000",
           f"counted by the receiver over the same {window:.1f} s")


def test_the_superseded_sessions_are_kept_and_described():
    first = EMULATED / "superseded" / "session1-7e4f62a"
    second = EMULATED / "superseded" / "session2-87bface"
    sums1 = [jload(first / f"incast-limit{L}.json")["incast"]["summary"]["sum_mbps"] for L in (16, 64, 256)]
    sums1.append(jload(first / "matrix-p14.json")["incast"]["summary"]["sum_mbps"])
    quotes("emulated", f"{min(sums1):,.0f} to {max(sums1):,.0f} Mbit/s against 941.5")
    sums2 = {L: jload(second / f"incast-limit{L}.json")["incast"]["summary"]["sum_mbps"] for L in (16, 64, 256, 1000)}
    others = [v for L, v in sums2.items() if L != 64]
    line = 941.48244473342
    assert max(others) / line - 1 < 0.006
    flows64 = [f["received_bps"] / 1e6 for f in jload(second / "incast-limit64.json")["incast"]["flows"]]
    quotes("emulated", "within 0.6% of the port at three queue depths",
           f"reached {sums2[64]:,.0f} Mbit/s at 64 frames, where one flow reported {max(flows64):.0f} Mbit/s")


# --- the figures ---------------------------------------------------------------------------------------------------
def test_the_network_figures_are_drawn_from_the_records():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import make_net_figures as mnf

    figs = mnf.build(ROOT / "results" / "net_traffic", EMULATED, ROOT / "results" / "comm_reference",
                     ROOT / "results" / "net_smoke")
    try:
        assert sorted(figs) == sorted(["net_wire", "net_traffic", "net_ceiling", "net_collectives", "net_bytes",
                                       "net_stageb", "net_emulator", "net_smoke"])
        page = text("network")
        for name in figs:
            assert (ROOT / "docs" / "images" / f"{name}.png").is_file()
            assert f"images/{name}.png" in page, f"docs/NETWORK.md does not show {name}.png"
        def titles(fig):
            return [ax.get_title(loc) for ax in fig.axes for loc in ("left", "center", "right")]

        assert any("up to 13.7×" in t for t in titles(figs["net_traffic"]))
        assert any("99% full" in t for t in titles(figs["net_emulator"]))
        assert any("2.6 Gbit/s, not 13" in t for t in titles(figs["net_emulator"]))
    finally:
        for f in figs.values():
            plt.close(f)
