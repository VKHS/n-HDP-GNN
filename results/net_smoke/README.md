# net_smoke

The network smoke test (`./scripts/net_smoke.sh`, [docs/NETWORK.md](../../docs/NETWORK.md#9-the-smoke-test)): 10 complete
runs on 2026-12-23 at code `7a5f35d`, one after another, started as an ordinary user, on the machine the network study was
emulated on: 4 emulated nodes, two processors, Linux 6.18.44, Python 3.12, torch 2.15.0, PyTorch Geometric 2.8.1.
**550 of 550 checks passed, 55 in every run.** One step was skipped in every run, the delay: this kernel has no netem qdisc.

| File | Content |
|---|---|
| `repeat.md` | every check: how often it passed and the range of the values it found |
| `repeat.json` | the same with the value of every single run |
| `run1/` | the first run in full: `report.md` and `report.json` (every check, the value found, the criterion), `checks.jsonl`, and the records that the checks read |
| `link-down-default-1.json`, `-2.json` | a cable pulled while GCN with a halo trains on 3 ranks, with PyTorch's default time limit (`scripts/net_fault.py`) |
| `killed-ranks.json` | 101 more kills of a rank: how every surviving rank ended, before and after the change below |

The records in `run1/`: `meta.json` and `star.json`, the machine, the code and the emulated star's settings; `ping.json`,
`links.json` and `incast.json` (`scripts/net_matrix.py`); `netbench-p2.json` and `netbench-p4.json` (`nhdp_gnn.netbench`);
`replay-p4.json` (`nhdp_gnn.netreplay`); `train-halo/` and `train-nhdp/`, the training across the emulated nodes, and beside
them `-loopback/`, the same training without the emulated network; `slow-link.json`; `killed-rank.json` and
`link-down.json`; `controls/`, the records of the networks that were broken on purpose; `delay.skip`, why the delay was
skipped.

**What the runs show.**

- **Every byte is accounted for.** In 590 windows (59 per run, 8.6 GB in all) every rank wrote exactly the bytes that
  gloo's algorithms make of its calls: not one byte off. The interfaces sent the segments of these connections and at
  most 2 packets more or fewer. TCP sent 222 segments again, which changes no count.
- **The network changes nothing in the result.** GCN with a halo and n-HDP-GNN end with the same weights, validation
  curve and scores, bit for bit, across the emulated nodes and over loopback, in all 20 trainings.
- **The links hold their rate.** One flow alone on a link: 917 to 940 Mbit/s, against 941.5 for an ideal link; three
  senders into one port: 938 to 941 Mbit/s.
- **A killed rank is noticed at once**, after 0.06 to 0.25 s, **a pulled cable only by a clock**: after 30.0 to 30.2 s with
  the 30 s that the test sets. With PyTorch's default, five of six ranks stopped after 15.5 to 16.0 minutes, when TCP gave
  up on data that nobody acknowledged, and one, which only waited, after 30.0 minutes.
- **The checks can fail.** On each of the four networks that were broken on purpose, in every run, the check in
  question reported it.

**What an earlier series found.** In the third of its runs a rank whose peer had been killed printed the right error and
then aborted (SIGABRT) instead of ending with status 1, because gloo threw once more while the interpreter shut down. In
41 further kills 6 of 123 surviving ranks did so. The programs now leave without that shutdown
(`nhdp_gnn.utils.run_program`), and in 60 kills none of 180 did (one-sided Fisher test, p = 0.004; `killed-ranks.json`).
The series above ran with this change.

```bash
./scripts/net_smoke.sh               # about four minutes; asks for the sudo password
RUNS=10 ./scripts/net_smoke.sh       # ten runs: writes repeat.md and repeat.json
```
