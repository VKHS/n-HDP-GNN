# net_smoke

The network smoke test (`scripts/net_smoke.sh`, [docs/NETWORK.md](../../docs/NETWORK.md#9-the-smoke-test)) on
2026-12-21 at code `6c6d9f4`, on the machine the network study was emulated on: 4 emulated nodes, two processors,
Linux 6.18.44, torch 2.15.0. **45 checks passed, none failed, one was skipped**: this kernel has no netem qdisc, so
the fixed delay per hop could not be built. `report.md` lists every check with the value found and its criterion;
`report.json` and `checks.jsonl` hold the same; the other files are the records the checks read.

| File | Step |
|---|---|
| `meta.json`, `star.json` | the machine and the code; the emulated star's settings |
| `ping.json`, `links.json`, `incast.json` | `scripts/net_matrix.py`: every pair, every link alone, 3 senders into one port |
| `netbench-p2.json`, `netbench-p4.json` | `nhdp_gnn.netbench` at 2 and 4 ranks |
| `replay-p4.json` | `nhdp_gnn.netreplay`: every arm of the communication study on Cora at 4 ranks |
| `train-halo/`, `train-nhdp/` | `nhdp_gnn.distributed` across the 4 emulated nodes: GCN with a halo, n-HDP-GNN with the cut edges dropped (6 epochs each) |
| `netbench-p4-slow.json` | the all-reduce with node 1's link at 100 Mbit/s |
| `killed-rank.json`, `killed-rank/` | rank 3 killed during an all-reduce: how the ranks ended, and their logs |
| `link-down.json`, `link-down/` | node 3's cable pulled during an all-reduce: how the ranks ended, and their logs |
| `delay.skip` | why the delay step was skipped |

In the rank logs the paths of the Python installation read `<python environment>` and those of the repository are
relative.

**What it showed.**

- Every networking part works on the emulated star: the shapers hold 1 Gbit/s Ethernet (each link alone 926 to
  934 Mbit/s), incast keeps the receiving port full (934 Mbit/s, Jain's fairness index 1.00), gloo's all-reduce,
  broadcast and all-to-all send the bytes of a ring, a binomial tree and pairwise exchanges, and the replayed
  gradients and halos cost at most 1.10 wire bytes per byte of payload.
- Training across the emulated nodes: the interfaces carried 1.151 times the bytes the code counted for GCN with a
  halo and 1.058 times for n-HDP-GNN; the rest is headers, acknowledgements and the evaluations' traffic.
- One link at 100 Mbit/s sets the pace of the whole ring: the 4 MiB all-reduce took 574 ms, against the 535 ms that
  link needs for its share of the bytes, and 99 ms with every link at 1 Gbit/s.
- A killed rank stops the others within 1.1 s: its kernel closes its connections and they read "Connection reset"
  or "Connection closed by peer". A pulled cable closes nothing: the others stop only when gloo's time limit runs
  out, 31 s after the fault with the 30 s limit the smoke test sets. `nhdp_gnn.distributed` sets no limit of its own,
  so PyTorch's default applies: a run whose cable is pulled waits 30 minutes before it fails.

**On a GitHub runner.** The `net-smoke` workflow ran the same test at the same code on four AMD EPYC 7763 processors
(Linux 7.0.0-1024-azure), whose kernel has netem: [run 50837976214](https://github.com/VKHS/n-HDP-GNN/actions/runs/50837976214),
46 checks passed. Its links carried 941.2 to 941.5 Mbit/s, the ideal 941.5 to within 0.03%, and a delay of 250 µs
per hop added 1.14 ms to a round trip, against the 1.00 ms of four hops. Its report and zip files are in the run's
artifact `net-smoke`.

```bash
sudo ./scripts/net_smoke.sh        # about 3 minutes; tail -f logs/net_smoke/net_smoke.out
```
