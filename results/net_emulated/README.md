# net_emulated

The network study on an emulated copy of the testbed's network: 14 network namespaces on one Linux machine, each
with its own TCP/IP stack and an address of the plan (`192.168.100.11` to `.24`), linked to one Linux bridge, the
switch, by 1 Gbit/s token-bucket shapers that charge every frame Ethernet's framing overhead
(`scripts/emulate_star.py`). `scripts/emulated_campaign.sh` ran every step below. What the emulation stands for, and
what it does not, is in [docs/NETWORK.md](../../docs/NETWORK.md#6-the-emulated-star): its counts (bytes, packets,
connections, retransmissions, which algorithm a collective uses) hold at every world size, its times only where the
two processors keep up, that is between two nodes.

The machine: two processors, Linux 6.18.44, iperf 3.16, Python 3.13, torch 2.15.0 (CPU), TCP congestion control
CUBIC in every node.

| File | Step | Content | Code |
|---|---|---|---|
| `calibration-b{8,16,32,64}.json` | e0 | one TCP connection each way between two nodes (iperf3, 5 s), with a token bucket of 8, 16, 32 and 64 full frames | `7e4f62a` |
| `matrix-p14.json` | e1 | 14 nodes: ping between all 91 pairs (20 each); every link alone, one after another (iperf3, 3 s); all 14 links at once, each node sending to the next, started together and counted by each receiver | `6877b25` |
| `incast-limit{16,64,256,1000}.json` | e2 | 13 nodes sending to one, with switch ports that queue 16, 64, 256 and 1000 frames: started together, the first second left out, every flow counted by the receiver over the same 4.9 s | `6877b25` |
| `netbench-p2.json` | e3 | `nhdp_gnn.netbench` between two nodes: ping-pong, all-reduce, broadcast, all-to-all and barrier from 8 B to 16 MiB, times with median and its confidence interval, bytes and packets on every rank's wire per call, and the fitted start-up and rate | `7e4f62a` |
| `netbench-p{4,8,14}.json` | e4 | the same at 4, 8 and 14 nodes for all-reduce, broadcast and all-to-all at 8 B, 1 KiB, 64 KiB, 1 MiB and 4 MiB | `7e4f62a` |
| `replay-p{2,4,8,14}.json` | e6 | `nhdp_gnn.netreplay`: the network traffic of one training step of every arm of the communication study and of stage B, separate and packed, without the computation (30 steps; the wire counted over 3) | `7e4f62a` |
| `connections-p14.json` | e7 | the most established TCP connections every node held during a 14-node replay | `7e4f62a` |
| `qdisc/<step>.json` | e3, e4, e6, e7 | for each node, the counters of both shapers of its link during the step: bytes, packets, drops, overlimits, requeues | `7e4f62a` |
| `stars/<build>.json` | | the state of every build of the star in the last session: `p14` (ports of 1000 frames, for e1) and `p14-limit<L>` (for e2): settings, TCP settings, kernel, processors | `6877b25` |
| `star.json` | | the state of the last build (`p14-limit1000`) | `6877b25` |
| `campaign.out`, `steps.tsv` | | the log of the campaign's three sessions, and every step's time and record | |
| `superseded/session1-7e4f62a/`, `superseded/session2-87bface/` | e1, e2 | the records of e1 and e2 that the third session replaced (below) | `7e4f62a`, `87bface` |

**Sessions.** All on 2026-12-21. The first (11:30 to 11:47 UTC, code `7e4f62a`) ran every step; it kept only the
state of its last build of the star, and each build's settings are in its log. In its ring and incast tests the
clients started one after another, and the rates of the 13 flows into one port, each measured by iperf3 over its own
seconds, added up to more than the port can carry: 952 to 1,105 Mbit/s against 941.5. The second (13:02 to 13:05,
code `87bface`) ran e1 and e2 again with every client starting at one moment; the sum stayed within 0.6% of the port
at three queue depths but reached 1,304 Mbit/s at 64 frames, where one flow reported 417 Mbit/s, a rate that only
seconds the other flows did not share can give. The third (13:08 to 13:11, code `6877b25`) ran e1 and e2 once more,
with every flow also counted by its receiver over one common window: the sums are 935 to 937 Mbit/s. Its records
are the ones above; those of the first two sessions for e1 and e2 are in `superseded/`. The other records are the
first session's.

**What it shows** (quoted in docs/NETWORK.md and recomputed from these files by `tests/test_network_results.py`):

- the link: 99% of the 941.5 Mbit/s a cable allows with the default bucket of 32 frames (930 and 933 Mbit/s);
- the pair: a start-up of 90.0 µs per message and 936.8 Mbit/s for ping-pong, from `netbench-p2.json`;
- gloo: the all-reduce is a ring (each rank sends 2(p−1)/p of the buffer), the broadcast a binomial tree whose root
  sends ⌈log₂ p⌉ copies; rank 0 holds 41 TCP connections at 14 ranks, every other rank 27;
- incast: 13 senders keep the port full (935 to 937 Mbit/s) and share it with Jain's fairness index 0.94 to 0.99;
  they resend 5,974 segments per second with ports of 16 frames and 70 with 1000;
- the emulator's limit: all 14 links at once carry 2.58 Gbit/s in all, against 13.05 Gbit/s for the links one at a
  time; two processors cannot move what 14 links can.

```bash
sudo ./scripts/emulated_campaign.sh          # about 20 minutes on two processors; tail -f logs/emulated/campaign.out
```
