# The network of the 14-node testbed

The distributed runs of the article (Tables 9-12) pass every message through one 24-port Gigabit Ethernet switch, to
which each of the 14 desktops has one cable ([README](../README.md#the-14-node-testbed),
[CLUSTER.md](CLUSTER.md)). This page treats that network as a system with numbers of its own: what a training step
puts on the wire, what the wire adds to each message, what the collectives cost, what the network allows the
testbed, and how to measure all of it on the machines themselves.

Every number here is one of three kinds, and the text says which:

- **counted**: exact, from the code, the partitions and the TCP/IP and Ethernet headers; no clock is involved;
- **emulated**: measured on an emulated copy of the star on one Linux machine with two processors
  ([section 6](#6-the-emulated-star) says what that copy stands for and what it does not);
- **projected**: from the latency-bandwidth model, with the wire's exact time per byte and a start-up time per
  message taken from the emulated pair.

None of it was measured on the 14 desktops; [section 7](#7-measuring-the-testbed-itself) lists the steps of
`scripts/cluster_campaign.sh` that do. The addresses are those of the repository's plan
([CLUSTER.md, section 5](CLUSTER.md#5-the-addressing-plan)): workers `nhdp-w01` to `nhdp-w14` at `192.168.100.11` to
`.24`, rank *i* on `nhdp-w(i+1)`.

1. [The stack and the connections](#1-the-stack-and-the-connections)
2. [What a training step sends](#2-what-a-training-step-sends)
3. [What the wire adds](#3-what-the-wire-adds)
4. [The collectives](#4-the-collectives)
5. [What the network allows the testbed](#5-what-the-network-allows-the-testbed)
6. [The emulated star](#6-the-emulated-star)
7. [Measuring the testbed itself](#7-measuring-the-testbed-itself)
8. [Reproducing this page](#8-reproducing-this-page)

## 1. The stack and the connections

![What one message passes through on its way out of a rank, with the bytes each layer adds](diagrams/net-stack.svg)

A message of the run goes down the stack above. Three facts in it were checked on the code that runs, not taken
from documentation:

- **gloo's all-reduce is a ring.** `gloo/allreduce.cc` sends an all-reduce without a named algorithm to its ring;
  each rank sends to rank *r*−1 and receives from rank *r*+1 (`sendRank = (size + rank - 1) % size`), in a
  reduce-scatter and an all-gather phase. PyTorch's gloo backend names no algorithm. Every rank therefore sends
  2(*p*−1)/*p* of the buffer, the least that some rank of any all-reduce must send (Patarasuk & Yuan 2009), in
  2(*p*−1) steps; section 4 measures exactly this factor on the wire.
- **No message waits for Nagle's algorithm.** `strace` of a two-rank run shows `TCP_NODELAY` set on every gloo
  connection and on the connections of the key-value store (torch 2.15.0).
- **Each process group is a full mesh of TCP connections.** The sequence below is one run's set-up. On the
  emulated star at 14 ranks, with the halo's own process group, every rank but rank 0 held 27 established TCP
  connections (13 per group and one to the store) and rank 0 held 41 (it also holds the server ends of the 14
  store connections) (emulated, `results/net_emulated/connections-p14.json`).

![The connections of one run: the rendezvous on rank 0's store, then one connection per pair of ranks and group](diagrams/net-connections.svg)

On 1000BASE-T with 1500-byte packets and TCP timestamps (Linux's default), a full frame occupies 1538 byte times
of the cable and carries 1448 bytes of data (counted): 94.1%, so one TCP connection can move at most
941.5 Mbit/s of data, 8.497 ns per byte. That is the time per byte, β, of every projection on this page; the
iperf3 check of [CLUSTER.md](CLUSTER.md#7-checking-the-cluster-before-the-long-runs) expects the same 0.94 Gbit/s.

## 2. What a training step sends

`scripts/net_traffic.py` computes, from the partitions themselves, which rows every rank sends every other rank in
a halo exchange, and reads the gradient buckets from DistributedDataParallel (counted). It recomputes the run of
every arm of the communication study (`configs/comm_study.toml`: five graphs, three ways of splitting, 2 to 14
parts, three seeds) and compares, run by run, with what the run recorded: all 1,617 runs, 540 of them with a halo,
agree on the gradient payload, the boundary rows, the halo nodes and the halo bytes per step, with no exception
(`results/net_traffic/traffic.json`, `checks.jsonl.gz`).

![Bytes per training step between every pair of 14 ranks on Computers (a-c); the busiest port per step on every graph (d); the share of the other ranks each rank exchanges halo rows with (e)](images/net_traffic.png)

*Counted. (a-c) GCN on Computers at 14 ranks, seed 0: bytes per training step from each rank (rows) to each rank
(columns), the gradient all-reduce and the halo together; the bright cells just off the diagonal are the ring of
the gradient all-reduce, rank r to rank r−1. (d) The bytes through the busiest port per step, sent or received,
at 14 ranks: open circles with the cut edges dropped (gradients only), filled circles with the halo exchanged.
(e) The share of the other ranks with which a rank exchanges halo rows, averaged over the ranks; line: mean of the
five graphs, band: from the lowest to the highest graph.*

- **Gradients**: DistributedDataParallel all-reduces every model of the study in one bucket per step, from
  129,036 bytes (GCN on PubMed) to 1,053,208 bytes (n-HDP-GNN on CiteSeer); at 14 ranks each rank sends 26/14 of
  it, 669.1 KiB per step for GCN on Cora. The payload depends on the model and the number of input features, not
  on the graph's size.
- **Halo**: at 14 ranks the busiest port of a GCN step carries, in MiB:

  | Graph | cut edges dropped | halo, random split | halo, METIS | halo, community-aware |
  |---|---|---|---|---|
  | Cora | 0.653 | 0.977 | 0.715 | 0.725 |
  | CiteSeer | 1.682 | 1.959 | 1.726 | 1.723 |
  | PubMed | 0.229 | 2.270 | 0.672 | 1.031 |
  | Photo | 0.342 | 2.843 | 1.218 | 1.326 |
  | Computers | 0.353 | 4.822 | 2.246 | 2.465 |

  On Computers a step moves 66.3 MiB in all under a random split, 20.3 MiB under METIS and 21.1 MiB under the
  community-aware split; the busiest port carries 13.7 times the gradient-only load under a random split.
- **Partners**: under a random split every rank exchanges rows with all 13 others on every graph; under METIS with
  35% (CiteSeer) to 100% (Computers) of them, under the community-aware split with 66% (CiteSeer) to 100%. A halo
  exchange at 14 ranks is therefore close to an all-to-all: many senders reach one receiver at the same moment,
  the pattern of [incast](#6-the-emulated-star). The median halo message is 11 KiB (11,264 bytes; from 256 bytes
  to 280.5 KiB).
- **Stage B** all-reduces 33,800 bytes per n-HDP iteration, whatever the graph, in five all-reduces of 8, 512,
  16,384, 16,384 and 512 bytes (the ELBO, then `Nk`, `Sx`, `Sxx` and the stick counts, float64 at K = 64 atoms and
  d = 32 dimensions): `distributed.np_allreduce` reduces the entries of its dictionary one by one.
- **Stage A** broadcasts the part of every node as one 8-byte integer. gloo's broadcast is a binomial tree
  (section 4): rank 0 sends ⌈log₂ 14⌉ = 4 copies, 32 bytes per node of the graph, 0.27 µs per node on 1 GbE
  (projected, bytes alone). One byte per node would do for up to 256 parts.

## 3. What the wire adds

![The bytes of a full frame (a); the data share of the wire against message size (b); wire byte times per data byte of each kind of message of a run, measured (c)](images/net_wire.png)

*(a, b) Counted: the headers of one full frame, and the share of the cable's byte times that carries data for a
message of n bytes sent whole (MTU 1500 and 9000), and for MTU 1500 with the acknowledgements of an equal stream
coming back the other way, which share the sender's port. Marks: the stage B arrays, the median halo message at 14
ranks, the smallest gradient buffer. (c) Emulated, 14 ranks: the interface's bytes plus 24 byte times of preamble,
check sequence and gap per packet, divided by the bytes the code handed to gloo, for every replayed arm (points)
and their median (bar); the window of the counters closes after a barrier, which adds a few hundred bytes. Lines:
full frames (1.062) and full frames with the acknowledgements of an equal stream (1.093).*

A message of a few hundred bytes spends more than half of its wire time on headers: 64 bytes take 154 byte times
in one segment, 42% data. Measured on the emulated star at 14 ranks, the gradient all-reduce costs 1.11 wire byte
times per byte of data, the halo 1.07 (random split) to 1.10 (METIS and community-aware), one packed stage B
all-reduce 1.41 and stage B's five separate all-reduces 2.46: their small arrays travel in many small segments.

## 4. The collectives

`nhdp_gnn/netbench.py` times ping-pong, all-reduce, broadcast and all-to-all from 8 bytes to 16 MiB over the
process group, as every run's code calls them, and reads every rank's interface counters around back-to-back
calls. Each size is repeated after a barrier, a call's time is the longest any rank spent in it, and the record
gives the median with its distribution-free 95% interval (Hoefler & Belli 2015; Le Boudec 2010).

![Time and rate of four collectives between two emulated nodes against message size](images/net_collectives.png)

*Emulated, two ranks on two nodes of the star. (a) Median time per call, band: 95% interval of the median; lines:
α + nβ with α the median of the sizes up to 1 KiB and β the slope over the sizes from 1 MiB. (b) Data per link
per second: n for ping-pong (one way) and broadcast, 2(p−1)/p n for all-reduce, (p−1)/p n for all-to-all. Grey:
sizes that the shaper's token bucket (32 frames, 49 kB) lets through at once after an idle moment, faster than a
cable would.*

Between two emulated nodes a message starts in 90 µs one way and then moves at 936.8 Mbit/s (ping-pong; emulated):
these are the α and β of this machine's network stack on a 1 Gbit/s link. Broadcast (184 µs, 925.4 Mbit/s) and
all-to-all (158 µs, 922.9 Mbit/s) reach the wire's rate as well; the all-reduce starts in 353 µs and reaches
576.0 Mbit/s here, where both directions of each link carry data at once and the reduction runs on the same two
processors.

![Bytes each rank sends per call, in message sizes, against the number of ranks: all-reduce, broadcast, all-to-all](images/net_bytes.png)

*Emulated, 4 MiB per rank and call, every rank's interface counters: points, one per rank. Lines (counted): the
bytes the algorithm sends, with the 1514/1448 of Ethernet, IP and TCP headers that the interface counts.*

The bytes settle what gloo does, independent of the emulator's processors (emulated, 4 MiB):

- **all-reduce**: rank 0 sends 1.047, 1.570, 1.833 and 1.947 message sizes at 2, 4, 8 and 14 ranks, and every
  other rank within 0.001 of it: 2(p−1)/p times 1.047 to 1.048, a ring, with headers and a few tenths of a percent
  of acknowledgements;
- **broadcast**: rank 0 sends 1.046, 2.091, 3.137 and 4.185 message sizes, ⌈log₂ p⌉ copies: a binomial tree, in
  which some of the other ranks forward the message once or more (up to 3.145 at 14 ranks), not p−1 copies from
  the root;
- **all-to-all**: rank 0 sends 0.524, 0.786, 0.918 and 0.974, every other rank within 0.002 of it: (p−1)/p.

In Hockney's model a message costs α + nβ (Hockney 1994), and the collectives combine messages as Thakur,
Rabenseifner & Gropp (2005) give for a switched network with one full-duplex port per node: a ring all-reduce costs
2(p−1)α + 2(p−1)/p nβ, recursive doubling ⌈log₂ p⌉(α + nβ) plus two steps when p is not a power of two. At 14
ranks and α = 90 µs, a ring all-reduce spends as long on its 26 start-ups as on its bytes at n = pα/β, about
145 KiB: below that size it is bound by latency (projected). Stage B's 33,800 bytes per iteration are far below;
the gradient buffers (126 KiB to 1 MiB) straddle it. On a 32-node Gigabit Ethernet cluster Patarasuk & Yuan (2009)
measured their ring all-reduce ahead of Open MPI's and MPICH2's from 256 KB of data on.

## 5. What the network allows the testbed

A training step on p ranks cannot be shorter than the network time of its messages, so the one-process step time
T(1) divided by that network time is the most speed-up the network allows (projected). `nhdp_gnn/netmodel.py`
computes the network time of a step from the counted traffic of section 2: one ring all-reduce per gradient
bucket, and per halo exchange a forward and a backward exchange, each at least one start-up plus the busiest
port's bytes, since every node has one full-duplex port. With the start-up of the emulated pair it is a lower
bound on what the testbed's network will take, so the speed-ups below are upper bounds.

![The speed-up that the network allows at 2 to 14 ranks, for n-HDP-GNN with the cut edges dropped and for GCN with a halo under METIS and a random split](images/net_ceiling.png)

*Projected: T(1) of the communication study's one-process runs (`results/comm_reference`, GitHub runners, one
thread, Intel Xeon 6975P-C), over the network time of one step at 1 Gbit/s: solid with α = 0 (bytes alone),
dashed with α = 90 µs per message. Dotted: speed-up p. A curve below the dotted line means the network alone keeps
the run from a linear speed-up, whatever the processors do.*

At 14 ranks (projected; bytes alone / with α = 90 µs; one-process step time in brackets):

| Graph | n-HDP-GNN, cut edges dropped | GCN, halo, METIS | GCN, halo, random split |
|---|---|---|---|
| Cora | 10.1 / 7.7 (75.6 ms) | 8.6 / 6.2 (55.4 ms) | 6.3 / 4.9 (55.4 ms) |
| CiteSeer | 12.8 / 11.2 (212.1 ms) | 12.6 / 10.9 (194.5 ms) | 11.1 / 9.7 (194.5 ms) |
| PubMed | 97.9 / 59.8 (359.1 ms) | 35.9 / 25.5 (221.4 ms) | 10.8 / 9.6 (221.4 ms) |
| Photo | 94.4 / 63.0 (441.8 ms) | 17.4 / 14.4 (210.5 ms) | 8.3 / 7.5 (210.5 ms) |
| Computers | 193.8 / 130.1 (925.4 ms) | 20.5 / 18.3 (418.2 ms) | 9.7 / 9.2 (418.2 ms) |

- With the cut edges dropped, the network leaves room for 14 ranks on PubMed, Photo and Computers; on Cora and
  CiteSeer, whose gradients are large next to their computation (CiteSeer has 3,703 input features), it does not.
- With a halo under a random split no graph reaches 14; METIS keeps PubMed, Photo and Computers above 14 with
  α = 90 µs.
- These ceilings scale with T(1). The desktops' 6-thread processors give a T(1) of their own, and the ceilings
  change in proportion; the campaign's one-rank runs measure it.

**Stage B.** Its five all-reduces per iteration cost 5 × 26 = 130 start-ups at 14 ranks against 26 for one
packed buffer of the same 33,800 bytes:

![Stage B's network time per iteration against the start-up α (a), measured between two emulated nodes (b), and its bytes on the emulated wire (c)](images/net_stageb.png)

*(a) Projected, 14 ranks, 1 Gbit/s: five ring all-reduces as the code makes them, one packed ring all-reduce, and
one packed all-reduce by recursive doubling. (b) Emulated pair, 30 replayed iterations: median, bar from the first
to the third quartile. (c) Emulated: the bytes on the wire per rank and iteration, and the data alone.*

- Projected at 14 ranks and α = 90 µs: 12.2 ms per iteration for the five all-reduces, 2.87 ms for one packed
  ring all-reduce and 1.89 ms for one packed all-reduce by recursive doubling; the bytes alone take 0.53 ms. A fit
  runs up to 100 iterations (`nhdp_max_iter`).
- Emulated pair: 7.60 ms per iteration (interquartile 4.50 to 10.15 ms) for the five, 0.49 ms (0.43 to 0.55 ms)
  for one packed.
- Emulated, 14 ranks: 150.6 KiB on the wire per rank and iteration for the five, 86.5 KiB packed, for 61.3 KiB of
  data.

Packing the statistics (one `torch.cat` before the all-reduce and a split after it in `distributed.np_allreduce`)
would remove four start-ups per iteration. It changes the order in which the ranks' values are added, so the
results of stage B could change in their last bits; the pipeline does not make this change, and runs made before
it keep their meaning.

**Incast.** At 14 ranks a halo exchange makes many ranks send to one at the same moment: all 13 others under a
random split, and on average 4.6 (CiteSeer, METIS) to 13 under METIS and the community-aware split (section 2).
On the emulated star, 13 nodes that start sending into one port at the same moment keep it full at every depth of
its queue, 935 to 937 of the 941.5 Mbit/s it can carry, and share it nearly evenly: Jain's fairness index (Jain et
al. 1984) is 0.94 to 0.99, and the median sender gets 65 to 79 Mbit/s against a fair share of 72.4. The depth of the
queue decides how often they resend: 5,974 retransmitted segments per second with a queue of 16 frames, 70 with
1000 (emulated, each sender counted by the receiver over the same seconds, `results/net_emulated/incast-limit*.json`).
When a switch's buffer for one port overflows under such synchronized traffic, TCP waits for retransmission
timeouts of hundreds of milliseconds and the receiver's throughput collapses (Vasudevan et al. 2009); Linux's
shortest retransmission timeout is 200 ms. The switch's buffer is not known (CLUSTER.md, section 2); step 02 of the campaign
measures the pattern on it.

## 6. The emulated star

![The emulated star: one network namespace per node and one for the switch, a veth pair from each node to the switch's bridge, token-bucket shapers at 1 Gbit/s on both ends](diagrams/net-emulation.svg)

`scripts/emulate_star.py` builds, on one Linux machine with root, the testbed's network in the manner of Mininet
(Lantz et al. 2010): one network namespace per node with its own TCP/IP stack, one more for the switch, which is a
Linux bridge, a veth pair from every node to it, and a token-bucket shaper at 1 Gbit/s on both ends of every pair, with a size table that adds the 24 byte
times of preamble, check sequence and gap to every packet, so that a full frame costs 1538 byte times as on a
cable. The shaper on the bridge's side is the switch's output port and its queue (1000 frames unless set). The
nodes get the plan's addresses, `192.168.100.11` to `.24`. Segmentation offloads are off, so that the shapers see
wire-sized packets, and receive packet steering keeps each TCP connection on one processor, without which the
emulator reorders packets and TCP resends them. The nodes run CUBIC, Ubuntu's default congestion control. Nothing of
the star is in the machine's own network, so no firewall or network manager of the machine reaches it.
`scripts/emulated_campaign.sh` runs every measurement of this page in one file, with logs in `logs/emulated/` and two
zip files in `outputs/emulated/`.

![What the emulated star can stand for: the link's rate against the shaper's bucket (a), all links at once (b), incast into one port (c, d)](images/net_emulator.png)

*Emulated. (a) One TCP connection between two nodes, both directions, against the shaper's token bucket (iperf3,
5 s). (b) Each link alone, one after another (iperf3, 3 s), and all 14 links at once, each node sending to the next.
(c, d) 13 nodes sending to one, against the queue of the receiving port: goodput per sender (bar: median; J: Jain's
fairness index) and retransmitted segments per second. In (b) and (c) the flows start at one moment and leave out
their first second; the receiving node then counts each flow's bytes over the next 4.9 s in (c), and over 2.6 to
3.0 s in (b), where the 14 receivers count on processors that the flows keep busy.*

What it measured about itself (emulated; this machine: two processors, Linux 6.18):

- **Rate**: one connection reaches 905 and 861 Mbit/s with a bucket of 8 frames, 925 and 924 with 16, 933 and
  930 with 32, 938 and 941 with 64; 32 frames is the default, 99% of the 941.5 Mbit/s a cable allows.
- **Latency**: 0.112 ms round trip (median of the 91 pairs' means; 0.037 ms the least; 0.260 ms the worst pair's
  mean; no loss). This is the machines' software, which on the testbed is the desktops' kernels, network cards
  and switch.
- **Load**: each link alone carries 927 to 936 Mbit/s, 13.05 Gbit/s over the 14; all 14 at once carry 67 to
  393 Mbit/s each, 2.58 Gbit/s in all. Two processors cannot move what 14 links can.

So the emulated star stands for the testbed in what it counts: bytes and packets on every wire, connections,
retransmissions, which algorithm a collective uses, the share of a port under incast. Its times stand for a
1 Gbit/s link between two nodes, where the two processors keep up. With more ranks than processors the times are
those of the processors (busy 88% to 99% of the time during the 14-rank benchmarks at 4 MiB), which is why this
page quotes no emulated time beyond two ranks. Handigol et al. (2012) state the same condition for container-based
emulation: results hold only while the emulator keeps pace with the links it emulates, which they check by the
processors' idle time.

## 7. Measuring the testbed itself

`scripts/cluster_campaign.sh` runs these steps between the cluster check (01) and the scaling runs (10), with the
same conventions: one file, `tail -f logs/campaign.out`, every step's logs in `logs/<id>.out` and `.err`, and the
records in the two zip files of `outputs/` (`net/` in both).

| Step | What it measures | What it settles |
|---|---|---|
| `02-net-matrix` | `scripts/net_matrix.py`: ping between all 91 pairs; every link alone; all 14 links at once; 13 nodes into one | whether every link reaches about 941 Mbit/s; whether the switch carries all ports at once (the ring test); how its buffer takes incast |
| `03-netbench-p<p>` | `nhdp_gnn.netbench` at every world size: four collectives, 8 B to 16 MiB, bytes per call | α and β of the testbed's network, and what gloo sends there |
| `04-netreplay-p<p>` | `nhdp_gnn.netreplay`: every arm of the communication study and stage B, without computation | the network time of every arm's step on the testbed, next to the projections of section 5 |
| `05-netem-<setting>` | the same with every node's link slowed on purpose (`NETEM_SETTINGS`, e.g. `"delay 200us;rate 100mbit"`) | how the run degrades with a slower or longer network; needs password-less sudo on every node, else recorded as skipped |

The inventory (step 00) records which machine is rank 0 and its graphics card, so the campaign itself records
which host coordinates; the article names a GTX 1080 Ti tower as master and launcher. Every distributed run
(`nhdp_gnn.distributed`) also records, per rank, what its interface and TCP stack counted during training: bytes and
packets sent and received, segments retransmitted and retransmission timeouts (`systems.wire`), next to the payload
its code counts.

```bash
HOSTFILE=hosts.txt GLOO_SOCKET_IFNAME=eno1 ./scripts/cluster_campaign.sh      # steps 00-05 and 10, then the zips
python scripts/campaign_outputs.py ingest outputs/minimal.zip                  # -> results/cluster_campaign/net/
python scripts/make_net_figures.py --emulated results/cluster_campaign/net --out docs/images/cluster
```

## 8. Reproducing this page

```bash
python scripts/net_traffic.py --out results/net_traffic           # counted traffic, checked against every run
./scripts/emulated_campaign.sh                                     # every emulated measurement (about 20 minutes; asks for sudo)
python scripts/make_net_figures.py --out docs/images               # the figures
python scripts/net_numbers.py                                      # every number this page quotes (--markdown: its tables)
pytest tests/test_network_tools.py tests/test_network_results.py   # the tools, and the numbers against the records
```

The records are in `results/net_traffic/` and `results/net_emulated/` ([results/README.md](../results/README.md));
their code commit is in each. `tests/test_network_results.py` recomputes every number of this page and of the
README's network section from them.

## 9. The smoke test

```bash
sudo apt install iproute2 ethtool iperf3 iputils-ping      # once
source .venv/bin/activate                                  # the environment of the README's "Install"
./scripts/net_smoke.sh                                     # about four minutes; asks for the sudo password
```

One question: does every networking part of the repository work, end to end, on this machine? The script builds the
emulated star with 4 nodes, runs the steps below on it, and `scripts/net_smoke_check.py` compares what each step left
behind with what a working network, emulator and code must give. Only what needs root runs as root; the programs under
test run as you, in the Python of your shell, and every file belongs to you. Before it builds anything the script
checks that all it needs is there; otherwise it says what is missing and stops. Nothing of the machine's own network
is changed, and a firewall on the machine, such as Docker's, does not reach the star. Without a connection to download
Cora the training steps use a planted graph.

Each check prints one line, with the value found and the criterion: `PASS` or `FAIL` is a verdict; `SKIP` means that
this machine cannot run the check, and says why; `INFO` is a value without a verdict. Only verdicts are counted as
checks.

| Step | What must hold |
|---|---|
| `star` | a namespace for every node and one for the switch, the plan's addresses, 1 Gbit/s with 24 bytes per frame on both ends of every link, offloads off, nothing in the machine's own network |
| `ping` | every pair answers every ping, in less than 1 ms (median) |
| `links` | every link alone carries at least 95% of the 941.5 Mbit/s of section 3, and no more than that |
| `incast` | 3 nodes send to one, counted by the receiver over one window: the port stays full, never above its line, and no sender starves |
| `netbench-p2`, `netbench-pN` | ping-pong, all-reduce, broadcast and all-to-all from 8 B to 4 MiB: **every byte accounted for**; between two nodes also the start-up time against ping and the rate against iperf3 |
| `replay` | every arm of the communication study on Cora, and stage B: every byte accounted for |
| `train-halo`, `train-nhdp` | GCN with a halo and n-HDP-GNN, 20 epochs across the nodes: every byte accounted for; the bytes per step of section 2; the same weights, validation curve and scores, bit for bit, as over the machine's loopback interface |
| `slow-link` | one link at 100 Mbit/s: a 4 MiB all-reduce takes the time that link needs for its share of the bytes, and at most 30% more |
| `killed-rank` | a rank is killed while n-HDP-GNN trains: every other rank stops with an error within 10 s |
| `link-down` | a cable is pulled while GCN with a halo trains: every rank stops with an error when gloo's time limit runs out |
| `delay` | a fixed delay per hop adds four hops to a round trip (needs the kernel's netem qdisc) |
| `control-*` | four networks broken on purpose: the checks must notice |
| `teardown` | nothing of the star is left |

**Every byte accounted for.** This check has no tolerance. The kernel keeps a record of every TCP connection, and from
it each rank reads how many bytes it has written, each byte once, whatever was lost or sent again
(`nhdp_gnn.netcounters.own_tcp`). How many it must write follows from its own calls, gloo's algorithms and gloo's
48-byte headers (`nhdp_gnn.netmodel.WireLedger`). The two are equal to the last byte. The packets that left the
interface are compared with the segments of the same connections, so the traffic of anything else would show. This
found traffic that no line of the repository asks for: before its second step, DistributedDataParallel cuts its
gradient buckets anew and makes two small broadcasts, in which rank 0 tells the others the new order of the gradients
(1,248 bytes in all for n-HDP-GNN on 4 ranks). `tests/test_wire_ledger.py` makes the same comparison over loopback,
without root.

**Checks that can fail.** A check that always passes shows nothing. In the four `control-*` steps the network is broken
on purpose: a link at half its rate, a pulled cable, another program's traffic on a link, a job that dies before it
starts. The check in question must report a failure, or the smoke test fails.

**When a rank or a cable fails.** The other ranks must stop with an error, and how soon they do depends on what failed:

| What fails | gloo's time limit | When the other ranks stop | What they report |
|---|---|---|---|
| a rank is killed | any | after 0.06 to 0.25 s | "Connection reset by peer", "Connection closed by peer" |
| a cable is pulled | 30 s, set by the test | after 30.0 to 30.2 s | "Timed out waiting 30000ms" |
| a cable is pulled | none set, so PyTorch's 30 minutes | five of six ranks after 15.5 to 16.0 min; one after 30.0 min | "No route to host"; "Timed out waiting 1800000ms" |

A killed rank's kernel closes its connections, and its peers learn it at once. A pulled cable closes nothing: the packets
are lost, and only a clock can tell. Two clocks run. TCP gives up on data that nobody acknowledges after sending it 15
times again (`net.ipv4.tcp_retries2`), 924.6 s after the first try on a link as fast as this one, so a rank that was
sending to the dead node stops after about a quarter of an hour. A rank that only waits for the dead node's data stops
when gloo's time limit runs out. `nhdp_gnn.distributed --net_timeout_min` sets that limit for both process groups of a
run. It must be longer than the longest computation between two collectives, such as the partitioning on rank 0, for
which all other ranks wait; the default is therefore PyTorch's.

![The rates found in 10 runs of the smoke test against the range it allows (a); the time from a fault until every rank had stopped (b)](images/net_smoke.png)

*Emulated, 10 runs in a row and two runs with PyTorch's default time limit. (a) Goodput of one iperf3 flow on each link, of
the incast receiver's port, and of large messages between two ranks (the ping-pong's fitted rate). Green: what the
checks allow. (b) Every point is one rank; dashed: the limit the test sets, the time after which TCP gives up, and
PyTorch's default limit.*

**How stable the checks are.** Ten runs in a row on the machine of this page (two processors, Linux 6.18) passed all 55
checks every time; one step was skipped, the delay, because this kernel has no netem. The `net-smoke` workflow ran the
command above from a fresh clone, three times on Ubuntu 26.04 and three times on 24.04 (four processors each), behind a
firewall that drops every forwarded frame: 336 of 336 checks passed and nothing was skipped. In all, 886 of 886.

| Value | Here, 10 runs | On GitHub, 6 runs | Allowed |
|---|---|---|---|
| one flow alone on a link, Mbit/s | 917.2 to 939.6 | 941.0 to 941.5 | 894.4 to 943.4 |
| the port of the incast receiver, Mbit/s | 938.4 to 940.8 | 936.6 to 941.5 | 894.4 to 946.2 |
| the slowest of the 3 incast senders, Mbit/s | 298.1 to 312.6 | 312.1 to 313.8 | at least 31.4 |
| round trip, median of the 6 pairs, µs | 77 to 117 | 73 to 88 | below 1000 |
| large messages between two ranks, Mbit/s | 916.9 to 935.3 | 939.1 to 940.5 | at least 90% of one flow |
| 4 MiB all-reduce, one link at 100 Mbit/s, ms | 548.0 to 551.1 | 549.4 to 549.8 | 523.9 to 695.0 |
| 250 µs of delay per hop add to a round trip, ms | skipped | 1.07 to 1.15 | 0.99 to 1.35 |
| bytes off the count | **0** in 590 windows, 8.6 GB | **0** in 354 windows, 5.1 GB | 0 |
| trainings whose weights differ from the run without the network | **0** of 20 | **0** of 12 | 0 |

TCP sent 233 segments again in these windows, which changes no count. Sixteen runs without a failure exclude, with 95%
confidence, a check that fails in more than 17% of runs, not a rarer one. An earlier series had found such a case, in the
repository's own code: a rank whose peer was killed sometimes aborted instead of ending with status 1. It is mended
([results/net_smoke](../results/net_smoke/README.md)).

```bash
RUNS=5 ./scripts/net_smoke.sh                # five times: how often did every check pass, and in what range
NODES=6 ./scripts/net_smoke.sh               # six nodes; each needs 0.5 GB of free memory
ONLY=incast ./scripts/net_smoke.sh           # one step, with those it needs
tail -f logs/net_smoke/net_smoke.out         # follow it from another terminal
```

The report is `runs/net/smoke/report.md`; `outputs/net_smoke/minimal.zip` holds the records, `full.zip` also every log.

<details>
<summary>References of this page</summary>

- Ha, S., Rhee, I. and Xu, L. (2008). CUBIC: a new TCP-friendly high-speed TCP variant. *ACM SIGOPS Operating
  Systems Review* 42(5), 64-74. [doi:10.1145/1400097.1400105](https://doi.org/10.1145/1400097.1400105)
- Handigol, N., Heller, B., Jeyakumar, V., Lantz, B. and McKeown, N. (2012). Reproducible network experiments using
  container-based emulation. *Proceedings of the 8th International Conference on Emerging Networking Experiments
  and Technologies (CoNEXT)*, 253-264. [doi:10.1145/2413176.2413206](https://doi.org/10.1145/2413176.2413206)
- Hockney, R. W. (1994). The communication challenge for MPP: Intel Paragon and Meiko CS-2. *Parallel Computing*
  20(3), 389-398. [doi:10.1016/S0167-8191(06)80021-9](https://doi.org/10.1016/S0167-8191%2806%2980021-9)
- Hoefler, T. and Belli, R. (2015). Scientific benchmarking of parallel computing systems: twelve ways to tell the
  masses when reporting performance results. *Proceedings of SC15*, 73:1-73:12.
  [doi:10.1145/2807591.2807644](https://doi.org/10.1145/2807591.2807644)
- Jain, R., Chiu, D.-M. and Hawe, W. (1984). A quantitative measure of fairness and discrimination for resource
  allocation in shared computer systems. DEC Research Report TR-301.
  [arXiv:cs/9809099](https://arxiv.org/abs/cs/9809099)
- Lantz, B., Heller, B. and McKeown, N. (2010). A network in a laptop: rapid prototyping for software-defined
  networks. *Proceedings of the 9th ACM SIGCOMM Workshop on Hot Topics in Networks*.
  [doi:10.1145/1868447.1868466](https://doi.org/10.1145/1868447.1868466)
- Le Boudec, J.-Y. (2010). *Performance Evaluation of Computer and Communication Systems*. EPFL Press (Theorem 2.1:
  confidence interval of the median).
- Li, S., Zhao, Y., Varma, R., Salpekar, O., Noordhuis, P., Li, T., Paszke, A., Smith, J., Vaughan, B., Damania,
  P. and Chintala, S. (2020). PyTorch distributed: experiences on accelerating data parallel training.
  *Proceedings of the VLDB Endowment* 13(12), 3005-3018.
  [doi:10.14778/3415478.3415530](https://doi.org/10.14778/3415478.3415530)
- Patarasuk, P. and Yuan, X. (2009). Bandwidth optimal all-reduce algorithms for clusters of workstations.
  *Journal of Parallel and Distributed Computing* 69(2), 117-124.
  [doi:10.1016/j.jpdc.2008.09.002](https://doi.org/10.1016/j.jpdc.2008.09.002)
- Postel, J. (1981). Internet Protocol. RFC 791. [doi:10.17487/RFC0791](https://doi.org/10.17487/RFC0791)
- Borman, D., Braden, B., Jacobson, V. and Scheffenegger, R. (2014). TCP extensions for high performance.
  RFC 7323 (the timestamp option). [doi:10.17487/RFC7323](https://doi.org/10.17487/RFC7323)
- Eddy, W. (ed.) (2022). Transmission Control Protocol (TCP). RFC 9293.
  [doi:10.17487/RFC9293](https://doi.org/10.17487/RFC9293)
- Shao, Y., Li, H., Gu, X., Yin, H., Li, Y., Miao, X., Zhang, W., Cui, B. and Chen, L. (2024). Distributed graph
  neural network training: a survey. *ACM Computing Surveys* 56(8). [doi:10.1145/3648358](https://doi.org/10.1145/3648358)
- Thakur, R., Rabenseifner, R. and Gropp, W. (2005). Optimization of collective communication operations in MPICH.
  *International Journal of High Performance Computing Applications* 19(1), 49-66.
  [doi:10.1177/1094342005051521](https://doi.org/10.1177/1094342005051521)
- Vasudevan, V., Phanishayee, A., Shah, H., Krevat, E., Andersen, D. G., Ganger, G. R., Gibson, G. A. and Mueller,
  B. (2009). Safe and effective fine-grained TCP retransmissions for datacenter communication. *Proceedings of
  ACM SIGCOMM 2009*, 303-314. [doi:10.1145/1592568.1592604](https://doi.org/10.1145/1592568.1592604)
- Gloo's ring all-reduce: [gloo/allreduce.cc](https://github.com/pytorch/gloo/blob/main/gloo/allreduce.cc).

</details>
