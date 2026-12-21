# Network smoke test

2026-12-21 15:47 UTC, code `6c6d9f4`, 4 emulated nodes, 2 processors, Linux 6.18.44-fc-v3140, torch 2.15.0+cu132.

**45 passed, 0 failed, 1 skipped.**

| Step | Check | Result | Found | Criterion |
|---|---|---|---|---|
| star | one network namespace per node | PASS | [0, 1, 2, 3] | nhdpn0 to nhdpn3 |
| star | addresses of the plan | PASS | [192.168.100.11/24, 192.168.100.12/24, 192.168.100.13/24, 192.168.100.14/24] | node i at 192.168.100.(11+i)/24 |
| star | 1 Gbit/s token bucket with 24 bytes per frame on both ends of every link | PASS | [True, True, True, True] | tbf 1Gbit, size table overhead 24 |
| star | segmentation and receive offloads off | PASS | node_side.tso off, node_side.gso off, node_side.gro off, switch_side.tso off, switch_side.gso off, switch_side.gro off | tso, gso, gro off on both ends |
| ping | every pair answers | PASS | pairs 6, lossy 0 | 6 pairs, no loss |
| ping | round trip below 1 ms | PASS | 0.162 | median of the pairs' mean round trips < 1 ms |
| links | every link alone carries traffic | PASS | [926.7, 925.5, 933.7, 928.6] | 4 links, each >= 80% of 941.5 Mbit/s |
| links | no link exceeds 1 Gbit/s Ethernet | PASS | 933.7 | <= 950.9 Mbit/s (the shaper holds the rate) |
| incast | every sender counted by the receiver | PASS | basis receiver window, senders 3 | receiver window, 3 senders |
| incast | the receiving port carries no more than its line | PASS | 934.2 | sum <= 950.9 Mbit/s |
| incast | the receiving port stays busy | PASS | 934.2 | sum >= 85% of 941.5 Mbit/s |
| incast | the senders share the port | PASS | 0.9996 | Jain's fairness index >= 0.8 |
| incast | the senders start together | PASS | 2.86 | spread of their starts < 1000 ms |
| netbench-p2 | one counter group per rank | PASS | 1 | each rank in its own network namespace |
| netbench-p2 | all_reduce: bytes on the wire per call, 4 MiB | PASS | [1.046, 1.046] | a ring: 2(p-1)/p of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements |
| netbench-p2 | broadcast: bytes on the wire per call, 4 MiB | PASS | [1.046, 0.0035] | a binomial tree: the root sends ceil(log2 p) of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements |
| netbench-p2 | every median inside its confidence interval | PASS | 15 | order-statistics interval of the median |
| netbench-p2 | ping-pong start-up | PASS | 118.9 | 5 µs to 2 ms one way |
| netbench-p2 | ping-pong rate | PASS | 910.2 | 70% to 101% of 941.5 Mbit/s |
| netbench-pN | one counter group per rank | PASS | 1 | each rank in its own network namespace |
| netbench-pN | all_reduce: bytes on the wire per call, 4 MiB | PASS | [1.048, 1.048, 1.048, 1.048] | a ring: 2(p-1)/p of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements |
| netbench-pN | broadcast: bytes on the wire per call, 4 MiB | PASS | [1.046, 0.5245, 0.0018, 0.0008] | a binomial tree: the root sends ceil(log2 p) of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements |
| netbench-pN | all_to_all: bytes on the wire per call, 4 MiB | PASS | [1.049, 1.048, 1.048, 1.049] | pairwise: (p-1)/p of the buffer per rank, times 1.02 to 1.09 for headers and acknowledgements |
| netbench-pN | every median inside its confidence interval | PASS | 6 | order-statistics interval of the median |
| replay | every arm replayed | PASS | 15 | >= 10 arms of the study for one graph, each with its counters |
| replay | wire bytes per payload byte, gradients and halos | PASS | 1.099 | 1.00 to 1.35 on every rank: the code's count plus headers |
| replay | stage B: five small all-reduces cost more wire per byte than one packed | PASS | separate 1.436, packed 1.14 | separate > packed |
| train-halo | the run finishes and scores the test set | PASS | 0.606 | test score in (0, 1] |
| train-halo | every rank's interface counted | PASS | ranks 4, interface nhdpe0, ranks_per_group 1 | 4 ranks, each on its own emulated interface |
| train-halo | the wire carries at least what the code counts | PASS | wire_bytes 31694048, counted_bytes 27541488, ratio 1.151 | code-counted bytes of the training steps <= interface bytes <= 3 times as many (evaluations, headers) |
| train-halo | TCP retransmissions during training | PASS | 1 | reported, not judged |
| train-halo | halo rows exchanged | PASS | halo_nodes 4642, bytes_per_step 2.377e+06 | halo nodes and bytes > 0 |
| train-nhdp | the run finishes and scores the test set | PASS | 0.379 | test score in (0, 1] |
| train-nhdp | every rank's interface counted | PASS | ranks 4, interface nhdpe0, ranks_per_group 1 | 4 ranks, each on its own emulated interface |
| train-nhdp | the wire carries at least what the code counts | PASS | wire_bytes 17984132, counted_bytes 17004528, ratio 1.058 | code-counted bytes of the training steps <= interface bytes <= 3 times as many (evaluations, headers) |
| train-nhdp | TCP retransmissions during training | PASS | 2 | reported, not judged |
| slow-link | one link at 100 Mbit/s sets the pace of the ring all-reduce | PASS | one_100mbit_ms 574.1, its_bytes_at_100mbit_ms 534.6 | at least 90% of the time the slow link needs for the 2(p-1)/p of the 4 MiB buffer that crosses it |
| slow-link | slower than with every link at 1 Gbit/s | PASS | 1gbit_ms 99.2, ratio 5.79 | at least twice the time |
| killed-rank | every other rank stops with an error | PASS | [1, 1, 1, -9] | non-zero exit, not killed by the launcher's time limit (124) |
| killed-rank | they stop soon after the fault | PASS | 1.07 | <= 60 s |
| killed-rank | what the ranks reported | PASS | 0 [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:561] Connection closed by peer [192.168.100.12]:59010. This is typically caused by a remote worker crashing. Check the logs of the remote worker before, 1 [rank1]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:545] Read error [192.168.100.14]:58001: Connection reset by peer. This is typically caused by a remote worker hanging or bugs in the application. Check, 2 [rank2]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:545] Read error [192.168.100.14]:40600: Connection reset by peer. This is typically caused by a remote worker hanging or bugs in the application. Check, 3 [W1221 16:48:30.352918607 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [fdff:ffff:fd7f:0:2d:5c45::]:17665 (errno: 97 - Address family not supported by protocol). | reported, not judged |
| link-down | every other rank stops with an error | PASS | [1, 1, 1, 1] | non-zero exit, not killed by the launcher's time limit (124) |
| link-down | they stop soon after the fault | PASS | 31.14 | <= 60 s |
| link-down | what the ranks reported | PASS | 0 [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:78] Timed out waiting 30000ms for recv operation to complete, 1 [rank1]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:129] Timed out waiting 30000ms for send operation to complete, 2 [rank2]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:78] Timed out waiting 30000ms for recv operation to complete, 3 [rank3]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:78] Timed out waiting 30000ms for recv operation to complete | reported, not judged |
| delay | a fixed delay of 250 µs per hop | SKIP | RuntimeError: --delay-us needs the netem qdisc, which this kernel lacks: Error: Specified qdisc kind is unknown. | needs the kernel's netem qdisc |
| teardown | nothing of the star is left | PASS | namespaces [], links 0 | no nhdp namespace, veth or bridge |
