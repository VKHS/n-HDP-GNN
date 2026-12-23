# Network smoke test

2026-12-23 11:33 UTC, code `7a5f35d`, 4 emulated nodes, 2 processors, Linux 6.18.44-fc-v5705, Python 3.12.3, torch 2.15.0+cu132, PyTorch Geometric 2.8.1.

**55 checks: 55 passed, 0 failed.** 1 skipped; 7 values reported without a verdict.

| Step | Check | Result | Found | Criterion |
|---|---|---|---|---|
| star | one network namespace per node and one for the switch | PASS | nodes [0, 1, 2, 3], switch True | nodes 0 to 3, the switch |
| star | nothing of the star in the machine's own network | PASS | no interface | every interface of the star is inside its own namespaces |
| star | addresses of the plan | PASS | [192.168.100.11/24, 192.168.100.12/24, 192.168.100.13/24, 192.168.100.14/24] | node i at 192.168.100.(11+i)/24 |
| star | both directions of every link shaped to 1 Gbit/s Ethernet | PASS | 8 of 8 | token bucket at 1 Gbit/s, 24 bytes of framing added to every frame |
| star | segmentation and receive offloads off on every link | PASS | 24 of 24 settings | one packet in the counters is one packet on the wire |
| star | every link connected to the switch | PASS | 4 | 4 ports up |
| ping | every pair answers every ping | PASS | pairs 6, of 6, pings each 20 | all pairs, no loss |
| ping | round trip | PASS | 0.091 | median over the pairs below 1 ms |
| links | every link alone carries 1 Gbit/s Ethernet's goodput | PASS | [923.7, 938.8, 933.2, 935.6] | 4 links, each at least 95% of 941.5 Mbit/s |
| links | no link exceeds it | PASS | 938.8 | at most 941.5 Mbit/s (+0.2% for the clock): the shaper holds the rate |
| links | TCP with CUBIC and 1448 data bytes per packet | PASS | congestion control [cubic], data per packet [1448] | Ubuntu's defaults on Ethernet |
| incast | every sender sends during the whole count | PASS | senders 3, counted by receiver window, started within ms 0.96011 | 3 senders, counted by the receiver, all started within the 1 s that are left out |
| incast | the receiving port carries no more than its line | PASS | 939.78 | at most 941.5 Mbit/s (+0.5% for the moments of the two readings) |
| incast | the receiving port stays full | PASS | 939.78 | at least 95% of 941.5 Mbit/s |
| incast | no sender starves | PASS | 311.84 | every sender gets at least a tenth of its fair share of 313.8 Mbit/s |
| incast | how evenly the senders share the port (Jain's index) | INFO | 0.99996 | reported, not judged: within a few seconds TCP flows need not share evenly |
| incast | segments the senders resent | INFO | 0 | reported, not judged |
| netbench-p2 | each rank alone on its node | PASS | 1 | one rank per set of counters |
| netbench-p2 | pingpong, all-reduce, broadcast: to the byte | PASS | windows 15, megabytes 132.78, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| netbench-p2 | pingpong, all-reduce, broadcast: nothing else on the links | PASS | largest difference packets 0, resent segments 0 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| netbench-p2 | a small message takes at least half a ping, and less than 2 ms | PASS | message us 100.58, half the shortest ping us 21 | start-up of the ping-pong, one way |
| netbench-p2 | large messages move at the link's rate | PASS | ping pong mbps 933.82, slowest link mbps 923.67 | at least 90% of what one connection reached alone, at most 941.5 Mbit/s (+1% for the fit) |
| netbench-pN | each rank alone on its node | PASS | 1 | one rank per set of counters |
| netbench-pN | all-reduce, broadcast, all-to-all: to the byte | PASS | windows 15, megabytes 318.79, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| netbench-pN | all-reduce, broadcast, all-to-all: nothing else on the links | PASS | largest difference packets 2, resent segments 8 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| replay | every arm of the communication study replayed | PASS | arms 15, missing [] | the 15 arms that results/net_traffic holds for Cora on 4 ranks and for stage B |
| replay | gradients, halos and stage B: to the byte | PASS | windows 24, megabytes 119.32, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| replay | gradients, halos and stage B: nothing else on the links | PASS | largest difference packets 2, resent segments 0 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| replay | stage B: wire bytes per byte of data, five all-reduces or one packed | INFO | separate 1.427, packed 1.135 | reported, not judged |
| train-halo | the run trains to its last epoch on every node | PASS | epochs 20, ranks 4, interface nhdpse0 | 20 epochs, 4 ranks, each on its own emulated node |
| train-halo | all traffic of the run (stages A and B, training, evaluations): to the byte | PASS | windows 2, megabytes 96.849, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| train-halo | all traffic of the run (stages A and B, training, evaluations): nothing else on the links | PASS | largest difference packets 1, resent segments 3 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| train-halo | every rank ends with the same model | PASS | True | SHA-256 of the parameters equal on every rank |
| train-halo | the network changes nothing in the result | PASS | parameters sha256 63c6ba921263, over loopback 63c6ba921263, equal parameters True, curves True, val True, test True, best epoch True | weights, validation curve and scores equal, bit for bit, to the run over loopback |
| train-halo | bytes per step as counted for the study | PASS | run gradient 368924, halo 2376704, study gradient 368924, halo 2376704 | equal to results/net_traffic |
| train-halo | test score after these few epochs | INFO | 0.733 | reported, not judged |
| train-nhdp | the run trains to its last epoch on every node | PASS | epochs 20, ranks 4, interface nhdpse0 | 20 epochs, 4 ranks, each on its own emulated node |
| train-nhdp | all traffic of the run (stages A and B, training, evaluations): to the byte | PASS | windows 2, megabytes 61.762, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| train-nhdp | all traffic of the run (stages A and B, training, evaluations): nothing else on the links | PASS | largest difference packets 0, resent segments 4 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| train-nhdp | every rank ends with the same model | PASS | True | SHA-256 of the parameters equal on every rank |
| train-nhdp | the network changes nothing in the result | PASS | parameters sha256 35c694ef3ec5, over loopback 35c694ef3ec5, equal parameters True, curves True, val True, test True, best epoch True | weights, validation curve and scores equal, bit for bit, to the run over loopback |
| train-nhdp | bytes per step as counted for the study | PASS | run gradient 472348, study gradient 472348 | equal to results/net_traffic |
| train-nhdp | test score after these few epochs | INFO | 0.403 | reported, not judged |
| slow-link | one link at 100 Mbit/s sets the pace of the ring all-reduce | PASS | measured ms 550.09, least possible ms 534.6 | between 98% and 130% of the time that link needs for its share of the 4 MiB |
| slow-link | all-reduce over the slow link: to the byte | PASS | windows 1, megabytes 125.86, bytes off 0 | every rank wrote exactly what gloo's algorithms, with gloo's headers, make of its calls |
| slow-link | all-reduce over the slow link: nothing else on the links | PASS | largest difference packets 0, resent segments 0 | packets each interface sent = its rank's own TCP segments, within 4 per peer (address resolution, acknowledgements between the two readings) |
| slow-link | the link is back at 1 Gbit/s | PASS | [True, True] | both directions |
| killed-rank | struck while the training was at work | PASS | action killed 1 process(es) of node 3, link carried mb 28.96, mb per s at the fault 17.721 | the struck node's link carried traffic during the second before the fault |
| killed-rank | every other rank notices and stops with an error | PASS | exit codes [1, 1, 1, -9], errors [connection closed, connection closed, connection closed, none] | exit code 1 with a closed connection; the killed rank -9 |
| killed-rank | they stop at once | PASS | [0.23, 0.25, 0.23] | within 10 s of the fault |
| killed-rank | the words each rank stopped with, as it should | INFO | rank 0 Read error [192.168.100.14]:30381: Connection reset by peer, rank 1 Connection closed by peer [192.168.100.13]:9878, rank 2 Read error [192.168.100.14]:14048: Connection reset by peer, rank 3 none, it was killed | reported, not judged |
| link-down | struck while the training was at work | PASS | action link of node 3 down, link carried mb 27.76, mb per s at the fault 17.091 | the struck node's link carried traffic during the second before the fault |
| link-down | every rank notices and stops with an error | PASS | exit codes [1, 1, 1, 1], errors [time limit, time limit, time limit, time limit] | exit code 1; the cut-off rank and at least one other by the time limit, the rest when that one stops |
| link-down | they stop when the time limit runs out | PASS | [30.18, 30.18, 30.18, 30.14] | 28 to 45 s after the fault, limit 30 s |
| link-down | the node is back when its cable is | PASS | 1.11 | answers a ping within 15 s |
| link-down | the words each rank stopped with, as it should | INFO | rank 0 Timed out waiting 30000ms for recv operation to complete, rank 1 Timed out waiting 30000ms for recv operation to complete, rank 2 Timed out waiting 30000ms for recv operation to complete, rank 3 Timed out waiting 30000ms for recv operation to complete | reported, not judged |
| control-half-rate | one link at 500 Mbit/s: noticed | PASS | noticed True, found [469.9, 477.4, 925.4, 929.6] | the check “every link alone carries 1 Gbit/s Ethernet's goodput” of links must not pass on this network |
| control-pulled-cable | one cable pulled: noticed | PASS | noticed True, found pairs 3, of 6, pings each 2 | the check “every pair answers every ping” of ping must not pass on this network |
| control-stray-traffic | another program sends on node 0: noticed | PASS | noticed True, found other traffic [[all_reduce 1048576 B, [29, 29]]] | the check “all-reduce: nothing else on the links” of netbench-p2 must not pass on this network |
| control-dead-job | a job that dies before it starts: noticed | PASS | noticed True, found action not struck: the job was not at work, link carried mb 0, mb per s at the fault 0 | the check “struck while the training was at work” of killed-rank must not pass on this network |
| delay | a delay of 250 µs per hop adds four hops to a round trip | SKIP | this kernel has no netem qdisc (Ubuntu: linux-modules-extra-6.18.44-fc-v5705) | needs the kernel's netem qdisc |
| teardown | nothing of the star is left | PASS | namespaces [], interfaces [] | no namespace and no interface |
| teardown | no measuring program is left | PASS | none | every iperf3 server stopped |
