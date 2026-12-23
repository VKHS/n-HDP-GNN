# Network smoke test, 10 runs

Code `7a5f35d`. **550 checks: 550 passed, 0 failed.** 10 skipped; 70 values reported without a verdict.

| Step | Check | Passed | Range found |
|---|---|---|---|
| star | one network namespace per node and one for the switch | 10 of 10 | nodes 0 to 3 |
| star | nothing of the star in the machine's own network | 10 of 10 |  |
| star | addresses of the plan | 10 of 10 |  |
| star | both directions of every link shaped to 1 Gbit/s Ethernet | 10 of 10 |  |
| star | segmentation and receive offloads off on every link | 10 of 10 |  |
| star | every link connected to the switch | 10 of 10 | 4 |
| ping | every pair answers every ping | 10 of 10 | pairs 6; of 6; pings each 20 |
| ping | round trip | 10 of 10 | 0.077 to 0.117 |
| links | every link alone carries 1 Gbit/s Ethernet's goodput | 10 of 10 | 917.2 to 939.6 |
| links | no link exceeds it | 10 of 10 | 937.3 to 939.6 |
| links | TCP with CUBIC and 1448 data bytes per packet | 10 of 10 |  |
| incast | every sender sends during the whole count | 10 of 10 | senders 3; started within ms 0.14091 to 3.463 |
| incast | the receiving port carries no more than its line | 10 of 10 | 938.35 to 940.84 |
| incast | the receiving port stays full | 10 of 10 | 938.35 to 940.84 |
| incast | no sender starves | 10 of 10 | 298.15 to 312.6 |
| incast | how evenly the senders share the port (Jain's index) | INFO | 0.99705 to 0.99999 |
| incast | segments the senders resent | INFO | 0 |
| netbench-p2 | each rank alone on its node | 10 of 10 | 1 |
| netbench-p2 | pingpong, all-reduce, broadcast: to the byte | 10 of 10 | windows 15; megabytes 132.78; bytes off 0 |
| netbench-p2 | pingpong, all-reduce, broadcast: nothing else on the links | 10 of 10 | largest difference packets 0 to 1; resent segments 0 |
| netbench-p2 | a small message takes at least half a ping, and less than 2 ms | 10 of 10 | message us 74.502 to 118; half the shortest ping us 18 to 25.5 |
| netbench-p2 | large messages move at the link's rate | 10 of 10 | ping pong mbps 916.89 to 935.3; slowest link mbps 917.21 to 932.86 |
| netbench-pN | each rank alone on its node | 10 of 10 | 1 |
| netbench-pN | all-reduce, broadcast, all-to-all: to the byte | 10 of 10 | windows 15; megabytes 318.79; bytes off 0 |
| netbench-pN | all-reduce, broadcast, all-to-all: nothing else on the links | 10 of 10 | largest difference packets 0 to 2; resent segments 3 to 10 |
| replay | every arm of the communication study replayed | 10 of 10 | arms 15 |
| replay | gradients, halos and stage B: to the byte | 10 of 10 | windows 24; megabytes 119.32; bytes off 0 |
| replay | gradients, halos and stage B: nothing else on the links | 10 of 10 | largest difference packets 1 to 2; resent segments 0 to 3 |
| replay | stage B: wire bytes per byte of data, five all-reduces or one packed | INFO | separate 1.417 to 1.428; packed 1.13 to 1.135 |
| train-halo | the run trains to its last epoch on every node | 10 of 10 | epochs 20; ranks 4 |
| train-halo | all traffic of the run (stages A and B, training, evaluations): to the byte | 10 of 10 | windows 2; megabytes 96.849; bytes off 0 |
| train-halo | all traffic of the run (stages A and B, training, evaluations): nothing else on the links | 10 of 10 | largest difference packets 1; resent segments 0 to 12 |
| train-halo | every rank ends with the same model | 10 of 10 |  |
| train-halo | the network changes nothing in the result | 10 of 10 |  |
| train-halo | bytes per step as counted for the study | 10 of 10 | run gradient 368924; run halo 2376704; study gradient 368924; study halo 2376704 |
| train-halo | test score after these few epochs | INFO | 0.733 |
| train-nhdp | the run trains to its last epoch on every node | 10 of 10 | epochs 20; ranks 4 |
| train-nhdp | all traffic of the run (stages A and B, training, evaluations): to the byte | 10 of 10 | windows 2; megabytes 61.762; bytes off 0 |
| train-nhdp | all traffic of the run (stages A and B, training, evaluations): nothing else on the links | 10 of 10 | largest difference packets 0 to 1; resent segments 1 to 18 |
| train-nhdp | every rank ends with the same model | 10 of 10 |  |
| train-nhdp | the network changes nothing in the result | 10 of 10 |  |
| train-nhdp | bytes per step as counted for the study | 10 of 10 | run gradient 472348; study gradient 472348 |
| train-nhdp | test score after these few epochs | INFO | 0.403 |
| slow-link | one link at 100 Mbit/s sets the pace of the ring all-reduce | 10 of 10 | measured ms 548.02 to 551.07; least possible ms 534.6 |
| slow-link | all-reduce over the slow link: to the byte | 10 of 10 | windows 1; megabytes 125.86; bytes off 0 |
| slow-link | all-reduce over the slow link: nothing else on the links | 10 of 10 | largest difference packets 0 to 1; resent segments 0 |
| slow-link | the link is back at 1 Gbit/s | 10 of 10 |  |
| killed-rank | struck while the training was at work | 10 of 10 | link carried mb 28.96 to 31.96; mb per s at the fault 16.395 to 20.676 |
| killed-rank | every other rank notices and stops with an error | 10 of 10 | exit codes -9 to 1 |
| killed-rank | they stop at once | 10 of 10 | 0.06 to 0.25 |
| killed-rank | the words each rank stopped with, as it should | INFO |  |
| link-down | struck while the training was at work | 10 of 10 | link carried mb 27.76 to 30.25; mb per s at the fault 17.091 to 19.654 |
| link-down | every rank notices and stops with an error | 10 of 10 | exit codes 1 |
| link-down | they stop when the time limit runs out | 10 of 10 | 30.02 to 30.21 |
| link-down | the node is back when its cable is | 10 of 10 | 0.75 to 1.11 |
| link-down | the words each rank stopped with, as it should | INFO |  |
| control-half-rate | one link at 500 Mbit/s: noticed | 10 of 10 | found 467.8 to 938.8 |
| control-pulled-cable | one cable pulled: noticed | 10 of 10 | found pairs 3; found of 6; found pings each 2 |
| control-stray-traffic | another program sends on node 0: noticed | 10 of 10 | found other traffic 19 to 35 |
| control-dead-job | a job that dies before it starts: noticed | 10 of 10 | found link carried mb 0; found mb per s at the fault 0 |
| delay | a delay of 250 µs per hop adds four hops to a round trip | SKIP |  |
| teardown | nothing of the star is left | 10 of 10 |  |
| teardown | no measuring program is left | 10 of 10 |  |
