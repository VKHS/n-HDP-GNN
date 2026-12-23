# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 240 runs expected, 210 completed, 0 failed, 30 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: ae9b3a03cb12851fbb4bb3c6c22ca743aa467e55, c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 51.88 ± 4.79 (n=10) | 81.99 ± 2.36 (n=10) | 87.39 ± 0.73 (n=10) | 87.88 ± 0.80 (n=10) |
| Louvain | 42.93 ± 4.17 (n=10) | 76.06 ± 2.74 (n=10) | 83.83 ± 1.22 (n=10) | 84.09 ± 1.16 (n=10) |
| cosine | 49.76 ± 88.72 (n=2) | 79.19 ± 9.00 (n=3) | 87.95 ± 9.19 (n=2) | 87.37 ± 3.00 (n=3) |
| n-HDP | 54.04 ± 6.19 (n=10) | 82.86 ± 1.77 (n=10) | 87.46 ± 0.92 (n=10) | 87.76 ± 0.88 (n=10) |
| n-HDP from DP | 56.74 ± 7.42 (n=10) | 82.08 ± 2.04 (n=10) | 87.36 ± 0.89 (n=10) | 87.70 ± 0.75 (n=10) |
| random | 41.23 ± 3.76 (n=10) | 74.20 ± 3.04 (n=10) | 84.63 ± 0.97 (n=10) | 85.29 ± 0.89 (n=10) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| Louvain | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| cosine | 38.79 ± 75.83 (n=2) | 74.53 ± 13.96 (n=3) | 85.35 ± 15.86 (n=2) | 84.17 ± 4.17 (n=3) |
| n-HDP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| n-HDP from DP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| random | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 70521c97d9a5 | tag | probe | cosine | 2 | 0 |
| 7934f6efa9cf | tag | probe | cosine | 2 | 1 |
| 0dfada0f2b2b | tag | probe | cosine | 2 | 3 |
| 8c9e8efe89b1 | tag | probe | cosine | 2 | 4 |
| 5555fcf5880d | tag | probe | cosine | 2 | 5 |
| 31e163ea6bae | tag | probe | cosine | 2 | 7 |
| 0ba1a6d542f2 | tag | probe | cosine | 2 | 8 |
| 654c0824368f | tag | probe | cosine | 2 | 9 |
| e7e7a1ec4143 | tag | probe | cosine | 2 | 1 |
| 80744e55c43c | tag | probe | cosine | 2 | 2 |
| 6ae8d12b2fae | tag | probe | cosine | 2 | 3 |
| 639fa431b57e | tag | probe | cosine | 2 | 5 |
| cd4495bb0a61 | tag | probe | cosine | 2 | 6 |
| 4540f644dfb1 | tag | probe | cosine | 2 | 7 |
| b980376fbae0 | tag | probe | cosine | 2 | 9 |
| bdb51d1d7fad | tag | probe | cosine | 2 | 0 |
| d18041bacf59 | tag | probe | cosine | 2 | 1 |
| 89be86be4da9 | tag | probe | cosine | 2 | 3 |
| ade53df8ea96 | tag | probe | cosine | 2 | 4 |
| 15c25b78e282 | tag | probe | cosine | 2 | 5 |
| 745b1072799b | tag | probe | cosine | 2 | 7 |
| a5e0a63c71bd | tag | probe | cosine | 2 | 8 |
| 18fe1731849e | tag | probe | cosine | 2 | 9 |
| 76264656adc4 | tag | probe | cosine | 2 | 1 |
| 2aca263a26ec | tag | probe | cosine | 2 | 2 |
| 7b8c4b6f8ddf | tag | probe | cosine | 2 | 3 |
| 54b7567c3380 | tag | probe | cosine | 2 | 5 |
| e3df58609542 | tag | probe | cosine | 2 | 6 |
| 6f2feafe8902 | tag | probe | cosine | 2 | 7 |
| 9fb4a9506d99 | tag | probe | cosine | 2 | 9 |
