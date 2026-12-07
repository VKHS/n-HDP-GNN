# part_memory

Sweep `configs/part_memory.toml`: 60 runs expected, 13 completed, 47 failed (47 memory), 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Failed runs are counted per cell by reason: *memory*: the run needed more memory than the budget while running alone.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## footprint.peak_rss_mb.after_load (peak resident memory in MB once the whole dataset is loaded, as every rank loads it)

**ogbn-products / 10** -- footprint.peak_rss_mb.after_load

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.peak_rss_mb.after_load

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.peak_rss_mb.after_load

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 12897.91 (n=1) | 12895.54 (n=1) |
| gcn-halo | failed: 1 memory | 12895.73 (n=1) | failed: 1 memory |
| gcnii-drop | 12901.43 (n=1) | 12895.68 (n=1) | 12897.08 (n=1) |
| gcnii-halo | 12894.69 (n=1) | 12906.49 (n=1) | 12894.84 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.peak_rss_mb.after_load

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 12895.78 (n=1) | 12905.72 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 12899.48 (n=1) | 12895.48 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## footprint.peak_rss_mb.after_training (peak resident memory in MB of one rank on the largest part, after its stage outputs, batch, model and three training steps)

**ogbn-products / 10** -- footprint.peak_rss_mb.after_training

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.peak_rss_mb.after_training

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.peak_rss_mb.after_training

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 12897.91 (n=1) | 12895.54 (n=1) |
| gcn-halo | failed: 1 memory | 12895.73 (n=1) | failed: 1 memory |
| gcnii-drop | 12901.43 (n=1) | 12895.68 (n=1) | 12897.08 (n=1) |
| gcnii-halo | 13296.05 (n=1) | 12906.49 (n=1) | 12894.84 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.peak_rss_mb.after_training

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 13132.90 (n=1) | 12905.72 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 12899.48 (n=1) | 12895.48 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## footprint.part_nodes (nodes of the largest part)

**ogbn-products / 10** -- footprint.part_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.part_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.part_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 16568.00 (n=1) | 9751.00 (n=1) |
| gcn-halo | failed: 1 memory | 16568.00 (n=1) | failed: 1 memory |
| gcnii-drop | 33134.00 (n=1) | 16568.00 (n=1) | 9751.00 (n=1) |
| gcnii-halo | 33134.00 (n=1) | 16568.00 (n=1) | 9751.00 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.part_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 16568.00 (n=1) | 9751.00 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 16568.00 (n=1) | 9751.00 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## footprint.halo_nodes (remote neighbours it copies (halo arms))

**ogbn-products / 10** -- footprint.halo_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.halo_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.halo_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 0.00 (n=1) | 0.00 (n=1) |
| gcn-halo | failed: 1 memory | 70138.00 (n=1) | failed: 1 memory |
| gcnii-drop | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=1) |
| gcnii-halo | 67452.00 (n=1) | 70138.00 (n=1) | 87451.00 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.halo_nodes

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 0.00 (n=1) | 0.00 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 0.00 (n=1) | 0.00 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## footprint.part_edges (edges of the largest part's batch)

**ogbn-products / 10** -- footprint.part_edges

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.part_edges

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.part_edges

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 7071480.00 (n=1) | 6506168.00 (n=1) |
| gcn-halo | failed: 1 memory | 7947470.00 (n=1) | failed: 1 memory |
| gcnii-drop | 11952930.00 (n=1) | 7071480.00 (n=1) | 6506168.00 (n=1) |
| gcnii-halo | 13349795.00 (n=1) | 7947470.00 (n=1) | 9714744.00 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.part_edges

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 7071480.00 (n=1) | 6506168.00 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 7071480.00 (n=1) | 6506168.00 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## footprint.time_per_step_s (seconds per training step on the largest part, one process)

**ogbn-products / 10** -- footprint.time_per_step_s

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-products / 30** -- footprint.time_per_step_s

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 10** -- footprint.time_per_step_s

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 34.97 (n=1) | 35.96 (n=1) |
| gcn-halo | failed: 1 memory | 47.37 (n=1) | failed: 1 memory |
| gcnii-drop | 57.34 (n=1) | 44.42 (n=1) | 30.47 (n=1) |
| gcnii-halo | 92.25 (n=1) | 44.29 (n=1) | 55.04 (n=1) |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

**ogbn-proteins / 30** -- footprint.time_per_step_s

| tag | 4 | 8 | 14 |
|---|---|---|---|
| gcn-drop | failed: 1 memory | 145.20 (n=1) | 109.40 (n=1) |
| gcn-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| gcnii-drop | failed: 1 memory | 95.99 (n=1) | 129.37 (n=1) |
| gcnii-halo | failed: 1 memory | failed: 1 memory | failed: 1 memory |
| nhdp | failed: 1 memory | failed: 1 memory | failed: 1 memory |

## Failed runs

| key | dataset | model | tag | depth | seed | reason | detail |
|---|---|---|---|---|---|---|---|
| 0e0af9d396d0 | ogbn-products | gcn | gcn-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13936 MB) |
| 47b37fb4ff27 | ogbn-products | gcn | gcn-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13431 MB) |
| e69c9c15568a | ogbn-products | gcn | gcn-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13747 MB) |
| 435d3109621d | ogbn-products | gcn | gcn-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13743 MB) |
| 88845c9b0e47 | ogbn-products | gcn | gcn-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13678 MB) |
| b3a8fe44775c | ogbn-products | gcn | gcn-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13622 MB) |
| 199e7ed04071 | ogbn-products | gcn | gcn-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13655 MB) |
| cc04c6e2e3f6 | ogbn-products | gcn | gcn-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13429 MB) |
| fb6674d0ed40 | ogbn-products | gcn | gcn-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13344 MB) |
| 25f14c79ef08 | ogbn-products | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13937 MB) |
| b6e821ccb5cd | ogbn-products | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13643 MB) |
| d8009454cd1f | ogbn-products | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13342 MB) |
| 02996ebed2e2 | ogbn-products | gcnii | gcnii-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13520 MB) |
| 81358f5994d5 | ogbn-products | gcnii | gcnii-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13657 MB) |
| 85da1db95031 | ogbn-products | gcnii | gcnii-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13839 MB) |
| 230a53c31c7d | ogbn-products | gcnii | gcnii-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13315 MB) |
| 8848e000505e | ogbn-products | gcnii | gcnii-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13350 MB) |
| c83aa37102f6 | ogbn-products | gcnii | gcnii-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13374 MB) |
| 40d21b14615b | ogbn-products | gcnii | gcnii-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13937 MB) |
| 877869403a14 | ogbn-products | gcnii | gcnii-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13601 MB) |
| f055a90300e6 | ogbn-products | gcnii | gcnii-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13609 MB) |
| 269debfceebf | ogbn-products | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13495 MB) |
| 7d4e59867e6b | ogbn-products | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13754 MB) |
| f6c776f4cd92 | ogbn-products | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13426 MB) |
| 607219642e80 | ogbn-products | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13935 MB) |
| 946feca170da | ogbn-products | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13638 MB) |
| bbb0e9f9cf80 | ogbn-products | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13930 MB) |
| 4155d75ac299 | ogbn-products | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13447 MB) |
| c171f29564d6 | ogbn-products | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13920 MB) |
| c5426c306d88 | ogbn-products | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13814 MB) |
| 85da884fe50d | ogbn-proteins | gcn | gcn-drop | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13807 MB) |
| deaf5ab7b5e9 | ogbn-proteins | gcn | gcn-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13374 MB) |
| 95dabb68658a | ogbn-proteins | gcn | gcn-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13705 MB) |
| cdcc81d83941 | ogbn-proteins | gcn | gcn-halo | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13535 MB) |
| 17bf3139cd92 | ogbn-proteins | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13558 MB) |
| 5467897de63e | ogbn-proteins | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13576 MB) |
| b3a3936fec8a | ogbn-proteins | gcn | gcn-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13750 MB) |
| 4f68957d014c | ogbn-proteins | gcnii | gcnii-drop | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13475 MB) |
| 06b9bca89bde | ogbn-proteins | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13391 MB) |
| 55956768afbf | ogbn-proteins | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13329 MB) |
| a67f3787bb06 | ogbn-proteins | gcnii | gcnii-halo | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13425 MB) |
| 4177d5cbc040 | ogbn-proteins | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13521 MB) |
| 86812c12e0cd | ogbn-proteins | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13372 MB) |
| 8bffbea3558e | ogbn-proteins | nhdp | nhdp | 10 | 0 | memory | exceeded the 13 GB memory budget while running alone (13538 MB) |
| c1a7ed35279f | ogbn-proteins | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13512 MB) |
| d1027cb17f06 | ogbn-proteins | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13479 MB) |
| e3dc4a548af1 | ogbn-proteins | nhdp | nhdp | 30 | 0 | memory | exceeded the 13 GB memory budget while running alone (13344 MB) |

