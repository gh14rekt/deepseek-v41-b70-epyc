# Overlapping attention and expert transfers in STEVE-182

> **Rebuild the 182 worker before using it.** In the original revision a faster GPU could overwrite a peer’s attention or expert output before the last reader finished. The corrected schedule waits for all readers at both transitions. Recorded timings below predate this change. They do not measure its overhead.

A and B run in one loaded worker on eight 32 GB Intel Arc Pro B70 GPUs. A selects the [STEVE-177 schedule](../solo177/README.md) in the new build. B adds three changes to the prompt. Both use the same Flash 1214 UD-Q4_K_XL weights, 150 fixed experts per late layer, 36 or 40 cache entries, prompt residual DPAS, FP32 exchange, Q8_0 DSpark and adaptive 1/3/5/7 verification.

* The [attention pipeline](../../../engine/src/stage2/packet3/backend/visit178.inc) overlaps both X1 and X2 exchanges with work for upcoming blocks. For each full group of 4,096 tokens, the count of extra X1 visits drops from 240 to 15 per rank.
* The [expert pipeline](../../../engine/src/stage2/packet3/backend/ff179.inc) carries the output of one block into the next exchange. It joins X4 with the next X3 and launches shared work earlier. Fourteen such joins in each of 15 eligible layers eliminate 210 separate waits per group per rank. Startup and drain remain in the measurement.
* The [post-processing step](../../../engine/src/stage2/packet3/backend/post181.inc) skips 256 unused collapse operations per group per rank. A following layer computes the required input from the retained streams.

## Paired observations

Columns show A then B. Order gives the execution sequence. TTFT includes request setup and the first output token. Input rate divides the full input length by TTFT. Decode covers only the subsequent tokens. Total time runs through the final output token.

| Input | Order | Output | Input tok/s | TTFT s | Decode tok/s | Total s | TTFT saved |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 16K | AB | 4,096 | 889.74 → 948.04 | 18.415 → 17.282 | 105.39 → 107.22 | 57.272 → 55.475 | 6.15% |
| 32K | BA | 903 | 968.03 → 1011.97 | 33.850 → 32.380 | 103.85 → 103.79 | 42.536 → 41.072 | 4.34% |
| 64K | AB | 910 | 992.14 → 1041.80 | 66.055 → 62.907 | 100.73 → 101.51 | 75.079 → 71.862 | 4.77% |
| 128K | BA | 910 | 1001.05 → 1047.73 | 130.935 → 125.101 | 106.00 → 105.85 | 139.511 → 133.689 | 4.46% |

These are single pairs at each input length. The 16K coding workload used its full 4,096-token output budget. The remaining workloads finished before the 1,024-token limit. The warmup, host page touch and two 32K state checks are excluded. [Raw timing columns in execution order](results.csv) are rounded independently.

For each pair the final prompt logit vector matched bit for bit. Emitted tokens, verifier widths, rounds, decode cache misses, staged expert bytes and prompt peer payload also matched. The benefit comes from scheduling the same traffic and avoiding redundant work. A separate padded tail experiment changed final logits at a one-row remainder. This profile uses aligned lengths only.

The parity reference uses the same residual DPAS math. The observations do not cover a full-precision quality baseline, every intermediate logit, a partially reused conversation or simultaneous users. Small decode differences can reflect run order. The lab launcher used a calibrated expert bank. The [offline guide](../../SOLO.md) uses the same engine source with a neutral example bank and locally supplied input IDs. Hardware placement and inputs affect timing.
