# Single-request TP8 evidence

These measurements use eight B70 GPUs and the 1214 UD-Q4_K_XL model with residual DPAS during prefill and FP32 exchange. Each late layer has a 150-expert fixed bank. All arms except the full-depth control of 165 use a mixed 36/40 cache. We verified stored receipts and recomputed input and decode rates from durations and actual output counts. No private prompts or token streams are distributed.

## Combined result at each length

[STEVE-177](results.csv) compares the selected 169 schedule (A) with the same schedule plus pipelined X1 copies, Engram row ownership and frequency-aware eviction (B). The CSV order column is chronological. All pairs below read A → B for comparison.

| Input and order | Output | Input through first, tok/s | First token, s | Post-first decode, tok/s | Total, s |
|---|---:|---:|---:|---:|---:|
| 16K AB | 4,096 | 851.53 → 900.81 | 19.241 → 18.188 | 105.05 → 107.06 | 58.222 → 56.439 |
| 32K BA | 903 | 907.01 → 965.48 | 36.127 → 33.940 | 101.44 → 103.90 | 45.019 → 42.621 |
| 64K AB | 910 | 931.31 → 993.40 | 70.370 → 65.971 | 98.61 → 101.21 | 79.588 → 74.953 |
| 128K BA | 910 | 938.71 → 1000.30 | 139.630 → 131.033 | 103.13 → 105.90 | 148.444 → 139.617 |

The verifier changed its eviction policy at fixed capacity. At 16K it needed 18,089 expert uploads per rank, down from 19,314. Each card sent 14.92 MB per 256 prompt rows for the two Engram projections and gate output, down from 45.88 MB. Two additional collectives per block are included in the timings. All four pairs passed the final prompt logit, output and draft decision comparisons against the earlier 169 run.

## How to read the speedup across builds

The following values come from separate paired experiments. Each row has its own control. The control in a later row reruns the previous selection in a new build, so the numbers can move slightly. Use the paired times to measure each step.

| Study | Main change | 16K first token, s | 128K first token, s |
|---|---|---:|---:|
| 165 | Skip upper layers on earlier groups and tune verification | 36.133 → 23.881 | 288.653 → 164.966 |
| 169 | Narrow the suffix and move grouping earlier | 23.836 → 19.193 | 165.321 → 139.554 |
| 177 | Overlap transfers, distribute Engram and change eviction | 19.241 → 18.188 | 139.630 → 131.033 |

The input lengths count real tokens, with K equal to 1,024. Output rates use actual completion counts. One worker served requests serially. Time through the first token includes request setup. The timer stops for decode at the last output token. All runs exclude initial model load, a 4K warmup, a paired 32K diagnostic and a page residency check before timing. The machine had two EPYC 7452 CPUs, 512 GiB of RAM and eight 32 GB Intel Arc Pro B70 GPUs. All GPU workers were pinned to the socket attached to the cards. The worker preallocated a shared KV pool with 524,288 usable positions. The fast path accepted at most 131,072 input tokens in this build. The driver reported 1,801–1,810 MiB free per card after slot allocation. A later driver sample recorded 1.685 GiB free on the tightest card. The example bank in the [run guide](../../SOLO.md) uses neutral placement. Different inputs and placement can change expert traffic, acceptance and timing.

## How one pass can skip so much work

For a fresh request, the engine needs the first answer token, the KV state used to continue and the draft history. It can discard intermediate outputs that cannot affect any of those three. This is specific to the attention and compressed memory layout of Flash 1214.

1. Process every input row through the lower layers. The [last compressed source](../../../engine/src/stage2/packet3/backend/publish167_plan.inc) reads the input of layer 20, counting from zero. It still publishes history for every row of every earlier 4,096-token group. Older tokens remain visible through those long-range sources.
2. Bound the work that depends on local attention by walking backwards. A 128-row window adds at most 127 older rows per layer. Even the conservative bound for 20 layers is `128 + 20 × 127 = 2,668` rows, inside one 4,096-token group. This allows the worker to stop after source publication in older groups.
3. Narrow the final group. At layer L from 22 through 39 the [suffix plan](../../../engine/src/stage2/packet3/backend/band166_plan.inc) retains at least `128 + (39 − L) × 127` rows. It rounds outwards to pairs of 256-row blocks. The schedule runs 100 of the original 288 layer-blocks in those 18 layers. The unused rows are outside the dependency window.
4. Schedule the remaining work across eight ranks. Start grouping at layer 2 and carry the second Engram projection to layer 14. [Pipeline X1](../../../engine/src/stage2/packet3/backend/x1173.inc) while the next block computes on 15 resident layers. [Divide Engram](../../../engine/src/stage2/packet3/backend/owners176.inc) into 32 rows per GPU for each block of 256 and exchange compact results. During decode, give [recently frequent experts](../../../engine/src/stage2/packet3/backend/retention174.hpp) priority in the existing cache. Their score decays with a 32-round half-life. The bank size and model weights stay the same.

This schedule cannot supply prompt log probabilities at all positions. It does not establish that one can rewind the request to any earlier token. The setup here targets one fresh request with a known endpoint. Each timed request reports zero reused prefix tokens.

## Full versus reduced upper layers

[STEVE-165](baseline.csv) compares all 40 layers on the full input with the first reduced schedule. That version runs through layer 21 on all input rows and runs layers 22–39 on the final group. It also distributes verifier hyperconnection work and replaces 32 cache entries per late layer with 36 for layers 22–30 and 40 for layers 31–39. Both arms keep 150 fixed experts per late layer.

At 128K, the number of late layer groups requiring staging fell from 576 to 18. Across the eight cards the counters recorded 1,410 GiB less prompt expert upload traffic and 2,069 GiB less peer traffic. Time through the first token fell from 288.653 to 164.966 seconds. Physical capacity, model quantization and input length stayed fixed.

## Moving the start of grouped work

[STEVE-169](baseline.csv) holds the verifier constant. A is the earlier STEVE-165 path. B narrows the dependency bands in the last span, publishes source state earlier and starts grouping at layer 2, retaining the second Engram projection for layer 14. For 16,384 input tokens the time through the first token dropped from 23.836 to 19.193 seconds. For 131,072 tokens it dropped from 165.321 to 139.554 seconds.

## Handling unaligned inputs

[STEVE-170 and STEVE-171](endpoints.csv) compare the full grouped core to the reduced core while retaining the same native tail for both. The tail duration is part of time to first token. Test 170 ends its core on a 4,096-token boundary. Test 171 also covers a partial first group so the last complete group can end at other 256-token boundaries. All eight pairs matched boundary logits and output. Outputs were limited to 96 tokens, so these rows only support input timing and parity comparisons. The two 16,385-token pairs are separate builds.

## Interpretation

Each profile number identifies a separate build. A comparison between profiles can also include changes in compiler output. Within a study each input length has one pair, with the role going first alternating across lengths. Order resets after the three excluded warmup and diagnostic requests. Do not combine these observations into an average for arbitrary workloads. The 16K coding workload generates 4,096 tokens. On longer inputs the response can end earlier. Acceptance, output length and context all affect decode.

The reference uses the same residual DPAS arithmetic. Matching it does not establish parity with full SIMT, task accuracy, repeated-turn behavior, shared serving or a 256K context. These synthetic-check and offline benchmark methods are described in [the run guide](../../SOLO.md).
