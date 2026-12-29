# DeepSeek V4.1 Flash 1214 on 8 Intel Arc Pro B70 GPUs

This experimental SYCL port builds on [Steve Seguin’s tp135 engine](https://github.com/steveseguin/deepseek-v4.1-flash-b70/tree/3c50ad6e724853d9bca567157d480b8fe6054ac7). It targets two AMD EPYC processors, eight 32 GB B70 cards and the [Unsloth 1214 UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) with Q8_0 DSpark. The model exceeds aggregate VRAM. A fixed subset of experts stays on the GPUs while the rest stream from host memory.

## The live worker today

**Release 277** is the current engine. It keeps up to four conversations on the cards, shares one 512K context pool between them and moves idle ones to host RAM.

### Two variants

| Branch | Release | Arithmetic |
|---|---|---|
| `main` (this one) | 277 | Can read prompts with rounded FP16 kernels and FP16 exchanges between the cards. The first token comes 20 to 29% sooner. Answers can be worded differently |
| [`exact`](https://github.com/gh14rekt/deepseek-v41-b70-epyc/tree/exact) | 275 | None of the rounded code. Every speed change since release 263 returned the same bits as before |

**If you need reproducible answers, use [`exact`](https://github.com/gh14rekt/deepseek-v41-b70-epyc/tree/exact).** It stays at release 275 and does not get the later speed changes.

The rounded kernels are compiled into `main` but do nothing until you [switch them on](port/LIVE.md#release-277). They are used only while a prompt is read, never while an answer is written. The FP16 exchanges also need a request that has the cards to itself. The same prompt can therefore get one wording alone and another beside other users.

In 140 coding tasks with unit tests both settings solved the same 120, and 125 answers were equal to the letter. That is one kind of task. Long conversations with many tool calls have not been compared for quality.

"Exact" here means equal to the earlier releases of this port. Both variants read prompts with residual DPAS kernels, which already differ from a plain FP32 computation, see [a single coding request](#a-single-coding-request).

### Releases 276 and 277

Both settings ran in turns on one engine start, on eight cards.

| Time to first token, fresh prompt | Off | On (`mode276` = 31) | Change |
|---|---:|---:|---:|
| 2K tokens | 2.63 s | 2.03 s | -23% |
| 4.9K tokens | 4.70 s | 3.67 s | -22% |
| 11.6K tokens | 8.03 s | 5.84 s | -27% |
| 29K tokens | 17.01 s | 12.13 s | -29% |
| 116K tokens | 64.72 s | 46.09 s | -29% |
| 3.9K tokens added to 29K | 4.49 s | 3.50 s | -22% |

| Writing speed, one user | Off | On (`copy277` = `3 16 1`) |
|---|---:|---:|
| Answer to a prompt below 4K tokens | 75 to 78 tok/s | 104 to 112 tok/s |
| File edits through tool calls | 119 tok/s | 182 tok/s |
| Repeating a passage, 145K tokens of context | 103 to 105 tok/s | 202 to 204 tok/s |
| Repeating a passage, 387K tokens of context | 77 to 83 tok/s | 145 to 147 tok/s |
| New text behind a prompt of 5K tokens | 96 tok/s | 95 tok/s |

**What 277 changed**

- **Drafts copied from the conversation.** When the last tokens of an answer occurred before, the engine proposes the text that followed them. The full model still checks every token, so a wrong copy costs time and never changes the answer. Edits and quotes gain, new text does not.
- **A larger expert cache for answers to short prompts.** Long conversations had it already.

**What 276 changed**

- **Rounded prompt kernels and FP16 exchanges**, as described above. If a value in an exchange does not fit into FP16, the engine reads the prompt once more with the exact kernels before it sends anything.
- **Short prompts in one span.** Fresh prompts of 1,281 to 4,095 tokens reach the first token 33 to 43% sooner. This change is exact and always on.

Measurements and their limits: [rounded kernels](port/approx276/README.md), [FP16 exchanges and coding tasks](port/approx276/exchanges/README.md), [short prompts](port/evidence/short276/README.md), [copied drafts](port/copy277/README.md).

### Up to release 275

These releases made the engine faster without changing an answer. Release 275 is the one on the `exact` branch. The table compares nine releases on the same 20 requests, each release straight after its start. All 20 answers are the same in every column.

| Workload | 263 | 266 | 268 | 269 | 271 | 272 | 273 | 274 | 275 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Time to first token** | | | | | | | | | |
| Fresh prompt, 4.5K to 5.8K tokens | 7.28 s | 6.26 s | 6.39 s | 6.26 s | 6.21 s | 5.79 s | 4.92 s | 4.81 s | **4.66 s** |
| Fresh prompt, 29K tokens | 27.24 s | 22.62 s | 23.49 s | 23.02 s | 21.53 s | 22.85 s | 18.84 s | 18.28 s | **17.18 s** |
| Fresh prompt, 116K tokens | 102.98 s | 82.90 s | 87.61 s | 82.88 s | 79.50 s | 86.54 s | 72.10 s | 69.60 s | **65.05 s** |
| 306 tokens added to a 29K conversation | 2.34 s | 2.30 s | 1.61 s | 1.55 s | 1.56 s | 1.53 s | 1.49 s | **1.49 s** | 1.50 s |
| 3.9K tokens added | 8.17 s | 7.81 s | 5.74 s | 5.37 s | 5.19 s | 5.37 s | 4.83 s | 4.78 s | **4.67 s** |
| 14.5K tokens added | 18.57 s | 17.99 s | 13.72 s | 12.95 s | 12.14 s | 13.08 s | 11.20 s | 10.89 s | **10.48 s** |
| 306 tokens added to a 116K conversation | 1.47 s | 1.42 s | 1.12 s | 1.05 s | 1.03 s | 1.03 s | 0.98 s | **0.98 s** | 0.98 s |
| **Reading speed (PP)** | | | | | | | | | |
| Fresh prompt, 4.5K to 5.8K tokens | 706 tok/s | 821 tok/s | 804 tok/s | 821 tok/s | 828 tok/s | 888 tok/s | 1,046 tok/s | 1,069 tok/s | **1,103 tok/s** |
| Fresh prompt, 29K tokens | 1,067 tok/s | 1,284 tok/s | 1,237 tok/s | 1,262 tok/s | 1,349 tok/s | 1,271 tok/s | 1,542 tok/s | 1,590 tok/s | **1,691 tok/s** |
| Fresh prompt, 116K tokens | 1,128 tok/s | 1,401 tok/s | 1,326 tok/s | 1,401 tok/s | 1,461 tok/s | 1,342 tok/s | 1,611 tok/s | 1,669 tok/s | **1,786 tok/s** |
| **Writing speed (TD)** | | | | | | | | | |
| 14 answers of about 300 tokens | 98.2 tok/s | 98.6 tok/s | 118.5 tok/s | 121.3 tok/s | 119.2 tok/s | 120.8 tok/s | **124.3 tok/s** | 122.0 tok/s | 123.4 tok/s |

Reading speed is the number of new tokens divided by the time to the first token. Releases 267 and 270 are not in the table: 267 changed only short additions, and 270 was a test version.

**How to read it:** releases 271 and 272 run the same code for everything except the last incomplete block of a fresh prompt. Even so, 272 was 6 to 9% slower here on long prompts and long additions, so that much can come from one start to the next. Differences of a few percent between neighbouring columns say little. Each release was therefore also tested against the one before it, with old and new code in one build. Those results are listed below. Releases 276 and 277 have not run these 20 requests. From column 273 on there is also a hardware change: two of the cards moved to a slot with its own PCIe root.

**What 275 changed**

- **The cards wait less for each other.** In 15 layers one exchange between the cards now carries the data of two blocks, and the cards compute the next block in the meantime. With old and new order in one build the first token of fresh prompts of 11.6K to 116K tokens came 6 to 7% sooner, and 3 to 4% sooner for long additions. All 37 pairs gave the same answer.
- **Only complete tool calls.** An answer cut by a stop string of the client or by its token limit no longer delivers a tool call.
- **A refused request changes nothing.** The scheduler now checks for room before it moves any conversation.

Short additions and writing do not use the new order and did not change.

**What 274 changed**

- **Engram rows from pinned memory.** Every block of 256 tokens needs 12.6 MB of Engram rows on each card. They were sent from ordinary host memory, which the driver has to map for each copy. They now wait in pinned memory and leave on the copy queue while the card computes the first layer. With old and new code in one build the first token of a prompt of 11.6K tokens came after 8.57 s instead of 8.84 s, 3% sooner. Pinning alone gives nearly all of it, the earlier start very little.
- **Cut answers stay text.** An answer that ends at its token limit can no longer be read as a tool call in a looser format.

Writing did not change. The 2% difference in the table comes from the start: seven other answers, run on both releases a few minutes apart, gave 103.7 and 103.6 tok/s.

**What 273 changed**

- **The right card for every tile.** The driver numbers cards by PCI address, so moving two cards to another slot changed the numbers of five tiles. The copy order between cards of release 266 then sent two cards on one adapter to work against each other. The start settings now name the card of every tile, and the engine refuses to start if one is missing. One exchange between all cards takes 1.80 ms instead of 2.41 ms. Together with the new slot, long prompts reach the first token 17 to 18% sooner than on release 272.
- **A faster start of every prompt block.** One launch computes all embeddings of a block, and a few host threads fetch the Engram rows. With old and new code in one build the first token of fresh prompts came 3.5% sooner.
- **Safer tool calls.** A text argument may now contain the tags of a tool call. Before, such a call lost its arguments or disappeared.

**What 272 changed**

- **A faster end of a fresh prompt.** Prompts of 4,096 and more tokens are read in blocks of 256, and the last incomplete block used the oldest expert kernel. It now uses the grouped one. This part takes 45% less time. In eight paired prompts of 4.4K to 7K tokens the first token came 6.3% sooner on average. On long prompts the same fraction of a second hardly shows.

**What 271 changed**

- **Three faster kernels, a small gain.** On one card the kernel for the stream mix is about twice as fast on 256 tokens, and the prompt kernel for experts about 1.2 times on full tiles. They are a small part of the whole: over eight pairs of runs the first token came 0.6 to 1.3% sooner. Writing did not change. The third, the 268 kernel with a better memory order, made no measurable difference. All answers are the same.

**What 269 changed**

- **Faster kernels for dense projections.** A second automated search found one kernel for reading and one for writing. Both return the same bits as before. In four paired turns with the same texts, fresh prompts of 29K tokens reached the first token 6.7% sooner on average, additions of 3.9K tokens 7.6% sooner, and writing went from 96.1 to 97.8 tok/s.

**What 268 changed**

- **A faster kernel for small groups of experts.** Writing and additions to a conversation use it. An automated search on synthetic data found it. On one card it is 3.0 to 3.6 times as fast as the old kernel and returns the same bits.

**What 267 changed**

- **One tile for the lead-in.** The engine reads added text in blocks that start at multiples of 128 tokens. The first tokens of an addition, up to the next such point, used to go through a slower path eight at a time. Now one tile covers them. The gain depends on where the conversation happens to end: nothing close to a block edge, up to 0.7 s far from it. In 29 paired turns at about 320K tokens of context the first token came after 1.70 s instead of 2.06 s on average.

**What 266 changed**

- **Faster expert kernels.** One unpacked block of weights now serves up to 16 prompt rows instead of being read again for every 8.
- **A better order for card-to-card copies.** Cards talk in pairs, so they no longer compete for the same PCIe root. The kernels alone gave little, because the cards then waited for these copies.
- **Safer conversation shelf.** A request that is refused or cancelled while it waits leaves every stored conversation where it was.
- **min-p sampling**, next to temperature and top-p.

**Not measured again since 268:** additions while another client is being served. The lead-in tile of 267 runs only when the request has the cards to itself.

Measurements and their limits: [release 275](port/evidence/live275/README.md), [release 274](port/evidence/live274/README.md), [release 273](port/evidence/live273/README.md), [release 272](port/evidence/live272/README.md), [release 271](port/evidence/live271/README.md), [release 269](port/evidence/live269/README.md), [release 268](port/evidence/live268/README.md), [release 267](port/evidence/live267/README.md), [release 266](port/evidence/live266/README.md).

## Continuing a conversation

The [live TP8 worker](port/LIVE.md) defaults to profile **262**. It supports four owners, exact prefix reuse across turns, idle KV snapshots in host RAM, a shared 512K context pool and optional temperature, top-p and min-p sampling. Short requests can share the pool even when both clients select 512K. A request that grows to the full budget needs the pool to itself.

In a [paired workload](port/evidence/live250/README.md), appending 4,097 tokens to a 16K prefix during another answer took 18.08 s to the first token, down from 82.46 s. The other stream's largest gap between frames rose from 0.20 s to 1.01 s. The [live guide](port/LIVE.md) explains when requests queue, how to observe [progress](port/LIVE.md#optional-progress) and how much RAM to reserve. The offline measurements below use their own executables and inputs.

## Fresh prompts on a loaded eight-card worker

These are earlier offline measurements. For the current service see [the live worker today](#the-live-worker-today).

The largest prefill gain came from identifying which earlier layer outputs can affect the first answer and subsequent decode. Every input token contributes to long-range memory. For older groups of 4,096 tokens, computation can stop once layer 20 publishes the last compressed source. Upper layers need only a suffix of the final group. This avoids most of the trips to host RAM for late expert weights.

> **Rebuild the 182 worker before using it.** In the original revision a faster GPU could overwrite a peer’s attention or expert output before the last reader finished. The corrected schedule waits for all readers at both transitions. Recorded timings below predate this change. They do not measure its overhead.

The **STEVE-182** schedule overlaps attention and expert transfers between neighboring blocks. It also distributes Engram rows across eight GPUs and keeps recently frequent experts in VRAM. All timed measurements below use fresh requests with zero prefix reuse.

| Input | Output tokens | Input through first, tok/s | First token, s | Decode, tok/s | Total, s |
|---:|---:|---:|---:|---:|---:|
| 16K | 4,096 | **948.04** | 17.282 | 107.22 | 55.475 |
| 32K | 903 | **1011.97** | 32.380 | 103.79 | 41.072 |
| 64K | 910 | **1041.80** | 62.907 | 101.51 | 71.862 |
| 128K | 910 | **1047.73** | 125.101 | 105.85 | 133.689 |

Each length has one matched pair. The new schedule matched its STEVE-177 control on every final prompt logit, generated token and adaptive verification decision. Both use residual DPAS during prefill and FP32 exchange. This comparison covers one fresh offline request at a time. It does not evaluate arbitrary prompt logits, concurrent serving or quality against full-precision weights.

Input rate is the input count divided by time from submission through the first generated token. Decode measures the remaining output. Load, warmup and diagnostic requests are excluded. At 128K the input has 131,072 tokens and the output budget is 1,024. The example uses a neutral bank of 150 experts per late layer. The measured bank was calibrated, so results on other inputs and placements can differ.

[Paired results and implementation](port/evidence/solo182/README.md) · [Aggregate timings in CSV](port/evidence/solo182/results.csv) · [Reproduce the comparison](port/SOLO.md) · [Earlier controls](port/evidence/solo177/README.md)

## Combined Engram and adaptive verification

Both arms used the copy engines, paired shared Q8 and residual DPAS with FP32 exchange. One worker ran a warmup, then the same 16,384-token coding input twice in the order shown. Each response contained 4,096 tokens. Input rate includes time through the first token. Decode rate covers the remaining 4,095 tokens.

| Engram KV | Proposals | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---|---:|---:|---:|---:|
| G8 | 5/7 | 415.05 | 39.475 | 94.76 | 82.688 |
| X8R2L chunk 32 | 3/5/7 | 418.74 | 39.127 | 99.00 | 80.491 |

Both arms reproduced the full output and final prompt logits of the earlier FP32 profile. This is a single coding example with no independent quality grade. The order can affect timing. [Build and protocol](port/README.md#steve-130-combined-comparison) · [Aggregate CSV](port/evidence/combo130/results.csv)

## A single coding request

One loaded offline worker processed 16,384 input tokens and generated 4,096 tokens. Input rate includes time through the first token. Decode rate excludes that token. Model load and warmup are excluded.

| Profile | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---:|---:|---:|---:|
| Exact reference | 334.31 | 49.01 | 84.82 | 97.29 |
| Residual DPAS with FP32 exchange | 408.04 | 40.15 | 94.96 | 83.27 |
| Residual DPAS with FP16 exchange | 418.36 | 39.16 | 90.55 | 84.38 |

We use FP32 exchange for further coding experiments. It had the shortest total time and less divergence at the final prompt position than FP16. Both variants changed the generated coding sequence relative to Exact. The coding answer was ungraded. The test used a single order and a separate reference build. Draft acceptance varies with the generated text.

[Measurements and limitations](port/evidence/combo114/README.md) · [Aggregate CSV](port/evidence/combo114/results.csv)

## TP8 copy engine comparison

The follow-up used residual DPAS with FP32 exchange on the same coding task. It includes exchange setup in time to first token. The four measured requests ran in the order shown, after a separate 4,096-token warmup.

| Transport | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---:|---:|---:|---:|
| Rotation | 408.06 | 40.15 | 95.09 | 83.22 |
| X3 copy | 414.00 | 39.57 | 95.38 | 82.51 |
| X3 and X4 copy | 414.97 | 39.48 | 95.38 | 82.41 |
| X3 and X4 copy with paired shared Q8 | 415.52 | 39.43 | 95.38 | 82.36 |

All four matched the earlier FP32 run on all final prompt logits, all 4,096 generated tokens and every adaptive draft decision. Small timing differences may reflect run order. [Protocol](port/README.md#steve-120-transport-comparison) · [Aggregate CSV](port/evidence/confirm120/results.csv)

## Implementation

- [TP8 prompt and decode paths](engine/src/stage2/packet3/backend/backend_sycl_v41_mt.inc) and [peer exchange](engine/src/stage2/packet3/backend/xchgp8.hpp)
- [Residual MXFP4](engine/src/stage2/packet3/kernels/dpas42.hpp) and [shared Q8 projections](engine/src/stage2/packet3/kernels/shared56.hpp). The measured profiles apply DPAS during prefill and preserve the target verifier during decode.
- [Adaptive draft verification](engine/planning/dsv41-fixtures/live86.hpp), [slot scheduler](port/slots74/scheduler.hpp) and [KV pool](engine/src/stage2/packet3/backend/kv83.hpp)
- [Host Engram decoder](engine/src/stage2/packet3/backend/engram1214.hpp) and [1214 model manifest](port/manifest1214.json)

## Build and validation

Run on Linux from the repository root. CPU checks use Python 3.10 or later and a C++20 compiler. The GPU build requires Intel oneAPI DPC++ with the BMG G31 target, device compiler and Level Zero development files. The benchmark used icpx 2026.1.0.

```bash
bash port/check-cpu.sh
bash port/check-solo.sh
python3 port/profile.py --version 1214 /absolute/path/to/model-root
SYCL_JOBS=16 bash port/compile-solo.sh 177
```

The model root contains the UD-Q4_K_XL directory and the draft GGUF listed in the manifest. Verify the SHA-256 values before use. The generator checks file sizes, tensor geometry, offsets and tokenizer assumptions, then writes four local tables. The 177 build produces `build/bin/own_run_v41_177`. The [solo guide](port/SOLO.md) covers local inputs, host memory, runtime settings and the fixed comparison order.

For the earlier builds, see the [TP8 worker notes](port/README.md). This is a research snapshot. Private prompts, generated text, site-specific launchers, access settings and model weights are excluded.

## Upstream

The [original README](README-upstream.md), six-card installation scripts, host settings and original server describe Steve’s 1017 IQ2_XXS setup. Those installation scripts can change host configuration. Use the build steps above for this port. See the [upstream research lab](https://github.com/steveseguin/b70-optimization-lab) and [license](LICENSE).
