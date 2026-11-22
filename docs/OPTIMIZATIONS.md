# Optimizations in the engine

This page lists the speed and memory changes in `own_run_v41`, the SYCL engine that runs DeepSeek V4.1 Flash
(Unsloth UD-IQ2_XXS GGUF plus its engram table) on six Intel Arc Pro B70 cards. The shipped build is **tp135**
(lab commit `702af143ee`). The served settings are the `engine_env` block in the server's `config.json`.

One rule runs through all of it: **every change must give the same answers, bit for bit.** A change may reorder
work, move it to another card or launch, or skip work that provably cannot matter. It may not change a single
number the model computes. Where a shortcut needs an approximation, it comes with a proven error bound and a
fallback to the exact path, and the check compares both.

Speeds below were measured on the build that was current when each change landed, so they do not add up. The
speeds of the shipped build are in [PERFORMANCE-SOURCES.md](PERFORMANCE-SOURCES.md). Host safety rules are in
[STABILITY.md](STABILITY.md).

## Summary

| Area | Entries | Largest measured steps |
|---|---|---|
| [Loading and memory](#loading-and-memory) | 16 | packed rows 9.0 -> 28.0 tok/s; KV rows split by card let a long-context start fit when a full copy was refused |
| [Prompt reading](#prompt-reading) | 26 | many tokens per step 70 -> 250 tok/s at 3K; weight-stationary rows +17.8 %; pb-1 -15.6 % prompt time; idxsplit-1 95K read -15.4 % |
| [Writing (answer speed)](#writing-answer-speed) | 24 | six-card split 31.2 -> 47.4 tok/s; keep-warm 6.2 -> 9.0; driver lock removed 50 -> 60 |
| [Long context up to 1M](#long-context-up-to-1m) | 9 | dtopk-1 705K writing 64.4 -> 89.7 tok/s; candidate index at 95K 56.5 -> 65.2; dtopk-2 1M guessing +25 % |
| [Guessing (speculative decoding)](#guessing-speculative-decoding) | 21 | the draft model on the cards 68.7 -> 86.8 tok/s at 3K; draft router fix +6-10 % |
| [Multi-card exchanges](#multi-card-exchanges) | 4 | pulls by loads: 3K prompt 94.7 -> 179.2 tok/s |
| [Stability](#stability) | 3 | one exchange at a time: 54 of 54 starts without a reset, about 13 % slower prompts |

That is **103 numbered entries** that ship. Another 46 lines cover what was tried and dropped, and 5 cover what
not to use.

### How to read the tables

**Status**
- **On**: on by default in the tp135 engine. Nothing to set.
- **On (config)**: off in the engine by default. The served `config.json` turns it on.
- **Opt-in**: in tp135, but off, and the served config leaves it off.

**Same answers? (how it was checked)**
- **trace**: the engine's full state after the first steps, compared byte for byte with a reference run.
- **answers**: every answer token the same as a fixed reference answer.
- **guess = plain**: with guessing on, the output equals the run without guessing.
- **bench**: a one-card test that compares every output float of the new kernel with the old one, bit for bit.
- **on-card check**: a diagnostic mode that computes both the old and the new way inside the engine and compares.

**Sources.** Every number has one. Short forms:
- **SB n**: [2026-11-11-dsv41-speed-strategy.md](2026-11-11-dsv41-speed-strategy.md), line n. This is the lab's
  running scoreboard. Its "Worked" table (from line 320) lists only bit-identical changes.
- **notes/...**: a lab study note copied into [notes/](notes/).
- **LANE §n**: `/home/steve/b70-optimization-lab/experiments/own-xpu-runtime/notes/2026-11-09-dsv41-device-load-host-memory.md`,
  section n (the bring-up log).
- **DATA/...**: `/home/steve/b70-optimization-lab/experiments/own-xpu-runtime/data/dsv41-bringup-20261109/...`
- **RUNS/...**: `/home/steve/dsv41-work/runs/...` (gate summaries).
- **CHAIN hh:mm**: `/home/steve/dsv41-work/chainq118.txt`, the lab's run log, line stamped 2026-11-17 hh:mm.
- **SERVE/...**: `/home/steve/dsv41-serve/tests/...` (tests of the shipped server).
- **SRC file:line**: a comment in this repo's [engine/](../engine/) source.
- A 10-digit hex id is a lab commit. Its message holds the number.

Paths under `/home/steve` are on the reference host. They are not part of this repo, except the copies in `notes/`.

## Loading and memory

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| A1 | Loader with one runtime context per card | On | Each card gets its own context. Before the upload the loader checks each card's free memory and refuses to start if the model will not fit, because an overfilled card spills into host RAM. | 108.8 GB onto four cards in 12.3 s when it landed (`bc8c01cd2c`). Today: 183.3 GB in 25.7 s, 7.14 GB/s (SERVE/out135/engine-reset.log line 30). A start that did not fit was refused: "needs 29.28 GiB, has 29.19" (SERVE/out135b/engine-reset.log line 50). | Loading only. No math changes. |
| A2 | Host-memory floor, hostfloor-1 and hostfloor-2 (`OWN_HOST_FLOOR_MIB`, default 3072; served 1600) | On (floor set by config) | Refuses to load when the host's free memory is under the floor. A short dip during start-up or the upload now waits up to 15 s instead of failing at once. | No speed effect. Needed because the runtime's post-build memory spike fell inside the upload's first seconds and ended a load in the lab's 1M test `x1m_b` (`0e832319e5`; also `de2f74df9a`). | Loading only. |
| A3 | Packed weight rows (`OWN_PACKED`, default 1) | On | The same weight bytes, regrouped so a sub-group reads them in large blocks, with new kernels for every weight format. | 9.0 -> 28.0 tok/s on six cards (`461db9aade`). | Yes: trace byte-identical (`461db9aade`). |
| A4 | Driver "indirect access" off (`OWN_INDIRECT_ACCESS=1` turns it back on) | On | Kernels no longer make the driver re-register every allocation at each launch under a lock that all six card threads share. | 50 -> 60 tok/s (`fc56c3e483`). | Yes: trace byte-identical (`fc56c3e483`). |
| A5 | Kernels compiled ahead of time | On (build) | The engine binary already holds the cards' machine code. | First run 30 s instead of about 6 min (`c62e4abe71`). | Same code. |
| A6 | Large register mode where a kernel would spill | On (build) | The compiler picks the bigger register file for kernels that would otherwise spill to memory. | Spilling kernel forms 92 -> 29; five-prompt guessing median 102.06-102.08 tok/s (`2ddb1784cd`; LANE §27 title: about 99.1 -> 102.1). | Yes: "same instructions, all gates identical" (`2ddb1784cd`). |
| A7 | All kernels built at start-up (`OWN_PREBUILD`, default on) | On | Builds every card's kernels before the first step. | Needed: a cold compiler cache made the first exchange time out (`0a8f7165a5`). See [Do not use](#do-not-use) for `OWN_PREBUILD=0`. | No math changes. |
| A8 | hostmem-1: host memory handed back after the load (`OWN_MALLOC_TRIM=0` skips it) | On | Frees the loader's host memory with `malloc_trim` and keeps a host copy of the engram rows only when needed. The build also drops the runtime's extra copies of the kernel code (`-exclude_ir`). | The engine held about 6.2-6.9 GB of host memory, about 4.7 GiB of it copies of kernel images; `-exclude_ir` drops about 1.3 GiB (`9bc805e72a`). About +190 MiB free host memory (`77c09e593f`). Shipped server: 2980 -> 3179 MiB free (SERVE/out135/engine-reset.log line 32). | Memory only. |
| A9 | privmem-1 to privmem-4 | On | Kernels stop carrying their launch arguments in per-thread private memory, so the driver no longer reserves a large private buffer per kernel. | Before: free card memory fell after the load, 3.33 -> 2.28 GiB by 65,536 tokens (guessing 1.97 -> 0.88). privmem-1 removed about 0.94 GiB per card (`069121f625`). privmem-3 fixed kernels that would have taken 1,757 MiB per card if all ran (`ce1d349e19`). privmem-2 (`1b417c59cf`) and privmem-4 (`4597df2f15`) cover the rest. | Yes: same values read. c120: 10 fresh starts identical to their references (`e74ba9f8b5`). |
| A10 | ropewin-1: rope tables as a window (`OWN_ROPE_WIN`, default 1) | On | Each card keeps a 16,384-position window of the rope tables (two copies) instead of a table for the whole context. | 0.32 GiB less per card at 700K (RUNS/ck1m2-20261116T2344/summary.txt line 5); 0.08 GiB at 194K (RUNS/c129-20261117T0621/summary.txt line 261). | Yes: same values. Gated in c120 (`e74ba9f8b5`). |
| A11 | ropedev-1: rope windows computed on the card (`OWN_ROPE_DEV`, default 1 since tp126) | On | The card fills its own rope window. At load the engine compares every window with the host's values and stores fix-ups for the few floats that differ. | 2 of 134,217,728 floats differ at 1,048,576 positions, and those become fix-ups (`7b06b0b089`). | Yes, by construction. Gate c125 identical (`1b2418074a`). |
| A12 | idxrows-1 and idxrows-2 (`OWN_IDX_ROWS`, default 2) | On | Compact index score rows. The two halves of a prompt block share one score region. | About 172 MB less card memory per card at 1M (`6223a23c79`); 0.42 GiB less per card at 194K (RUNS/c129-20261117T0621/summary.txt line 264). | Yes: each half's scores are read only by its own selects, in queue order (`6223a23c79`). |
| A13 | idxmem-1 | On | The pre-filter's per-token buffers are sized for the most tokens one call can have. | 128 MiB -> 21 MiB per card at 1M. A 1M run with guessing had failed with two cards at 5 MiB free (`13ec276571`). | Memory only. c130: 6 fresh starts identical (CHAIN 07:35). |
| A14 | kvshard-1 with its push form and kvdedup-1 (`OWN_KV_SHARD=1`; `OWN_KV_PUSH` and `OWN_KV_DEDUP` default 1 with it) | On (config) | Each card stores only its share of the compressed attention rows, plus a ring of the newest rows. The rows a step needs are staged before attention. Prompt halves push rows with the copy engines, and each listed row is staged once. | Without it, a 512K-context start was refused for lack of card memory (CHAIN 13:05, SERVE/out135b/engine-reset.log line 50). At 1M: per card 0.40 GiB of chunks + 0.02 GiB of tails + 0.25 GiB of staging rows, no full copies (RUNS/c131-20261117T0801/summary.txt line 694). Cost: 0.46 ms per one-token step (95.56 -> 91.51 tok/s, [notes/ledger1m](notes/ledger1m/README.md)). kvdedup-1: 194K read with kvshard 563.3 -> 635.8 tok/s, 10.1x fewer staged rows (`1b2418074a`). | Yes: answers identical at 194K (RUNS/c127-20261117T0230/summary.txt line 159), 700K (RUNS/ck1m2-20261116T2344/summary.txt line 46) and 1M with guessing (RUNS/c130-20261117T0705/summary.txt lines 241-242). |
| A15 | Row shares per card (`OWN_TP_WEIGHTS=30,29,29,30,29,29`) | On (config) | Moves one output-row unit (195 MiB) from cards 2 and 5, which hold the most, to cards 0 and 3. | Smallest card's free memory +0.19 GiB; 3K read 684.8 vs 683.1 tok/s, the same (CHAIN 06:28). | Yes: answers and guess logs the same (c129 identity PASS, CHAIN 06:28). |
| A16 | hl232: attention-head layout {3,3,2,3,3,2} (when `OWN_TP_HEADS` is unset) | On | Chooses which cards hold the doubled attention groups. | +0.17 GiB free on card 2, same speed (`84453b5c74`). | Covered by later gates on the defaults (c130, CHAIN 07:35). |

## Prompt reading

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| B1 | Many tokens per step (`OWN_PROMPT_BLOCK=512`) | On (config) | Reads a block of prompt tokens in one step. Each token's results are bit-identical to the one-token step. | 16 tokens per step: 69.6-69.9 -> 90.0-91.5 tok/s (LANE §20 title). With the items below: 70 -> 250 tok/s at 3K (`aa721dda42`). | Yes: 104 bench checks bitwise (LANE §20); traces identical. |
| B2 | No output head for prompt tokens before the last | On | The head (logits) runs only where a token is needed. | Prompt reading 58.8 / 57.9 -> 69.6 / 69.9 tok/s at 3K / 10K (LANE §19). | Yes: defaults gate, 3K and 10K answers identical (LANE §19). |
| B3 | Token groups (`OWN_MT_TG=4`, `OWN_MT_TG_MAX=16`) | On (config) | A sub-group runs a small group of tokens through each weight row, so each token keeps its own sum order. | 3K at blocks of 16: 202.6 -> 250.7 tok/s (LANE §21). | Yes: traces identical after blocks of 16, 5 and 7 (LANE §21). |
| B4 | Shared expert rows (`OWN_MT_EU=6`) | On (config) | Tokens of a block that picked the same expert share one decode of that expert's weights. | 3K 176.6-179.2 -> 202.6 tok/s (LANE §21). | Yes: 41 of 41 bench checks bitwise (LANE §21). |
| B5 | Token groups for the 16-bit rows (`OWN_MT_TGU=2`) | On (config) | The unpacked BF16 rows run only as many accumulators as the block needs. | No separate number in the records (LANE §22 item 2). | Yes: traces identical (LANE §22). |
| B6 | Dense forms by shape for 16-token blocks (`OWN_MT_W16`) | On | Picks the fastest dense-row form per matrix shape. | 3K read +2.4 % (`a64347e2b9`). | Yes: text identical (`a64347e2b9`). |
| B7 | Attention heads split between neighbouring cards in prompt blocks (`OWN_TP_HEADS_MIN=16`) | On | The two cards with doubled attention groups share them with a neighbour for blocks of 16 tokens or more. | 3K read 278 -> 293 tok/s (`1562843b82`). | Yes: traces after blocks of 16 / 5 / one token byte-identical, plain answers identical, 24 of 24 guessing answers SAME (`1562843b82`). |
| B8 | ws: weight-stationary dense rows (`OWN_MT_WS=1`) | On | Each weight is decoded once per token group, with a per-matrix, per-size form picked from a bench. | Prompt +17.8 % (SB 334). | Yes (SB 322). |
| B9 | routed r4 in the prompt expert kernels | On | The faster expert decode (r3) in the kernels that work expert by expert. | +4 % prompt, +4 % guessing (SB 335). | Yes (SB 322). |
| B10 | pcd-1: mix dot rows split by tokens (`OWN_MT_DSPLIT`, `OWN_MT_SKDOTS=8`) | On | The stream mix's dot rows are split across the cards by token and gathered with the existing pulls. | Prompt +12.7 %, guessing +0.7-2.6 % (SB 338); 3K read 416.3 -> 469.3 tok/s (`3382fa1b67`). | Yes (SB 322). |
| B11 | rux-1: two-row tiles for prompt expert kernels (`OWN_MT_RUX=1`, cap 6) | On | Each read of a token's activations feeds two (or four) expert rows. Expert groups are capped at 6 tokens. | +5.3 % prompt (SB 346). | Yes: same decoded weights, same order ([notes/rux](notes/rux/README.md)). |
| B12 | Plain expert-group order (`OWN_MT_EU_HEAVY=0`, default since tp106) | On | Runs expert groups in plain order instead of heaviest first. | 3K read 5.52 -> 5.43 s ([notes/rux3](notes/rux3/README.md)). | Yes: identical traces ([notes/rux3](notes/rux3/README.md)). |
| B13 | pb-1: blocks of 256 done right (`OWN_PB`, default mask 0x1e since tp102) | On | Kernel by kernel: tiles that keep weights in cache, weight-reusing forms for 16-bit rows, parallel expert grouping, 6-bit kernels without a slow scratch array. | Prompt time -15.6 %: 3K 6.65 -> 5.68 s (SB 349). | Yes: each switch bit gives the production outputs bit for bit ([notes/pb256](notes/pb256/README-pb1.txt)). |
| B14 | Blocks of 512 as two halves of 256 (`OWN_PX=1`, `OWN_PX_BIG=1`) | On (config) | Splits each block into two halves so one half's exchanges can be queued beside the other half's work. | First form (halves of 128) neutral: 5.68-5.71 vs 5.71 s (SB 393). Halves of 256: 3K 5.56 vs 5.71 s, -2.8 % (SB 480). | Yes: all identical (SB 480). |
| B15 | bcs-1: prompt-half pushes on the copy engines (`OWN_PX_BCS`, default 1 since tp108) | On | Moves the halves' card-to-card copies onto the cards' copy engines. | Blocks of 512: 5.415 -> 5.015 s mean, -7.4 % ([notes/bcs](notes/bcs/README.md)). | Yes: traces identical ([notes/bcs](notes/bcs/README.md)). |
| B16 | rux4: faster routed-expert forms for prompt blocks (default since tp109) | On | New tile choices for the cap-6 expert launches, picked per weight format. | Per launch on card 2 at 256 tokens: -5.0 % to -18.4 % ([notes/rux4](notes/rux4/README.md)); 3K read 4.82 s (`67696759d8`). | Yes: bench bitwise PASS on every format ([notes/rux4](notes/rux4/README.md)). |
| B17 | rux6: expert launches with activation prefetches (`OWN_RUX6`, default on since tp112) | On | Expert kernels ask for the next activations early. | 3K 4.87 / 4.78 -> 4.72 / 4.73 s; 10K 15.71 -> 15.61 s (`630371f1b2`). | Yes: traces identical ([notes/rux6](notes/rux6/README.md), `630371f1b2`). |
| B18 | rux7: layer 0's Q2_K expert down rows grouped (`OWN_RUX7`, default 1 since tp113) | On | A grouped form replaces a slow generic kernel. | 3K -0.9 %, 10K -1.5 % (`543b796ca6`). | Yes: every trace and answer identical (`543b796ca6`). |
| B19 | prt-1: router and q_a/kv rows split by tokens (`OWN_PRT=3`) | On | Work that every card repeated for every token is split across the cards by token and gathered. | Under a 200 W cap: 3K 5.24-5.31 -> 4.90-4.94 s, 10K 17.24 -> 15.81 s, 34K 56.06 -> 52.41 s (`543b796ca6`). | Yes: identical (`543b796ca6`). |
| B20 | skip39-1 (`OWN_SKIP39`, default on since tp115) | On | Prompt blocks that do not hold the prompt's last token run only the rows of the last layer that later steps read. | 3K read 4.27 / 4.31 -> 4.18 / 4.20 s (DATA/round19-tg114/README.md). | Yes: on-card check compared the full layer bitwise; traces identical (DATA/round19-tg114/README.md). |
| B21 | idxsplit-1: index work split by tokens (`OWN_IDX_SPLIT=1`) | On | Each card scores and selects the index rows for its share of the block's tokens; the lists are gathered. | 19K 28.47 -> 26.64 s, 34K 53.48 -> 48.57 s, 95K 166.34 -> 140.72 s (-15.4 %) (`912ac09001`; [notes/idxsplit](notes/idxsplit/README.md) section 6). | Yes: the same lists (SRC own_run_v41.cpp line 456). |
| B22 | idxrp-1: more rows per work item for index scores (`OWN_IDX_RP=2`, `OWN_IDX_RMAJ=1`, default since tp124) | On | The prompt halves' index scores read each key row for several rows at once, with the same sums. | 705K read +3.4 % (`de2f74df9a`). | Yes: c123 identical (`de2f74df9a`). |
| B23 | idxbc-1: index scores by sub-group broadcast (`OWN_IDX_BC`, default since tp127) | On | The multi-row index scores share the query by broadcast inside a sub-group. | -18 % to -21 % per index-score launch at 95K-993K (`af53c5d4d6`); 1.24 s saved on a 194K read ([notes/ledger1m](notes/ledger1m/README.md)). | Yes: same sums. Gate c127 on tp127: 12 fresh starts identical to their references (RUNS/c127-20261117T0230/summary.txt line 344). |
| B24 | idxfilt-1/2: proven-bound pre-filter for index scores (`OWN_IDX_FILT=1`) | On (config) | The matrix engines compute every index score roughly, with a proven error bound. Only rows the bound cannot rule out get the exact score, then the unchanged selects run. | Bench at 993K: 20.6 ms vs 50.8 ms exact (CHAIN 06:06). 1M read 1764.58 s (tp127) -> 1602.25 s (tp130 with this, `OWN_DR_LAST` and `OWN_TP_WEIGHTS`) (CHAIN 07:50). At 194K no visible change: 295.59 s (RUNS/c127-20261117T0230/summary.txt line 98) vs 295.61 s (RUNS/c131-20261117T0801/summary.txt line 566). | Yes: proof in DATA/round19-idxfilt/README.md. Check mode `OWN_IDX_FILT=2`: 325,632 lists + 87,552 block lists, 0 differ at 95K (CHAIN 06:36); 1,436,576 lists, 0 differ at 194K with guessing (RUNS/c131-20261117T0801/summary.txt line 693). |
| B25 | drlast-1: the draft skips early prompt blocks (`OWN_DR_LAST=1`) | On (config) | Prompt blocks before the prompt's last 128 positions skip the draft's capture and injection (SERVE/out135b/engine-reset.log line 5). | About 9.3 ms per 512-token block, about 18 s of a 1M read (`501bc070ce`). No gain at 3K: 683.9 vs 676.6 tok/s (CHAIN 06:28). | Yes: guess logs the same (CHAIN 06:28); 1M answers identical (CHAIN 07:50). |
| B26 | Router, FFN mix finish and shared gate/up in one launch for blocks (`OWN_MT_RFUSE=1`) | On (config) | Fuses three small launches of each block layer. | No separate number in the records (SRC backend_sycl_v41_mt.inc line 192). | Covered by every gate since (c130, CHAIN 07:35). |

## Writing (answer speed)

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| C1 | Every layer split across six cards (`OWN_TP=6`) | On (config) | Each card holds a slice of the big matrices; the cards gather results four times per layer. | 31.2 -> 47.4 tok/s (`a0d94e2c4e`). | Yes: trace byte-identical (`a0d94e2c4e`). |
| C2 | Keep idle cards warm (`OWN_KEEP_WARM`, default 1) | On | After each layer, a tiny kernel on every other card keeps it at full clock. An idle card clocks down and runs about 40 % slower. | 6.2 -> 9.0 tok/s (`0c450489ba`); 0.187 -> 0.110 s per token (LANE §9). | Yes: trace byte-identical, 100 tokens equal (LANE §9). |
| C3 | Router fused with the shared expert's gate/up rows | On | One launch runs the router and the shared expert's rows. | 30.1 -> 31.2 tok/s (`f104f29017`). | Yes: trace byte-identical (`f104f29017`). |
| C4 | Stream mix rides later launches; router rows stored as 16-bit (`OWN_HC_RIDE`, `OWN_ROUTER16`) | On | The stream mix's partial sums run as extra sub-groups inside launches that already run. | 60 -> 66 tok/s (`27c65e7656`). | Yes: trace byte-identical (`27c65e7656`). |
| C5 | Launch diet (`OWN_DIET`) | On | Fuses neighbouring small launches. | 66.3 -> 67.0-67.4 tok/s (`0a64a39437`). | Yes: trace byte-identical (`0a64a39437`). |
| C6 | Engram projection split across cards (`OWN_ENG_SPLIT`) | On | Each card computes a sixth of the engram rows and pushes them. | 67.0 -> 68.3-68.5 tok/s (`3c5b21868c`). | Yes: trace byte-identical (`3c5b21868c`). |
| C7 | Expert gate+up in one launch (`OWN_EXP_PAIR`) | On | One launch instead of two. | 68.3 -> 71.2-71.7 tok/s (`c7d78e28fb`). | Yes: trace byte-identical (`c7d78e28fb`). |
| C8 | Mix dots in the norm launch, inverse rope in the output store (`OWN_NORM_DOTS`, `OWN_ROPE_OUT`) | On | Two more small launches folded into their neighbours. | 71.5 -> 73.7-73.9 tok/s (LANE §18 title, `0a8f7165a5`). | Yes: trace byte-identical (`0a8f7165a5`). |
| C9 | Engram rows read sooner and later (`OWN_ENG_EARLY`, `OWN_ENG_LATE`) | On | The engram table (read from disk through the page cache) is asked for ahead of use. | First answer vs repeat 0.976 -> 0.995 (`21b500ee75`); a new prompt's cost 2.4-2.6 % -> 0.2 % (LANE §26 title). | Yes: same rows read. |
| C10 | Stream-mix finish form (`OWN_HC_FIN=1`) | On (config) | The 4 x 4 finish broadcasts its values from a fixed lane and sums them in the same order. | 12.50 -> 7.29 us per call; plain 75.5 / 76.3 -> 76.8 / 76.6 tok/s (LANE §23). | Yes: bench 0 of 98,304 values differ; traces identical (LANE §23). |
| C11 | Exact fast norm sums, wider norm launches, two-stage router pick (`OWN_NORM_FF`, `OWN_NORM_WG`, `OWN_ROUTE_Q`) | On | Norm sums use a fast bracket that proves the result, with the old serial chain as fallback. | Plain 78.1 -> 85.2 tok/s (`21eec1e85c`); norm +2.9 %, spread +1.7 %, router pick +3.3 % (SB 325-327). | Yes (SB 322). |
| C12 | Branch-free router pick, engram gate over 16 sub-groups | On | Fewer comparisons and no branches in the router's choice. | 85.2 -> 86-87 tok/s (`616e858f84`); engram gate 116 -> 12 us in the engine (SB 325). | Yes: bit-identical (`616e858f84`). |
| C13 | One-token attention per slot count (`OWN_ATT_HG`) | On | More sub-groups for per-head work; kernels built per size so they stay in 128-register mode. | 86.39 -> 88.11 tok/s, +2.0 % (SB 329); bench 13.8 -> 6.1 us (`ab5f6e51c2`). | Yes: traces identical (SB 329); bench bitwise (`ab5f6e51c2`). |
| C14 | Small host copies on a second queue (`OWN_ENG_CQ`, `OWN_PRE_K`) | On | Engram row copies leave the card's main queue. | Plain +0.3-0.5 %, 91.77 -> 92.27 tok/s (SB 347). | Yes: traces identical (SRC own_run_v41.cpp line 431). |
| C15 | routed r2 + r3: fewer integer steps per weight in expert kernels | On | Less address math per weight. | Plain +3.7-5.8 %, 92.0 -> 95.4-97.5 tok/s (SB 332). | Yes: every engine trace identical (SB 332). |
| C16 | smallk-1 (`OWN_SMALLK`, `OWN_SMALLK_DOTS=8`) | On | One-work-group forms of small serial kernels, with proven fast sums and a fallback. | Plain +2-4 %, to 99.6 tok/s (SB 333). | Yes: bench-checked including forced fallbacks (SRC own_run_v41.cpp line 386). |
| C17 | attn-a2: scores and softmax in one launch (`OWN_ATT_T`, default since tp97) | On | One launch, with an uncached hand-over between work-groups. | +2-3 % plain, +3-6 % after long prompts (SB 344). | Yes (SB 322). |
| C18 | xperm-1 + xperm-2 (`OWN_PAIR_G128`, grid tables from a constant image) | On | Pins one expert kernel to 128-register mode and copies lookup tables instead of computing them. | Plain 101.5 -> 103.9 tok/s, +2.4 % (SB 352); IQ1_S gate+up 27.34 -> 23.50 us (`c62e092486`). | Yes (SB 322). |
| C19 | fl-1: fold launches (`OWN_FL=3`, default since tp106) | On | Folds the FFN pre-norm into the router launch and the expert combine into the shared down rows. | +2 % plain (SRC backend_sycl_v41.hpp line 487). | Yes: same bits (SRC backend_sycl_v41.hpp line 487). |
| C20 | qkv-1: q_a + kv rows split across cards (`OWN_QKV_SPLIT=14`) | On | Each card computes a sixth of these rows instead of all of them, then they are gathered. | Plain 109.11 -> 111.04 tok/s; guessing code 155.0 / 155.7 -> 158.0 / 158.1, analysis 172.8 / 173.2 -> 176.1 / 176.4 (`787729bcfc`). | Yes: every answer and guess log the same; traces identical (`787729bcfc`). |
| C21 | rux5: rux4's method for one-token and check expert kernels (`OWN_RUX5`) | On | Better tile forms for the small-block expert launches. | Checks -9 % to -15 % per launch (`96ffc00a2d`); guessing +2-3 %, code 155.1, analysis 173.5 tok/s (`e004ace38e`). | Yes: bitwise (`96ffc00a2d`); gate tg109 identical (`e004ace38e`). |
| C22 | eng-warm-1 and eng-spread-1 (`OWN_ENG_WARM=1000`, `OWN_ENG_SPREAD`) | On | A tiny 4 KiB disk read every millisecond keeps the NVMe drive awake between answer steps. Each card thread asks for its own share of a step's engram rows. | 95K writing: base 91.59 / 91.46, warm 94.15, spread alone 91.56, both 94.61 tok/s (`ac7d505ac5`). | Yes: the warm-up read goes to a private buffer the engine never uses (SRC own_run_v41.cpp line 74). |
| C23 | Draft experts and draft rows packed (`OWN_DR_MXN`, `OWN_DR_FC_SPLIT`, `OWN_DR_MXP`) | On | The draft model's expert rows get fixed-size kernels; its big output matrix is split across cards. | Guessing median about 92 -> 97.2-97.7 tok/s (`d7d907d59e`); split output matrix median 91.72 -> 94.45 (LANE §24). | Yes: guesses identical, every answer guess = plain (`d7d907d59e`). |
| C24 | Faster expert kernel forms for Q2_K and BF16 rows | On | Specific fast forms instead of generic kernels. | Q2_K experts: five-prompt median 92.45 tok/s generic vs 94.97 fast (LANE §24 table). | Yes: trace gates and guess = plain (LANE §24). |

## Long context up to 1M

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| D1 | Index selection on the card (`OWN_DEV_INDEX`) | On | The top-512 selection runs on the card instead of copying scores to the host. | Answers 55.73 / 55.42 -> 59.8 / 57.5 tok/s at 3K / 10K (LANE §19). | Yes: on-card check 475,136 lists, 0 mismatches (DATA/round13-devindex-summary.txt). |
| D2 | Index score one row per work-group (`OWN_SCORE_B`) | On | Query and weights in shared memory; each key row read once; same sums in the same order. | 14-27x faster alone; answers 67.1 / 67.7 tok/s (LANE §19; DATA/round13-scoreb-summary.txt). | Yes: bitwise at 513 to 131,072 rows (LANE §19). |
| D3 | Candidate index, select by ranges, attention over live rows (`OWN_IDX_CAND`, `OWN_TOPK_R`, `OWN_ATT_TRIM`) | On | Past 16,384 rows, later index layers score only the rows of the blocks layer 20 chose. | 95K answers 56.5 -> 65.2 tok/s; short chat +2.8 % (`650b401d8f`). | Yes: text identical; `=2` compares with the full path (`650b401d8f`). |
| D4 | Top-512 selects with keys in registers (`OWN_TOPK_Q`) | On | Each work item loads its range of scores into registers once. | 69K answers 67.04 -> 67.92 tok/s, +1.3 % (`1b2963f437`). | Yes: text identical (`1b2963f437`). |
| D5 | Attention output from local memory (`OWN_ATT_OUT_C`) | On | One-token and small-block attention output from fast local memory. | 69K answers +3 % (`a64347e2b9`). | Yes: text identical (`a64347e2b9`). |
| D6 | idxsplit-3: answer and check steps split the index scores (`OWN_IDX_DSPLIT=3`, default since tp115) | On | From 8,192 rows, the one-token and check steps' index scores are split across the cards by rows and gathered; the unchanged selects run on every card. | With skip39 also on: 95K writing 91.41 -> 93.66 tok/s; guessing after 95K 124.63 -> 129.79 tok/s (DATA/round19-tg114/README.md). | Yes: on-card check compared the full score; every answer the same (DATA/round19-tg114/README.md). |
| D7 | dtopk-1: one-token selects by candidates (`OWN_IDX_DTOPK=1`, default since tp123) | On | Each card keeps the top 512 of its own sixth and sends only those. Every card merges 6 x 512 candidates instead of all rows. The overall top 512 is always inside the six local top 512s. | 705K writing 64.4 -> 89.7 tok/s (`c715cf7551`); 194K 90.94 -> 95.85, 388K 92.40 tok/s (was 76.90) (`77c09e593f`). | Yes: test PASS on 441 cases; on-card check 10,710 / 7,650 / 30,690 lists at 3K / 95K / 194K, 0 differ (`77c09e593f`). |
| D8 | dtopk-2: checks select by candidates, and the batched form (`OWN_IDX_DTOPK_M=1`, `OWN_IDX_DTOPK_MB`, default since tp128 / tp129) | On | The same candidate method for the guess checks' index layers. | 1M with guessing 104.46 -> 130.66 tok/s, +25 % (SB 354; RUNS/c127-20261117T0230/summary.txt line 289). Batched form: 194K guessing 127.20 -> 129.95 tok/s (RUNS/c128-20261117T0432/summary.txt lines 229, 266). | Yes: on-card check 32,610 lists, 0 differ (RUNS/c127-20261117T0230/summary.txt line 247); guess = plain. |
| D9 | Follow-up turns and the server mode (`OWN_TURNS`, `OWN_SERVE=1`), reset-1 | On (config: `OWN_SERVE=1`) | The engine keeps one conversation and reads only what is new. reset-1 starts a new conversation without reloading the model. | Turn 2: 11 new tokens read in 0.037 s, against 0.923 s for a fresh read of the whole 604-token conversation (SERVE/out135/summary.txt lines 4-5). A reset takes 0.003-0.005 s (CHAIN 12:33). | Yes: turn 2 equals a fresh read; every test after a reset is SAME as the command-line reference (SERVE/out135/summary.txt lines 6-16). |

## Guessing (speculative decoding)

The draft model (DSpark) guesses a few tokens. The main model checks them all in one step and keeps the guesses
that match what it would have written. The output is the main model's own greedy text by construction, so
guessing changes speed only. Every guessing run in the records ends with "SAME AS the plain run".

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| E1 | The draft model on the cards (`OWN_SPEC=5`, `OWN_DSPARK`) | On (config) | Runs the official DSpark draft (Q8_0) and checks up to 5 guesses per round. | 3K answers 68.7 -> 86.8 tok/s at 3 guesses (`aa721dda42`, LANE §22). | Yes: guess = plain by construction (LANE §22). |
| E2 | Guess only while the draft is sure (`OWN_SPEC_TAU=0.5`, `OWN_SPEC_KMIN=0`) | On (config) | Checks guesses while the product of the draft's confidences stays at or above 0.5. A round may check no guess at all. | Simulator over real logs: 0.4 and 0.5 give 89.9, 0.6 gives 88.5, fixed 2 guesses 84.5, fixed 3 80.4 (LANE §23). | Yes: guess = plain (LANE §23). |
| E3 | Commit in parallel | On | After a check, each card applies the commit at the start of its next step, all at once. | Check 41.7 -> 33.7 ms per round at 5 guesses (LANE §22 item 1). | Yes: traces identical (LANE §22). |
| E4 | Token-group size per block size (`OWN_MT_TGM=1:1,2:1,3:3,4:2,5:3,6:3`) | On (config) | Picks the best token-group size for each check size. | Blocks of 4: 25.0 ms with groups of 2 vs 26.9 with 1 and 25.3 with 4; blocks of 6: 30.5 vs 31.8 ms (LANE §22 item 4). | Yes (LANE §22). |
| E5 | Mix dot rows ride in check launches (`OWN_MT_RIDE=1`) | On (config) | The stream mix's dot rows run inside q_a's and the router's launches. | No separate number in the records (LANE §22 item 3). | Yes (LANE §22). |
| E6 | Small row launches spread (`OWN_MT_RWG=128`) | On (config) | One sub-group per work-group, so small launches spread over the cores. | Block of 4: 25.0 -> 24.4 ms (LANE §22 item 6). | Yes (LANE §22). |
| E7 | Row blocks (`OWN_MT_TGR=2:4,...`, `OWN_MT_TGR_ROWS=4096`) | On (config) | A sub-group computes 4 rows at once, so each activation is read once for 4 rows. | Check -0.9 to -1.2 ms per round; bench 70 -> 51 us on a large Q8_0 matrix (LANE §23). | Yes: traces identical (LANE §23). |
| E8 | Draft router fix | On | The draft picked its experts from router entries left over from the main model. Fixed. | Guessing +6-10 %: code 105.9 -> 117.0, analysis 118.7 -> 130.0 tok/s (SB 331). | Yes: 8 of 8 traces identical, guess = plain 6 of 6 (`43605b0b20`). |
| E9 | ckpath-1: a zero-guess check runs the plain step (`OWN_CK1`, `OWN_RING_ONE`, `OWN_DR_NOWAIT`) | On | Cuts the fixed cost of the check path. | Guessing +3.2 % code, +2.2 % analysis (SB 336). | Yes (SB 322). |
| E10 | q_a + kv in one launch, mix finish in q_b's launch (`OWN_MT_KVPAIR`, `OWN_MT_FIN_QB`, blocks up to 16) | On | Fewer launches in small blocks. | +0.5 % guessing (SB 337). | Yes (SB 322). |
| E11 | draft-head-1: draft matrices in the fast forms (`OWN_DR_WS=1`, `OWN_DR_ANCHOR_ARG=1`) | On | The draft uses the check path's fast kernels. | +0.4-1.4 % (SB 340); draft 2.13 -> 1.96 ms (`3382fa1b67`). | Yes: guesses bit for bit the same ([notes/draft](notes/draft/README)). |
| E12 | Draft candidate vocabulary (`OWN_DR_VOCAB`, `OWN_DR_VOCAB_N=60000`) | On (config) | The draft's last step scores only likely tokens instead of all 129,280. | +0.8-2.6 % (SB 341); -0.33 ms per round ([notes/draft](notes/draft/README)). | Answers yes, guesses no: the draft misses about 0.3-0.7 % of guesses it would have got right, and the check still decides ([notes/draft](notes/draft/README)). |
| E13 | skn-1: block norms in the one-token fast forms (`OWN_MT_SKNORM=15`, `OWN_MT_HCPP=1`) | On | Fast norm forms, one work-group per token, in checks. | +3.3 % guessing, +6.5 % on 3K (SB 342); code 128.66 / 129.34 -> 132.80 / 132.61 tok/s (`44d35b860c`). | Yes: 7,988 bench comparisons, 0 differ ([notes/skn](notes/skn/README.md)). |
| E14 | Mix split from 4 tokens (`OWN_MT_DSPLIT_MIN=4`, `OWN_MT_SKDOTS_MIN=4`) | On | Uses B10's split only where it pays. | +0.6-0.9 % (SB 343). | Yes (SB 322). |
| E15 | ck-2: check forms that keep the fast paths (`OWN_MT_CK`) | On | Better forms for the checks' dense rows and riders at 2-6 tokens. | +3.4 % alone, +4.2-8.4 % with C17 (SB 345). | Yes (SB 322). |
| E16 | ck2-1 (`OWN_CK2=0x3`, default since tp107) | On | Cheaper dense rows for checks of 2-3 tokens. | +0.6-1.1 % guessing (SRC backend_sycl_v41_mt.inc line 227). | Yes: identical (same source line). |
| E17 | No row pairs in one check kernel (`OWN_U3_NOPAIR`, default since tp106) | On | A form choice for one expert kernel in checks. | "faster checks"; no number in the record (SRC backend_sycl_v41_mt.inc line 350). | Yes: identical (same source line). |
| E18 | dride-1: mix finishes ride bigger launches in checks of 4-6 (`OWN_MT_DRIDE`) | On | Two small launches per layer become the first rows of the next big launch. | +1.2-1.8 %, +4.9 % after a 3K prompt (SB 348). | Yes: bench 0 differences ([notes/dride](notes/dride/README-dride1.txt)). |
| E19 | pace-1: one-wave launches for the 16-head cards' rows in checks | On | Loads the next weight segment while the current one multiplies. | Guessing +1.2-1.4 %, +4.7 % after 3K (SB 350); one launch 32.6 -> 21.6 us (`40f9b95496`). | Yes (SB 322). |
| E20 | wa-2: window append per shape (`OWN_ATT_WA=2`) | On | Folds a small append launch into the attention launch where that is faster. | +0.5 % short prompts, +4.1 % after 3K (SB 351). | Yes: bench bitwise on all slot counts ([notes/attn](notes/attn/README)). |
| E21 | Draft slots padded to 128 bytes | On | Each card's draft result sits on its own memory lines. Shared lines had let a stale value be read. | Fixes 2 stale reads in about 50,000 rounds (`40f9b95496`; [notes/linebench](notes/linebench/README.txt)). | A correctness fix. |

## Multi-card exchanges

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| F1 | XchgP: card-to-card gathers through shared memory areas | On | Each card writes its slice into memory areas the other cards can map. | Part of C1: 31.2 -> 47.4 tok/s (`a0d94e2c4e`). | Yes: trace byte-identical (`a0d94e2c4e`). |
| F2 | XchgPull: big slices fetched by loads (`OWN_XPULL`, from 8,192 bytes) | On | On this host a card reads from a peer fast (23-25 GB/s) but writes into a peer slowly (about 1 GB/s), so each card fetches the others' rows itself. Tiny slices stay pushes. | A block of 16's exchange 773 -> 40 us; 3K prompt 94.7 -> 179.2 tok/s; writing 74.6-74.8 -> 75.7-76.7 tok/s (LANE §21). | Yes: 0 wrong values in 2,000 iterations of every shape; traces identical (LANE §21). |
| F3 | Pull kernels pinned to 128 registers (`OWN_XPULL_GRF=128`, default since tp88) | On | Avoids a register-mode switch before and after each of 83 launches per step. | +3.1 % plain, 88.2 -> 91.0 tok/s (SB 330). | Yes (SB 322). |
| F4 | xchg2-1: answer and check exchanges as peer-ordered pushes (`OWN_XPUSH2`, classes 0x0F, default since tp109) | On | The small exchanges of one-token steps and checks become pushes in a fixed peer order. | Writing +3 %: plain 109.2, code 152.4, analysis 169.2 tok/s (`67696759d8`). | Yes: traces identical (SRC own_run_v41.cpp line 305). |

## Stability

| # | Change and switch | Status | What it does | Measured effect (source) | Same answers? |
|---|---|---|---|---|---|
| G1 | One card-to-card exchange at a time (`OWN_PX_SERIAL=1`, default since tp115) | On | Part of the stable mode with Gen4 links and SMT off ([STABILITY.md](STABILITY.md)). Card-to-card read traffic was tied to the host freezes. | 54 fresh six-card starts, no reset or fault. Cost: prompts about 13 % slower: 34K 51.6 vs 44.2 s, 95K 148.3 vs 128.1 s (`/home/steve/b70-optimization-lab/experiments/own-xpu-runtime/data/dsv41-bringup-20261109/stable-mode/README.md`). The cost is mostly waiting for copies that used to overlap ([notes/barrier](notes/barrier/README.md)). | Yes: same exchanges, only their timing changes. c115: 23 fresh starts identical ([STABILITY.md](STABILITY.md)). |
| G2 | eng-gate-1 (`OWN_ENG_GATE`, default 1) | On | In prompt blocks, each card thread waits on the host until every card has read its engram rows. A late thread then holds launches on the host instead of making the peers spin on the card. | Three long runs had died when one card's host thread was held up about 1.3-1.7 s (`e74ba9f8b5`); one took 1.661 s (`72c9b8acce`). | Yes: launch timing only (`72c9b8acce`). |
| G3 | kvshard push form (`OWN_KV_PUSH`, default 1 with `OWN_KV_SHARD`) | On (with A14) | Prompt halves push KV rows with the copy engines instead of reading them from peers. | Exists because card-to-card reads during prompts came with the host resets ([notes/kvshard](notes/kvshard/README-push.md)). | Yes: same rows (A14's gates). |

## Tried and dropped

Each line was measured and not kept. "Opt-in" lines are still in tp135 but off.

| What | Why it was dropped | Source |
|---|---|---|
| One persistent kernel for the dense chain (S1) | Separate launches already reach 79 % of the measured read rate | SB 363 |
| Emulated launch overlap (PDL) | 215 / 184 us per layer against 74 for plain launches | SB 364 |
| Packed logical lanes for IQ2_XXS (K2, xperm) | Bit for bit, but 36-48 % slower for gate+up | SB 365; [notes/xperm](notes/xperm/README.md) |
| One shared runtime context for all six cards (L1) | Safe but no faster | SB 366 |
| Prefetching the next matrix during exchanges (`OWN_XPF`) | Slower in every form | SB 367 |
| Guesses copied from earlier text (`OWN_SPEC_NGRAM`) | Slower: code 116.8 -> 106.5 / 107.1 tok/s | SB 368 |
| Prompt blocks of 256 early on (mtx256) | 3K read 306 tok/s at 256 against 338 at 64 | SB 369 |
| One-token attention forms in big blocks (`OWN_ATT_M`) | 301 vs 306 tok/s at 256 | SB 370 |
| Cache prefetch on the copy queue (`OWN_XL2`), and on its own queue | Plain 95.4 / 97.5 -> 82.7 / 82.8 tok/s; own queue still slower | SB 372-373 |
| Host threads poll before sleeping (`OWN_TP_SPIN_US=300`) | Neutral | SB 374 |
| Argmax readback on the copy queue (`OWN_HEAD_CQ=1`) | Slower: 125.1 vs 127.4 tok/s | SB 375 |
| Old small forms for checks (`OWN_MT_RIDE_MIN=7`, `OWN_MT_EU_MIN=7`) | Neutral to slower | SB 376 |
| Pulls with 96 work-groups (`OWN_PAIR_WG=96`) | Slower for the 3K read: 294.9 vs 320.3 tok/s | SB 378 |
| Lower or looser guess thresholds (`OWN_SPEC_TAU` 0.34 / 0.40 / 0.45) | Mixed or neutral; 0.5 stays | SB 379, 386 |
| Draft rows at 5 work-groups (`OWN_DR_TGW=5`) | Slower | SB 380 |
| Heads split in checks from 2 tokens (`OWN_TP_HEADS_MIN=2`) | Neutral: the pair exchange costs what it saves | SB 381 |
| Heads split in checks from 3 or 4 tokens (`OWN_TP_HEADS_MIN=3` / `4`) | Measured +1.2 % and called a candidate default, but the shipped default stayed 16. The records do not say why. | SB 339; SRC: `OWN_TP_HEADS_MIN` default 16 |
| q_b offload with an in-launch cross-card wait (qb-off-2, qb-off-3) | Both hung two cards on their first run | SB 382; [notes/qboff](notes/qboff/README.md) |
| q_b offload by pushes (qb-off-1, `OWN_QB_OFF`) | Bitwise, no gain | SB 384 |
| Head-balance weights for prompt blocks (`OWN_MT_DSPLIT_WA`) | Neutral | SB 383 |
| Mix dot sums riding the exchange (`OWN_K7`) | k7-1 timed out in every run; k7-2 worked but was 1.5 % slower | SB 385; `b145d1a44e`; [notes/k7](notes/k7/README.md) |
| Runtime switches on top of ck-2 (`OWN_MT_XPUSH=2`, `OWN_MT_FIN_QB=0`, others) | Within +-0.2 % or slower (`OWN_MT_XPUSH=2` -3.9 %) | SB 387 |
| Expert grouping folded into the gate+up launch (eg-fold-1) | Slower | SB 388; [notes/egf](notes/egf/README.md) |
| Restructured exact dequant for experts ("T form") | Slower | SB 389 |
| Private arrays moved back to fast memory (gp-1) | Under 0.05 ms per step or check | SB 390; [notes/pb256](notes/pb256/README-private-mem.txt) |
| Prefetching expert weight rows (`OWN_R2_PF`) | Slower in every form | SB 391 |
| pace-2: one-wave forms for more roles | Checks moved -0.3 to +0.2 ms; guessing unchanged | SB 392 |
| Pre-touching tables; reading x once per row pair in checks (L3) | No gain; L3 3-21 % slower | SB 394 |
| Fused softmax into the attention output | Slower | SB 397 |
| Head without row blocks | Cards drop clocks | SB 398 |
| Checks or draft split across card pairs | Each pair exchange costs more than it saves | SB 399 |
| Shared-down in the expert down launch, moved mix finishes, prefetch riders (`OWN_DOWN_EX`, `OWN_FIN_MOVE`, `OWN_PF`) | Slower | `c7d78e28fb` |
| Exchange in the producer's last work-group (`OWN_XTAIL`) | Slower | `0a8f7165a5` |
| Index scores with 2 or 4 rows per item (`OWN_IDX_R`) | Gained 10-15 % only at 24-34K; kept off | `1562843b82` |
| One-launch attention (attn-a1) | Not bitwise | `807e732f27` |
| Bigger expert groups (rux3) | Bit-identical but 4-14 % slower | [notes/rux3](notes/rux3/README.md) |
| Activations staged in local memory for expert kernels (rux9, `OWN_RUX9`, opt-in) | Exact, -0.2 % to -1.2 % only | CHAIN 07:06; [notes/rux9](notes/rux9/README.md) |
| Four rows per activation read in dense prompt rows (R4, pb-2, opt-in) | Slower on every role: +2 % to +84 % | CHAIN 08:12; [notes/densews](notes/densews/README.md) |
| Splitting the replicated router and mix rows | Best case under the go line | [notes/rep2](notes/rep2/README.md) |
| More cuts to each extra checked token | At most about 0.2-0.32 ms per check left, under the stop line | [notes/ckm](notes/ckm/README.md) |
| Pre-filter in the checks (idxfilt-2c, `OWN_IDX_FILT_CK`, kept off) | Its on-card check found 108 of 745,768 lists different at 194K | RUNS/c129-20261117T0621/summary.txt line 282; RUNS/c131-20261117T0801/summary.txt line 472 |
| Filter selects and filter for candidate layers (idxfilt-3/4, `OWN_IDX_FILT_SEL`, `OWN_IDX_FILT_BC`, opt-in) | Exact, but no visible gain at 1M (1606.23 vs 1602.25 s); -0.5 % at 194K | CHAIN 08:51, 09:05 |
| Check index scores at 4 rows (idxbc-2, `OWN_IDX_CK_R=4`, opt-in) | -0.18 ms per check round (measured at 194K, weighted for the 1M mix); the 1M run that combined it ran out of card memory | [notes/ledger1m](notes/ledger1m/README.md); CHAIN 06:06 |
| Dedup for check pulls (kvdedup-2, `OWN_KV_DEDUP_CK`, opt-in) | -0.53 ms per check round (measured at 194K, weighted for the 1M mix); the same 1M run ran out of card memory | [notes/ledger1m](notes/ledger1m/README.md); CHAIN 06:06 |
| Padded head-output stride (obpad-1, `OWN_OB_PAD`, opt-in) | Bench -25 % on one launch and answers the same, but never speed-gated: the host froze during that gate and the owner paused optimizing | CHAIN 10:51 |
| Uneven row shares, first try (`OWN_TP_WEIGHTS`) | Slower then (`d7d907d59e`); adopted later for memory at the same speed (A15) | `d7d907d59e`; CHAIN 06:28 |

## Do not use

These froze the host or were banned after host freezes on the reference machine.

| Setting | Why, in plain words | Source |
|---|---|---|
| `OWN_XLL` (one-trip pulls) | The last three host freezes before the ban happened while one-trip pulls were running. It was banned. | SB 578 |
| The `t3k_b300` form (blocks of 300 = overlapped halves of 150) | It reset the host twice in two tries. No other run did. The resets were CPU watchdogs stuck on PCI reads, which ties them to heavy card-to-card read traffic. | SB 474-480; DATA/round19-tg104/README.md |
| `OWN_UP_PAR` below 6 (fewer cards uploading at once) | Both starts that used it froze the host during the upload. It is not in tp135; the default of 6 stays. | CHAIN: t136a 13:29 and t136k 18:59 (2026-11-17); [STABILITY.md](STABILITY.md) |
| `OWN_PREBUILD=0` (build kernels on first use) | Both test loads that used it froze the host. Note: in that period every test load started outside boot froze, so the switch itself may not be the cause. Load at boot with the default. | CHAIN: t136k 18:59 (2026-11-17) and t136k6 (entry of 2026-11-22 16:20); [STABILITY.md](STABILITY.md) |
| Any GPU sampler during runs | The gates' sampler read card registers 120 times a second. It was turned off while the host resets were hunted, because a CPU stuck on a PCI config read was the reset signature. | SB 471, 474-479; `9273a097a5` |
