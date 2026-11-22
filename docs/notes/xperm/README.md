# xperm: faster routed expert kernels, bit for bit (DeepSeek V4.1 Flash, six B70s, own engine)

2026-11-11, card 5, engine tree tp97 (b145d1a44; snapshot in `b/`, `b/REPO_HEAD.txt`). The patch is made against
the tp98 tree (`/home/steve/dsv41-work/src98` = repo fde892b5c + the uncommitted tp98 changes); `git apply --check`
also passes on the tree at 17:15 (c09920936 + the uncommitted tp99 changes) in `experiments/own-xpu-runtime/engine`.
Not compiled into the engine here (no icpx window); the derived-aggregate construction `K k{rows, false, ex}` was
checked on the host compiler, and the identical kernel code was built and run in the bench.

## Outcome

1. **The packed-lane idea (the task) does not pay; closed.** Bit-for-bit, but 36-48 % slower for IQ2_XXS gate+up
   and 28-40 % slower for downs; a producer-permuted x is worse still. The production kernels are limited by the
   number of instructions they issue, not by the table loads the idea saves (section 1).
2. **Found on the way, in the patch: the IQ2_S gate+up kernel runs in the wrong register mode.** The compiler's
   automatic choice builds `RoutedIQ2SPe<20>` (15 launches per one-token step) at 256 registers; every other
   kernel around it is at 128, so each launch pays a register-mode change before and after (the tp96 timeline's
   two largest repeated gaps, ~1 us each). The same code pinned to 128 registers builds without spills, gives the
   same bits, and removes the gaps: **29.80 instead of 32.15 us per launch between 128-register neighbours
   (-2.35 us, -7.3 %)** on card 5; predicted **-30 to -35 us per one-token step (~0.3 % plain tok/s)**.
   `xperm-1.patch`, switch `OWN_PAIR_G128=1`, default off (section 2).
3. **Checks of 2-6 tokens (step 7):** the time per (token, expert) pair is mostly the decode of each new expert
   (~4.3 us each, as in the one-token kernels), because 67-87 % of the pairs in a check bring an expert no other
   token of the check uses. An extra token on an expert already decoded costs only 0.6-1.25 us, close to the
   multiply-add floor (~0.7 us). So the lever is fewer decode instructions per weight, which the packed-lane form
   does not deliver; no other form found here (section 3).
4. **Exact-dequant study (section 4):** every weight of the five IQ types is exact in FP32 for every fp16 d (CPU,
   exhaustive); Q2_K is not. A table form that needs 21-23 % fewer instructions was built and is bit-for-bit, but
   it runs 13-19 % slower (local-memory bank conflicts and its table build); closed. The routed hot loops keep no
   private arrays, so pb256's private-in-global effect costs them ~0. Found on the way: production's own table
   fill is slow; copying the tables from a constant image (`xperm-2.patch`, compile-time `OWN_R2_TAB_COPY=1`,
   bit-identical) saves ~73 us per one-token step per card (~0.7 %).

## 1. Packed logical lanes for IQ2_XXS (the asked-for idea): closed

Form tried (`src/xperm_iq2xxs.hpp`, `RoutedIQ2XXSQ<NB, PF, XP, PROBE>`): each sub-group takes 4 rows; lane 4k + q
holds row q's 4 consecutive weights per chunk, so one 16-byte local-memory load gives its 4 grid magnitudes
(production: one 4-byte load per weight), the scale and sign words come by region operands, and x comes either
by region operands from the plain x block read (no producer change) or from a 4x-replicated x copy that a
producer would write (XP; "x permuted by the producer"). Output order: per lane the same `sum = sum + v * x` over
the same weights in the same order, then the same xor butterfly over the 8 lanes of a row and the 4 row partials
combined as production's butterfly does ((a0 + a2) + (a1 + a3) after the 16 / 8 / 4 steps), so every output bit
is production's. Proven: random banks (4 launch shapes, 12 slots with two tokens' x, wide-exponent x) and real
GGUF rows with real picks (u84, 16 tokens), all 0 differing floats:

| case | random | real rows | production us | Q us (512:0 / 256:0 / 512:128) |
|---|---|---|---|---|
| gate+up 384 rows, prefetch | 0 / 101,376 | blk.12, 40 experts: 0 / 73,728 | 23.55 | 34.89 / 31.97 / 34.75 |
| gate+up, no prefetch | 0 / 101,376 | 0 / 73,728 | 23.08 | 34.54 / 31.86 / 34.54 |
| gate+up, producer-permuted x (XP) | 0 / 101,376 | 0 / 73,728 | 22.70 | 54.98 / 51.91 / 54.97 |
| down 864 rows, prefetch | 0 / 114,048 | blk.3, 50 experts: 0 / 82,944 | 12.59 | 17.23 / 17.26 / 16.96 |
| down, no prefetch | 0 / 114,048 | 0 / 82,944 | 12.09 | 16.68 / 16.86 / 16.64 |
| down, XP | 0 / 114,048 | 0 / 82,944 | 12.03 | 26.76 / 26.51 / 26.76 |
| down 848 rows / odd 862 / gate+up odd 386 | PASS | | 12.41 | 16.94 / 15.88 / 16.70 |

(`out/run-v1-a.txt`; 128 registers, no register spills in any form, `isa/v1`, `isa/v2`.)

Why it loses (timing-only probes, `out/run-v2-probe.txt`, gate+up us): production 23.23; production's code with
its table loads replaced by a constant 23.84 (so production does not wait on its table); Q 32.71; Q without the
table load 26.02; Q without the x region move 31.24; Q without both 24.60; Q without table, x move and sign 21.09
(not a valid kernel, a floor for the form). Stall samples (`out/run-v2pcs.txt`): production busy 60 %, scoreboard
waits 20 %, ALU pipe 9 %, send queue 0.2 %: it is instruction-bound, not load-bound, so saving table loads cannot
pay. Q: busy 43 %, send queue 18 %, distance 13 %: 4 rows per sub-group leave ~4.5 threads per vector engine, the
16-byte table loads sit on a long serial chain, and the float multiplies cannot take lane-permuting regions
(the compiler inserts a move per weight for x and per chunk for the scale: `isa/v2`, 97 moves per 64 weights).
Per 64 weights per lane Q issues 537 instructions against production's ~579 (-7 %) and still runs 40 % longer.
The XP copy reads 4x the x bytes (~94 MB of L1 reads per launch) and is slower still. Even the stripped floor
(21.09) is only 9 % under production, below the 5 % bar once any real piece is put back.

Other formats: IQ2_S (32 KB table) and IQ1_S have no local memory to spare and the same structure; their
production kernels are also issue-bound (stall samples `out/run-v3pcs.txt`: IQ2_S e form busy 56 % / scoreboard
28 % / send 0.1 %; IQ1_S busy 63 % / send 16 %; IQ2_S down busy 55 %; IQ3_XXS down busy 49 % / send 28 %; IQ2_XXS
down busy 60 %), so the packed-lane form has nothing to save there either. Not built for them.

## 2. xperm-1: IQ2_S gate + up pinned to 128 registers (`xperm-1.patch`)

What the patch does (3 files, paths relative to `experiments/own-xpu-runtime/engine`):

- `src/stage2/packet3/kernels/sycl_v41_routed_r2.hpp`: adds `RoutedIQ2SPe128<NB, A, EX>`, derived from
  `RoutedIQ2SPe` with nothing overridden, plus `static constexpr unsigned GRF = 128`. No existing kernel's code
  changes (the coordinator's lesson 1: the derived type is a separate kernel; production's own build is
  untouched).
- `src/stage2/packet3/backend/backend_sycl_v41.hpp`: `Options::pair_g128` (default false); `routed_pair`'s IQ2_S
  case launches `RoutedIQ2SPe128<20, Act, NoRows>` when it is set (only with no extra rows, the default
  one-token configuration). `launch_rows` already runs `K::GRF` kernels through `RowsGrfK` with `grf_size<128>`
  (rux-1 path).
- `planning/dsv41-fixtures/own_run_v41.cpp`: `OWN_PAIR_G128=1` sets it.

Why the bits are the same: the pinned kernel is the same source and the same instruction sequence on the same
values; only register allocation and scheduling change, and nothing is reassociated (`-fp-model=precise
-ffp-contract=off`). Machine code (`isa/v4`): automatic build numGRF=256, pinned numGRF=128 and **no scratch
(no spills)**; identical counts of every arithmetic and memory instruction (mul 934, add 769, shl 420, bfn 328,
local-table loads 288, x / row block loads 96 + 21); only scheduling no-ops differ (sync.nop 230 -> 105). Local
memory unchanged (the 32 KB table; the coordinator's lesson 2). Proven on card 5 (`out/run-v4-grf.txt`): random
banks 0 of 101,376 floats differ (4 launch shapes, 12 slots with two tokens' x, wide-exponent x); real blk.30
gate / up rows of card 2 with the real picks of 16 tokens (49 experts) 0 of 73,728 differ.

Timing (card 5, the engine's launch: 512 items, 128 work-groups, 6 slots; us per launch, mean of 3 alternating
rounds of 160 launches; "with neighbours" = each launch between two small 128-register kernels, device span per
pair minus the small kernel = what a launch costs inside the engine's chain):

| kernel | alone | with neighbours: span | kernel | gaps |
|---|---|---|---|---|
| IQ2_S gate+up, production (automatic = 256 registers) | 28.20 | 32.15 | 29.21 | 2.40 |
| IQ2_S gate+up, pinned 128 | 28.58 | **29.80** | 29.02 | **0.24** |
| (second round) production / pinned 256 | 27.12 / 27.05 | 32.43 / 31.94 | 29.38 / 28.89 | 2.10 / 2.11 |
| control: IQ2_XXS gate+up (already 128) / pinned 128 | 23.21 / 23.23 | 24.97 / 24.93 | 24.15 / 24.14 | 0.28 / 0.26 |

The kernel itself runs the same at 128 (it doubles the threads per core, but the kernel is limited by issued
instructions: stall samples of the 256 build, `out/run-v3pcs.txt`, busy 56 %, scoreboard 28 %, send 0.1 %). The
whole saving is the two register-mode changes per launch, ~1.1 us each, which sit between dependent launches on
every card (lesson 3: nothing runs beside them, so removing them shortens the step).

Expected saving per one-token step (every card, all 15 IQ2_S layers): measured 15 x 2.35 = **35 us**; from the
tp96 one-token timeline (`ck2tok96/tables/one_token_timeline_report_att.txt`: 14.7 us idle before
`RoutedIQ2SPe` + ~14.8 us of `SwigluBothS`'s 18.0 after it) **~30 us**: 0.3-0.36 % of the 9.78 ms step, plain
~101 -> ~101.3 tok/s. Checks and prompt blocks do not use this launch (they run `routed_m` / RoutedU3, 128
registers already, `egf/isa-*`), so guessing and prompt reads should not change.

Gate arms wanted (tg-style; `G=OWN_PAIR_G128=1`):

1. Traces: `h1g|$T1 $G` and `h5g|$T5 $G` (prompt 1, one-token decode steps): TRACE_IDENTICAL and IDS40_SAME
   against the h1 / h5 references.
2. Plain speed, alternating with the default, 2 rounds: `d99_$rd|99|` and `g128_$rd|99|$G` on `$PL`
   (SPEED128 same answers). Expect +0.3 %: likely inside run-to-run noise, so arm 3 is the real check.
3. One-token timeline with and without: `r tl_one ... $PL OWN_TIMELINE=$D/tl_one.txt OWN_TIMELINE_STEPS=20-27`
   and `tl_one_g` with `$G`. Expect the gap pairs `RoutePRows -> RoutedIQ2SPe` and `RoutedIQ2SPe ->
   SwigluBothS` (~0.99 us each, 15 per step) to drop to the ~0.12 us of other pairs, and the busy time per step
   to drop by ~30 us; `RoutedIQ2SPe128` per launch ~ the same as `RoutedIQ2SPe` (35.1 us in tp96).
4. Guessing once each (code, analysis) with `$BEST $G`: GLOG_SAME against the default arm, SAME AS the plain run
   (one-token steps are rare there; a safety check, not a speed arm).

## 3. Checks of 2-6 tokens: where a pair's time goes (step 7)

`src/bench_ru.cpp` (`out/run-r1.txt`): `RoutedIQ2XXSU<20, 6>` (= RoutedU3, what `routed_m` runs for IQ2_XXS
gate+up at 2-6 tokens) on a random bank, the engine's launch, group tables built from blk.12's real picks
(u84 dump, windows spread over the 3K prompt). Three tables per M with the same launch: **real** (one group per
distinct expert, its slots in order, as ExpertGroupM forms them), **one slot each** (the same experts, one slot
each) and **all distinct** (6M experts, one slot each). us per launch, card 5:

| M | experts (real) | real | one slot each | all distinct |
|---|---|---|---|---|
| 1 | 6.0 | 27.06 | 27.29 | 28.10 |
| 2 | 10.1 | 44.10 | 42.94 | 51.84 |
| 3 | 13.6 | 62.65 | 58.78 | 76.64 |
| 4 | 17.6 | 81.77 | 75.82 | 101.01 |
| 5 | 19.5 | 96.82 | 84.73 | 128.97 |
| 6 | 23.9 | 118.95 | 103.77 | 157.65 |

- Per expert (decode + its first slot): (103.77 - 27.29) / (23.9 - 6) = **4.3 us** (all distinct: 4.3 too),
  about what an expert costs in the one-token kernels (production IQ2_XXS one-token: 23.2 us for 6).
- Per extra slot on an expert already decoded: real - one slot each = 1.16 us for 1.9 extra slots at M = 2
  (0.6 us each), 15.2 us for 12.1 at M = 6 (1.25 us each); the multiply + add floor is ~0.7 us per pair.
- Picks of consecutive tokens overlap little: distinct experts / pairs = 0.87 (M = 2), 0.80, 0.74, 0.70, 0.67
  (M = 6) over all layers of the u84 dump. So ~3 us per pair = mostly new-expert decode.
- Machine code (`isa/r1`): 128 registers, no spills; per slot and 8 weights per lane 4 block loads of x + 8 mul +
  8 add + 1 address op (~2.9 instructions per weight and slot); the decode part is the same ~7 instructions per
  weight as the one-token forms.

So the same idea cannot cut the per-pair cost: it targets decode instructions and saves only ~7 % of them while
adding latency (section 1). The extra-slot path is already near its floor, and RoutedU3's own row pairs (x read
once for two rows) lose at 1-6 tokens (its header comment, bench_routed_u2). What would cut it is a decode with
clearly fewer instructions per weight in the IQ formats; none was found here.

## 4. Exact-dequant study (2026-11-11 evening)

Question: since every weight w = d x scale x grid value x sign is exact in FP32, can the dequant be rebuilt with
fewer instructions per weight (only the w * x multiply and the fixed-order adds must stay)?

### 4.1 Exactness verdict per type (CPU, exhaustive over every fp16 d)

`exact/exact_check.cpp` (built with g++ against the engine's own `math.hpp` / `grids.hpp`, `-ffp-contract=off`;
output `exact/exact_check.txt`): for every finite fp16 d (subnormals included, through the engine's `half()`), every
scale value and every grid value, each float operation of production's expression is compared with the exact value
(double); other operation orders and inf / NaN / zero behaviour are checked too.

| type | expression (production order) | grid values | float ops checked | rounded | verdict |
|---|---|---|---|---|---|
| IQ2_XXS | ((d (0.5 + s)) 0.25) g, sign | 8, 25, 43 | 9,142,272 | 0 | EXACT (max 22 significant bits) |
| IQ2_XS | same | 8, 25, 43 | 9,142,272 | 0 | EXACT |
| IQ2_S | same (16-weight scales) | 8, 25, 43 | 9,142,272 | 0 | EXACT |
| IQ3_XXS | ((d (0.5 + s)) 0.5) g, sign | 4 .. 62 (8 values) | 24,379,392 | 0 | EXACT (max 21 bits) |
| IQ1_S | (d (2k + 1)) (c + delta), delta = +-1/8 | c in {-1, 0, 1} | 9,142,272 | 0 | EXACT (max 19 bits) |
| Q2_K (layer 0 down only) | (d sc) q - dmin m | - | 135.8 M sampled | 26.96 M | NOT exact |

|w| stays in [7.5e-9, 3.2e7]: no FP32 underflow or overflow. Every operation order gives the same bits, so any
exact way of forming w is allowed for the five IQ types. (NaN d, absent from valid files, can change a NaN's sign.)

### 4.2 Instructions per 64 weights (per lane), from the machine code (`isa/xdq1`)

Counted in the hot loop of each production form at the engine's one-token shapes (all instructions incl. sync.nop;
"per 64 weights per lane" = per 64 chunk instructions; the "537-579" quoted before were the packed Q form (537)
and the IQ2_XXS e form without its sync.nop (583)):

| form (layers) | today | restructured (T form) | change |
|---|---|---|---|
| IQ2_XXS gate + up, e form (15) | 616 | 477 (built, `RoutedIQ2XXSPeT`, `isa/xdq2`) | -22.6 % |
| IQ1_S gate + up, b form (10) | 676 | 530 (built, `RoutedIQ1SPbT`, `isa/xdq2`) | -21.6 % |
| IQ2_S gate + up, e form, 256 regs (15) | 737 | ~615 (not built: same change) | ~-16 % |
| IQ2_S down, d form (15) | 781 | ~655 (not built) | ~-16 % |
| IQ2_XS down, b form (6) | 870 | ~745 (not built) | ~-15 % |
| IQ2_XXS down, d form (3) | 691 | ~565 (not built) | ~-18 % |
| IQ3_XXS down, b form (15) | 836 | no form found under 15 % | - |

What the restructure is (`src/xdq.hpp`): today a chunk instruction (32 weights) costs add (table address), table
load, scale multiply, shl + bfn (sign), mul x, add = 7 (IQ1_S: add, 16-bit load, shl, add delta, mul dl, mul x,
add = 7). The three IQ2 grids use only {8, 25, 43} and IQ1_S only {-1, 0, 1}, so a half group (4 weights) has one
of 81 magnitude patterns. A local table indexed by (half pattern, the half's 4 sign bits) holds the signed
magnitudes (IQ2: 81 x 16 x 4 floats = 20.25 KB + a 1 KB grid -> pattern map; IQ1_S: (half pattern, delta sign)
-> c + delta, 2.6 KB + 8 KB map). The per-row prep (one lane per grid group, 32x fewer instructions) builds each
half's table offset from the map and the sign byte / delta bit, so a chunk costs add, load, scale multiply, mul x,
add = 5. Float operations: IQ2 computes db * (sign ? -mag : mag) instead of (db * mag) ^ sign (the same float for
every non-NaN db: rounding is sign-symmetric, and the product is exact anyway); IQ1_S computes dl * T with
T = c + delta formed by the same float add at table build: production's operation on production's values.
Checked: CPU `exact/tcheck.cpp` (every fp16 d x every scale x grid / sign / position, 2.68 G values, 0 differ) and
on card 5 (below).

Other ideas from the brief, counted and dropped: precomputing the 3 products d*s*g per sub-block and picking per
weight needs a compare / select per weight (2 instructions to save 1 multiply); integer mantissa arithmetic needs
more integer ops than the one float multiply; sign-in-table at the full 8-weight group needs 256 x 256 x 8 floats.
IQ3_XXS: groups are 4 weights with 8 magnitudes, so a signed table per group is 256 x 16 x 4 floats = 64 KB (over
the 32 KB a work-group can have at 4 work-groups per core); a pair-level table (64 x 4 x 2) needs twice the prep
lanes and saves ~8 % at best.

### 4.3 Card 5, bit for bit and timed (`out/run-xdq1-t2xx.txt`, `out/run-xdq1-t1s.txt`)

| form | random rows (6 shapes) | real rows | production | T form | with 128-reg neighbours |
|---|---|---|---|---|---|
| IQ2_XXS gate + up | 0 of 101,376 differ | blk.12: 0 of 73,728 | 23.75 us | 28.37 us (+19 %) | span 24.41 -> 29.63 |
| IQ1_S gate + up | 0 of 101,376 (+ 386 rows: 0 of 101,904) | blk.5: 0 of 73,728 | 27.34 us | 31.38 us (+15 %) | span 26.81 -> 30.88 |

Bit for bit, but slower despite 21-23 % fewer instructions (the counts above are after removing the per-use
shift moves, `isa/xdq2`; the first build, 493 / 544, was no faster). Probes (`out/run-xdq2-probe.txt`, us per
launch, 128 work-groups of 512; probe variants give wrong outputs and are timing only):

| kernel | production | T form | T, conflict-free table index | T, fill skipped | T, both | T, table copied from an image |
|---|---|---|---|---|---|---|
| IQ2_XXS gate + up | 23.36 | 28.68 | 26.01 | 24.60 | 22.88 | 26.31 |
| IQ1_S gate + up | 27.43 | 31.12 | 28.65 | 26.11 | 27.03 | 28.24 (16-byte pattern stride) |

Fill-only launches: IQ2_XXS production 1.66 / T 4.95 (T image copy 2.37); IQ1_S production 6.21 / T 2.61 (image
copy 1.26-1.37). Two causes: (a) the T table is computed per work-group at launch, on the critical path (divisions
and grid byte loads); (b) a SIMD32 T load reads 8 random 16-byte pieces where production reads 4 random 32-byte
pieces, so it meets more local-memory bank conflicts. Even with both removed the IQ2_XXS T form is only 2 % under
production, and (b) is inherent to 16-byte pieces. The integer instructions it removes were not on the critical
path (the kernels wait on table loads and the multiply-add chain). **T forms closed.** What the probes did show is
that production's own table fill is slow, which section 4.5 fixes.

### 4.4 Private memory in global (pb256's finding) and the routed kernels

tp99 image 7 (`pb256/isa/tp99/img7.bin`, `pb256/tools/privaudit.py`, disassembled with `ocloc disasm`): the only
routed kernels with private memory are the five gate + up forms with the stream-mix finish row (HcFinishRows,
OWN_HC_FIN=1 as the gates run): RoutedIQ2XXSPe / RoutedIQ2SPe / RoutedIQ1SPb / RoutedIQ2XSPb / RoutedIQ3XXSPb<20,
HcFinishRows>, 512 B per lane each, placed in global. Every NoRows form (all downs, NoRows gate + up) has none. In
their machine code the private traffic (store.ugm.d32.a64 / load.ugm.d32.a64 scatter, 7 stores + 3 loads in a
96-instruction loop) sits only in the finish row's code, which R2_EX_ROWS runs once per launch (n() = 1) on one
sub-group before its routed rows. The expert hot loops have no private arrays: e.g. the IQ2_XXS pair loop (614
instructions per 64 weights) has 64 table loads, 20 transposed block loads (x, row words) and no other global
access; the IQ1_S row loop (1,690) has 2 SIMD32 global loads (the row's d) and 1 store (the result). So it explains
none of the per-weight expert time; at most the finish row's own latency on one of ~2,048 sub-groups per launch,
and that sub-group is one of those with a routed row fewer (the extra row continues the round). The multi-token
RoutedUT forms (8 / 16 tokens) spill 0.25-10.7 KB to scratch at 128 registers: register spills, not private arrays.

### 4.5 xperm-2: copy the grid tables from a constant image (`xperm-2.patch`, bit-identical)

Every work-group of every routed launch first builds its local grid table (IQ1_S 32 KB, IQ2_S 32 KB, IQ2_XS 16 KB)
by computing each entry (a byte load from the grid, an int -> float convert; IQ1_S also a sign select). The patch
lets the compiler compute those tables once (`constexpr` images with the same expressions, `r2_tab_img.hpp`) and
each work-group copy its table (8 loads in flight per item, then 8 stores). The table bits are the same (CPU check
`p2/check/imgcheck.cpp`, every word: 0 differ), so every output bit is the same; the row code is not touched.

Card 5 (`out/run-xdq3-f1.txt`, `run-xdq3-f2.txt`, `run-xdq4-f3.txt`, `run-xdq5-f5.txt`; production code with only
the fill replaced; every case 0 of 101,376-114,048 random and 73,728-82,944 real-row outputs differ; no fault
lines):

| launch (layers) | production | copy fill | between 128-register neighbours (span) | per step per card |
|---|---|---|---|---|
| IQ1_S gate + up (10) | 27.42 | 23.03 | 27.34 -> 23.50 | -38 us |
| IQ2_S gate + up at 128 registers, xperm-1 (15) | 28.34 | 27.54 | 30.09 -> 28.96 | -17 us |
| IQ2_S gate + up at 256 registers (15, without xperm-1) | 28.31 | 27.16 | 32.67 -> 31.11 | (-23 us) |
| IQ2_S down (15) | 16.91 | 15.84 | 17.97 -> 16.88 | -16 us |
| IQ2_XS down (6) | 14.60 | 14.23 | 15.78 -> 15.39 | -2 us |
| IQ2_XXS gate + up (15) / down (3) | 23.78 / 12.26 | 23.20 / 12.24 | 24.78 -> 24.70 / 13.44 -> 13.40 | ~0: not in the patch |
| IQ3_XXS down (15) | 17.93 | 18.41 | 19.04 -> 19.38 | +5 us: not in the patch |

Fill-only launches (128 x 512): IQ1_S 8.62 -> 3.12 us, IQ2_S 6.25 -> 5.09, IQ2_XS 2.33 -> 1.80, IQ2_XXS 2.33 -> 2.21,
IQ3_XXS 0.90 -> 1.14 (its 1 KB table computes faster than it copies). 16 loads in flight instead of 8: better
alone, no better between neighbours. The copy loop's 8 values stay in registers (privaudit on the bench binary:
no private memory in any image), so pb256's private-in-global effect cannot touch it.

Predicted, on top of xperm-1: **about -73 us per one-token step on each card (IQ1_S 10 x 3.8 + IQ2_S gate+up
15 x 1.1 + IQ2_S down 15 x 1.1 + IQ2_XS down 6 x 0.4), ~0.7 % of a ~9.9 ms step**; the multi-token check kernels
(RoutedUT fill(), RU3) get the same copy for the same three types.

The patch (paths relative to `experiments/own-xpu-runtime/engine`; made against the working tree of 20:08 =
HEAD 184e62c52 + `/home/steve/dsv41-work/tree-wip-pb1.diff` (xperm-1, wa-2, pb-1); it touches only
`src/stage2/packet3/kernels/sycl_v41_routed_r2.hpp` and adds `src/stage2/packet3/kernels/r2_tab_img.hpp`):
- compile-time switch `OWN_R2_TAB_COPY`, default 0. At 0 the header is the original text line for line (checked
  by stripping the switch blocks), so a default build is unchanged;
- at 1: `r2::tab_copy` replaces the fill loop in RoutedIQ2SPb / Pd / Pe, RoutedIQ2XSPb, RoutedIQ1SPb (table mode
  3 only; modes 0 / 1 keep their loops) and the RoutedUT fill() of IQ2_S, IQ2_XS and IQ1_S (8 sites);
- `icpx -fsyntax-only` of `own_run_v41.cpp` passes with the switch at 1 on the pb-1 tree (`p2/check/syn_wait.txt`)
  and at 0 and 1 on the tree before pb-1 (`p2/check/syn.sh`); at 0 the header is the original text (tp100's).

Gate arms: two engine builds of the same tree, A without and B with `-DOWN_R2_TAB_COPY=1`, both with
`OWN_PAIR_G128=1` (xperm-1) since that is how the IQ2_S numbers were taken; bitwise on every gate check
(the tables are the same bits, so any difference is a defect); speed on the plain one-token step, where it
should show as ~70-75 us per step (~0.7 %), and on a guessing run (checks use the same fills).

## Files

- `xperm-1.patch` (opt-in, default off), `xperm-2.patch` (compile-time `OWN_R2_TAB_COPY=1`, default off;
  patched tree `p2/b`, original header `p2/a`, checks `p2/check`: `imgcheck.cpp`, `syn.sh`) and this README.
- Exact-dequant study: `exact/exact_check.cpp` + `exact_check.txt` (verdict per type), `exact/tcheck.cpp` +
  `tcheck.txt` (T tables), `exact/loops2.py` (hot-loop counts), `src/xdq.hpp` (T forms, copy-fill forms),
  `src/bench_xdq.cpp`, `bwait.sh`; machine code `isa/xdq1`-`isa/xdq4`.
- `src/xperm_iq2xxs.hpp` (packed-lane form, probes), `src/xperm_probe.hpp` (production e-form copy for probes),
  `src/bench_xperm.cpp` (bitwise + timing + neighbours + stall-sample modes; `src/bench_xperm.v2.cpp` = before
  the register-mode cases), `src/bench_ru.cpp` (step 7).
- `build.sh` (refuses while six.active / build locks / MemAvailable < 5 GiB), `run.sh` / `run_pcs.sh` (card 5
  under the card-share rules, journal fault check), `wait5.sh`, `watch6.sh`, `queue1.sh`.
- Results: `out/run-v1-a.txt` (packed lanes), `out/run-v2-probe.txt` (probes), `out/run-v2pcs.txt` and
  `out/run-v3pcs.txt` (stall samples), `out/run-v4-grf.txt` (register mode), `out/run-r1.txt` (step 7).
  Machine code: `isa/v1`, `isa/v2`, `isa/v3pcs`, `isa/v4`, `isa/r1`. Section 4: `out/run-xdq*.txt`.
  No fault lines after any bench.
