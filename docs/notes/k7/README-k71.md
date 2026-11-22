# k7-1: the stream mix's dot sums ride the exchange (OWN_K7)

## In plain words

In every layer of a one-token step the model mixes its four "streams" twice, once before attention and once
before the FFN. Each mix needs 25 long sums over all 20,480 stream values. Today every card waits for the exchange
that gathers the layer's output. Then every card computes all 25 sums over the whole width by itself, in the launch
that also runs the pre-norm (`SkNormDotsW<8>`).

With `OWN_K7` each card already holds its own 848-864 columns of the new output and all the old streams before the
exchange. So each card computes the 25 sums over its own columns only (one sixth of the work). It does this inside
the exchange launch, beside the existing exchange work-group, and sends each row's partial sum to the other cards.
After the exchange each card adds the six partial sums in card order, so every card gets the same numbers. The
launch after the exchange (`SkNormK7`) then costs little more than the norm alone.

**The bits stay the same.** The fast sums are never trusted blindly. The proven check that the default build
already relies on since tg89 (`SkDotsFF<8>::check`) decides, row by row, whether the fast sum is certain to round
to the same float as production. A row that fails the check is recomputed the production way (`HcMixDotsP::row`)
from the gathered streams, exactly as `SkNormDotsW<8>` does today. These all come out as production's, bit for bit:

- the new streams
- the norm output
- the mix's pre / post / comb outputs

Only the doubles in the partial-sum buffer differ. That is already true of the default build, and the trace does
not record them.

**Off by default.** With `OWN_K7=0` (or unset) the build runs today's code launch for launch. Every K7 branch is
behind `o.k7`. Nothing is allocated, nothing is launched and no message is printed.

## One-card bench (card 4, 2026-11-11, `out/run-final-c4.txt`, `out/run-seed2-c4.txt`)

The bench simulates six cards on one card: six exchange arenas, and the model rows split as the engine splits
them. **PASS: 0 mismatches** in both runs.

| check | result |
|---|---|
| real mixes from `runs/ab1/base.trc` (steps 1-3 x the 77 mixes per step K7 covers; fn / norm / finish weights from the GGUF) | 231 sets, 0 mismatches; also equal to the trace's own new streams, norm output and finish outputs |
| synthetic sets (random streams with random or real fn; exact float ties and near-ties spread across cards; cancelling rows; inf / NaN / subnormal / huge / zero / -0.0 / underflow) | 63 + 111 sets (two seeds), 0 mismatches |
| rows where the check failed naturally | 9 of 5,775 real rows, 194 + 180 synthetic, each production's partials bit for bit |
| forced fallbacks (every row, plus random masks) | 882 + 1,026 launches, all production's partials |
| host prediction of pass / fail per row | 0 differences |
| proof's bound \|T - t_chain\| <= 2.678e-13 E_up (+6e-41) | 0 rows outside; largest seen 5.9e-15 E_up |
| time-out path (no peer flag) | poison word set, error word = 1 + the late peer |

Each set also checks that:

- every receiver writes the same y and the same 200 partials
- y equals `SkNormDotsW`'s y
- both finish forms match production

Times (microseconds per launch, cold caches, median):

| launch | us |
|---|---|
| `SkNormDotsW<8>` (today) | 5.9-6.0 |
| `SkNormK7` (K7's receive side) | **3.3** |
| `SkNormW<5120,16>` (the norm alone, the floor) | 2.4-2.5 |
| `XchgP` push (today's exchange, local arenas) | 2.1-2.2 |
| `XchgPK7` (the same + the 25 partial rows) | 3.9-5.0 |
| `SkNormK7` with one row falling back | 12.7 |

Getting `SkNormK7` from 6.0 us down to 3.3 us took four changes, all measured with `bench_k7v.cpp` (variants):

1. One flag per row. Each partial work-group sends its own row, so no counter is needed and the last work-group
   no longer waits on the others. The sender got about 1.4 us shorter with warm caches (cold medians are noisy:
   3.7-5.1 us now against 4.7-4.9 before).
2. On the receiver, 125 items each poll one (row, peer) flag at once. One loop polling five flags in a row costs
   about 2 us.
3. The slot and output cache lines are prefetched while the polls are in flight. Cold this saves 1.5 us (0.9 for
   the slots, 0.6 for the output lines); warm it saves nothing.
4. Row 24's check, which needs a double square root and divide, runs on its own sub-group (0.5-0.6 us). The
   work-group also leaves right after the second barrier when no row failed (1.1 us warm, 0.3 us cold, even
   when nothing falls back).

Both kernels build with 128 registers and no register spills (only predicate-flag spills; ISA in `isa/`).

## Expected gain per step

The receive side saves about 2.6 us per mix (6.0 -> 3.3) at 77 mixes per step, so 0.20 ms on one-card numbers.
The engine's kernels ran about 10 % slower than the bench in tg89 (`SkNormDotsW` 6.65 us, `SkNormW` 3.17 us), so
the six-card saving should be 0.20-0.22 ms.

That holds only while the sender's extra 1.8-2.8 us stays hidden. `XchgP` waits for its peers: xw92 shows every
card waiting 4.7-7 us on average in each output-b and ffn-rows exchange, even the card that most often arrives
last. If one card were consistently last and its exchange got longer, the gain would shrink toward about 0.05 ms.

Fallback rows happen about as often as today: about 3 mixes per step have one. Each costs about 3 us more than
today's fallback (about 10 us per step).

**Expected: about 0.15-0.2 ms per step, 1.5-2 % of the ~10.1 ms plain step (99 -> about 101 tok/s).** That is the
low end of the 0.15-0.3 ms estimate. It applies to plain one-token steps and to the guesser's anchor-only checks
(`OWN_CK1`), which run as one-token steps. Check blocks of 2-6 tokens are not covered.

## What the patch changes

`/home/steve/dsv41-work/k7/k7-1.patch` passes `git apply --check` on the repo of 2026-11-11 ~11:45 (HEAD
c3f515c40, with attn-a1, ck and qb-off-1 in it). It has four parts:

- New `kernels/sycl_v41_k7.hpp`, with three kernels:
  - `K7Part`: one row's partial over the card's columns.
  - `XchgPK7`: work-group 0 is `XchgP`, unchanged. Work-groups 1..25 are the partial rows; each stores its row
    into every card's arena, fences, then raises that row's flag.
  - `SkNormK7`: work-group 0 is the norm (`SkNormSplit<5120,16>`, the same y as `SkNormW` / `SkNormDotsW`).
    Work-group 1 polls, adds, checks and falls back per row.

  The header comment holds the full proof and the arena layout.
- `backend_sycl_v41.hpp`: option `k7` and two sites in `tp_phase`, the one-token tensor-parallel step:
  - Site 1 is the FFN mix. The output-b exchange in case 2 carries the partials; case 3 uses them after
    `HcPostPreP`.
  - Site 2 is the next layer's attention mix. The ffn-rows exchange in case 4 carries the partials; the next
    layer's case 0 uses them.

  That makes 40 + 37 = 77 mixes per step. Site 2 skips layers 1 and 14, which add their engram rows first, and the
  last layer. Every condition depends on options and shapes only, so all cards always make the same choice. A
  partial result is tagged (site, layer) and dropped once its consumer case has run.
- `own_run_v41.cpp`: `OWN_K7=0..3` (bit 1 = site 1, bit 2 = site 2).
- `tools/bench/bench_k7.cpp`: the bench above. Build with `build_bench.sh`; run with `run_bench.sh TAG CARD`.

K7 stays off, and prints `OWN_K7=...: off` at start-up, unless all of these hold:

- the h exchange is a push exchange
- `OWN_SMALLK_DOTS=8` (the default)
- `OWN_NORM_DOTS` (the default)
- no `OWN_XTAIL` and no `OWN_XWAIT`
- float activations
- 2 to 6 cards

Arena use is words 256..855 of the flags block `[0, 1024)`: six slots of 25 rows x {T (2 words), E, flag}. That
is clear of `XchgP`'s flags (words `16 d`), the poison word 96 and `OWN_QB_OFF`'s flags (128..223); a
`static_assert` holds this. A slot is reused safely: sender d rewrites it only after passing a later exchange that
waits for this card. Between two K7 exchanges there is always an output-a or expert-activation exchange, and this
card reaches it only after its `SkNormK7` (in-order queue).

## Why the finish's outputs are the same bits (the six-way bound)

Notation: u = 2^-24, v = 2^-53, E = the sum of |terms| of a row.

1. Production's chain obeys |t_chain - s| <= gamma_91 E = 1.0103e-14 E (`SkDotsFF`'s proof).
2. K7's sum T, per item: two float-float blocks of 8 exact products. Each block's low part rounds by at most
   8 x 9 u^2 E_b, as in `SkDotsFF`.
3. On any path from a term to T there are at most 4 + 5 + 3 + 5 = **17 double adds** (`SkDotsFF` itself has 30):
   - 4: the two blocks' hi / lo
   - 5: the 32-lane tree
   - 3: the 8 sub-group tree
   - **5: the six cards added in card order**
4. So, with SkDotsFF<8>::check's CK constant of 2.8e-13:

       |T - t_chain| <= (72 u^2 + gamma_17 + gamma_91) E = (2.5580e-13 + 1.887e-15 + 1.0103e-14) E
                      = 2.678e-13 E  <  2.8e-13 E

5. E is a float sum over at most 16 + 5 + 3 + 5 = 29 adds, so E <= E_float (1 + 1.8e-6) < E_up = E_float (1 + 1e-5),
   the check's own margin.
6. Underflow: the terms go through the same 20,480 per-term float operations as `SkDotsFF`, under 6e-41 in all,
   inside the check's 1e-38 allowance.

So a passing row's float is production's, and a failing row gets production's partials. The fallback always has
its inputs: `SkNormK7` runs after `HcPostPreP` on the same queue (the gathered new streams), and every card holds
every fn row. All six cards add the same six partials in the same order, so they write the same 200 doubles.

## What the gate must cover

1. Build with the patch and leave `OWN_K7` unset:
   - the 3-step trace is byte-identical to `runs/ab1/base.trc`
   - gprof shows no `XchgPK7` / `SkNormK7`, and the same kernel counts as the tree without the patch
2. Run with `OWN_K7=3`:
   - no `OWN_K7=3: off` line at start-up
   - the trace is byte-identical to `runs/ab1/base.trc`
   - gprof per plain step: `XchgPK7` 77, `SkNormK7` 77, and 77 fewer `SkNormDotsW<8u>` and `XchgP`

   If time allows, `OWN_K7=1` and `OWN_K7=2` once each (trace only).
3. Answers at 40 / 128 / 256 tokens are the same as with `OWN_K7=0`; the guessing run is SAME. Do both with and
   without `OWN_QB_OFF`.
4. Speed: plain tok/s A/B, `OWN_K7=0` vs `3`, interleaved. With `OWN_TIMELINE`:
   - on the last card to arrive, `XchgPK7` should not end later than `XchgP` would (its partials should hide in
     the wait)
   - `SkNormK7` should be about 3.5 us against 6.7 us
5. No GPU fault lines and no exchange time-out (error word 0, poison word clear).

## Not done (follow-ups)

- Check blocks of 2-6 tokens are not covered. There the mix's dot rows are already split across cards by tokens
  (`OWN_MT_DSPLIT`), and the h gather is a pull exchange from 3 tokens up. The block form needs its own design
  (per-token partials in the pull's slots).
- `OWN_XTAIL` (the exchange inside its producer) and `OWN_XWAIT` (wait clocks) turn K7 off.
- A row that falls back costs about 9 us (two rows at a time on 16 sub-groups). That is about 3 us more per
  fallback than today; it could be made faster later.

## Files

All in `/home/steve/dsv41-work/k7/`:

- `k7-1.patch`: the patch. `make_patch.sh` rebuilds and checks it. If the tree moves again,
  `tools/edit_backend.py` reapplies the backend / runner edits to a fresh tree.
- `engine/src/stage2/packet3/kernels/sycl_v41_k7.hpp`: the kernels and the proof.
- `bench_k7.cpp`, `build_bench.sh`, `run_bench.sh TAG CARD`, `out/`: the correctness and timing bench.
- `bench_k7v.cpp`, `build_v.sh`: diagnostic timing variants.
- `isa/`: ISA dumps, both kernels at 128 registers.
