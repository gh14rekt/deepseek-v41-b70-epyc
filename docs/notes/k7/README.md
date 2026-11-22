# k7-2: the stream mix's dot sums ride the exchange (OWN_K7), with a transport that works on six cards

## In plain words

**What went wrong with k7-1.** In the six-card gate (tg96) every `OWN_K7` run stopped with "exchange timed out".
It was not a wait-order problem between the cards' host threads. It was a memory problem in how k7-1 moved its
small partial sums between cards:

- The receiving launch read the partial sums **in the same launch that waited for them**, and even pre-loaded
  their cache lines before the data had arrived. Inside one launch a card can keep reading its old cached copy.
  That gives wrong sums.
- The partial sums, their flags and the slots of different cards **shared 64-byte cache lines**, and the receiving
  card wrote into some of those lines itself. A card that writes back its own copy of a line can wipe out the
  newer words another card put there. That loses flags, and the wait then times out.

Both are the two rules `xchg_direct_bench` and qb-off already found; k7-1 broke them. The one-card bench could not
show either problem, because there all writes come from one card and the senders ran before the receivers.

**What k7-2 changes.** The partial sums now travel exactly the way the existing h exchange (`XchgP`) moves its
rows, and the reading happens one launch later:

1. Each card computes its 25 partial sums (as before) and writes them into its own slot.
2. The exchange launch's existing work-group first pushes the h rows and raises the h flags, unchanged. Then it
   copies the 25 partial sums into every other card and raises **one K7 flag per card**, alone on its own cache
   line. Then it waits for the other cards' h rows, unchanged.
3. On the receiving card, the next launch (`HcPostPreP`, unchanged) gets **one extra work-group that waits for
   the five K7 flags** (`HcPostPreK7`).
4. Only the launch after that (`SkNormK7`) reads the partial sums. It no longer waits for anything.

Every cache line another card writes into is now written by that one card only. Flags sit alone on their lines.
The receiving card never writes those lines. Data is read only by a later launch than the one that waited.

**Trace mode and threaded mode.** In tg96 the h1 runs (prompt read one token at a time) died during the prompt.
Prompt steps run on the card threads even with `OWN_TRACE` (`OWN_TP_THREADS=1`). The h5 / h16 / h64 / h256 runs
died in the first traced step, which runs in the serial trace mode. So both modes failed the same way. In k7-2,
in both modes every card submits its exchange launch (which raises the K7 flags without waiting for anyone first)
before any card submits the launch that waits for them. The only host waits between them wait on a card's own
queue for earlier work. Neither mode can block on a K7 flag that was not yet submitted (details below).

**The bits stay the same.** Unchanged from k7-1. The proven check (`SkDotsFF<8>::check`) decides, row by row,
whether the fast sum rounds to the same float as production. A row that fails is recomputed the production way.
`HcPostPreK7` runs `HcPostPreP`'s own work-groups unchanged, so the new streams and the norm input are
production's bits.

**Off by default.** With `OWN_K7=0` or unset nothing changes, launch for launch.

## One-card bench (card 4)

`out/run-final2-c4.txt` (2026-11-11 13:37, card 4, `bench_k7_2` from `engine2`): **PASS, 0 mismatches.** The
second seed was dropped because the cards went to tp97 / tg97.

| check | result |
|---|---|
| real mixes from `runs/ab1/base.trc` (231 sets = steps 1-3 x the 77 mixes K7 covers) | 0 mismatches; new streams, norm output and finish outputs equal the trace |
| synthetic sets (ties, near-ties, cancelling rows, inf / NaN / subnormal / huge / zero / -0.0 / underflow) | 63 sets, 0 mismatches |
| `HcPostPreK7`'s new streams and x against `HcPostPreP` (every receiver, every set) | the same bits |
| every slot word (incl. the copied local flags), every h flag and K7 flag, slot pad words never written | all as expected |
| forced fallbacks | 882 launches, all production's partials |
| rows outside the proof's bound | 0 (largest 4.3e-15 E_up) |
| time-out path of the new wait | poison word set, error word = 1 + the peer, `HcPostPreP`'s outputs still production's |

Times (us per launch, cold caches, median of 31):

| launch | production | k7-2 | change |
|---|---|---|---|
| exchange: `XchgP` push / `XchgPK7` (+ 25 partial rows, local wait, copy, K7 flags) | 1.77 | 4.48 | +2.7 (sender, normally hidden in its h wait) |
| `HcPostPreP` / `HcPostPreK7` (+ the K7 flag wait, flags already up) | 1.15 | 1.35 | +0.2 |
| `SkNormDotsW<8>` / `SkNormK7` | 6.25 | 4.17 | -2.1 |
| `SkNormW<5120,16>` (the norm alone, the floor) | 2.40 | | |
| `SkNormK7` with one row falling back | | 12.92 | |

`SkNormK7` is 0.8 us slower than k7-1's 3.3. That was the price of k7-1's cache-line prefetch while it polled, which is
exactly what had to go. Both kernels: 128 registers, only predicate-flag spills, the same fence / flag instructions
as production `XchgP` (ISA in `isa2/`). A variant that prefetches the slots inside `SkNormK7` (`engine2pf/`, safe
there) is built but not timed.

## What the gate must cover (k7-2)

The same as for k7-1 (below), plus:

- every `OWN_K7` trace run of tg96 again: h1k7 / h1k71 / h1k72 / h5k7 / h16k7 / h64k7 / h256k7 / h1attk7 / h5all.
  Each must give a byte-identical trace and the same 40 ids, with no "timed out" line.
- gprof per plain step with `OWN_K7=3`: `XchgPK7` 77, `HcPostPreK7<ActF32>` 77, `SkNormK7` 77; and 77 fewer
  `XchgP`, `HcPostPreP<ActF32>` and `SkNormDotsW<8u>`.
- speed A/B `OWN_K7=0` vs `3` (plain, interleaved). With `OWN_TIMELINE`: `HcPostPreK7` should not be much longer
  than `HcPostPreP` (the extra wait hides behind its 80 work-groups), and `SkNormK7` about 3 us against 6.7.

## Why neither mode can wait on a K7 flag that is not submitted

- A card's K7 flags are raised inside its `XchgPK7` launch (case 2 for site 1, case 4 for site 2), after only the
  launch's own work: the h push, its own 25 local rows, the copy. It does not wait for any other card first.
- The wait for them is in `HcPostPreK7`: case 3 (site 1) and case 5 (site 2), later in the same layer.
- Serial trace mode (`tp_step_serial`) submits a phase for all cards before the next phase. So every card's
  case-2 / case-4 launch is queued before any card's case-3 / case-5 launch. The trace copies after a phase wait
  only on card 0's queue, after the whole phase is submitted.
- Threaded mode: a card thread blocks only on its own queue (`sync_rows` / `sync_cidx` in case 1, the lead's
  host top-k, the head) or on the lead's `tp_mark`. All of these come before that card's own case 2 of the same
  layer and depend only on launches of earlier phases. A card blocked in layer L's case 1 has already submitted
  its layer L - 1 case-4 launch, the only K7 flags anyone waits on at that point.

## Expected gain per step

Per mix, one-card numbers: the receiving card saves 2.1 us in `SkNormK7` and pays 0.2 us in `HcPostPreK7`: **1.9 us
per mix, x 77 mixes = 0.145 ms per step** (the engine ran ~10 % slower than the bench in tg89, so 0.15-0.16 ms).

The sender's +2.7 us is the open question. It is free while a card would wait at least 2.7 us for its peers' h rows
anyway: xw92 shows 4.7-7 us of waiting per card in each output-b and ffn-rows exchange, even on the card that
arrives last most often. The K7 flags leave the sender ~2.7 us after its h flags; the receiving cards need them
~2.4 us after the h flags (one launch gap + `HcPostPreK7`), so about 0.3-0.5 us of that can show up in
`HcPostPreK7` behind the last card.

**Expected: about 0.1-0.15 ms per step, 1-1.5 % (99 -> about 100-100.5 tok/s plain).** If one card is the
last to arrive at nearly every exchange and waits under 2.7 us, its +2.7 us lands on the critical path. Then K7
gains nothing or loses up to ~0.06 ms per step. OWN_TIMELINE on that card tells which case it is.

Risks to watch in tg97:

- **Any "exchange timed out" with `OWN_K7`**: the transport still has a cross-card hole. Note the error word's
  card. The new wait is `HcPostPreK7`'s; `XchgPK7`'s local wait reports the card itself (1 + its own index).
- **A trace that differs without a time-out**: a stale slot read. Look at the first differing record; K7 shows up
  first in `ffn_mix_pre` (site 1) or the next layer's `attn_mix_pre` (site 2).
- `OWN_K7: the partials' slots read before HcPostPreK7's wait`: a site-condition mismatch. Should never happen.
- gprof per plain step with `OWN_K7=3`: `XchgPK7` 77, `HcPostPreK7<ActF32>` 77, `SkNormK7` 77.
- Arena: qb-off-1 / qb-off-2 flags (128..223) and K7 (256..1023) do not overlap. Checked on the tree with
  qb-off-2.

## What the patch changes

`/home/steve/dsv41-work/k7/k7-2.patch` goes on top of the repo tree of 2026-11-11 12:33 (ck-2, attn-a2, rux-1
and k7-1 applied; HEAD 8c9345226). `git apply --check` passed. It is applied and in tp97. The applied backend
and kernel files equal the benched ones. `k7-2b.patch` is a bench-only follow-up: in the timing loop, each
`XchgPK7` launch gets a new sequence number, so its local wait is real (the 4.48 us above already used it). Three
files:

- `kernels/sycl_v41_k7.hpp`:
  - New slot layout: six slots of 112 words (seven whole cache lines), and six K7 flags at word `928 + 16 d`, one
    line each. All inside the arena's flags block `[256, 1024)`.
  - `XchgPK7` work-group 0: `XchgP` push only, then a wait for the 25 local rows, the copy to every card, a fence,
    the K7 flags, then `XchgP`'s wait. The partial work-groups write only their own card's slot.
  - New `HcPostPreK7<A>`: `HcPostPreP`'s work-groups unchanged plus one work-group that waits for the K7 flags
    (`XchgP`'s wait code: poll, poison word, error word).
  - `SkNormK7`: no wait and no prefetch.
- `backend_sycl_v41.hpp`: `k7_post_pre()` launches `HcPostPreK7` at cases 3 and 5 when a K7 exchange for that
  site and layer ran. `k7_norm()` refuses to run unless that wait was queued. The `static_assert` now also
  requires whole-line slots and flags.
- `tools/bench/bench_k7.cpp`: the new layout and kernels. It also checks that `HcPostPreK7` writes `HcPostPreP`'s
  bits, that the pad words of a slot are never written, and the time-out path of the new wait.

---

# k7-1 (history; the transport part is replaced by k7-2)

The rest of this file is the k7-1 README. The bound, the check and the sites are unchanged in k7-2. The "Arena
use", the receiver's polling / prefetch description and the times of `XchgPK7` / `SkNormK7` are k7-1's.

### In plain words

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

### One-card bench (card 4, 2026-11-11, `out/run-final-c4.txt`, `out/run-seed2-c4.txt`)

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

### Expected gain per step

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

### What the patch changes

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

### Why the finish's outputs are the same bits (the six-way bound)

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

### What the gate must cover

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

### Not done (follow-ups)

- Check blocks of 2-6 tokens are not covered. There the mix's dot rows are already split across cards by tokens
  (`OWN_MT_DSPLIT`), and the h gather is a pull exchange from 3 tokens up. The block form needs its own design
  (per-token partials in the pull's slots).
- `OWN_XTAIL` (the exchange inside its producer) and `OWN_XWAIT` (wait clocks) turn K7 off.
- A row that falls back costs about 9 us (two rows at a time on 16 sub-groups). That is about 3 us more per
  fallback than today; it could be made faster later.

### Files

All in `/home/steve/dsv41-work/k7/`:

- `k7-1.patch`: the patch. `make_patch.sh` rebuilds and checks it. If the tree moves again,
  `tools/edit_backend.py` reapplies the backend / runner edits to a fresh tree.
- `engine/src/stage2/packet3/kernels/sycl_v41_k7.hpp`: the kernels and the proof.
- `bench_k7.cpp`, `build_bench.sh`, `run_bench.sh TAG CARD`, `out/`: the correctness and timing bench.
- `bench_k7v.cpp`, `build_v.sh`: diagnostic timing variants.
- `isa/`: ISA dumps, both kernels at 128 registers.
