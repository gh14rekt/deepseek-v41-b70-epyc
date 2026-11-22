# pcd-1: the stream mixes' dot rows in prompt blocks (prefill plan item C, plus C0)

Files (all in /home/steve/dsv41-work/pcd/):

- `pcd-1.patch`: apply from the engine dir with `patch -p1`. It dry-runs clean (no fuzz, no offsets) on the tree
  as of 2026-11-11 05:51, which has ws.patch and draft-head-1 in it. Base snapshot: `base2/` with checksums in
  `base2.md5`; patched copy: `work2/`.
- `check.sh syntax|bench|xtest`: copies the repo tree to `pcd/tree`, applies the patch there, then runs the syntax
  check or builds a bench. It follows the card-share rules (no six.active, no other icpx, at least 6 GiB free).
- `run_bench.sh TAG`: runs the one-card bench (card 1 by default) under a lock file.
- `run_xtest.sh`: the six-card exchange test. **Main thread only.**
- `build-tpc1.sh`: builds the engine (repo snapshot + patch) into `own_run_v41_tpc1`. **Main thread.**
- `gate-pcd1.sh`: draft gate in the style of tg90.sh. **Main thread.**

**Status: written and desk-checked, but not compiled.** The tp90 build was running and then tg90 created
six.active, so the rules left no compile window. Before anything else, run `check.sh syntax` and then
`check.sh bench` + `run_bench.sh t1` in the next window.

## Does it still pay? (numbers as of today)

The baseline moved while I worked. tg90's 3K traces on tp90 (r4 expert kernels; trace-mode settings) read the
document at:

| setting | tok/s | total | per block |
|---|---|---|---|
| blocks of 64 | 360 | 9.27 s | about 178 ms (52 blocks) |
| blocks of 64 + OWN_MT_WS | 416 | 8.07 s | about 155 ms |
| blocks of 256 | 347 | 9.62 s (incl. a 0.79 s first step) | about 680 ms (13 blocks) |

The task's figure was 339 tok/s (tp89).

There are two stream mixes per layer: attention and FFN. Each one computes 25 dot rows x 8 segments, giving 200
double partials per token, on every card. Production config: OWN_MT_RIDE=1. The attention mix's rows ride in q_a's
launch. The router is unpacked F32, so the FFN mix's rows run as their own rows launch just before it.

Measured cost of the rows (bench_dense_ws, cold, Q8_0 q_a 1280x5120, `pa/table_prompt3.txt`):

| block | q_a alone | q_a + dot rows | the rows' share | per token |
|---|---|---|---|---|
| 16 (engine G4) | 62.1 us | 106.0 us | +43.9 us | 2.7 us |
| 32 | 101.4 | 216.8 | +115.4 | 3.6 |
| 64 | 208.5 | 539.4 | **+330.9** | 5.2 |
| 64, OWN_MT_WS best forms | 135.4 | 372.7 | +237.3 | 3.7 |

Estimate per 64-block, 40 layers: (~330 attention + ~250-330 FFN, the FFN launch not measured alone) x 40 =
**about 23-26 ms of 178 ms (13-15 %)**. With OWN_MT_WS it is about 19-23 ms of 155 ms (12-15 %). The rows are FP64
chains. B70 FP64 is about 1/11 of FP32 (calib fp64_lanes 1.44), and the launches run at about 22 % of FP64 peak, so
they are latency bound.

At 256 tokens the cost scales with tokens: about 1.3 ms per mix, roughly 100 ms per block of about 680 ms (about
14 %).

So yes, it still pays, and more than at 339 tok/s: the rest of the block got faster and the dot rows did not. They
are the largest replicated piece of a prompt block that is left.

## Design

### C, OWN_MT_DSPLIT=1: split the dot rows across cards by token

In blocks of at least OWN_MT_DSPLIT_MIN tokens (default 16):

1. **Token split.** Card d computes the dot rows of tokens [t0[d], t1[d]) only, using exactly the production
   rider type (`TokRows<HcDotsRows<5120, 8>>`). The streams and partials pointers start at the share's first token
   and m = the share size. The rows write into a new arena region: `xdsA` for the attention mix, `xdsF` for the
   FFN mix, MTA tokens x 200 doubles each, about 0.85 MB per card. This needs OWN_MT_DSPLIT at startup, because
   the arena is sized before the tp setup (`o.mt_dsplit`).
   - Why by token and not by partial row: it reuses the production rider and finish types. The patch adds **no new
     dense_m / gemv_m instantiations**. The only new kernels are XchgPull2's two launch forms and SkDotsWM<4/8>.
2. **Where the shares ride.** The shares sit where the full rows sat:
   - attention: q_a's launch (or kvpair's, or the norm's launch with RIDE=0)
   - FFN: the router's rows launch (or the norm's)
3. **Gathering the shares.** They ride the output-a pull and the expert-act pull as a second region of the same
   exchange. `ops41sycl::XchgPull2` runs XchgPull unchanged (publish, wait, acquire, region 1 copy) and then copies
   region 2 with `copy_seq`: every peer's tokens, 400 floats per token, one slot. `xchg()` gets one line:
   `if (xr2[c].on) return xchg_pull2(...)`. `ds_arm()` sets xr2 right before oa_m / the act xchg_m, and xchg clears
   it. Peer pointers are direct kernel arguments only: the `XPullK128x2` functor fields, or the lambda captures.
   XchgPull2 holds scalars only.
   - Region safety is the same as region 1. A card rewrites its share rows only in the next layer, and it gets
     there only after waiting on later exchanges that every peer publishes after finishing its read. Each card's
     other rows are written only by its own pull.
4. **The finishes run on every card from the gathered partials.** They are production's HcFinishRows; only the
   partials pointer changes (`fmix`).
   - attention: after the output-a pull, riding in output-b's launch
   - FFN: after the act pull, riding in shared-down's launch
   - OWN_MT_DSPLIT_FIN: 1 = ride, 0 = own launches, 2 (default) = ride unless OWN_MT_WS. With WS, a rider makes
     dense_m look up WS_DOTS, and there are no WS_DOTS entries for 8,192 or 2,304 columns, so riding would lose
     the WS forms there.
   - Because of this, the attention finish leaves the q_a/kv norms launch (and q_b's with FIN_QB), and the FFN
     finish leaves route_shared_m's launch (`with_fin = false`).
5. **Split weights.** These are integers, and ds_split computes the same values on every card from M, the layout
   and the options.
   - Attention default: weight 4 on the cards with fewer heads than the most, 1 on the others. In blocks of 16 or
     more tokens the layout is 12,12,12,12,8,8, so the **8-head cards are 4 and 5**. (The "16 heads on cards 2 and
     5" layout is the one-token layout, used only for blocks under OWN_TP_HEADS_MIN.)
   - Why 4: the 8-head cards finish attention about 150-300 us earlier at 64 tokens (q_b 6144 vs 4096 rows, the
     attention itself, o_a 1024 vs 512 rows). Their larger share, 22 of 64 tokens or about 110 us, fits into that
     wait.
   - FFN: weight 1 everywhere (the expert work before the act pull is balanced).
   - Overrides: OWN_MT_DSPLIT_WA / _WF = "w0,...,w5". A share can be zero; an empty router-side share launches
     nothing.
6. **When it runs.** Only when both pulls are XchgPull exchanges (use_pull, the same on every card). If an
   OWN_XWAIT record is armed, it throws instead of hanging.

### C0, OWN_MT_SKDOTS=8 (or 4): use the one-token fast dot rows in blocks too

`SkDotsWM<K>` gives one work-group per (token, row) and runs `SkDotsFF<K>::run`. That is the same per-row code as
the one-token SkNormDotsW, which has been the default there since tg89. It is its own launch: right after the
pre-norm for the attention mix, and right after the FFN norm for the FFN mix. q_a and the router then run without
the rider.

- It works alone, writing all tokens into the token buffers, with the finish in its production place.
- It also works together with DSPLIT, writing this card's tokens into the arena.
- OWN_MT_SKDOTS_MIN defaults to 16.

I added it because the numbers show the rows are slow, not just duplicated. The float-float form runs on the FP32
pipe: an estimated 31-47 us for 64 tokens' rows against about 330 us now. That estimate is from the FLOP model;
bench_dsplit measures it.

### D (replicated q_a / kv / router / compressor / indexer rows split by card): analysis only, not in this patch

| case | 64-block saving | why |
|---|---|---|
| without WS | about 8-10 ms (4.5-5.5 %) | q_a 208.5 + kv 86.7 us at 64 tokens; splitting saves 5/6 of that, minus one more pull per layer before the q_a/kv norms (1,792 floats per token, about 25-35 us). That is about 210 us/layer x 40 = 8.4 ms, plus a little from the router and the compressor / indexer rows on compressed layers. |
| with OWN_MT_WS | about 5 ms (3 %) | q_a 135 + kv 62 us at 64 tokens |

D is invasive:

- a third pull per layer
- every reader of qa/kv moves to arena pointers
- token strides change at the norm / StatePack / publish call sites
- it touches dense_m/gemv_m row ranges, which is helper A's area

Recommendation: gate C/C0 first, then do D with the decode-once patch in.

## Expected speed

These are estimates from the table above plus the FLOP model; bench_dsplit and the gate replace them with
measurements. Per-block time is on the critical path, 3K document, tp90 baselines from tg90.

| setting | 64-block | 3K tok/s at 64 | 64 + WS: block | tok/s | 256-block | tok/s at 256 |
|---|---|---|---|---|---|---|
| today (switches off) | 178 ms | 360 | 155 ms | 416 | ~680 ms | 347 |
| C: OWN_MT_DSPLIT=1 | 155-161 ms | **397-412 (+10-14 %)** | 138-139 ms (finishes in own launches) | ~460 (+10 %) | ~595 ms | ~390 (+12 %) |
| C0: OWN_MT_SKDOTS=8 | 155-159 ms | 400-412 | ~139 ms | ~460 | ~592 ms | ~393 |
| C + C0 | ~154 ms | **~415 (+15 %)** | ~137 ms | **~466 (+12 %)** | ~584 ms | ~400 (+15 %) |

**C at 64, per layer critical path.**

- Before: about 630 us of dot rows.
- After:
  - the 12-head card's attention share, 5 tokens, about 14 us in q_a's launch
  - the FFN share of 10-11 tokens, about 30-57 us
  - XchgPull2's extra copy, about 4 us per pull: 5/6 x 64 x 400 floats = 85 KB per card
  - the riding finishes, about 2 x 2 us
- Total after: about 60-80 us. Saving: about 550-570 us x 40 = 22-23 ms per block.
- If the finishes run as their own launches (FIN=0, or auto with WS), add about 0.7 ms per block.
- With OWN_MT_WS the starting point is lower (attention +237 us), so the gain is about 2-3 ms smaller.

**C at 256.**

- Before: about 2.5 ms of dot rows per layer.
- After:
  - attention share of 21 tokens, about 110 us
  - FFN share of 43 tokens, about 220 us
  - pulls about 2 x 17 us
- Total after: about 370 us per layer. Saving: about 2.1 ms per layer, about 85 ms per block, which is about
  1.1 s of the 9.62 s read.

**C0.** Its own launch costs about 40 us per mix at 64 tokens (about 125-190 us at 256) instead of the riding rows.
If SkDotsWM measures slower than estimated, for example 80 us at 64, C0 drops to about +11 %.

**C + C0.** Each card's SkDots share costs about 5-10 us, so C adds only about 1-2 ms per 64-block on top of C0.
**If the bench confirms SkDotsWM, C0 is the cheaper half: no exchange change, and about 90 % of the gain.**

## Bit-identity argument

- **Partials (C).** Every partial is HcMixDotsP::row (via HcDotsRows) for the same (token, row, segment), on the
  same token's streams and the same fn rows. Every card holds the same streams: they are rebuilt from the
  exchanged rows on every card, and the existing engine already relies on that. Only the card that runs the row
  changes, plus the base pointers and the token count of the launch it rides in. RowsPair dispatches each row to
  the same function wherever it sits, and per-row results do not depend on the work-group or sub-group (pure
  per-row code, -fp-model=precise, -ffp-contract=off). So the gathered region holds bit for bit what the full
  launch wrote into the token buffers.
- **Exchange.** XchgPull2 is pure 16-byte copies, made after the same flags and fences as region 1.
- **Finish.** It is the same HcFinishRows code reading the same values, on every card, and it still runs before its
  first consumer: phase 3's HcPostPrePM for the attention mix, phase 5 for the FFN mix.
- **Moved launches.** The production q_b, o_b, shared down and shared gate/up rows keep their dense forms. A rider
  only skips dense_m's TGW_ROWS branch (fride checks for that) and the WS lookup's KIND (all WS forms give the same
  sums).
- **C0.** SkDotsFF's partials differ: T and seven zeros. But its check gives float(T) equal to float(production sum)
  for the 24 mix rows, and the same float rsqrt for row 24. Those are exactly the two roundings HcMixFinishSG
  applies (`float(t) * rsqrt`, with `t = d[8r] + 0 + ... + 0 = T`). Where the check fails, the row writes the
  production partials. This is the argument accepted for the one-token path (tg89); blocks use the same finish code.
- **Off.** With every switch off (the defaults), the code paths are the old ones:
  - `dsp` = `skd` = false
  - `dmix` returns the old `dots()`
  - `route_shared_m`'s new argument defaults to true
  - `xr2` is never armed
  - the arena does not grow

## What the gate must test (gate-pcd1.sh)

0. **xchg_pull2_test, six cards, 2,000 iterations** (`check.sh xtest`, then `run_xtest.sh` or gate step 0).
   - Both regions right on every card under changing data, at the output-a shape (8192 x M, head layout bounds)
     and the expert-act shape (2304 x 7M), M = 16/64/256.
   - Lambda and 128-register forms, no timeouts.
   - Prints XchgPull vs XchgPull2 time.
1. **One-card bench_dsplit** (`check.sh bench`, `run_bench.sh`), which a helper may run on card 1. All "bitwise":
   - token-share union = full launch for the attention / FFN / zero-share splits
   - finish from the region = production finish (forms 1 and 0)
   - SkDotsWM<8>/<4> finished = production finish (with fallback counts)
   - SkDots shares = full launch
   - plus the timings that replace the estimates above
2. **Prompt-1 traces + 40 ids against runs/ab1**:
   - switches off at 5 and 64 (proves "off = as before")
   - DSPLIT at blocks 16 / 33 / 64 / 256, and at 5 / 16 with MIN=2 (zero shares and the one-token layout)
   - FIN=0 / FIN=1, with KVPAIR + FIN_QB, with RIDE=0, uneven weights WA=0,0,0,0,1,1 WF=1,0,0,0,0,1
   - with WS (auto, so own-launch finishes, and FIN=1)
   - SKDOTS 8 at 16 / 64 / 256, SKDOTS 4, SKDOTS with RIDE=0 and MIN=2
   - DSPLIT + SKDOTS at 64 / 256 / 5 (MIN=2), and everything on with WS + MS
3. **3K traces + 40 ids against gm64's tp84 trace:** DSPLIT, SKDOTS, both, both + WS + MS, at 64 and 256.
4. **3K read, 256 answers, alternated twice, ANSWER256_SAME against e52:**
   - at 64: off / DSPLIT / SKDOTS / both / WS+MS / WS+MS+DSPLIT / WS+MS+both
   - at 256: off / DSPLIT / both
   - The "prompt:" lines give the speeds to compare with the table above.
5. **Guessing (code, analysis; BEST + CK):**
   - SAME AS the plain answers
   - guess counts equal to the switches-off run
   - with the switches for prompt blocks only, and with MIN=2 so the checks' 2-6-token blocks use them too (zero
     shares again)
6. **OWN_GPROF=2 profiles of the 3K read at 64 on card 2 (12 heads) and card 4 (8 heads):** off / DSPLIT /
   DSPLIT + SKDOTS. Check the q_a launch, the FFN rows launch, SkDotsWM and XchgPull2 against XchgPull.

Note on trace strength: the decode traces see prompt tokens only through their bf16 KV rows. A one-ulp slip in a
prompt token's mix could hide there, so the bench's direct bitwise checks on the finish outputs are the strong
test for C and C0, and the traces and answers are the system test.

## Overlap with helper A (the decode-once patch: dense_m / route_shared_m / gemv_m)

- **dense_m, gemv_m, gemv_pair_m:** untouched. The patch only calls them:
  - with the same rider type as before (`TokRows<HcDotsRows>`, smaller m)
  - with the finish rider type that FIN_QB already uses (`TokRows<HcFinishRows>`), on output-b and shared down,
    so there are no new instantiations
  - If helper A changes how a rider steers the form choice (the WS KIND, the TGW branch), FIN=2's auto rule
    ("ride unless OWN_MT_WS") and `fride` should follow.
- **route_shared_m:** 3 lines.
  - a new last parameter `bool with_fin = true`
  - `const FR fin` becomes non-const
  - `if (!with_fin) fin.m = 0;`

  If helper A rewrites this function, keep a way to launch it without the finish rows.
- **Members and options:** members sit before the ckpath-1 block and next to `xoaM`, and option parsing sits after
  OWN_MT_RFUSE, to keep away from other patches' insertion points. The first base had to be redone because
  draft-head-1 landed at 05:51.
