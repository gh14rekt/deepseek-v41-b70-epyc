dride-1.patch: the stream mix's split finishes ride output-b's and shared down's launches (checks of 4-6 tokens)
===================================================================================================================
2026-11-11, helper (card 4 only). Patch: /home/steve/dsv41-work/dride/dride-1.patch, against the repo's working tree
(HEAD 422a8434b, tp97 committed in b145d1a44, clean; git apply --check ok). Generator: dride/mkpatch.py (python3 -I).
Files: kernels/sycl_v41.hpp, backend/backend_sycl_v41_mt.inc (fride), planning/dsv41-fixtures/own_run_v41.cpp
(switch parsing). Bench: dride/bench/bench_dride.cpp (build.sh, run.sh, wait_quiet.sh), logs dride/bench/dride-*.log,
summary tool dride/tools/summ.py. The patched runner passes icpx -fsyntax-only with the engine's flags (dride/rtree:
the repo's engine tree with the three patched files; syntax.sh, exit 0). Not built as a full engine binary here.

In plain words
--------------
In a guessing check of 4, 5 or 6 tokens, every layer today runs two small "finish" launches on their own (the
stream mix's split finishes, about 8 us each in the engine, 80 per check, ~0.65-0.67 ms). This patch runs each
finish as the first rows of the big launch that follows it (output-b after the attention, shared down after the
FFN), and keeps the big matrix in exactly the kernel form it uses today. Nothing about the numbers changes: the
bench compared every launch bit for bit with today's launches (0 differences, random and real weights) and the
kernel code and inputs are the same.
  * Bench saving: 0.56-0.58 ms per 4-token check, 0.59-0.72 ms per 5-token check, 0.59-0.74 ms per 6-token check
    (two estimates, below). That is about 1 % of the code run's round time and 1.5 % of the analysis run's
    (0.15-0.16 / 0.26-0.31 ms per round on average; ~139 -> ~140.6 and ~154 -> ~156.5 tok/s on tg96b's numbers).
  * The existing switch OWN_MT_DSPLIT_FIN=1 already lets the finishes ride, but then the big matrices fall to
    slower generic kernels; by the same bench it saves 0.33-0.50 ms per check, so this patch is ~0.12-0.26 ms per
    check better. (The six-card gate tg97c measured DSPLIT_FIN=1 at 0.39-0.62 ms per 4-token check, 0.10-0.18 per
    5-token and 0.54-0.55 per 6-token: close to the bench at 4 and 6 tokens, below it at 5, so the patch's 5-token
    figure may also come in lower.) Off by default: OWN_MT_DRIDE=1 turns it on.

Switch (opt-in, default off)
----------------------------
  OWN_MT_DRIDE=1          checks of 4, 5 and 6 tokens (mask 0x1c)
  OWN_MT_DRIDE=n (n != 1) the sizes M = 2 .. 6 whose bit M - 2 is set (0x.. accepted)
  OWN_MT_DRIDE_MS="4,6"   those sizes
  ops41sycl::g_ws_dride_mask / ws_dride_on(mt). Acts under OWN_MT_WS (the default): with OWN_MT_DSPLIT_FIN=2 (the
  default) fride now lets the finishes ride where the form is kept; with OWN_MT_DSPLIT_FIN=1 (riders everywhere) the
  riders at those sizes find the new WS_DOTS entries and keep the WS forms too; OWN_MT_DSPLIT_FIN=0 or OWN_MT_WS=0:
  nothing changes. Off: every launch exactly as today (the new WsTab entries return 0 and fride is unchanged).

What changes
------------
  * kernels/sycl_v41.hpp: WsTab<8, 8192, WS_DOTS>, WsTab<6, 8192, WS_DOTS> (output-b, Q8_0 / Q6_K),
    WsTab<8, 2304, WS_DOTS>, WsTab<5, 2304, WS_DOTS> (shared down, Q8_0 / Q5_K). WS_DOTS is the table dense_m looks up
    whenever a launch carries a rider. Under OWN_MT_DRIDE each entry returns WS_PLAIN's own pick for the same rows
    and size (WsTab<fmt, cols, WS_PLAIN>::pick(rows, mt); the forms list is WS_PLAIN's, in the same order), so the
    rider never changes the matrix's form; outside the switch's sizes 0 (as today). ws_ride_keeps<DK>(rows, mt): true
    when WS_DOTS picks a form, or WS_PLAIN picks none (then the plain and
    the rider launch both take the engine's DenseRowsG form: dense_m's rules past the table differ with a rider only
    in OWN_MT_TGW_ROWS, which fride already checks).
  * backend_sycl_v41_mt.inc, tpm_layer's fride(wn): as before, plus, with OWN_MT_DSPLIT_FIN=2 under OWN_MT_WS and
    ws_dride_on(M): ride when ws_ride_keeps holds for the matrix's kernel and rows on this card (dense_kernel). So the
    finish rides only where the matrix keeps the form it has without the rider. q_b's lesson (a rider sending a matrix
    to G R4: 46.7 against 32.0 us) cannot repeat here: the form is the same by construction, and the bench shows it.
  * own_run_v41.cpp: the switch.

Forms each matrix gets (pace cards, 864 rows; light cards 848: the same picks, WsTab rows 768-1024)
  (OWN_MT_CK's default mask 0x1f; T = tokens per group, R = rows per sub-group, X2 / PF = the WsF step and load variants)
                               4 tokens                 5 tokens                  6 tokens
  Q8_0 output-b (layers 0-26)  C2R1P5 (T2 R1 X2 PF5)    C3R2P15 (T3 R2 X2 PF15)   C3R2P15
  Q6_K output-b (27-39)        none: engine G2 *        K5R2 (T5 R2)              K3R2 (T3 R2)
  Q8_0 shared down (0-26)      C2R2P5 (T2 R2 X2 PF5)    C2R2P5                    C2R2P5
  Q5_K shared down (27-39)     K2R1 (T2 R1)             D3R2P15 (T3 R2 PF15)      D3R2P15
  * DenseRowsG<GemvQ6KP<32>, 2>: WS_PLAIN has no form here, and the rider launch takes the same engine form.
  Without the patch, with a rider (OWN_MT_DSPLIT_FIN=1): every one of these falls to the engine's DenseRowsG<K, G>,
  G2 at 4 tokens and G3 at 5 and 6 (no WS_DOTS entry). With the patch: the table above, rider or not. The bench
  prints both picks for every shape and size: plain pick == dride pick and ws_ride_keeps = 1 in all 12 cases.
  These two launches are the only riders on these (format, columns) tables: fmix is the only rider ever passed to
  attn_output_b / ffn_down_shexp (the other riders ride q_a, q_b and gate_inp, 5,120 / 1,280 columns), the draft
  path launches them without riders, and the mask only covers M = 2 .. 6 (DSPLIT starts at 4).

The bit-for-bit argument
------------------------
Today (DSPLIT, 4-6 tokens): ... -> XchgPull2 (output-a + the attention mix's partials) -> RowsP<TokRows<HcFinishRows>>
(the finish, M rows) -> output-b rows -> ... ; ... -> XchgPull2 (expert act + the FFN mix's partials) -> routed down ->
RowsP<TokRows<HcFinishRows>> -> shared down -> ... With dride the finish's M rows are the first rows of the matrix's
launch: RowsP<RowsPair<TokRows<HcFinishRows>, D>>, D the matrix's rows type. Every output keeps its bits:
  1. The matrix rows. D is the same type as in the plain launch: WS_DOTS's pick is WS_PLAIN's for the same rows and
     size, by construction, or both take the engine's DenseRowsG<K, G> (the bench prints both picks; they agree on
     every shape and size). RowsPair hands position r >= M to D::row(r - M): the same rows, token groups,
     loads, per-lane chains and sub-group tree as alone. All WS forms already sum each (row, token) exactly as the
     one-token rows (the WS proof; the bench re-checks every launch against GemvQ8P / GemvQ6KP / GemvQ5KP run one token
     at a time). The build flags (-fp-model=precise -ffp-contract=off) forbid reassociation and contraction, so a
     different kernel around the same code cannot change a sum; GRF mode and occupancy change timing only.
  2. The finish rows. HcFinishRows::row is HcMixFinishSG::run on one sub-group per token, sub-group operations only
     (no SLM, no barrier, no work-group size dependence), reading the partials (XchgPull2's second region, complete:
     the in-order queue starts the matrix launch after the pull, as it started the lone finish), the mix's scale /
     base weights, writing pre / post / comb of its token. The same code on the same inputs; the bench compares
     pre / post / comb of every rider launch with the lone launch's, all 24 floats per token, bit for bit.
  3. No new hazards. The finish writes b.pre_* / post_* / comb_*, which nothing reads before phase 3's HcPostPrePM
     (attention mix) or phase 5's (FFN mix), both after the launch and the exchange that follows it; output-b reads
     the arena's output-a rows and writes its xobM slice, shared down reads b.act's shared rows and writes b.shd: no
     buffer is shared between the two parts of the launch. The order of the finish against every other launch is
     unchanged (it ran right before the matrix; now it runs inside it).
  This is the code path OWN_MT_DSPLIT_FIN=1 (and OWN_MT_WS=0's default) already runs (gemv_m with the fmix rider);
  dride only lets it run under OWN_MT_WS where the form is kept.

The one-card bench (card 4, 0000:a3:00.0; bench/dride-t1.log, bench/dride-l848.log)
------------------------------------------------------------------------------------
bench_dride.cpp builds the launches the engine builds (RowsP over the rows type, the finish as TokRows<HcFinishRows>
with the engine's strides, the finish alone in one sub-group per work-group as OWN_MT_RWG=128 gives, the rider launch
as RowsP<RowsPair<TokRows<HcFinishRows>, D>>), at 4, 5 and 6 tokens, for the four matrices (output-b: 8,192 columns,
x stride 8,192; shared down: 2,304 columns, x stride 7 x 2,304; y stride 5,120). Every launch is checked bit for bit:
the matrix rows against one-token GemvQ8P / GemvQ6KP / GemvQ5KP references, with no stray writes outside the rows; the
finish's pre / post / comb (24 floats per token) against the lone finish launch. Once with random rows and inputs,
once with real GGUF rows (blk.3 for Q8_0, blk.30 for Q6_K / Q5_K; the pace card's 864 rows). Timing (864 rows,
pace cards 2 and 5): SEQ=128 launches back to back over copies of the weights (18-64 copies, >= 128 MB in all, so
the weights are cold in L2 as in the engine), the median per launch over 41 repeats ("seq") and the wall time per
layer of the whole sequence ("span"). "Today" is the
sequence lone finish, then the plain launch; "cost" is the rider launch minus the plain launch alone.

Result: PASS, 0 of 784 launches differ (864 rows: 286 random + 166 real; 848 rows, the light cards: 166 random + 166
real, bitwise only), kernel journal clean both times; plain pick == dride pick, ws_ride_keeps 1, at both row counts.
us; span = per layer; the patch's span is two runs of the same kernel (the plain pick + the finish, and the same
through the new WS_DOTS table), so the spread is the bench's noise.
  matrix (layers)        M   | today: lone fin + plain  span   | patch     cost   span        | FIN=1 form span  
  Q8_0 output-b (27)     4   |  6.98 + 17.92              25.62 |  16.36   +0.53  16.58-17.40 | G2   18.65  18.83
                         5   |  7.08 + 22.50              31.44 |  19.79   +0.00  19.94-20.79 | G3   21.25  21.42
                         6   |  7.40 + 22.81              32.11 |  20.00   -0.31  20.07-21.41 | G3   21.35  21.47
  Q6_K output-b (13)     4   |  6.46 + 21.98              28.98 |  19.58   -0.11  19.68       | G2   19.58  19.68
                         5   |  6.67 + 23.75              32.42 |  22.71   +0.11  22.95-22.97 | G3   30.62  30.72
                         6   |  6.77 + 25.42              34.58 |  23.75   +0.63  23.78-24.74 | G3   30.83  31.36
  Q8_0 shared down (27)  4   |  6.35 +  7.40              14.05 |   8.23   +1.46  8.34-8.48   | G2   10.94  11.03
                         5   |  6.35 +  8.96              15.69 |   9.69   +2.19  9.84-9.98   | G3   12.39  12.46
                         6   |  6.35 +  8.65              15.46 |   9.69   +2.19  9.84        | G3   12.29  12.42
  Q5_K shared down (13)  4   |  6.35 +  8.86              15.61 |  10.21   +2.61  10.28-10.40 | G2   11.15  11.28
                         5   |  6.67 + 10.62              19.29 |   8.96   +0.31  9.02-9.26   | G3   12.50  12.57
                         6   |  6.67 + 10.62              19.35 |   8.96   +0.31  9.04-9.07   | G3   12.29  12.63
  The finish alone costs 6.4-7.4 us in the bench (8.2-8.4 us in the engine's timelines). Riding costs -0.3 to +0.6 us
  on output-b, +1.5 to +2.2 on Q8_0 shared down, +2.6 on Q5_K shared down at 4 tokens and +0.3 at 5 and 6. With
  OWN_MT_DSPLIT_FIN=1's engine forms the riding launch costs +1.0 to +8.0 us more (Q6_K output-b at 5 and 6 tokens:
  G3 30.6-30.8 against the K5R2 / K3R2 forms' 22.7-23.8).
  Faster bitwise riders that would change the form (not taken; a later CK table question): Q5_K shared down K4R2 +
  finish 8.12 at 4 tokens (against 10.28-10.40) and K5R2 8.31 at 5 (9.02-9.26); Q8_0 output-b C3R1P5 (T3 R1 X2 PF5)
  19.1-19.2 at 5 and 6 (19.9-21.4), which is also faster alone there (a WS_PLAIN question). Together under ~0.06 ms
  per check.

Expected saving per check
-------------------------
Per check: 27 layers of Q8_0 output-b + Q8_0 shared down, 13 of Q6_K output-b + Q5_K shared down; 80 lone launches
gone. Two estimates (tools/summ.py):
  bench: today's span minus the patch's span, per layer, summed;
  engine: the timelines' lone finishes (ck2tok96/tables/kernels_pace_m3_m4_m5.txt: 669-671 us per 4-token check,
          653 per 5-token check, 6 taken as 5) minus 40 x the bench's rider cost per matrix kind.
  tokens   patch (bench | engine)     OWN_MT_DSPLIT_FIN=1 (bench | engine)
  4        0.563 | 0.583 ms           0.442 | 0.436 ms
  5        0.718 | 0.588 ms           0.467 | 0.327 ms
  6        0.739 | 0.590 ms           0.499 | 0.348 ms
So 0.56-0.74 ms per check of 4-6 tokens (ck2tok96's estimate was 0.36-0.66, central 0.55). The bench spans include
the gaps between launches as one card sees them; the engine estimate leaves out the 80 launch gaps that go away.
Per round (tg96b's round weights; checks of 4-6 tokens are 55 of 223 code rounds and 81 of 180 analysis rounds):
  code: 0.145-0.164 ms per round (0.9-1.0 % of 16.45 ms; 139.3 -> ~140.6 tok/s)
  analysis: 0.264-0.307 ms per round (1.4-1.7 % of 18.46 ms; 154.1 -> ~156.5 tok/s)
  (OWN_MT_DSPLIT_FIN=1 by the same arithmetic: 0.09-0.12 / 0.17-0.21 ms per round.)

Does OWN_MT_DSPLIT_FIN=1 do part of this already?
-------------------------------------------------
Partly, yes. OWN_MT_DSPLIT_FIN=1 already makes both finishes ride output-b's and shared down's launches (the same
RowsPair code path; this patch only lets it run under OWN_MT_WS), so it removes the same 80 lone launches. But with a
rider and no WS_DOTS entry, dense_m drops these matrices from their WS forms to the engine's DenseRowsG<K, G2 / G3>:
+1.0 to +8.0 us per launch in the bench (worst: Q6_K output-b at 5 and 6 tokens, 30.7 / 31.4 against 23.0 / 23.8
us per layer). Its bench saving is 0.44 / 0.33-0.47 / 0.35-0.50 ms per check at 4 / 5 / 6 tokens, against the
patch's 0.56-0.58 / 0.59-0.72 / 0.59-0.74: the patch is ~0.12-0.26 ms per check better. DSPLIT_FIN=1 also acts at
every block of 4 or more tokens (prompt blocks too, where the riders move the matrices to other forms); OWN_MT_DRIDE
acts at 4-6 tokens only and leaves every other block's launches as today.
tg97c measured DSPLIT_FIN=1 on tp97 (runs/tg97c): traces at prompt blocks 4 / 5 / 6 identical, all 12 guessing
runs SAME AS the plain run, dsf's guess logs the same as d97's (4 of 4); its README (round19-tg97) calls it neutral.
Check medians, ms, d97 -> dsf (two rounds each):
  code      3 guesses (4 tokens) 17.66 -> 17.28 (-0.39), 4 guesses 20.46 -> 20.28 (-0.18), 5 guesses 22.69 -> 22.15
            (-0.54)
  analysis  3 guesses 17.92 -> 17.30 (-0.62), 4 guesses 20.77 -> 20.68 (-0.10), 5 guesses 22.36 -> 21.81 (-0.55)
  tok/s: code 138.8 / 138.1 -> 140.0 / 139.5; analysis 152.5 / 152.6 -> 151.0 / 152.1 (dsf's analysis means carry
  outliers at 0 and 1 guesses, where neither switch acts: 10.92 / 13.43-13.98 ms means against 10.36-10.41 /
  13.07-13.20 medians). The 5-token checks gained less than the bench said (0.10-0.18 against 0.33-0.47 ms), so read
  the patch's 5-token figure with that in mind; at 4 and 6 tokens the gate and the bench agree.

Suggested gate arms
-------------------
As tg97c (tg97c.sh's G, TM, BEST and helpers; tp-next = a build with the patch):
  TM="OWN_TP=6 OWN_TP_THREADS=1 OWN_MT_TG=4 OWN_MT_TG_MAX=16 OWN_MT_TGM=1:1,2:1,3:3,4:2,5:3,6:3 $G"
  DR="OWN_MT_DRIDE=1"
1. prompt-1 traces (must be TRACE_IDENTICAL and IDS40_SAME, as h4dsf / h5dsf / h6dsf):
     "h4dr|$TM OWN_PROMPT_BLOCK=4 $DR"  "h5dr|$TM OWN_PROMPT_BLOCK=5 $DR"  "h6dr|$TM OWN_PROMPT_BLOCK=6 $DR"
   (tg97c's h5 used T5 = OWN_PROMPT_BLOCK=5 with OWN_MT_TGM up to 5:3 and no OWN_MT_TG / TG_MAX; either works.)
   Optional: "h5drf|$TM OWN_PROMPT_BLOCK=5 $DR OWN_MT_DSPLIT_FIN=1" (riders as dsf, but at 4-6 tokens they now find
   the WS_DOTS entries: the same launches as h5dr) and "h64dr|$TB OWN_PROMPT_BLOCK=64 $DR" (block 64: nothing
   changes; prompt time as without).
2. guessing, two rounds each, code and analysis: BEST (d97), BEST + $DR (dr), BEST + OWN_MT_DSPLIT_FIN=1 (dsf), each
   with OWN_SPEC_LOG and OWN_VERIFY_REF; glog dr against d97 (GLOG_SAME), SAME AS the plain run. Expect check medians
   at 3-5 guesses ~0.56-0.74 ms under d97 and ~0.1-0.25 under dsf; 0-2 guesses unchanged.
     sp ${n}_dr_$rd $n $BEST $DR; glog $D/${n}_dr_$rd-spec.txt $D/${n}_d97_$rd-spec.txt ${n}_dr_$rd
3. one timeline (as tl_ck3, checks 42-49) with $DR: no RowsP<TokRows<HcFinishRows>> launches left in checks of 4-6
   tokens; output-b's and shared down's launches named RowsP<RowsPair<TokRows<HcFinishRows>, DenseRowsWS<...>>>
   with the same WS parameters as without the switch (Q6_K output-b at 4 tokens: RowsPair<.., DenseRowsG<GemvQ6KP<32,
   ..>, 2>>); their time per launch should sit at the bench's cost (+0-2.6 us over the plain launch).
