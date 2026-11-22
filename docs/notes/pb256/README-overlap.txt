Overlap of a prompt block's exchanges with compute ("E"): plan, numbers, risks, the six-card check (2026-11-11)
======================================================================================================================
Helper, CPU only (nothing ran on a card, nothing in the repo touched). Arithmetic: tools/overlap_model.py ->
logs/overlap_model.txt. Six-card check: xov2_layer_test.cpp (build_xov2.sh -> bin/xov2_layer_test), gate_xov2.sh.

In plain words
--------------
* 22:55: tg102b found every 3K trace with OWN_PX=1 different (deterministic, PX_SERIAL too). Cause: my patch missed
  the fused router's own block base (route_shared_m, risk 11): half B's tokens got no FFN output. Fix px/px-1b.patch
  (for tp103). tg102b's PX speed (5.71 -> 5.28 s) is not valid: half B's expert launches ran on stale ids.
* Engine patch written (px-1, 2026-11-11 22:00): OWN_PX=1 reads each prompt block of 256 as two 128-token halves,
  with every card-to-card exchange of the layers on a second queue, each queued beside the other half's work.
  Off by default: unset, every launch is as before (the second queue is not even created). The patch applies to the
  current working tree (tp102 defaults, pace-1, DR slots) and passes the syntax check. The coordinator applied it
  (22:05); it is compiled into tp102 and tg102 runs its first arms. It needs six cards to run at all (blocks need
  OWN_TP > 1). On one card, the queue pattern it uses kept every value right (0 wrong in all guarded runs; the
  unguarded control does show wrong values, so the test can see a missing dependency). The extra queue steps cost
  under 2 us per exchange. The gate arms are in section 7. No place found where it cannot stay bit for bit or keep
  the exchange order.
* Six-card check done (21:19, by the coordinator): with the planned order, 16-group pulls in matched modes hid 91 % of
  the exchange time at 128-token halves (88-95 % per site), with 0 wrong values. That is above the 70 % go line, so
  the engine patch is worth writing: predicted ~0.62 s off a 3K read at blocks of 256 (5.65 -> ~5.0 s).
* Worth doing: about 0.6 s off a 3K read. With pb-1, reading in blocks of 256 tokens is predicted at ~5.65 s; reading
  each 256-token block as two 128-token halves, with half A's exchanges running while half B computes, gives ~5.0 s
  (range 4.99-5.08 if 85-95 % of each exchange hides; 0.26 s off if only half of it hides). That is above the 0.25 s bar.
* It needs a second queue per card. Only changing the launch order on today's queue hides nothing: that queue starts a
  launch only when the one before it has finished, so a reordered exchange still runs alone. Reordered on one queue,
  the halves cost ~0.18 s more than plain blocks of 256 (the same as reading in blocks of 128).
* The catch is the register mode. A card runs two launches side by side only if both were built for the same register
  count (measured on six cards: 74-95 % hidden in the same mode, 0 % across modes). With pb-1 every matrix kernel is a
  256-register build; attention, norms, the expert gate/up kernels are 128. Both builds of the exchange kernel are
  already in the binary. The plan picks, per exchange, the build and the moment it is queued, so that it lands beside
  a long stretch of the other half's work in its own mode. On card 2 each window is 1.2x to 6.6x the exchange.
* Best at blocks of 256. At 128 it saves ~0.36 s against 128 without it, but that is only ~0.2 s below plain 256.
  At 64 it is not worth it (it lands near plain 256 at best).
* No new flags, no waiting inside compute launches, no remote polling: the exchange kernels, their flags and their
  sequence numbers stay exactly as they are; they only move, in the same order, to the second queue.
* Before the engine patch (~700-900 lines, the largest change on the list), one ~1-minute six-card run decides it:
  bin/xov2_layer_test (section 6).
* Side finding (sent at 20:30): in tp100 the dense prompt module (img8) is back in scratch memory, so the old 6-bit
  forms are fast again (pb-1's 64-token 6-bit gain shrinks to ~0.1 s). It changes nothing here.

Six-card check result (coordinator's gate_xov2, 21:18-21:19, runs/xov2/summary.txt): PASS, go
----------------------------------------------------------------------------------------------------------------
  * 0 wrong values, 0 timeouts on every check line: E16 and T64 on two queues, T64 on one queue, 128- and 64-token
    halves, 60 / 30 layers each, regions reused with no alternation; kernel log clean.
  * DECISION line: half 128, two queues, designed modes, 16 groups: 7,781 us per layer against 7,651 compute only
    (exposed 130 us) -> 91.3 % of the pulls hidden. Half 64: 90.7 %.
  * Per site (E16, the others serial): X1 output-a 88.1 %, X2 output-b 91.5 %, X3 act 95.1 %, X4 FFN rows 91.4 %
    (half 64: 85.0 / 90.8 / 94.5 / 91.5 %).
  * What the design choices buy: same modes but 64 groups 64.9 %; today's pull form (128 registers, 64 groups) on the
    second queue only 44.1 %. Order change alone (one queue): compute + pulls, nothing hidden. A 16-group pull alone is
    18 % slower than a 64-group one (1,771 vs 1,502 us per layer in line), inside the 1.33x the windows allow.
  * With h = 0.87-0.95: E at 256 saves 0.59 / 0.62 / 0.66 s -> a 3K read of ~5.0 s against 5.65 s with pb-1 alone
    (logs/overlap_model_xov2.txt). Decision rule (>= 70 %): write the engine patch.
  * Still open (the engine gate): real kernels instead of busy loops (dense rows are memory / port bound, the busy loops
    ALU only), the pair swaps, the per-half engine state, skew between real cards.

1. What runs where today (one layer of a prompt block, card 2 = 12 heads, the pace card)
-----------------------------------------------------------------------------------------
Segments in tpm_layer's order, with the register mode of their kernels (tp100 binary, zeinfo_tp100.tsv; pb-1 forms
from bench dense3 and tp100), and the four pull exchanges between them (backend_sycl_v41_mt.inc 1237-1810):
  S1 post+pre 128 | norm + dots 128 | q_a, kv rows 256 | q/kv norms 128 | q_b rows 256 | rope 128 | (index layers:
     H16 rows 256 with pb-1, score / top-k 128)
  S2 attention: window append, score, softmax, output, ring commit - all 128
  S3 output-a rows 256 (12-head cards: pair swap XchgPair 128, whole-group rows, pair swap, split-group rows)
  X1 = XchgPull2: output-a rows + attention-mix partials (OWN_MT_DSPLIT)
  S4 attention-mix finish 128 | output-b rows 256
  X2 = XchgPull: output-b rows
  S5 post+pre 128 | norm + dots 128 | router (H16, 256 with pb-1) | route pick + shared gate/up 256 | grouping 128 |
     routed gate/up 128 (all three quant types) | SwiGLU 128
  X3 = XchgPull2: expert act + FFN-mix partials
  S6 routed down (by layer: IQ3_XXS / IQ2_XXS 256, IQ2_S / IQ2_XS / Q2_K 128) | FFN finish 128 | shared down 256 |
     combine 128
  X4 = XchgPull: FFN rows (same region as output-b)
  S7 post (+ next layer's pre) 128
The pulls today: XPullK128 / XPullK128x2 (128 registers, 64 work-groups at these sizes); the 256-register builds of
the same XchgPull / XchgPull2 code are the OWN_XPULL_GRF=256 lambdas, also in tp100. XchgPair: 128 only.

Card 2, per read (pp97 profiles, tp97; prompt97/tables/exchanges_b64.txt), and per pull:
  block   XchgPull2  XchgPull  XchgPair  all     per pull (64 groups, incl. waiting for peers)
  64      0.565 s    0.422     0.039     1.027   X1 93 us, X2 / X4 90, X3 179
  128     0.535      0.400     0.034     0.969   X1 175 us, X2 / X4 171, X3 340
  256     0.565      0.383     0.031     0.978
(X1 / X3 split of XchgPull2 and X2 / X4 / engram split of XchgPull by their byte floors; no prompt-block timeline
exists, OWN_TIMELINE covers answer steps only, so these are the profile's per-launch times.)

2. Second queue, or a different order on today's queue?
-------------------------------------------------------
A second in-order queue per card (same context, same device), with every exchange kernel of that card on it in
program order. Plus a new launch order on the compute queue: the order decides what each exchange hides behind.
Recommended: both, as in section 3.
  * Order alone hides nothing. The engine's queues are in-order: the card starts a launch only after the previous one
    has finished (one card, xov/conc.log: big + small kernel on one in-order queue 30.00 ms = the sum; the E pattern on
    one queue 24.7 ms = the sum). Two halves on one queue = blocks of B/2 with pulls in line: at 256 that is
    C(128) + X(128) + gaps(128) = 5.83 s against 5.65 for plain 256, i.e. 0.18 s worse.
  * Two queues work when the exchange is queued before the compute it should overlap and both are the same register
    mode (xov/conc.log, xov/grf.log; six cards with real peer pulls, runs/xov1: 74-95 % hidden at 16 work-groups in
    the same mode, 50-78 % at 64, about 0 % across modes, 0 wrong values in 400 iterations of every shape). A pull can
    overlap several consecutive compute launches (grf.log E pattern: 24.68 -> 20.17 ms beside four 4 ms launches).
  * Pull work-groups riding inside the compute launches (xov design 4.6, plan B) are out: that is a wait inside a
    compute launch, the pattern that hung two cards in qb-off-2 / 3.
  * An out-of-order queue would also overlap, but the exchanges could then publish out of order (the flags test
    flag < seq); not considered further.

3. The plan
-----------
Block of B tokens = two halves A (tokens 0..B/2-1) and B (B/2..B-1). Each half runs today's launches for B/2 tokens
(the kernels, forms and sums of a block of B/2 at those positions: bit for bit what blocks of B/2 give today; the
traces are byte-identical across block sizes 1..256 incl. 129 / 255). q1 = today's queue, q2 = the new exchange queue.
Per layer, card thread order (every card the same; "-> q2" = queued on q2 at that point, after a depends_on the last
q1 launch; "wait" = q1 waits on that exchange's event before its consumer):

  wait X4(A, L-1); S7(A) post; S1(A); -> q2 X4(B, L-1) [128]; S2(A) attention; S3(A) output-a (+ pair swaps on q2)
  wait X4(B, L-1); S7(B); S1(B) post+pre, norm+dots; -> q2 X1(A) [256]; S1(B) q_a, kv, norms, q_b, rope, index;
      S2(B); S3(B)
  wait X1(A); A's attention-mix finish; -> q2 X1(B) [256]; A's output-b rows
  wait X1(B); B's finish; -> q2 X2(A) [256]; B's output-b rows
  wait X2(A); A's post+pre, norm+dots, router, route pick + shared gate/up; -> q2 X2(B) [128];
      A's grouping, routed gate/up, SwiGLU
  wait X2(B); B's post+pre, norm+dots, router, shared; -> q2 X3(A) [128]; B's grouping, routed gate/up, SwiGLU;
      -> q2 X3(B) [layer's routed-down mode]
  wait X3(A); A's routed down, FFN finish, shared down, combine; -> q2 X4(A) [routed-down mode]
  wait X3(B); B's routed down, FFN finish, shared down, combine
  (next layer)
Exchange order on every card: X4(A,L-1) X4(B,L-1) pair(A) X1(A) pair(B) X1(B) X2(A) X2(B) X3(A) X3(B) X4(A) ...

Per site: what is independent, what it hides behind, and how long (card 2, us; pull today = 64 groups incl. waiting;
16-group pulls are up to 1.33x slower alone (xov1 rates), so the windows are checked against 1.33x; window = the
same-mode compute of the other half, Q8 layers, pb-1 picks; Q6 layers in brackets):
  site   needed by (same half)          independent work it sits beside  mode  128-token halves      64-token halves
  X1(A)  A's finish + output-b          B's q_a + kv rows                256   232 vs 317 (1.4x)     123 vs 188 (1.5x)
  X1(B)  B's finish + output-b          A's output-b rows (A's finish    256   232 vs 277 (1.2x)     123 vs 162 (1.3x)
                                        moved before it)                       [Q6 307]              [Q6 147]
  X2(A)  A's post+pre .. router         B's output-b rows                256   227 vs 277 (1.2x)     119 vs 162 (1.4x)
  X2(B)  B's post+pre .. router         A's grouping + routed gate/up    128   227 vs 1500 (6.6x)    119 vs 800 (6.7x)
                                        + SwiGLU (queued after A's
                                        router + shared, 256)
  X3(A)  A's routed + shared down,      B's grouping + routed gate/up    128   452 vs 1500 (3.3x)    238 vs 800 (3.4x)
         FFN finish                     + SwiGLU
  X3(B)  B's routed down ..             A's routed down                  m_L   452 vs ~890 (2.0x)    238 vs ~450 (1.9x)
  X4(A)  A's post (next layer)          B's routed down                  m_L   227 vs ~890 (3.9x)    119 vs ~450 (3.8x)
  X4(B)  B's post (next layer)          next layer's A attention         128   227 vs 281 (1.2x)     119 vs 147 (1.2x)
                                        (queued after A's q_a .. q_b)
  pair   split-group output-a rows      - (stays exposed: 0.03 s)        128
  engram per block (3 pulls)            - (stays exposed: 0.04 s)        128
  m_L = the layer's routed-down mode (18 layers 256, 22 layers 128). Every half-B consumer comes after the matching
  half-A consumer on q1, so each pull's window ends before its consumer starts.
Dependencies between the halves that involve no exchange: B's attention reads A's key rows (ring), A's compressed
rows (publish) and index state, all written earlier on the same card's q1 - the order above keeps them first.

Why it stays bit for bit: no sum changes. Each half is a block of B/2 tokens at its positions; the exchanges copy
finished floats; the kernels are today's kernels. The register-mode choice of a pull changes its code, not what it
copies (copy only).

Why the exchange protocol is unchanged and cannot deadlock: all of a card's exchanges stay on one in-order queue in
the same program order on every card, so flags are still published in sequence order (the flag < seq test). A pull
publishes at its start, which is after the card's previous exchange completed, which needed every peer's publish of
the one before: every wait points to earlier work in every card's own order. q1 has no waits inside launches; it
waits only (host-side events) on exchanges queued before that wait. Region reuse (write after read), per region:
  output-a (A slot) written by A's next-layer output-a rows: after "wait X4(A, L-1)" -> every peer has published
  X4(A, L-1) -> finished X1(A, L-1) (its last read of that slot). Output-b slot (output-b rows and FFN rows share it):
  A's FFN rows written after "wait X3(A)" -> peers finished X2(A); A's next output-b rows after "wait X1(A, L+1)" ->
  peers finished X4(A, L). Act slot: A's SwiGLU after "wait X2(A)" -> peers finished X3(A, L-1). B the same.
  xov2 checks this with real pulls and no alternating regions (section 6).
Per-half state the patch must split (xov/design.md 4.4): the scratch views at token t0 (scm[c][t0]), positions and
lens, WindowAppendM / RingCommitM / publish / index per half in order, the expert groups (egrp: two copies, A's are
still read by A's routed down after B's grouping), eu_cap from the half's m, ds_split per half (partial regions at
the half's tokens), lay_m(m), use_pull / xp_oa_m from m, the engram pull once per block, the head after both halves.
Every pull call takes a mode (128: XPullK128 / XPullK128x2, 256: the lambda builds) and 16 work-groups.
Opt-in (OWN_PX=1, px-1; first named OWN_XOV), prompt blocks of >= 2 x OWN_PX_MIN tokens; checks and answers keep
today's path.

4. Numbers (card 2 per read, pb-1 on; logs/overlap_model.txt)
---------------------------------------------------------------
Inputs: pp97 kernels / exchanges (tp97), pb-1's predicted card-2 savings (README-pb1: 0.49 / 0.94 / 1.08 s at
64 / 128 / 256), unprofiled 3K walls (6.80 / 6.77 / 6.73 s). With pb-1: non-exchange kernels C = 5.12 / 4.77 / 4.61 s,
reads 6.31 / 5.83 / 5.65 s. Hidden share h = 0.85-0.95 (xov1, same mode, 16 groups, windows longer than the pull).
  E at block B: halves of B/2 run B/2-token kernels and B/2-token pulls.
    saving = h x (hideable pulls at B/2) - [C(B/2) - C(B)] - [X(B/2) - X(B)] - [gaps(B/2) - gaps(B)] - waits
  block   hidden          kernels at B/2   exch. launches   gaps     waits    saving (h .85/.90/.95)   read with E
  256     0.76-0.85 s     +0.156           -0.009           +0.033   0.006    0.57 / 0.62 / 0.66 s     4.99-5.08 s
  128     0.80-0.90       +0.351           +0.058           +0.071   0.012    0.31 / 0.36 / 0.40       5.43-5.52
  64      ~0.89-0.99      +0.05..0.35 est. +0.116           +0.08    0.025    0.32 .. 0.73             5.58-5.99
  (64: no 32-token profile on tp97+; the range spans tp88's 32-vs-64 read (+0.06 s) and pb-1's 128 -> 64 step.)
  Best: E at 256, ~5.0 s (about 660 tok/s) against 5.65 s for pb-1 alone. If only 50 / 60 % of each pull hides:
  0.26 / 0.35 s.
  Per site at 256 (h = 0.9): X3 act 0.32 s, X1 output-a 0.16, X2 output-b 0.16, X4 FFN rows 0.16; exposed: pair swaps
  0.03, engram pulls 0.04, the unhidden 10 % 0.09.
Where the kernel cost of halving comes from (pb-1 picks, README-pb1 bench; us per token per launch, 64 / 128 / 256):
  Q8 q_a 2.09 / 1.77 / 1.91; kv 0.84 / 0.70 / 0.72; q_b 2.38 / 2.34 / 2.45; o_a 1.37 / 1.21 / 1.21; o_b
  2.53 / 2.16 / 2.08; shared gate+up 1.22 / 1.06 / 1.10; shared down 0.89 / 0.63 / 0.56; Q6 o_b 2.30 / 2.40 / 2.13;
  engram 7.9 / 8.7 / 8.1; H16 router 0.57 / 0.56 / 0.43; experts gate+up (pp97, s per read) 1.680 / 1.557 / 1.492,
  down 1.036 / 1.016 / 0.997. So 128 against 256 costs little (+0.16 s per read, half of it the experts' fewer
  shared decodes), 64 against 128 costs +0.35 s (the dense forms are 10-15 % cheaper per token at 128).
Launches: E at 256 runs 1,524 launches per half-block (as blocks of 128) instead of per block: +~20K per read, their
fixed cost is inside the 128-token kernel times above, plus the host gaps (+0.033 s). Cross-queue: 2 per pull, 8 per
layer on q1's path (~1.5 us each assumed, 6 ms per read at 256; the one-card xov2 run measures it).

5. Risks
--------
 1. Register mode (measured): a 128- and a 256-register launch never share the card. If a window turns out to be the
    other mode, that pull runs alone (today's cost + two mode switches, ~3 us each). Modes are read from the built
    binary (tools/zeinfo.py); the per-site mode is a host table; pb-1's table changes can move a role between modes.
 2. Tight windows: X1(B), X2(A), X4(B) have 1.2x the 16-group pull on card 2. Card skew beyond ~40-50 us at those
    sites shows as waiting (never worse than today). The 8-head cards' attention is 2/3 as long, so X4(B) exposes
    ~40 us per layer there; they carry ~130 us per layer less work, so they stay off the critical path.
 3. Hang: no new flags, no waits inside compute launches, peer reads only by the existing XchgPull / XchgPull2 /
    XchgPair, flags published in sequence order (one in-order exchange queue per card). It relies on this driver
    feeding both queues to the one engine in submission order (measured: xov conc / grf / xov1). A driver that
    time-slices two queues would make spinning pulls cost compute time (slower, still right): re-run xov2 after any
    driver or oneAPI update.
 4. Wrong values from the per-half state (egrp copies, partial regions, positions, publish order): the trace gate
    (byte-identical to the reference at blocks of 64 / 128 / 256 and odd sizes) catches them.
 5. Write after read on the reused regions: argued per region in section 3; xov2 tests it with real pulls.
 6. Host resets (I210 / PCIe, 11-10 / 11): E adds no peer bytes and 16-group pulls lower the peak rate, but peer
    traffic now runs during compute. Short runs, fault grep after each.
 7. The halving cost rests on pb-1 at 128 vs 256 (tg100 measures it). tp100's img8 back in scratch moves the 6-bit
    numbers at every block size by similar amounts; the conclusion (E at 256) does not depend on it.
 8. Threads: a 16-group pull holds 6 % (128) / 12.5 % (256) of the card's threads while it runs; xov1 lost 5-16 % of
    the pull time to that (inside h).
 9. Size: ~700-900 lines of backend_sycl_v41_mt.inc (tpm_layer split into segments taking (t0, m), the per-half
    driver, q2 and its events, per-site modes). Default off; with OWN_PX unset every launch stays as today. (px-1: +466
    / -56 lines: the per-half state reuses tpm_layer instead of a copy of it.)
10. Proof of overlap in the gate: OWN_GPROF profiling events on both queues (q2 needs enable_profiling) show each
    pull's start / end against the q1 launches; OWN_TIMELINE does not cover prompt blocks.
    (px-1: xqs is created with profiling under OWN_GPROF; GPROF totals per kernel name only, so the overlap itself
    shows only as the read time: OWN_PX=1 vs OWN_PX=1 OWN_PX_SERIAL=1, the same queues without overlap.)
Added with the engine patch (px-1, section 7):
11. Per-half state (risk 4, now concrete). The halves interleave at piece boundaries (px_layers), so every card
    buffer written in one piece and read in a later piece must be per token or per half. Audited: the scratch views
    (scm, token-indexed: the half's base is scm[c][px_tok]), stream rows (strm[c] moved per half), index lists
    (cidxm + px_tok * 512), layer-20 block lists (blm, OWN_IDX_CAND), rows per kv source (mlen[c][si][px_tok + t]),
    expert groups (two copies, egrp / px_egrp[c][1]), eu_cap_c, mx_ready, shared_done (saved per half), the
    draft's features (dfeat moved per half), the regions (output-a, output-b / FFN rows, act, the two partial
    regions, head outputs, engram rows: the half's token slots). Shared on purpose, used in order on qs:
    pkv / psc (the ratio-2 states, read inside the same publish), the ring's block area (half A's ring commit runs
    before half B's window append, as in two blocks of 128), tlen and the carried ratio-2 state (A's publish
    before B's at every layer, as in two blocks of 128). A buffer missed here gives wrong values: the trace gate
    catches it (repeat runs if it is a timing race).
    MISSED (found 2026-11-11 22:55 after tg102b: every 3K PX trace differed, PX_SERIAL too): route_shared_m (the
    fused router + shared gate / up, OWN_MT_RFUSE=1) took its own base scm[c][0], so half B routed half A's rows
    again and B's ids / prob / shared rows were never written (fresh memory, ~zeros: B's tokens had no FFN output,
    and B's routed launches ran on one stale expert, which also made tg102b's PX speed look better than it is).
    The same pattern in hc_dots_m (OWN_MT_SMALL=0), idx_cand_check_m (OWN_IDX_CAND=2, excluded) and the engram
    gate's non-small branch (no pt). Fix: px/px-1b.patch (all four to the half's base). Sweep after the fix: no
    other scm[c][0] / region base in the layer pieces; the remaining ones (draft step, tpm_head_all) run after
    px_exit (px_tok 0). The prompt-1 trace arms never ran halves (36 tokens: 18 per half < OWN_PX_MIN), so a
    trace arm that really runs halves on a short prompt is needed: OWN_PROMPT_BLOCK=36 OWN_PX_MIN=16.
12. Host order and thread-local state: mt_n and the position are read through thread-local half values (MtN::half,
    px_tok) set by the card's own thread (tp_worker: one thread per card for the whole step). Blocks need card
    threads anyway (decode_block_tp throws without them). An exception inside a half resets them (px_exit).
13. Cost per layer and card: ~20 more queue operations (a qs barrier before each of the ~10 xqs launches, a qs
    barrier with an event for each of the ~9 waits) and tpm_layer called 16 times per layer (host arithmetic
    only). px_order_test measured the GPU side on one card: ~0.3-2 us per iteration for the two barriers (closed
    on the GPU side; the host side shows only in the six-card speed arms).
14. New kernels: XPullK256 / XPullK256x2 (the existing XchgPull / XchgPull2 code pinned to 256 registers; the
    auto-mode lambda forms already in the binary are 256 with 4,608 / 6,656 bytes private). A new kernel can move
    a device image's private memory (the tp97 QbmHeavyK lesson): the gate's first arm is a privaudit of the build
    against the base build (only the two new kernels may differ; img8 stays in scratch). pair_x's kernel moved
    into a named lambda (one kernel for both queues), same body: its register mode (128) to be confirmed in zeinfo.
    CLOSED 22:30 by the tp102 audit (arm 0 in section 7): no kernel changed mode, private bytes or placement, and
    pair_x's kernel is still 128.
15. Cache lines (coordinator's question, 2026-11-11 21:50): px-1 adds no region and changes no row layout; within a
    token slot the cards' rows (multiples of 4 floats) and in the partial regions the cards' tokens (400 floats,
    16-byte aligned) can share a 64 / 128-byte line exactly as today. The new thing is that a region is gathered in
    two pulls (half A, then half B) instead of one. Rows of one card at the half boundary: token 127's last row and
    token 128's first row of that card are a whole token slot minus that card's rows apart (thousands of floats),
    so no line holds both halves' rows of one card. In the partial regions token 127 and token 128 belong to
    different cards (ds_split gives each card consecutive tokens, the last card of half A and the first of half
    B), so a line copied from card d in half A is never read from card d again in half B. If the audit finds a
    stale-line hazard between pulls of different layers, it applies here unchanged.
16. Deadlock / hang argument for the patch (unchanged protocol): every card runs the same host order (px_layers);
    each xqs launch depends only on qs work queued before it, each qs wait only on an xqs launch queued before it,
    each pull only on peers' publishes of the same number, which they queue at the same place in the same order.
    By induction on the host order nothing waits on later work. The pair swaps keep today's form (publish, rows,
    wait + copy, split rows) with both halves of the swap on xqs and qs waiting for the copy before the split rows.

6. The smallest six-card check (for the coordinator's next gate; three short runs, ~2 minutes with the pauses)
------------------------------------------------------------------------------------------------------------
bin/xov2_layer_test (source xov2_layer_test.cpp, built by build_xov2.sh from the tp100 snapshot's headers). It runs
the per-layer order of section 3 on all six cards with the engine's XchgPull kernel unchanged on a second queue,
busy kernels in place of the compute segments (card 2's lengths and modes at 128- and 64-token halves), one region per
site reused every layer (output-b and FFN rows share one, as in the engine), every gathered row checked, each pull in
its designed mode (X3(B) / X4(A) alternating 128 / 256 by layer). No deliberately stuck exchange.
gate_xov2.sh (takes six.active, waits for empty locks, kernel-log fault check after each run, 30 s between runs):
  d128  60-layer check (E16, two queues); time per layer: compute only, one queue (the halves' order with pulls in
        line = order change alone), two queues E16 / E64 / T64 with exposed time and hidden share; per site (E16):
        hidden share of X1 / X2 / X3 / X4 with every pull still on the second queue in order (the other sites made
        serial) - ~7 s of exchange traffic
  d64   the same at 64-token halves - ~4 s
  c     the other checks (T64 on two queues, T64 on one queue, both sizes) - ~3 s
  Each run stops itself after 25 s (STOP_TIME); timeout 60 s per run.
Pass: 0 wrong values and 0 timeouts on every check line, no STOP_TIME, clean kernel log.
Decide on the summary's DECISION line ("half 128 two queues E16 ... hidden NN %"):
  >= 70 %  -> write the engine patch (predicted >= 0.45 s at 256);
  50-70 %  -> 0.26-0.45 s: still above the bar, weigh against the patch size (the per-site lines show which site
              falls short and whether moving its queue point fixes it);
  < 50 %   -> stop E; next prompt levers instead: expert kernels rux-2 (~0.4 s, prompt97 lever 3) and the replicated
              q_a + kv split by six (~0.23 s, lever 5).
d128 alone is enough to decide; d64 and c add the 128-block case and the remaining checks.
Also expected: the one-queue line equals compute + pulls (order alone hides nothing), and T64 on two queues hides
little at the 256-mode sites (today's 128-register pull form beside 256-register compute).
Not covered by xov2 (the engine gate covers them): real kernels instead of busy loops, the pair swaps, the per-half
engine state. Before it reaches the gate I run it once on card 2 alone (XOV2_ONE=1: same schedule, the pulls copy
nothing) to check the host side and measure the cost of the extra launches and cross-queue waits.

7. The engine patch (px-1, 2026-11-11)
-------------------------------------
Patch: px/px.patch (backend_sycl_v41.hpp, backend_sycl_v41_mt.inc, own_run_v41.cpp; +466 / -56), against the working
tree on c62e09248 (with tp102's defaults, pace-1, the DR slots). px/rebase.sh carries it onto a changed tree (patch +
git apply --check); px/syntax.sh is the syntax check (icpx -fsyntax-only, memory-capped): exit 0 (22:00).
Switches (runtime; one binary serves off and on):
  OWN_PX=1          prompt blocks of 2 x OWN_PX_MIN tokens or more, even, not checks: as two halves (px_ok decides on
                    the main thread; any other block, every check and every answer step run as before)
  OWN_PX_MIN=128    the smallest half (64: blocks of 128 too; 92: the 3K prompt's last block of 184)
  OWN_PX_WG=16      work-groups of the four per-layer pulls on the second queue
  OWN_PX_GRF=256,256,256,128,128,0,0,128   modes of X1A X1B X2A X2B X3A X3B X4A X4B (0: the layer's routed-down mode,
                    256 for IQ2_XXS / IQ3_XXS down rows, else 128, from tp100's zeinfo)
  OWN_PX_SERIAL=1   diagnostic: the same queues and order, qs waits for each pull at once (no overlap)
  OWN_PX_CHECK=1    diagnostic: after each block as halves, per card: the numbers published on its exchange queue
                    strictly increase; every card queued the same pulls (number, mode) in the same order; every flag
                    word holds its card's last number and no card is poisoned. Prints "OWN_PX_CHECK: ... bad".
What it does (section 3's order, backend_sycl_v41_mt.inc px_layers):
  * xqs[c]: a second in-order queue per card, same context (created only with OWN_PX). While a card's layers run as
    halves (px_q[c]) every exchange launch goes there: xchg's pulls (px_pull), xchg_pull2 (with the partial region),
    pair_x (both halves of a pair swap), the engram rows' pull, OWN_ENG_LATE's engram publish. Each xqs launch
    depends on a barrier event of qs[c] (everything queued on qs so far); qs[c] waits for one by a barrier on its
    event (px_wait) right before its consumer. The kernels, flags, numbers and their order are today's.
  * tpm_layer(L, c, seg): the layer split into ten pieces (PX_P0A .. PX_P5) with the four exchange sites (xsite):
    seg = PX_ALL runs every piece in today's order and xsite calls xchg_m as before (off = today's launches); inside
    px_layers xsite holds the exchange (its arguments and the armed partial region) and px_fire queues it on xqs in
    the mode and moment of section 3's table, with OWN_PX_WG work-groups.
  * Halves: px_half(c, h) moves the card's views to half h (thread-local px_tok / MtN::half for the token base and
    count, strm, dfeat, egrp, per-half mx_ready / eu_cap / shared_done); tpm_layer, tpm_publish, tpm_index, oa_m and
    pair_x read the half's slots (scm[c][px_tok], regions + px_tok x stride, cidxm / blm / mlen offsets).
  * The engram rows: published once per block (as before), pulled once per block at layers 1 and 14 before half A's
    gate (px_eng: the whole block's 2 x 256 slots, today's work-groups and mode); each half's gate reads its tokens.
  * After the last layer: X4(B) fired, both halves' stream posts, qs joins xqs (px_exit); the head and the draft's
    injection run on qs as before, on the whole block.
Not possible on one card: the engine's blocks need OWN_TP > 1, so the patch itself only runs in a six-card gate.
One-card plumbing instead (px/px_order_test.cpp, bin/px_order_test; card 2 under locks/pb256-card2): the queue pattern
of px_submit / px_wait with checked values every iteration (producer on q1 -> copy on q2 after a q1 barrier event ->
second copy in order on q2 -> independent q1 work -> q1 barrier on the q2 event -> check on q1), 128- and
256-register copies, plus a negative control without the dependency (shows the check can see a missing one).
Order test results (card 2, 2026-11-11 22:11 and 22:12, journal clean both times; logs/run-pxorder1.log, -2.log):
  * The guarded patterns (all on q1; two queues; two queues waiting at once): 0 wrong values in 400 + 100
    iterations each, at 128 and at 256 registers.
  * The negative control (copy on q2 with no dependency) with a slow producer (spin 10000): 1,495,136 wrong values
    at 128 registers, so the check does see a missing dependency. With the fast producer (spin 400) it saw 0: the
    copy starts late enough that the producer is always ahead, so only the slow run counts as a control.
  * At 256 registers the negative control is clean as well: a 256-register copy never runs beside the 128-register
    producer (the register-mode switch serializes them). This is the rule px_grf's per-site choice rests on.
  * Overlap and cost: at 128 registers two queues take 1342 us per iteration against 1679 all on q1 (the copies
    run beside the busy kernel); at 256 registers all modes take 1633-1635 us (no overlap, as expected). The two
    barriers per exchange cost ~0.3-2 us per iteration (256 registers: 13724.9 vs 13725.2 us).
Arm 0, build audit done (22:30, CPU only; px/audit/diff.txt, px/audit/imgcmp.txt, tool px/imgcmp.py):
  * tp102 vs tp101: 2,514 kernels in both builds, 0 with a changed register mode, private bytes, spill, SIMD or
    placement. New in tp102: XPullK256 (256 registers, 4608 B private, no spill) and XPullK256x2 (256, 6656 B, no
    spill) from px-1, the 24 PaceK kernels from pace-1, and the old xchg_pull2 kernel renumbered (lambda #1 -> #2:
    the same 256 registers / 6656 B, same image).
  * The two XPull kernels landed in the image of 20 kernels without private memory (tp101 img1 -> tp102 img2), with
    their private memory in global, as XPullK128's. No other kernel changed image. img8 (now img10, 908 kernels)
    is still in scratch at 256 KB. pair_x's kernel is still 128 registers / 3840 B.
  * Side note: XPullK128 spills 2048 B and XPullK128x2 2176 B; the 256-register forms spill nothing.
In tg102 (coordinator, 22:05): the prompt-1 trace at 256 + PX; 3K traces vs t3k_ref at 256 + PX, + PX_CHECK, +
PX_SERIAL, and 128 + PX + MIN 64; 3K reads 256 default vs + PX, two rounds. Sent for the next gate: arms 2 (250 / 64
/ WG + GRF), 4 and 5's SERIAL read; arm 0 I run myself on the tp102 binary (CPU only).
Gate arms I would run (binary = the tree + px.patch; every run with the kernel-log check; each run's six-card traffic
is one normal prompt read, under 30 s):
  0. Build audit: zeinfo + privaudit of the build with px-1 (tp102) vs the one before (tp101): only XPullK256 / XPullK256x2 new (256
     registers); every other kernel's mode, private bytes and placement unchanged; img8 still in scratch; pair_x's
     kernel still 128.
  1. Off = today: OWN_PX unset, the standard traces (prompt-1 at 1 / 5 / 64 / 128 / 256, the 3K trace at 256)
     TRACE_IDENTICAL + IDS40_SAME, and one 3K read A/B against the base binary (same time within noise).
  2. Traces with the switch (each with OWN_PX_CHECK=1, expecting "0 bad"): prompt-1 at OWN_PROMPT_BLOCK=256 OWN_PX=1;
     at 128 with OWN_PX_MIN=64; at 64 with OWN_PX_MIN=32 (small halves, the most blocks); the 3K trace at
     OWN_PROMPT_BLOCK=250 OWN_PX_MIN=64 (halves of 125: half A ends on an even position, so the ratio-2 carried state
     crosses from A to B, and odd half sizes - neither happens at 256); OWN_PX_WG=64 with
     OWN_PX_GRF=128,128,128,128,128,128,128,128 at 256 (copy forms do not change values).
  3. The 3K trace at 256 with OWN_PX=1 against runs/gm64/t3k_ref (TRACE_IDENTICAL, IDS40_SAME), three times in a row
     (a cross-queue race would show as a run-to-run difference), plus once with OWN_PX_SERIAL=1 (if SERIAL is identical
     and the overlapped run is not, the fault is an overlap race; if both differ, it is the per-half state).
  4. Draft path: one guessing run at OWN_PROMPT_BLOCK=256 with OWN_PX=1 (the draft's features per half) against the
     same without OWN_PX: GLOG_SAME + the plain answer.
  5. Speed: 3K reads at 256, whole times, back to back, alternated, two rounds: OWN_PX unset / OWN_PX=1; plus one
     OWN_PX=1 OWN_PX_SERIAL=1 (halving + queue cost without overlap: expected ~+0.16-0.2 s over unset) and one
     OWN_PX=1 OWN_PX_MIN=64 at 128 (the 128-block case). Expected with OWN_PX=1: ~5.0-5.1 s against ~5.68.
  6. If the speed falls short: OWN_GPROF=2 on card 2 with OWN_PX=1 (each pull's kernel time incl. spin, against its
     time without PX), and per-site variants (OWN_PX_GRF one site at a time to the other mode).
What to expect if something is wrong: a hang shows as "card-to-card exchange timed out waiting for card N" (XSPIN,
~0.9 s, as today) - not a new failure mode; OWN_PX_CHECK lines name the card and the number out of order.

Files
-----
  README-overlap.txt            this file
  px/px.patch                   the engine patch (px-1); px/base, px/new: the tree copies it is made from
  px/rebase.sh, px/syntax.sh    carry the patch onto the current tree / syntax check (logs/syntax.log)
  px/px_order_test.cpp, px/build_order.sh, bin/px_order_test   one-card cross-queue ordering test
  px/audit.sh, px/audit/, px/imgcmp.py   arm 0 (CPU only): zeinfo / privaudit / per-kernel compare, tp101 vs tp102
  tools/overlap_model.py        the arithmetic (python3 -I tools/overlap_model.py [h_low h_high])
  logs/overlap_model.txt        its output
  xov2_layer_test.cpp           the six-card check (and XOV2_ONE=1 one-card plumbing mode)
  build_xov2.sh, bin/xov2_layer_test, logs/build_xov2.log
  gate_xov2.sh                  the six-card run for the coordinator's gate
  zeinfo_tp100.tsv, privaudit_tp100.txt   register modes / private placement of tp100

8. Why PX gained only 0.05 s in pxdbg (RFUSE=0), predictions, blocks of 512 (23:25, sent to the coordinator)
----------------------------------------------------------------------------------------------------------
* RFUSE=0 moves the shared gate / up rows (gemv_m, 256-register pb-1 forms) to the start of phase 3b (mt.inc 1807),
  inside the 128-register windows of X2(B) and X3(A) (px_grf sites 3 / 4 = 128): those two pulls stall the shared
  rows and are exposed (12 blocks x 40 MoE layers x (227 + 452 us - grouping) = 0.13-0.27 s of ~0.49 s hidden).
* tg102b (RFUSE=1, px-1 bug in both arms): PX_SERIAL 5.77 vs PX 5.28 -> 0.49 s hidden (54 % of 0.91 hideable);
  SERIAL vs base 5.71 -> halves + queue cost +0.06 (separate 128 blocks: +0.21 in tg100; cache reuse or the bug).
* Predicted tp103 (px-1b, RFUSE=1, 256): base 5.71, PX 5.28-5.45, PX_SERIAL 5.77-5.92. Suggested arms: base256,
  PX256, PX256 SERIAL, PX256 OWN_PX_WG=32 (tight windows), base128.
* Blocks of 512 as two halves of 256: keep the kernels' MT_MAX = 256 (lens[MT_MAX] kernel arguments), a host-only
  block maximum of 512 for the block buffers (PX only); ~150-250 lines; +~0.25 GiB per card; predicted 5.15-5.25 s.
  Write it only if tp103's SERIAL - base >= 0.12 s.
* rux-2 interaction: the routed gate / up forms must stay 128-register or PX's sites 3 / 4 move with them.
