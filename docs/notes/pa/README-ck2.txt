ck-2.patch: OWN_MT_CK per block size + the rider launches' forms (checks of 2 .. 6 tokens)
=========================================================================================
2026-11-11, helper (card 2 only). Patch: /home/steve/dsv41-work/pa/ck-2.patch (208 lines; on top of the repo's
working tree = tp95 (HEAD c3f515c40) + k7-1; git apply --check ok). Generator: pa/ck2/mkpatch2.py. Bench:
pa/ck/bench_ck_rd_main.cpp (+ bench_ck_head.cpp), binaries bench_rd (tp95 header) / bench_rd2 (-DCK2, the ck-2 header),
logs pa/ck/ck-rd1.log (forms, NOFIN=1), ck-rd2.log (ck-2 picks, REAL=1), ck-rd3.log (q_b at 4,096 rows).
Files: sycl_v41.hpp, backend_sycl_v41_mt.inc (one guard), own_run_v41.cpp (switch parsing).

Switches
--------
  OWN_MT_CK=1            every check size (mask 0x1f), as before
  OWN_MT_CK=n (n != 1)   n as a mask over M = 2 .. 6, bit M - 2 (0x.. accepted; e.g. 29 = 0x1d = 2,4,5,6)
  OWN_MT_CK_MS="2,4,5,6" those sizes (overrides OWN_MT_CK)
  OWN_MT_CK_FIN=n        (new) the q_b + finish forms below get their own mask; default = OWN_MT_CK's sizes.
                         OWN_MT_CK=0 OWN_MT_CK_FIN=1 = the q_b fix alone.
  ops41sycl::g_ws_ck (bool) is now g_ws_ck_mask / g_ws_ckf_mask (unsigned); ws_ck_on(mt), ws_ckf_on(mt).

Why ck lost at 3 tokens / gained half at 2 (tg95b)
--------------------------------------------------
tp95's gate (DSPLIT / SKDOTS from 4 tokens, OWN_MT_RIDE=1, RFUSE=1, FIN_QB) puts riders on three check launches below
4 tokens, which the ck bench timed riderless:
  * q_b + the attention mix's finish: dense_m maps any rider to WsTab kind WS_DOTS, which had no 1,280-column entry,
    so q_b fell from its WS form to DenseRowsGR<G, 4>: Q8_0 36.4 / 45.9 us (tg95b timeline / profile, M 2 / 3) against
    23.1 / 30.0 for the WS forms tg93 ran there riderless. Not caused by ck (d95 has it too), but the largest piece.
  * q_a + kv pair + the dot rows: ck's pair forms gain 2.6 us riderless but 0.1 at 2 and LOSE 1.5 at 3 with the rider
    (G3 + dots 25.3 -> ck 26.8 us).
  * shared gate + up + the FFN finish (RoutePM): with the finish ck's 2-token T1 R1 is 0.98x; at 3 the bench says
    T2 R1 PF5 gains, but tg95b's profile puts it near 15 us in the engine (bench 10.2); Q5_K's T2 R1 at 3 ~16 us
    = G3's. Dropped there.
  * Q6_K q_a + kv at 2 / 3: the dots ride q_a, whose WS_DOTS form refused the pair: two launches, ck's pair unused.
The riderless M3 picks (o_a, o_b, shared down, Q6 o_a, engram, head) do gain in tg95b's profile. About 0.25 ms of the
M3 loss remains unexplained by these (0.2 ms net loss against ~0.2 ms predicted gain); an M3 timeline would show it:
OWN_TIMELINE_CHECKS=42-49 on the 256-token code prompt has M = 3,4,2,3,3,2,3,3 (first index 41 for the tools).

What ck-2 changes (all bitwise: 385 + 89 bench launches, 10 picks also on the GGUF's real rows, nothing stray)
--------------------------------------------------------------------------------------------------------------
us per launch, card 2, SEQ (back to back over weight copies), engine form -> ck-2:
                                n     M=2           M=3           M=4           M=5           M=6
Q8_0 q_b + finish (8192)       27  34.5->25.5    44.1->28.4    (46.9->32.0)  (64.2->31.8)  (62.0->34.2)
Q6_K q_b + finish (8192)       13  36.6->21.7    42.8->23.8    (54.7->25.7)  (68.9->28.3)  (72.6->30.7)
  (4,096 rows, 8-head cards: Q8 20.6->16.0, 18.3->16.7; Q6 23.0->13.1, 26.9->14.8; in brackets: only without DSPLIT)
  forms: Q8 T2R4, T3R1, T2R4, T5R1, T6R1 (tg90's own); Q6 T2R1, T3R1, T4R1, T5R1, T6R1 (new WsTab<8|6, 1280, WS_DOTS>)
Q8_0 q_a+kv pair (+dots < 4)   27  22.9->20.1    25.3->23.0    23.3->21.1    30.0->23.4    31.4->24.2
  forms: 2 T2R1P5+T1R1, 3 T3R1+T3R1 (new); 4-6 as ck
Q6_K q_a+kv (+dots < 4)        13  27.1->23.0    37.1->26.6    26.6->24.3    35.1->27.3    35.5->26.5
  2 / 3: two launches -> one pair (gemv_pair_m keeps the pair when WsTab WS_PAIR picks one: ws_pair_id);
  forms: 2 / 4 T2R1P5 x2, 3 T3R1 x2, 5 / 6 T3R1P5 x2 (ck had 2R2P10 x2, K3R2 x2, 5R2P10 + 2R2P10)
Q8_0 sh gate+up (+fin < 4)     27  11.4->10.0     kept          10.6->10.2    13.0->11.5    13.0->11.5
  2: T2R1P5 (ck: T1R1 11.5); 3: dropped (G3)
Q5_K sh gate+up (+fin < 4)     13   kept          kept          11.9->10.6     kept          kept
  3 / 5 / 6 dropped (ck's T2R1 / T3R2: no gain in tg95b's engine)
Everything else as ck.

Expected per check on card 2 (bench SEQ, against tp95 default; tg95b realized 70-100 % of such numbers at 2 / 4-6)
  M=2  ~0.86 ms  (q_b + fin 0.44, pairs 0.13, shared 0.04, ck's riderless picks 0.26)   ck gave 0.16-0.28
  M=3  ~1.03 ms  (q_b + fin 0.67, pairs 0.20, ck's riderless picks 0.16)                 ck gave -0.15..-0.25
  M=4  ~0.45 ms  (ck 0.42 + Q6 pair 0.03)                                                 ck gave 0.31-0.58
  M=5  ~0.74 ms  (ck 0.71 + Q6 pair 0.03)                                                 ck gave 0.5-0.7
  M=6  ~0.83 ms  (ck 0.78 + Q6 pair 0.05)                                                 ck gave 0.35-0.5
The q_b + finish part runs on every card (4,096-8,192 rows); the 8-head cards' q_b gains too (above).
Suggested gate: OWN_MT_CK=1 against d95, plus OWN_MT_CK=0 OWN_MT_CK_FIN=1 (q_b alone) and OWN_MT_CK_MS=2,4,5,6
(M3 off apart from q_b), and the M3 timeline above.

Not compiled here: own_run_v41.cpp and backend_sycl_v41_mt.inc (helpers do not compile the runner). The header
compiled and ran in bench_rd2 (ws_rows WS_DOTS, ws_pair_rows, WS_SHARED through the patched tables); the runner part
uses only getenv / strtoul (stdlib.h, as the file's atof); the backend part calls the new ws_pair_id<DK>.
