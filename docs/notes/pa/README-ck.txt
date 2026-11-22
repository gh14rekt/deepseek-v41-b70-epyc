ck.patch: the guessing checks' dense rows (blocks of 2 .. 6 tokens) - OWN_MT_CK
==================================================================================
2026-11-11, helper (card 2 only, one-card benches). Patch: /home/steve/dsv41-work/pa/ck.patch (on top of the
repo's current tree, tp92; git apply --check ok). Generator: pa/ck/mkpatch.py (+ mkpatch_k.py, the K-quant
entries). Bench: pa/ck/bench_ck_head.cpp + bench_ck_main.cpp + ck_block.hpp (build.sh, run.sh), logs pa/ck/ck-*.log.

What it changes
---------------
* own_run_v41: OWN_MT_CK=1 turns it on (default off: the tree's forms unchanged, bit for bit and in time).
* sycl_v41.hpp: WsPicks gets five more picks k2 .. k6 (the checks' blocks of 2 .. 6 tokens); with OWN_MT_CK=1 a
  non-zero kN replaces cN. WsTab::pick is no longer constexpr (it reads the switch; every caller is host code).
* WsQ8 / WsQ6 / WsQ5::rowt and DenseRowsWS take a fifth form parameter PF (WsF<T, R, XW, LOOP, PF>, id bits 16+):
    PF % 10 = 5: every quant word of the row block loaded first (Q8_0: all NQ words; K-quants: every block's)
    PF / 10 = 1: the weights' loads carry an L1-uncached read hint (annotated_ptr read_hint, L3 still cached),
                 so the streaming weights stop evicting the tokens' activations from L1
  PF = 0 is the old code exactly. The values are the same in every form: each lane's serial chain (chunks
  ascending, mul then add, no contraction) and the sg_tree32 pairs are the one-token kernel's; PF changes only
  when words are loaded and the cache hint.
* New table entries (card 2 of six at checks holds 16 heads in the whole-group layout: q_b 8,192 rows, output-a
  2,048 rows over two groups).
* q_a + kv: tp92's OWN_MT_KVPAIR launch (gemv_pair_m) stays one launch; under OWN_MT_CK its two matrices take WS
  forms in that launch (new kind WS_PAIR, WsPF<q_a's form, kv's form, id>, WsTab<8|6, 5120, WS_PAIR>::pair(ra, rb,
  mt), ws_pair_rows in sycl_v41.hpp; backend_sycl_v41_mt.inc gemv_pair_m: the WS_PAIR path after the existing
  WS guard, the rider rows first as before). No PLAIN / DOTS picks for 1,280 / 512 rows: those would make the
  guard refuse the pair (two launches lose to one).

Bitwise: every pick was run through the patched header's own ws_rows (bench "ckpick" lines) against the
one-token rows, random rows and the GGUF's real rows (REAL=1), every token of every block size 1 .. 6, and
checked for stray writes past the rows / past M tokens. 0 differ.


How it was timed
----------------
Two timings per form, both on card 2, every form bitwise first:
  SEQ  (engine-like): the form back to back over copies of the weights (>= 128 MB, cold in L2), no flush and no
       host wait between launches, activation strides powers of two as in the engine (XSP=0)
  cold: the old bench (256 MiB flush before each launch, padded strides)
tp92's timeline (tg92 tl_ck, card 2) sits between the two; the flushed timing inflated some K-quant forms by up to
1.9x against the engine (cold code / cold activations; real rows time the same as random rows, median ratio
1.000). A pick is kept where it does not lose in SEQ (>= 0.98x) and gains on the geometric mean of both.

Results: us per launch, engine form -> pick (SEQ / cold), card 2, launches per check
------------------------------------------------------------------------------------
(full per-M listing: pa/ck/final-v2.txt; logs pa/ck/ck-v2s.log (SEQ) ck-v2c.log (cold), sweeps ck-w1/w2/w3.log)

                            n    M=2            M=3            M=4            M=5            M=6
Q8_0 q_a+kv pair (1792)    27  20.9->18.3     20.6->18.9     23.8->22.0     30.8->24.0     31.0->23.6
Q8_0 o_a (2048 x 4096)     27  19.3->17.3     19.0->16.7     22.3->17.7     25.8->20.6     27.2->20.6
Q8_0 o_b (864 x 8192)      27  16.1->15.9     16.9->15.9     18.2->16.0     21.2->19.8     21.6->20.3
Q8_0 sh gate+up (2 x 384)  27   9.6->9.5      11.5->10.1     10.6->10.1     12.6->11.0     13.0->10.9
Q8_0 sh down (864 x 2304)  27   6.7->5.6       7.1->6.8       8.2->6.8      10.4->7.5      10.3->7.5
Q8_0 q_b (8192 x 1280)     27   kept          27.4->27.2     29.5->28.4     32.0->31.8     34.7->33.8
Q6_K q_a+kv pair (1792)    13  21.0->17.4     19.3->17.8      kept          35.1->29.3     35.5->30.4
Q6_K o_a (2048 x 4096)     13  24.7->14.9     17.5->15.4     22.5->17.7     28.8->19.5     29.7->22.3
Q6_K o_b (864 x 8192)      13   kept           kept           kept           kept          23.9->22.6
Q6_K engram (4266 x 6144)   2  54.7->46.7     57.4->48.2      kept           kept          76.6->76.6 (cold 100->79)
Q6_K head (21547 x 5120)    1  173->164       188->171        kept           kept           kept
Q5_K sh gate+up (2 x 384)  13   kept          15.9->10.6     11.8->10.6     17.6->16.4     17.6->16.4
Q5_K sh down (864 x 2304)  13   6.7->5.6       kept           9.2->7.4      10.6->8.6      10.6->8.5
Q6_K q_b: no pick (the R4 forms gain 6-8 % cold but lose 3-7 % in SEQ).

Forms (T tokens per sub-group, R rows, X2 = Q8_0 vec8 activation reads, PF as above):
  Q8_0  pair q_a+kv: 2: T2R1P5+T1R2P5, 3: T3R1P5+T1R2P5, 4: T2R1P5+T2R1P5, 5/6: T3R1P5+T2R1P5 (all X2)
        o_a: T1R2P5, T3R1P5, T2R2P5, T3R1P5, T3R1P5    o_b: T1R1x1, T2R1P5, T2R1P5, T3R2P15, T3R2P15
        sh gate+up: T1R1, T2R1P5, T2R1P5, T3R1P5, T3R1P5   sh down: T2R1x1, T2R2P5 x4
        q_b: 3 T3R4, 4 T2R4 (tg90's 2-token form, two groups), 5 T5R4x1, 6 T6R4x1
  Q6_K  pair: 2 T2R2P10+T2R2P10, 3/6 T3R2+T3R2, 5 T5R2P10+T2R2P10   o_a: T2R1P5, T3R2, T4R2P10, T5R2P10, T6R2
        o_b: 6 T3R2   engram: 2 T2R1P5, 3/6 T3R1P5   head: 2 T2R1P5, 3 T3R1P5
  Q5_K  sh gate+up: 3/4 T2R1, 5/6 T3R2   sh down: 2 T2R1P10, 4 T2R1, 5/6 T3R2P15

Per check on card 2 (these launches; us saved, SEQ / cold / tg92 timeline x the SEQ ratio)
  M=2   376 /  464 /  414     (SEQ 4074 -> 3698 us)
  M=3   337 /  850 /    -     (SEQ 4399 -> 4062)
  M=4   415 /  451 /  473     (SEQ 4876 -> 4461)
  M=5   727 / 1368 /  852     (SEQ 5799 -> 5073)
  M=6   792 / 1524 /    -     (SEQ 6042 -> 5250)
  Expected on the gate: ~0.4 ms per check at 2-4 tokens, ~0.75-0.85 ms at 5-6 (the timeline column where it
  exists; M 3 / 6 have no tg92 timeline step). The extra token's cost in these launches: 492 -> 388 us (SEQ,
  M 2 -> 6 averaged). Biggest pieces at 5 tokens: the Q8_0 pair (27 x 6.8 us), Q8_0 o_a (27 x 5.2), Q6_K o_a
  (13 x 9.3), Q6_K pair (13 x 5.8), Q8_0 shared down (27 x 2.9).
  Not in these numbers: the router (BF16 rows, 47 launches, no WS kernel), routed experts, exchanges, the draft's
  rows; the Q6_K pair at 2 / 3 tokens only where the dots do not ride q_a (OWN_MT_RIDE=0, the default).

OWN_MT_TGM
----------
Keep 1:1,2:1,3:3,4:2,5:3,6:3. With OWN_MT_CK=1 the check launches above no longer read it; what still does at
checks (the router, the draft's rows, the Q6_K pair at 4, Q6_K o_b at 2 / 4, Q5_K sh down at 3) shows no
consistent better group: in SEQ G3 is best at 5 / 6 for q_a-like 5,120-column rows (G2 0.96x) and Q5_K sh down
(G2 0.70x), G2 gains only 1-8 % on kv-like rows; groups of M are not compiled past 4 and the T = M forms only win
where listed. The draft's fc rows (Q8_0 480 chunks) jump 39.9 -> 63.5 us from G2 at 4 to G3 at 5 in tg92: one
launch per check, worth a look on its own (5:2 for that matrix only), not a TGM change.

Closed on the way (measured, card 2): two SIMD16 halves per row with an SLM exchange (slower at every M,
including 1); L1/L3 prefetch; WsQ8 LOOP=1; cache hints alone (PF 10/20 help only some shapes, kept per shape); the
128-register question: no pick spills (the build reports spills only for the engine's own G4 R4 forms); the T = M
forms lose on the small matrices where few row blocks leave the card under-filled (kept T <= 3 there).
The bit-exact floor is two issued ops per weight-token (mul, then add; no FMA) plus the Q8_0 / K decode once per
token group, so the coordinator's FMA-rate floor (~0.1 ms) is not reachable bit for bit; the best forms run
1.3-2.5x that structure's issue floor.

Bitwise status: every pick (97 ckpick launches in v2s, 44 of them on the GGUF's real rows; the pair picks on
random rows, their forms on real rows in the other shapes) equal to the one-token rows, no stray writes; bench
PASS in both timings; kernel journal clean after every run.

Patch status: /home/steve/dsv41-work/pa/ck.patch, 547 lines, three files (sycl_v41.hpp, backend_sycl_v41_mt.inc,
own_run_v41.cpp), made on the repo's working tree of 10:25 (tp93 + the default flips + attn-a1);
`git apply --check` ok. The engine with the patch has not been compiled here (own_run_v41.cpp is not compiled by
helpers): the header part compiled and ran in the bench (INC=tree), the gemv_pair_m path is the bench's
ws_pair_rows call with the engine's argument types.
