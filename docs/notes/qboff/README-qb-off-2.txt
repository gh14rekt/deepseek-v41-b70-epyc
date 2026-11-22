qb-off-2.patch: query-b offload from the two 16-head cards in guessing checks (blocks of 2..6 tokens), opt-in
==========================================================================================================
2026-11-11, helper (CPU only; nothing run on a card). Patch: /home/steve/dsv41-work/qboff/qb-off-2.patch (476 lines),
against the repo working tree as of 12:17 (HEAD 0117096dc + k7-1, rux-1, ck-2, attn-a2; git apply --check ok).
Files: kernels/sycl_v41_qboff.hpp (new kernels appended), backend_sycl_v41.hpp (setup, arena, helper / heavy
launches), backend_sycl_v41_mt.inc (dense_m: 2 lines; tpm_layer: the q_b spot only), own_run_v41.cpp (switch).
Syntax check: syntax2.sh on tree2/ (repo + patch), results in syntax2.sum (see the end of this file).

In plain words
--------------
In a 2..6-token check the two 16-head cards (2 and 5) reach the output-a exchange 16-25 us per layer after the
8-head cards. With OWN_QB_OFF_M=k each heavy card's two neighbours first compute k of its heads' query-b rows for
the whole block, keep them in their own memory and raise a flag; the heavy card computes only its other 16 - 2k
heads and, inside that same launch, copies the neighbours' rows over (reads from the peer, the fast direction).
Expected gain: 0.29 / 0.32 / 0.41 / 0.57 / 0.48 ms per check at M = 2 / 3 / 4 / 5 / 6 (best k), 0.18-0.39 ms in a
pessimistic case. All above the 0.15 ms bar, so the patch is written.

Switches
--------
  OWN_QB_OFF_M=k                 the same k for every block size 2..6 (0 = off, default)
  OWN_QB_OFF_M=k2,k3,k4,k5,k6    one k per block size (0 = off for that size)
  Suggested: OWN_QB_OFF_M=4,3,3,4,3 (best case below); safer: OWN_QB_OFF_M=3 or 2.
  k <= 4 (the heavy card's rows must stay >= 4,096 so WsTab's picks apply); refused for M >= OWN_TP_HEADS_MIN
  (that layout splits groups). OWN_QB_OFF (one token) is unchanged; both can be on (the extra copies on cards 0 / 3
  hold the wider of the two k). With OWN_QB_OFF=0 and OWN_QB_OFF_M=0 nothing changes: no new launch, no new memory.
  Needs f32 activations (as qb-off-1), OWN_MT_SMALL (default), six cards with 16/8 heads.

Who computes what (k = 4): card 1 heads 16-19 (own rows), card 3 heads 28-31 (extra copy), card 4 heads 48-51 (own
rows), card 0 heads 60-63 (extra copy). Extra copies: k x 512 rows per layer on cards 0 and 3 (~120 MB at k = 4).

Launches per layer (block path)
-------------------------------
  helper:  [new] its heavy neighbour's k heads for all M tokens: one RowsP<DenseRowsWS> launch (the WS form WsTab
           picks for a 4,096-row q_b at M tokens, the same row code), output into its arena staging (token t at
           xqm + t * k * 512); [new] QbmFlag (one sub-group: system release fence, then seq into the heavy card's
           flag word 128 + 16 * helper + 8); then its own q_b as today.
  heavy:   its q_b launch becomes QbmHeavyK: 2 * M * k pull sub-groups first (each polls its flag, acquires, copies
           one head of one token, 512 floats, by peer loads), then the launch's own rows (the finish rider at M <= 3
           and the 16 - 2k heads' rows in the form WsTab picks for (16 - 2k) * 512 rows). No new launch.
  rope:    unchanged: the block's one rope launch ropes all 16 heads after q_b (in-order queue).
  If the heavy q_b falls outside the checks' WS forms (OWN_MT_WS=0, or no OWN_MT_CK_FIN pick under the finish), it
  keeps dense_m's usual launch and runs the pull as a small launch after it (slower: + a launch, but correct).

Why the bits stay the same
--------------------------
  * q_b rows: the helpers run the same per-row code on the same packed bytes (own slice or a byte copy) and the
    same q_a-norm output, which every card computes identically. Every WS / G / GR form gives the one-token rows'
    sums bit for bit (the WS proof), so the form change on either card changes no value.
  * The pull is a copy of finished floats; the heavy card's q_b writes only the other heads' rows (no overlap).
  * Ordering: helper rows launch -> flag launch (system release) -> heavy polls, acquires (system), reads. The rope
    reads the pulled rows only in a later launch. Staging reuse: a helper overwrites its staging in layer L + 1 only
    after its layer-L output-a exchange, which waits for the heavy card's flag, raised after the heavy card's q_b
    launch (with the pull) has finished. Flag words: 128 + 16 d + 8 (qb-off-1 uses + 0..3, K7 [256, 856)).
  * Timeouts follow the exchanges: XSPIN polls, then the poison word and xerr = 1 + helper.

The arithmetic (per layer, us; 40 layers per check; tg95b timeline + ck-2's numbers)
-----------------------------------------------------------------------------------
  G  = heavy - light arrival at output-a. tg95b: 21.2 (M2), 18.0 (M4), 25.1 (M5); ck-2 shrinks the heavy q_b more
       than the light one (Q8 34.5 -> 25.5 vs 20.6 -> 16.0 at M2; 44.1 -> 28.4 vs 18.3 -> 16.7 at M3), so G'(2) ~ 16,
       G'(3) ~ 17; M6 ~ 23 (estimate; no M6/M3 timeline yet).
  m  = the heavy card's saving per head moved (its launch's marginal cost): 1.15, 1.35, 1.74, 1.85, 1.98 (M2..M6).
  a  = a helper's cost per head in a launch of its own (the light card's per-head average, which small launches
       pay): 1.88, 2.01, 2.14, 2.38, 2.51.
  f  = the flag launch, ~1.3 us (as a small rope launch). The pull (16-96 KB) runs inside the heavy launch while
       its other rows run: the helpers start at the same time as the heavy card (q_b start times differ by ~0.3 us
       in tg95b) and finish k * a + f = 9-11 us in, before the heavy launch's 16-18 us end, so it is hidden.
  All four light cards are helpers, so: gain = min(2 k m, G - k a - f).
        k=1   k=2   k=3    k=4    best                  pessimistic (a + 0.6, f = 2.5, G - 4)
  M=2   2.3   4.6   6.9    7.2    k4  7.2 = 0.29 ms     0.18 ms (k2)
  M=3   2.7   5.4   8.1    7.7    k3  8.1 = 0.32 ms     0.21 ms (k2)
  M=4   3.5   7.0  10.3    8.1    k3 10.3 = 0.41 ms     0.24 ms (k2)
  M=5   3.7   7.4  11.1   14.3    k4 14.3 = 0.57 ms     0.39 ms (k3)
  M=6   4.0   7.9  11.9   11.7    k3 11.9 = 0.48 ms     0.32 ms (k2)
  ck2tok predicted 0.2-0.26 (M2) and 0.3-0.4 (M3-6) for ~3 heads per helper: consistent.

The fused variant (helper rows inside its own q_b launch, written straight to the heavy card): not used
  * A helper's q_b launch (4,096 + k * 512 rows) runs as one wave, so the extra rows finish only at its end:
    M2 k4: 16.0 + 4 x 1.2 = 20.8 us after the start, against the heavy launch's 16.3 us end -> the heavy card
    waits ~4.5 us; gain 4.7 us/layer (0.19 ms) instead of 7.2.
  * Writing into the heavy card means peer stores (~1 GB/s): M * k * 2 KB = 16-48 KB per helper = 16-48 us. Far too
    slow; hence local staging + the heavy card's peer loads (25-37 GB/s).
  * No rope launch is needed in either variant: the block path's single rope launch already covers all 16 heads.
  * Possible follow-up (not in the patch): raise the flag from the helper rows launch's last work-group (a finished
    work-group counter) to drop the ~1.3 us flag launch: + ~0.05 ms per check where the helper side is the limit.

What the gate should test (main thread)
---------------------------------------
  1. Bits: OWN_QB_OFF_M=4,3,3,4,3 against tp96's best config (OWN_MT_CK=1, OWN_MT_CK_FIN on): identical tokens and
     logprob-level outputs on the usual prompts, including long ones (checks of every size 2..6 must occur).
  2. Speed: guessing tok/s and per-check time by M; also OWN_QB_OFF_M=3 and =2.
  3. A check timeline (OWN_TIMELINE_CHECKS): the heavy cards' QbmHeavyK launch should be ~2 k m shorter than the
     plain q_b; if it is not, the pull waited (helpers late). Note: qbdiag_m.py's q_b matcher also catches the
     helpers' new offload launch (RowsP<DenseRowsWS<...40u...>> before the own q_b) - count two per layer there.
  4. Start-up print: "query-b offload (OWN_QB_OFF=0, ...; blocks OWN_QB_OFF_M=4,3,3,4,3): card 2 (heads 16-31): card 1
     computes up to 16-19 (own rows), card 3 28-31 (extra copy); ...".

Risks
-----
  * If a helper reaches its q_b more than ~7 us after the heavy card (the heavy launch's slack), the heavy card
    spins in its pull sub-groups and the gain shrinks; it cannot deadlock (the helper's path to its q_b waits only on
    flags the heavy card raised before its q_b).
  * The spinning pull sub-groups (<= 48) take a little of the heavy launch's threads.
  * New kernel instantiations: QbmHeavyK for the checks' WS forms (Q8 / Q6, riderless and with the finish, ~20),
    QbmFlag, QbmPullK: a few more seconds of build.
  * One-token steps: with OWN_QB_OFF=0 the serial phase-0 card order stays as today (the patch keeps qbo_ord unset).

Syntax check (syntax2.sh: build96's icpx flags, -fsyntax-only)
---------------------------------------------------------------
  12:36  tree2 (plain build, the one that ships)   exit 0, 0 errors, 31 s
         (the gate then took the cards again at 12:36; the script stopped as the rules say)
  13:34  tree2 -DOWN41_XWAIT                       exit 0, 0 errors, 30 s
  13:34  bf16 build (-DOWN41_ACT_BF16): 14 errors on the unpatched tree and the same 14 (file + message) with the
         patch: pre-existing, none added
