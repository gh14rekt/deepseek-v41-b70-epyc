qb-off-3.patch: qb-off-2's hang in tg97 (h2qbm), cause and fix; same switch (OWN_QB_OFF_M), same values
=========================================================================================================
2026-11-11, helper (CPU only; nothing run on a card). Patch: /home/steve/dsv41-work/qboff/qb-off-3.patch (252 lines),
against the repo working tree as it stands (= src97: qb-off-2 + k7-2 in; git apply --check ok). Files:
kernels/sycl_v41_qboff.hpp (QbmFlag, QbmPull, QbmHeavyK, QbmPullK), backend_sycl_v41.hpp (qbm_pull, qbm_heavy_launch),
backend_sycl_v41_mt.inc (the block step's error message). own_run_v41.cpp and the switches are unchanged.
Work copies: m3/a (repo) and m3/b (patched); syntax tree: tree3 (repo + patch), tree3a (repo); script syntax3.sh.

What was wrong (plain words)
----------------------------
The 16-head card waited for its helpers' "done" flag in the wrong way. In qb-off-2 every one of its 2 x M x k pull
sub-groups polled the flag from all 32 lanes: at M = 2, k = 4 that is 256 lanes per flag word, 512 in all, each
poll an atomic read-modify-write (the compiler emits the relaxed system-scope load as atomic_or; k7/isa2). Production
(XchgP, XchgPull, K7) polls each flag word from ONE item per work-group. So (1) the one line the helper's flag store
must land in was under a constant stream of read-modify-writes, which most likely kept the flag from being seen;
(2) one "poll" was hundreds of serialized atomics, so the 5,000,000-poll timeout (~0.9 s at one poller) would have
taken tens of seconds: the driver's ~5 s job timeout reset both cards first, which is why no timeout message came.
Second, smaller faults fixed with it: QbmFlag fenced in every item before the barrier (oneAPI 2026.1 folds that into
a work-group fence; harmless here because the helper's rows come from an earlier launch, but not the proven form);
the staging was read with plain cached loads; and each lane copied its head in 4 dependent peer loads (4 PCIe round
trips, ~11-16 us) where one round trip suffices.

How sure: medium, about 60-70 %. What is certain: h2 (same settings without OWN_QB_OFF_M) passed and h2qbm hung both
16-head cards within 0.65 s; by reading, the addresses, flag numbers, launch order, the helpers' path to their flag
(no wait on the heavy card before it, no host-thread cycle, a helper exception would have been reported first) and
the WS rows (no work-group barriers) are all right, and the only thing qb-off-2 does that no working exchange does is
the 256-lanes-per-word polling. What is not proven: that such polling can hide a peer's store. Either way qb-off-3 now
reports instead of hanging: if a flag still does not come, the step fails within ~1 s with
  card <pci>: query-b offload (OWN_QB_OFF_M) timed out waiting for card <helper>'s flag (arena word <w>, seq <s>)
(w = 128 + 16 x helper + 8; s = the per-card counter, 1 at the first layer of the first block). This message is
checked before the exchange messages, since the heavy card's helpers may time out after it.

What changed
------------
  * Pull: the heavy card's q_b launch starts with 2 g pull work-groups (g = ceil(M k 512 / 4096) = 1..3 per helper),
    then dense_m's rows from work-group 2 g on (whole work-groups, so every row sits where it would alone).
    In each pull work-group item 0 alone runs XchgP's wait (poison, relaxed system-scope polls, err), then the
    system-scope acquire fence in that item, then a work-group barrier; then all 512 items copy, 8 words each, all
    loads issued before the first store, loads L1-uncached (WsLd's annotated_ptr read hint), 32-bit words.
    At most 3 pollers per flag word (XchgPull's work-groups: up to 64 per word, each one item per word).
  * Flag (helper): xchg_tail's form: barrier, then item 0 fences (release, system) and stores seq.
  * Timeout: err[0] = 1 + helper (as the exchanges), err[2] = 1 + flag word, err[3] = seq; xerr has 4 words and
    only [0], [1] were used. Host: the message above.
  * Same as qb-off-2: the helper's rows launch and staging (arena xqm), flag words, seq counters, switch parsing,
    the fallback (pull as its own small launch after dense_m's launch when the form is not a checks' WS form).
Line ownership (k7-1's rules): each flag line is written only by its helper (and polled only by the heavy card,
one word); the staging only by the helper (read by the heavy card after the wait, nothing reads it before in that
launch); the query rows only by the heavy card. Nobody stores to a line a peer writes.

Why the bits stay the same
--------------------------
Unchanged from qb-off-2: the helper's rows are the same per-row code on the same bytes and the same replicated q_a
norm output (any WS form gives the one-token sums bit for bit); the pull is a copy of 32-bit words; the heavy card's
rows are the same rows in the same form, only moved by whole work-groups (no WS form reads its work-group number or
uses a barrier); the rope reads q in the next launch.

Does the separate helper launch still pay? (reconciled with ck2tok96 section 4 lever 2 and 1.5)
---------------------------------------------------------------------------------------------
ck2tok96's "separate launch -> ~0" used qb-off-1's measured one-token helper cost (diag-tg95b-k4.txt): rows 7.71 us
for 2,048 rows (= the "3.8 ns per row", which already contains that launch's ~3.8 us fixed cost: the marginal rate
is 1.89 ns) plus 5.3 us = rope 1.04 + push 3.85 + gaps, plus a push at 2 GB/s growing with M. qb-off-2/3 has no push
(the heavy card pulls at 25-37 GB/s inside its own q_b launch) and no helper rope (the heavy card's one rope launch
covers all 16 heads); it adds only a 32-item flag launch (~1.1 us). With the study's own inputs (q_b pace/light per
check, M2..M5: 1102/721, 1224/781, 1274/734, 1395/813 us = 2.33 / 2.70 / 3.30 / 3.55 ns per row; lead 15.5 / 18.4 /
19.8 / 21.8 us per layer; qbm_levers.py, gain = min(2 k 512 r, lead - helper cost), heavy-card stall checked):
                                                                  M=2    M=3    M=4    M=5   (ms per check, best k)
  central: own launch 3.84 us + k 512 r + flag 1.1                 0.28   0.33   0.39   0.44  (k=3 at every M)
  own launch scaled by M (7.71 us x r_M / r_1 x k / 4) + flag      0.29   0.33   0.35   0.39  (k=3)
  study's numbers taken literally, push removed (3.8 ns + 5.3 us)  0.19   0.29   0.35   0.43  (k=2 at M2, else 3)
  pessimistic: scaled launch, helper 2 us late, pull 4.1 us + 6 GB/s 0.21  0.28   0.27   0.31
  the study's x0.8 on the pessimistic row                          0.17   0.23   0.22   0.25
So it clears 0.15 ms per check at every M, with M=2 the thin one (0.15-0.19 if the study's 5.3 us were all real).
Per guessing round (levers96.py's weights, M6 = M5, zero-guess checks 0): central 0.25 ms (code) / 0.31 (analysis);
pessimistic x0.8: 0.15 / 0.19. The heavy card's pull is hidden in every case (flag at ~10-12 us + one round trip +
bytes, against its 20-24 us shortened launch); M5 pessimistic shows a 0.2 us stall.
Why the study found best k = 2 at M3-M5: its helper cost has the push term k 512 M 4 B / 2 GB/s (3-5 us per layer
at k = 2-3); with a pull that term goes and k = 3 is best everywhere.
The study's preferred form (rows riding the helper's own q_b launch) wins over this only if the moved rows finish
early in that launch: with them first in a launch that finishes in one wave they finish near its end (M2 k3: ~21.6
us vs the heavy card's ~20.4 us shortened launch: a ~3 us stall, 0.16-0.24 ms); in several waves it could reach
0.38-0.56 ms but would need an in-launch hand-over (xchg_tail form + L1-uncached) and a bench of when a launch's
first rows finish. Not measured, so qb-off-3 keeps the separate launch; that form is a later option.

What the gate should run (main thread)
--------------------------------------
  1. A short first run: h2qb3 (OWN_PROMPT_BLOCK=2 OWN_QB_OFF_M=3) with OWN_TIMELINE_CHECKS. Pass: TRACE_IDENTICAL +
     IDS40_SAME; the heavy cards' q_b launch ~2 x 3 x 512 x r shorter. Fail: the new message names the helper, the
     flag word and seq (send it to me), and the cards are not lost.
  2. Then the tg97 qb arms with OWN_QB_OFF_M=3 (k = 3 at every M, the best in all four rows above) and =2 (the
     pessimistic choice); drop 4,3,3,4,3 (k = 4 is best nowhere in the reconciled numbers).
  3. Speed: per-check time by M against the same run without OWN_QB_OFF_M; expected 0.28-0.44 ms per check
     (central), 0.17-0.25 at worst.

Syntax check (syntax3.sh: build97's icpx flags, -fsyntax-only; only after six.active was absent 3 minutes)
---------------------------------------------------------------------------------------------------------
  14:55  stopped at once: a build lock (locks/build-xll) was present; the script now waits for no build lock,
         no six.active and >= 5 GB available, 3 minutes in a row
  14:59  tree3 (plain build, the one that ships)   exit 0, 0 errors, 31 s (only icpx's usual -ffp-contract warning)
  15:00  tree3 -DOWN41_XWAIT                       exit 0, 0 errors, 30 s
  15:00  bf16 build (-DOWN41_ACT_BF16): 14 errors on the unpatched tree (tree3a) and the same 14 (file + message)
         with the patch: pre-existing, none added
