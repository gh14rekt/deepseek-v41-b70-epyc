linebench: can the draft head's stale slot read also hit the main model?            (helper, 2026-11-11)
==========================================================================================================

IN PLAIN WORDS
--------------
* The two stale reads came from the draft head's tiny exchange. At git HEAD every card's 16-byte result sits right
  next to the others (6 x 16 B in a 96-byte row). So one 64-byte memory line holds the results of up to four
  sending cards AND the receiving card's own result, which the receiver writes itself. That breaks the rule the
  project already learned the hard way (k7-1, tg96): a line that other cards write into must be written by that one
  card only, and never by the receiver. k7-1 broke the same rule and failed every run; k7-2 obeyed it and passed.
* The main model never breaks that rule at 64 bytes. Every exchange it runs keeps each card's rows on whole 64-byte
  lines, and all but one kind of exchange copy by LOADS (the receiver fetches the rows itself, nothing is written
  into its memory by another card except the flag words, each alone on its own 64-byte line).
* The one exception is the h exchange (output-b rows and FFN rows, 3.4 KB per card) in one-token steps and in
  2-token checks: it is a PUSH, like the draft head. Its card boundaries are 64-byte aligned, but two of them
  (rows 848 and 3408) fall in the middle of a 128-byte line. If the hardware's unit of this problem were 128 bytes,
  the main model would be exposed there (cards 0/1 and 3/4). Whether the unit is 64 or 128 bytes cannot be read
  from the code; the bench measures it (arm D and arm H).
* Code reading says: H1 (line sharing) is the likely cause. H2 (flag overtaking data over PCIe) is unlikely: the
  main model's h push runs ~80 times per token with the same kernel and the same "read in the next launch" pattern,
  and at the draft head's rate it would have broken bit-exact answers many times over. H3 (stale cache in the
  receiver) is only plausible as a side effect of the same line sharing.
* The bench (six cards, ~1 minute of gate time, 3 x 20 s of light traffic) reproduces the draft head's pattern in
  five layouts and says which of these is true. The coordinator runs gate_linebench.sh.

FILES
-----
  linebench.cpp            the bench (one source; XchgP included unchanged from the engine header snapshot)
  src/                     git HEAD (c62e09248) snapshot of the engine kernel headers it includes; src/HEAD.txt has
                           the sha256 of each. XchgP there is byte-identical to the working tree's.
  build.sh                 the build (waits for: no icpx, no six.active, empty locks/; holds locks/build-linebench)
  bin/linebench            the binary (built by build.sh; logs/build.log)
  run_card0.sh             one-card plumbing runs on card 0 only (helper-allowed; logs/one_*.log, logs/one_runs.txt)
  gate_linebench.sh        THE SIX-CARD GATE (coordinator): runs/linebench/summary.txt + hot/cold/cold8 logs
  audit_bounds.py          CPU-only: prints every exchange's per-card row bounds and which 64/128/256-byte lines are
                           shared (python3 -I audit_bounds.py)

1. AUDIT (code reading, CPU only)
---------------------------------
Model: hidden 5120, mid 2304, output-a 8192 rows, 64 heads x 512, six cards, default row weights (tp_setup split by
16 rows), OWN_TP_HEADS 3,3,3,3,2,2 for blocks >= 16 tokens (own_run_v41 default), OWN_XPULL=1 with xpull_min 8192
bytes (largest card slice x slots decides pull vs push), OWN_MT_XPUSH=1, OWN_MT_DSPLIT on (blocks >= 4), OWN_XLL /
OWN_K7 / OWN_XTAIL / OWN_QB_OFF off (defaults). Arena offsets in floats from Backend41's tp setup + mt_offsets:
xoa 1024, xob 9216, xact 14336, xeng 30464, xoaM 81664, xobM 2244352, xactM 3596032, xengM 7853824,
xdrM 21370624 (HEAD), xfcM, xhoM after it; every region base is a multiple of 32 floats (128 bytes) from the
arena start (a large malloc_device allocation, page aligned).
Flags: word 16*d of every arena (sender d), poison word 96. A "shared line" below = a line holding rows of two cards.

 # | site (engine call)                    | when                | kernel                       | region, stride, slots | per-card rows (floats)                 | 64 B shared | 128 B shared                         | receiver writes lines peers push into? | push data -> flag (H2)?
---+---------------------------------------+---------------------+------------------------------+-----------------------+----------------------------------------+-------------+--------------------------------------+----------------------------------------+------------------------
 1 | output-a (arm_xtail XP_OA, oa_run)    | one-token steps     | XchgPull (8192 B >= 8192)    | xoa, 8192, 1          | 0,1024,2048,4096,5120,6144,8192        | no          | no                                   | no (pull: only flags arrive)           | no
 2 | output-b (case 2, XP_H)               | one-token steps     | XchgP PUSH, 1 WG (3456 B)    | xob, 5120, 1          | 0,848,1696,2560,3408,4256,5120         | no          | YES: [832,864) cards 0|1, [3392,3424) cards 3|4 | only at 128 B: own half written by the output-b gemv's per-row stores, other half pushed by one peer | YES
 3 | expert act (case 3, XP_ACT)           | one-token steps     | XchgPull (10752 B)           | xact, 2304, 7         | 0,384,768,1152,1536,1920,2304          | no          | no                                   | no                                     | no
 4 | FFN rows (case 4, XP_H, MoeCombineA)  | one-token steps     | XchgP PUSH, 1 WG             | xob (same as 2)       | as 2                                   | no          | as 2                                 | as 2 (MoeCombineA: one item per row, contiguous) | YES
 5 | engram kv (XP_ENG, mode 1 then 2)     | step start          | XchgPull (34 KB)             | xeng, 25600, 2        | 0,4256,8528,12800,17056,21328,25600    | no          | 8528, 21328 (pull: receiver writes both halves itself) | no                       | no
 6 | output-a, blocks < 16 (xchg_m XP_OA)  | checks 2-6, blocks  | XchgPull / XchgPull2 (dsplit)| xoaM, 8192, M         | as 1 (+ dsplit tokens x 400 floats)    | no          | no (dsplit: pull)                    | no                                     | no
 7 | output-a, blocks >= 16 (XP_OAP)       | prompt blocks       | XchgPair (xhoM) + XchgPull   | xoaM / xhoM           | 0,1536,3072,4608,6144,7168,8192; pair units of 2048 | no | no                                 | no                                     | no
 8 | output-b + FFN rows, blocks (XP_H)    | M = 2: checks of 2  | XchgPushM + XchgP(nslot 0) PUSH | xobM, 5120, M      | as 2                                   | no          | as 2 (M = 2 only)                    | as 2 (M = 2 only)                      | YES (M = 2)
   |                                       | M >= 3              | XchgPull                     |                       |                                        | no          | pull                                 | no                                     | no
 9 | expert act, blocks (XP_ACT)           | blocks              | XchgPull / XchgPull2         | xactM, 2304, 7M       | as 3                                   | no          | no                                   | no                                     | no
10 | engram kv, blocks (XP_ENG)            | blocks              | XchgPull mode 1 + 2          | xengM, 25600, 2M      | as 5                                   | no          | pull                                 | no                                     | no
11 | flags of every exchange               | always              | XchgP / XchgPull / XchgPair  | [0, 1024): 16*d, 96   | one sender per word                    | no          | flag pairs (0,1), (2,3), (4,5)       | receiver only polls (atomic RMW)       | it is the flag
12 | DRAFT HEAD at HEAD (dr_head)          | draft rows          | XchgP PUSH, 1 WG, part -1    | xdrM, row 24, slot 4  | slot c = [4c, 4c+4)                    | YES: up to 4 senders + receiver per line | 6 slots per line            | YES: DraftBest / DraftSumExp scalar stores | YES
13 | draft head, working-tree fix          | draft rows          | XchgP PUSH                   | xdrM (128 B al.), row 192, slot 32 | slot c alone in 128 B   | no          | no                                   | no                                     | YES
14 | draft dr_inject (xfcM, XP_H)          | after checks        | n <= 2 push, n >= 3 pull     | xfcM, 5120, n         | as 2                                   | no          | as 2 (n <= 2)                        | as 2 (draft only, not the answer)      | n <= 2
15 | draft stages (5 rows: XP_H/ACT/OAD)   | draft steps         | XchgPull                     | xobM / xactM / xoaM   | as 2 / 3 / 1                           | no          | pull                                 | no                                     | no
Off by default (not audited further): OWN_K7 (XchgPK7: k7-2 is line-separated), OWN_QB_OFF / QB_OFF_M (compiled out
/ off), OWN_XLL (banned), OWN_XTAIL (XchgP inside the producer), OWN_MT_XPUSH=0/2, OWN_XPULL=0 (every exchange a push:
then rows 1, 3, 5 ... are pushes too; their 64 B bounds hold, 128 B shares as listed).

Answers:
* H1 at 64 bytes: the main model is NOT exposed anywhere. The draft head at HEAD is the only exchange whose senders
  share 64-byte lines and whose receiver stores into lines that peers push into.
* H1 at 128 bytes: exposed only in the h push (rows 2, 4, 8 with M = 2): lines [832,864) and [3392,3424) of every
  token row of xob / xobM. (Pull exchanges cannot lose a pushed row: nothing but flags is pushed into them.) The flag
  words share 128-byte lines in pairs, but there the receiver only polls, and no exchange ever timed out outside the
  K7 runs of tg96 (grep "timed out" runs/*/*.log), so lost flags at 128 B have never been seen in millions of waits.
* H2: the exchanges that rely on push-data-then-flag ordering are XchgP with slots (rows 2, 4, the draft head 12/13)
  and XchgPushM + XchgP(nslot 0) (rows 8, 14 for 2 tokens). The IGC dump in tools/bench/xchg_direct_bench.cpp says
  memory_scope::system fences are emitted as GPU-scope LSC fences, so the order between data and flag at the
  receiver rests on PCIe posted-write order (Relaxed Ordering is enabled). Pull exchanges do not rely on it (the
  receiver's loads are issued after it saw the flag, the data was finished before the flag left).

2. VERDICT FROM CODE READING
----------------------------
H1 (line sharing): LIKELY. The HEAD layout puts slots of several senders and the receiver's own scalar stores
  (DraftBest: words 0, 1, 3; DraftSumExp: reads word 0, stores word 2) in one 64-byte line. This is exactly the
  layout that made k7-1 lose words on six cards ("a line written back by the receiver could cover a peer's newer
  words", sycl_v41_k7.hpp header, k7/README.md), and the one-card bench could not show it. The symptom also fits:
  either a peer's whole slot is an older one with a lower best value (same guess, different sum), or the receiver's
  own word 0 read back old inside DraftSumExp, so it pushed the right best value with a sum taken against the wrong
  maximum (same guess, different confidence, on every card). Both are "a write into a shared line went missing".
H2 (flag overtakes data): UNLIKELY as the cause. The main model's h push uses the same XchgP, the same fence/flag
  code and the same "consumer is the next launch" pattern ~80 times per token (one-token steps), i.e. ~300,000
  slot deliveries per 128-token answer. At the draft head's observed rate (~8e-6 per delivery: 2 events in ~50,000
  rounds x 5 peers seen by card 0) that is ~2-3 stale h rows per answer, and plain answers / traces are compared
  bit for bit in every gate (SPEED128_SAME, TRACE_IDENTICAL) without a miss. Also, to be seen at all, a reorder
  would have to outlast a whole launch gap (several us) between XchgP's wait and the reading launch.
H3 (stale cache in the receiver): UNLIKELY on its own. XchgP's acquire fence invalidates L1 (fence.ugm.invalidate),
  DraftPick is a later launch, and the main model re-reads the same h region every layer in the same way. A stale
  L2 line would need inbound peer writes not to update the receiver's L2, which would fail almost every round, not
  2 in 50,000. What remains is a rare race between the receiver's own access to a line and a peer's write landing in
  the same line, i.e. H1 again. The bench still classifies "stale in the reading launch only" (L1) separately.

3. THE BENCH
------------
Per exchange k (the same sequence on all six cards, exchange number k + 1 as XchgP's seq, 8 rows per layout used
round-robin like the engine's 8 draft rows, adjacent rows sharing lines as at HEAD):
  [churn]   optional: every card reads --churn-mb MiB before every --churn-every-th exchange (evicts the rows)
  writer    DraftBest's stores: one sub-group, lane 0 stores words 0, 1, 3 of the card's own slot (scalars)
  sumexp    DraftSumExp's shape: 512 items read word 0, exp-sum over 21,547 floats, item 0 stores word 2 = the
            exchange number it READ in word 0 (so a stale read of word 0 by the sender shows up as a stale word 2)
  xchg      ops41sycl::XchgP unchanged, launched as Backend41::launch_wg(c, 256, ...): off = row, stride = row,
            nslot 1, r0 = slot * c, r1 = r0 + 4 (the draft head's xchg(c, off, row, 1, slot c, slot c + 4))
  reader    DraftPick's loads (one item: words 0, 1 of all six slots, then 2 and 0 again, then 3), every word checked
            against (k << 5 | card << 2 | word); on a mismatch an acquire fence + re-read ("imm"), then up to 4,096
            fenced re-reads ("polls": how long until fresh data shows up, if it does)
  recheck   one exchange later: re-read ("later") and the sender's own copy over PCIe ("snd")
Layouts ("arms", blocks of 64 exchanges each, cycling A C D B H):
  A  slot 4   git HEAD layout (row 24 floats)                       -> reproduces the defect
  C  slot 4   as A, but the receiver never touches the shared row before the wait: its own slot lives in a separate
              shadow buffer; XchgP mode 1 with P[me] = shadow (push + flags into the peers' real arenas), then XchgP
              mode 2 (wait). Senders still share lines.            -> separates "receiver stores" from the rest
  D  slot 16  each slot alone on a 64-byte line, two per 128-byte line -> is the unit 128 bytes?
  B  slot 32  the working-tree fix (128-byte slots)                -> does the fix hold?
  H  rows     the main model's one-token h exchange itself: the card's rows [0,848,...,5120) stored as the output-b
              gemv does (one sub-group per row, lane 0; even k) or as MoeCombineA (one item per row; odd k), XchgP
              pushes them, a 20-work-group consumer checks all 5,120 rows -> is the main model exposed?
Classes printed per arm (stale reads by receiver x sender, then): w2only (only word 2 old: the sender's sumexp read an
old word 0), whole (all four words of one older exchange), other; immfresh (fresh right after an acquire fence in the
same launch = an L1 copy), late (fresh one exchange later), still (still old one exchange later = lost), sndstale (the
sender's own copy is old too = wrong before it was pushed); ages (1-8 exchanges = the previous use of that row);
fresh-while-re-reading (the data arrived during the reader's polls = it came late).
Engine rate for comparison: ~4e-5 per receiver-exchange (2 in ~50,000 rounds on card 0).

Gate runs (gate_linebench.sh; each run <= 20 s of six-card traffic, binary self-stops, hard cap 25 s; 30 s gaps):
  hot    all arms back to back (rows stay cached)
  cold   64 MiB read by every card before every 8th exchange: rows evicted between uses, as in the engine (a draft
         step's 5 rows come between ~14 ms of target work streaming GBs through the caches)
  cold8  as cold, arms switching every 8 exchanges (each arm's block starts cold)

What each outcome proves:
  A > 0, B = 0, D = 0, H = 0   line sharing at 64 B is the cause; the fix (B) holds; the main model is not exposed.
                               C = 0 as well: the receiver's own stores into shared lines are needed.
                               C > 0: several senders in one 64-byte line are enough (the fix covers that too).
  D > 0 or H > 0               the unit is 128 bytes: the main model's h push (rows 2, 4, 8) IS exposed at rows
                               832-863 / 3392-3423 -> apply the fix in section 4 before trusting long answers.
  B > 0                        padding does not help: H2 or H3. The classes say which: late / fresh-while-re-reading
                               -> flag before data (H2); immfresh -> a stale L1 copy (H3); still with sndstale
                               -> wrong on the sender. Then every push exchange of the main model is exposed in
                               principle (rows 2, 4, 8): section 4.
  all arms 0                   not reproduced: with N_A exchanges of arm A the 95 % upper bound on the rate is
                               3 / (6 N_A) per receiver-exchange; if that is well under the engine's ~4e-5, the
                               engine's surroundings matter (other traffic / timing); rerun the gate for more
                               samples or add the engine's head kernels.
  any TIMEOUT                  a lost FLAG (or a stalled card): look at which arm ran (summary line) and the kernel log.
Cross-receiver line: the same (exchange, sender) stale on several receivers means it was wrong at the sender
(sumexp read an old word 0, or the sender pushed an old slot), not lost on the way.

4. SMALLEST BIT-EXACT FIXES (only if the bench says the main model is exposed)
-----------------------------------------------------------------------------
* 128-byte unit (arm D or H stale): make the h exchange a pull. One setting, no code: OWN_XPULL_MIN=3456 (or any
  value <= 864 rows x 4 bytes). use_pull(XP_H, 1) then picks XchgPull for rows 2 and 4 and xchg_m picks it for 2-token
  blocks (row 8) and dr_inject (row 14); nothing is pushed into a receiver's data lines any more, only flags.
  XchgPull copies the same floats bit for bit (pure copies), so traces must stay identical. Cost: one PCIe read round
  trip per h exchange instead of a push (80 per token); measure plain tok/s A/B before making it the default
  (Backend41::Options::xpull_min). The draft head (part -1) stays a push and keeps its 128-byte slots.
  Zero-cost alternative (more code): split model rows in units of 32 (tp_setup's split(g.h, c, 32, ...)) so every
  card boundary is 128-byte aligned: [0,832,1696,2560,3392,4256,5120] (cards hold 832/864 rows). Every row is
  computed by the same per-row code on whichever card, so the bits stay; but it moves the output-b / ffn_down /
  dsp.fc row slices between cards 0/1 and 3/4 (upload) and must pass the full trace gate.
* Flags (only if a 128-byte unit AND time-outs appear): flag words 32 * d instead of 16 * d (one 128-byte line per
  sender) touches every exchange kernel; no evidence for it so far.
* H2 (arm B "late"): pulls for the main model as above (pull does not depend on posted-write order). For the draft
  head, either a pull form (give it a part with bounds) or carry the exchange number in the slot's word 3 and have
  DraftPick wait until every slot's word 3 equals it (data-carried number, the XLL idea), on 128-byte slots.
* Draft head itself: the working-tree fix (DR_SLOT = 32, 128-byte aligned rows) is the right shape for H1. It does not
  change the guesses' bits (the draft only proposes), only removes the shared lines.

5. HOW TO RUN
-------------
  build:      ./build.sh                                  (waits for its turn; logs/build.log)
  one card:   ./run_card0.sh                              (helper-allowed; card 0 only; logs/one_runs.txt)
  six cards:  ./gate_linebench.sh                         (coordinator; runs/linebench/summary.txt)
  by hand:    NEOReadDebugKeys=1 DisableIndirectAccess=1 ZES_ENABLE_SYSMAN=1 bin/linebench --secs=20
              [--churn-mb=64 --churn-every=8] [--blk=64] [--arms=ACDBH]
Exit codes: 0 done (stale reads are findings), 1 time-out (or plumbing FAIL), 2 refused setup.

6. STATUS
---------
2026-11-11 22:08  build OK (bin/linebench, logs/build.log: syntax + AOT bmg_g31, 8 s). Source re-read after the build:
                  XchgP field order / modes, the C arm's mode 1 (P[me] = shadow) + mode 2, row ring (8 rows per arm:
                  a peer can push at most two exchanges ahead of a reader, so no row is rewritten before its reader and recheck),
                  the plumbing expectations (lost: whole + still; late: whole + late; sender word 2: w2only + still on
                  every receiver, + sndstale on peers except arm C) all checked by hand.
                  One-card plumbing queued as user unit linebench-card0 (run_card0.sh): it waits for 3 quiet minutes
                  (no six.active, no lock in locks/, no icpx, no engine run), so it runs after tg102.
                  The coordinator's tg102 already carries the draft-head padding (DR_SLOT 32); this gate is the cause check.
2026-11-11 22:38  build rule (coordinator reminder): build.sh starts only with no icpx, no six.active, an empty locks/
                  and MemAvailable >= 6 GiB, holds locks/build-linebench, and now also kills its compile (exit 99) if
                  six.active appears or MemAvailable drops under 3 GiB mid-build. The one build so far ran 22:08:05-13
                  (six.active absent at start; probe2124 touched it at 22:08:12.5, its probe passed rc 0). No rebuild
                  is planned; run_card0.sh also waits while any icpx runs.
