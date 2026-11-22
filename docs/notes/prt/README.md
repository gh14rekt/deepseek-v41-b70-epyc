# prt-1: prompt work that every card repeats, split across the six cards (OWN_PRT)

Helper "prt", 2026-11-13. Base: lab HEAD 630371f1b (tp112 sources). Work tree: `tree/` (git: commit `base` = HEAD's
engine; working changes = prt-1). Patch: `prt-1.patch` (against lab HEAD). Binary: `bin/own_run_v41_prt`.

## In plain words (summary; kept current)

- In production prompt reading (blocks of 512 as two halves of 256), every card computes some things for every token
  although each card only needs a share of the work: the router (which experts each token uses) and the q_a + kv rows
  at the start of every attention. prt-1 lets each card do one sixth of the tokens and then copies the results to the
  other cards (bits copied, nothing recomputed differently), so the answers stay bit for bit the same.
- Switch `OWN_PRT` (default 0 = today's engine, nothing changes): bit 1 = router split, bit 2 = q_a + kv split (PX
  halves only; plain blocks already split q_a + kv by rows since qkv-1). `OWN_PRT=3` = both.
- Expected (card 2, one 512-token piece of ~725 ms): router ~-8 to -10 ms (not -20: most of the RoutePMRows launch is
  the shared expert's rows, which are already split), q_a + kv ~-35 to -45 ms. Together ~-6 % of a 3K read.
- STATUS (2026-11-13 21:49): patch `prt-1.patch` (`git apply --check` OK against lab HEAD 630371f1b and aa0d50916,
  no engine changes between them); engine built `bin/own_run_v41_prt` (1,333 s, exit 0; the one "Undefined function
  ...prefetch_ul4" warning is in tp112's build log too). Exactness batch ex1 queued (`prt-ex1` unit, behind tg112 and
  idxsplit's runs); then ex2, ab1 (section 6).

## 1. Ledger: prompt-block work replicated on all six cards

Source: tp109 prompt timeline `runs/tlp109/tlp_px512.txt` (3K prompt, blocks 3-4, production px-512 + copy engine,
profiled: per-kernel times valid, overlap not). Tool: `tools/ledger.py` (classifies launches by kernel name and the
launch after them; mean per block = per 512-token piece). Card 2 is the critical card (busy minus exchange waits per
piece: card 0 637 ms, 1 704, 2 708, 3 662, 4 641, 5 656).

| work (card 2, per piece) | ms | launches x us | replicated? | split pays? |
|---|---|---|---|---|
| q_a + kv rows (1,280 + 512 rows x 5,120; Q8_0 27 layers, Q6_K 13) | 56.06 | 160 x 350.3 | YES in PX halves (qkv-1 splits plain blocks by rows, not halves) | YES: by tokens, gather 7 KB/token; ~-35..-45 ms. **prt-1 bit 2** |
| RoutePMRows (router top-k + FFN mix finish + shared gate/up rows) | 24.73 | 80 x 309.2 | only the top-k (and the 10 us finish); the shared expert's 2 x 384 rows are already split by rows (every card its own 384 of 2,304) | top-k part only: ~-1..-2 ms (rides with bit 1) |
| mix dot rows (SkDotsWM) | 14.43 | 160 x 90.2 | no: OWN_MT_DSPLIT already splits them by tokens | - |
| stream post / pre (HcPostPrePMG, HcPreAM, HcPostPM) | 12.78 | 166 x 77.0 | yes | NO: outputs are the 4 streams + x (100 KB per token, 25 MB per half-layer to gather) |
| router logits (H16 rows, 384 x 5,120) | 10.66 | 80 x 133.2 | yes | YES: by tokens, gather 48 bytes/token (6 ids + 6 weights); ~-7..-8 ms. **prt-1 bit 1** |
| RoutedQ2KF (layer 0's Q2_K routed down, generic kernel) | 9.33 | 2 x 4666 | no (rows split) | not a split: a slow kernel (4.67 ms vs ~1.55 ms for the other down launches); a packed bit-exact Q2_K form would save ~6 ms: a kernel task for the routed-expert helper |
| indexer q_b + compressor small rows | 5.79 | 24 x 241 | indexer q_b: yes in tp109, split since tp111 (OWN_IDX_SPLIT=1) | done |
| pre-norms (attn_norm, ffn_norm) | 3.26 | 160 x 20.4 | yes | no: xn read by every-token consumers (shared / routed experts, compressor) |
| H16 5,120-col rows: compressor kv / gate (+ indexer proj, split since tp111) | 3.23 | 30 x 108 | compressor: yes (~2.6 ms) | ~-2 ms at best (needs token ranges aligned to the pooling): below the 5 ms bar |
| expert groups (ExpertGroupPM) | 1.95 | 80 x 24.3 | yes | no: needs every token's picks |
| attention mix finish | 1.63 | 160 x 10.2 | yes | no (tiny) |
| engram gate | 1.02 | 4 x 256 | yes | no (writes the streams) |
| q_a / kv norms (SkNormPairWM) | 0.62 | 82 x 7.6 | yes | no (tiny) |

Gather costs: a copy-engine push per half-layer runs on the copy engine beside compute (~30 GB/s per card); the reader
pays one XchgWaitB launch (~1-2 us when the data is there) plus any wait if the data is late. Existing per-half-layer
pushes per card: X2 / X4 ~4.4 MB each, X3 ~13.8 MB, X1 output-a; bit 2 adds ~1.7 MB (48 tokens x 7 KB x 5 peers),
bit 1 ~1.4 KB.

## 2. Design

`OWN_PRT` bits (default 0: nothing changes, not even the arena layout). `OWN_PRT_MIN` (default 64): blocks / halves of
at least this many tokens (at most MTX = 256). `OWN_PRT_W="w0,...,w5"`: the cards' token weights (default 3,2,2,3,3,3:
at 256 tokens 48 / 32 / 32 / 48 / 48 / 48, the small shares on the two slowest cards). Shares are whole units of 16
tokens (section 3), cumulative rounding as idxsplit's ix_split. On when: mt_small, not checks (mt_heads), not the
draft's steps, not with OWN_QB_OFF_M, not with OWN_MT_IDSTAT, the dot rows in their own launches (OWN_MT_SKDOTS: the
router / q_a launches carry no rider); PX halves only with the copy engine (OWN_PX_BCS=1) and halves that are a
multiple of 16 tokens; plain blocks with the pull exchanges.

**Bit 1, router (phase 3a / 3b).** Card c computes the router logits of its tokens [u0, u1) only (gemv_m on
b.xn + u0 x 5120 -> b.router + u0 x 384, un tokens) and their top-k: RoutePMRows with m = un and the logits / ids /
probability pointers moved to token u0, the riders (FFN mix finish, shared gate + up rows of every token) unchanged
(RoutePM likewise without OWN_MT_RFUSE). ids and probabilities move into the arena (region xrtM: ids of every token,
then the probabilities, each 6 x mtba_n() words rounded to 16; token t at 6 t, as before), so peers can write them.
Then the card's share goes to every peer:
* PX halves: bcs_push (2 slots: ids rows [6 u0, 6 u1) and probability rows), waited for by XchgWaitB at the start of
  phase 3b (before ExpertGroupPM). px_layers runs phase 3a of both halves before phase 3b of either (A: X2 wait, 3a;
  B: X2 wait, 3a; A: router wait, 3b; B: router wait, 3b), so A's gather hides behind B's phase 3a and B's behind A's
  routed gate / up.
* Plain blocks: XchgPull mode 1 (publish) after the top-k, mode 2 (wait + copy) at the start of phase 3b.

**Bit 2, q_a + kv (phase 0a / 0b, PX halves).** Card c computes q_a's 1,280 rows and kv's 512 rows for its tokens only
(two gemv_m with un tokens on b.xn + u0 x 5120) into the arena region xqk (qkv-1's: token t at xqk + t x 1,792, q_a
rows then kv rows; half B at + 256 x 1,792), at the end of phase 0a, and pushes the rows [u0 x 1,792, u1 x 1,792)
(contiguous) to every peer. Phase 0b starts with XchgWaitB, then both norms read the gathered rows from xqk with
stride 1,792 (qkv-1's norm path), then q_b, rope, publish, index as before. px_layers runs phase 0a (+ the
previous layer's phase 5) of both halves before phase 0b of either (A: X4 wait, 5, 0a; B: X4 wait, 5, 0a; A: 0b..1b;
B: 0b..1b), so each half's gather runs beside the other half's work. Layers whose q_a / kv are not packed Q8_0 /
Q6_K pairs of the usual shape run as before.

Files: `backend/backend_sycl_v41_mt.inc` (prt_* helpers, the arena region, tpm_layer phases 0a / 0b / 3a / 3b,
route_shared_m's share, px_layers' two orders), `backend/backend_sycl_v41.hpp` (options, xqk for bit 2, BCS alignment
check), `planning/dsv41-fixtures/own_run_v41.cpp` (env parsing).

## 3. Why the bits stay the same

* Rows: every dense form computes each (row, token) with the same sums whatever the token count and form (the property
  every block size relies on; idxsplit's q_b / proj rows of 42-43 tokens and qkv-1's shares were checked bitwise). The
  shares are gemv_m calls of the same matrices on the same token rows; only the token count and output stride change.
* Top-k: RouteP of token t reads only token t's logits (and its probability slots for unpicked NaN ranks: identical on
  every card, because every card's arrays are identical after each gather) and writes only token t's ids / weights.
  A share is the whole block's launch restricted to some tokens.
* Exchanges copy bytes. The phase reorders in px_layers only move independent work (each half has its own token
  buffers, regions, expert groups and per-half flags; the reorders are deadlock-free because every wait targets a
  push queued earlier in the common host order).
* Units of 16 tokens: a share starts at a multiple of 16 tokens, so the dense forms' spare-token reads (token groups
  of up to 16, results past the share not stored) never go past the reads of a whole-block launch (round_up(M, 16)),
  inside the buffers' MTA tokens; the ids / probability rows of a share start on a 64-byte line (6 x 16 words = 6
  lines), and halves of a multiple of 16 tokens keep half B's rows on lines of their own, so no line is written by two
  copy engines. Pull rows: multiples of 4 words (the last card's end rounded up inside the region).

Hazards (pushes, the bcs-1 chain): router rows of half h are read through P4(h, L); a card's next producer of its
slice (P3A(h, L+1)) runs after its X2(h, L+1) wait, which each peer pushed after its P2B(h, L+1), after its P4(h, L)
and after its own wait for this card's router flag (so the source was read). q_a + kv rows of half h are read by
P0B(h, L); the next producer (P0A(h, L+1)) follows the X4(h, L) wait, pushed by each peer after its P4(h, L), after
its P0B(h, L) wait for this card's flag. Pulls: XchgPull's rule as idxsplit (the next layer's X2 exchange orders it).

## 4. Prediction (card 2, per 512-token piece)

| part | today | with the split | saved |
|---|---|---|---|
| router logits | 80 x 133 us = 10.7 ms | 32 tokens: ~30-40 us each (WsPb H16 bench: 32 tok 25.7, 64 tok 36.7 vs 111 at 256) | ~-7..-8 ms |
| router top-k (inside RoutePMRows) | ~10-30 us of 309 each (bench WS_SHARED 256 tok: 281 us incl. top-k) | 32 work-groups instead of 256 | ~-1..-2 ms |
| q_a + kv | 160 x 350 us = 56.1 ms | 32 tokens: ~100-120 us per half-layer (both matrices) | ~-35..-45 ms |
| cost | | 160 XchgWaitB (~1-2 us), late data if the copy engine lags | +0.3..+3 ms |

3K read (4.7 s today, ~6.5 pieces): bit 1 ~-1.2 %, bit 2 ~-5..-6 %.

## 5. Validation plan

Build (`build.sh`, build112.sh's flags) when no six.active / HOLD_BUILDS, MemAvailable >= 6 GiB. Six-card runs only via
`six.sh` (copy of rux6/six.sh, paths -> prt), launched with `systemd-run --user --unit prt-<tag>`.
1. Exactness (OWN_PX_CHECK=1): 3K trace in production mode (OWN_PROMPT_BLOCK=512 OWN_PX=1 OWN_PX_BIG=1) with
   OWN_PRT=1, 2, 3 vs runs/gm64/t3k_ref; 3K plain blocks of 256 and 64 with OWN_PRT=1 (pull path); prompt-1 traces
   h64 / h256 vs runs/ab1/base.trc (36 tokens: below OWN_PRT_MIN, unchanged) and with OWN_PRT_MIN=16 (36-token plain
   block through the split, some cards with no tokens).
2. Speed: 3K read OWN_PRT=0 / 3 / 3 / 0 alternated (and bit 1 alone), unprofiled, answers vs runs/e52/p3kplain-ids.txt;
   one 10K read each vs runs/tg107/p10k_bcs-ids.txt.

## 5b. Implementation notes (what the patch does, where)

* `own_run_v41.cpp`: OWN_PRT (0..15), OWN_PRT_MIN (floor 8: blocks of 2 tokens take OWN_CK2's router rows),
  OWN_PRT_W. Bits 4 / 8 are diagnostics: bit 2's / bit 1's gather waited for right after its push (the old phase
  order in px_layers), to measure what the reorders buy.
* `backend_sycl_v41.hpp`: options + constructor checks (F32 build only, tp >= 2, not with OWN_XLL); xqk is allocated
  with mtba_n() slots also for bit 2; bcs_setup's 64-byte checks include xrtM / prt_rs() / xqk; a startup line
  "OWN_PRT=...".
* `backend_sycl_v41_mt.inc`: arena region xrtM (2 x prt_rs() words) for ids / weights when OWN_PRT is set (mt_alloc
  points scm's ids / prob there; with OWN_PRT=0 nothing moves); helpers block "prt-1" (PrtPend, prt_split, prt_on,
  prt_qkv_on, prt_pull, prt_route_send / wait, prt_qkv_send, prt_q_wait); route_shared_m takes the share (u0, un:
  top-k work-groups of the share, the finish + shared rows of every token; pace-2 only for the full block);
  tpm_layer: P0A end (bit 2 share + push), P0B start (wait; norms read xqk with stride 1,792; q_a / kv / kvpair
  launches skipped), P3A (router logits of the share, top-k of the share, push / publish), P3B start (wait / pull);
  px_layers: the two reorders (only where the split runs; otherwise the old order, unchanged).
* Run scripts: `build.sh` / `build-go.sh` (build112.sh's flags; lock `locks/prt-build`; waits for no six.active, no
  HOLD_BUILDS, MemAvailable >= 6 GiB), `six.sh` (copy of rux6/six.sh, paths -> prt), `one.sh <batch>` (the batches;
  env sets / prompts / references / compares copied from tg112.sh and run_exp.sh). Launch:
  `systemd-run --user --unit prt-<batch> /home/steve/dsv41-work/prt/six.sh <batch> /home/steve/dsv41-work/prt/one.sh <batch>`.
  Results: `runs/summary.txt`, logs `runs/<batch>/`, wrapper logs `sixlogs/<batch>.txt`.

## 6. Run log

All runs through `six.sh` (systemd-run units prt-<batch>), cards at the 200 W cap. Numbers copied from
`runs/summary.txt`.

### ex1 (2026-11-13 21:59-22:03, exactness; journal clean)

| run | env (beyond TB) | trace vs runs/gm64/t3k_ref or runs/ab1/base | 40 ids | OWN_PX_CHECK |
|---|---|---|---|---|
| t3k_px0 | OWN_PROMPT_BLOCK=512 OWN_PX=1 OWN_PX_BIG=1 OWN_PX_CHECK=1 OWN_PRT=0 | TRACE_IDENTICAL | IDS40_SAME | 0 bad |
| t3k_px3 | same, OWN_PRT=3 | TRACE_IDENTICAL | IDS40_SAME | 0 bad |
| t3k_px1 | same, OWN_PRT=1 | TRACE_IDENTICAL | IDS40_SAME | 0 bad |
| t3k_px2 | same, OWN_PRT=2 | TRACE_IDENTICAL | IDS40_SAME | 0 bad |
| h64p3 | prompt 1 (36 tokens), OWN_PROMPT_BLOCK=64 OWN_PRT=3 (below OWN_PRT_MIN: only the arena move) | TRACE_IDENTICAL | IDS40_SAME | - |
| h64p3m16 | prompt 1, OWN_PROMPT_BLOCK=64 OWN_PRT=3 OWN_PRT_MIN=16 (36-token plain block split, pull path; cards 1, 2, 4 no tokens) | TRACE_IDENTICAL | IDS40_SAME | - |
| h256p3m16 | prompt 1, OWN_PROMPT_BLOCK=256 OWN_PRT=3 OWN_PRT_MIN=16 | TRACE_IDENTICAL | IDS40_SAME | - |

(The trace runs' 3K read, OWN_PX_CHECK on: 5.28 s with OWN_PRT=0, 5.06 s with 3; not the speed A/B.)

### ex2 (2026-11-13 23:18-23:20, exactness; journal clean)

| run | env (beyond TB) | trace vs t3k_ref | 40 ids | OWN_PX_CHECK | 3K read (trace run) |
|---|---|---|---|---|---|
| t3k_b256p1 | OWN_PROMPT_BLOCK=256 OWN_PRT=1 (plain blocks: router pull path) | TRACE_IDENTICAL | IDS40_SAME | - | 5.41 s |
| t3k_b64p1 | OWN_PROMPT_BLOCK=64 OWN_PRT=1 (plain blocks of 64) | TRACE_IDENTICAL | IDS40_SAME | - | 6.26 s |
| t3k_px256p3 | OWN_PROMPT_BLOCK=256 OWN_PX=1 OWN_PX_CHECK=1 OWN_PRT=3 (halves of 128) | TRACE_IDENTICAL | IDS40_SAME | 0 bad | 5.14 s |
| t3k_px15 | OWN_PROMPT_BLOCK=512 OWN_PX=1 OWN_PX_BIG=1 OWN_PX_CHECK=1 OWN_PRT=15 (both splits, old phase order) | TRACE_IDENTICAL | IDS40_SAME | 0 bad | 4.96 s |

Hint (different times, trace runs): the old order (15: 4.96 s) was not slower than the reordered 3 (ex1: 5.06 s).
Batch ab3 (`one2.sh`) times 3 vs 15 alternated, plus a weights arm: under the 200 W cap card 3 is the critical card
in prompt reading (coordinator, round19-tlpx112: ~12 % slower at the same work, the only card not waiting; cards 4-5
wait most), so 3w = OWN_PRT=3 OWN_PRT_W=3,3,2,0,4,4 (halves of 256: 48/48/32/0/64/64 tokens; card 3 then does no
router / q_a + kv rows, ~-12 ms per piece of its work at ~3 us per token and half-layer).
