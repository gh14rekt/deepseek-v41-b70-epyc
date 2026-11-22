# idxsplit-1: the prompt index lists split across the six cards (OWN_IDX_SPLIT)

Helper work, 2026-11-13. Engine tree: lab 44081756b (`b/`, git: commit `base` = 44081756b's engine, working changes =
idxsplit-1). Patch: `idxsplit-1.patch` (against lab HEAD; `git apply --check` clean). Binary: `bin/own_run_v41_is1`
(build108.sh's flags, `build_engine.sh`). Runs: `runs/tr` (traces), `runs/lg` (the x34k_on run cut by the 06:02 host
reset), `runs/lg2` (long documents after the reset audit, `plan_lg2.sh`); wrappers `six.sh`,
`drive.sh`, `one.sh`, `plan.sh` (copied from xchg2 and adapted).

RESULTS: section 5 (reset audit: no defect) and section 6 (long documents: same answers; reads -6.4 % / -9.2 % / -15.4 %
at x19k / x34k / x95k).

## 1. Ledger (where the index time goes today)

From the tp109 prompt timelines (`runs/tlpx109/tlpx_34k.txt` blocks 62-63 of the 34K document, `runs/tlp109/tlp_px512.txt`
blocks 3-4 of the 3K prompt; px-512 + copy engine; tool `tools/idx_ledger.py`). One piece = one block of 512 tokens as two
halves of 256. Per (index layer, half) the launches of `tpm_index`: the indexer's q_b rows (WsH16<40u>, 4096 x 1280 H16),
the q rope, the proj rows (GemvH16P<160>, 32 rows), the scores (IndexerScoreBM, or IndexerScoreBCM past layer 20 over the
layer-20 candidates), the selects (TopKSel*). 8 index layers (2, 8, 14, 20, 24, 28, 32, 36) x 2 halves = 16 per piece.

Card 2 (the slowest card, per piece, ms):

| piece | q_b | rope | proj | scores | selects | index total | piece span | share |
|---|---|---|---|---|---|---|---|---|
| 3K, block 3 | 5.62 | 0.07 | 0.54 | 7.75 | 1.21 | 15.19 | 723.8 | 2.1 % |
| 3K, block 4 | 5.64 | 0.07 | 0.54 | 10.69 | 1.26 | 18.19 | 726.7 | 2.5 % |
| 34K, block 62 | 5.72 | 0.06 | 0.55 | 127.58 | 4.18 | 138.10 | 857.3 | 16.1 % |
| 34K, block 63 | 5.74 | 0.07 | 0.54 | 128.83 | 4.17 | 139.35 | 855.4 | 16.3 % |

Per (layer, half) at 34K on card 2: layers 2 / 8 / 14 (ratio-2 source, ~16K rows) score 6.9-7.0 ms + select 0.17;
layer 20 (ratio 1, ~32K rows) 13.8-13.9 ms + 0.22 (block select) + 0.33; layers 24-36 (candidates) 7.2-7.3 ms + 0.26;
q_b 0.35-0.37 ms every time. Other cards: 123-136 ms per piece (card 0 is ~10 % faster on the same kernels).

All of it is replicated: every card computes every token's lists (the attention on each card reads every token's list).

Model (card 2): q_b + rope + proj ~6.2 ms per piece (constant), scores + selects ~2.2 ms + 4.04 ms per 1,000 positions.
Summed over a document's pieces (the index on the slowest card), and what the split takes off (the biggest share is 43
of 256 tokens, so ~83 % of it), with an assumed 0.1 ms of exchange cost per (layer, half):

| document | index (s) | saved (s) | read today (s) | predicted read |
|---|---|---|---|---|
| 3K (3,323) | 0.10 | 0.08 | 5.13 | ~5.06 (-1.4 %) |
| x19k (18,692) | 1.68 | 1.40 - 0.06 | ~30 | ~-4.5 % |
| x34k (33,815) | 5.06 | 4.21 - 0.11 | 56.1 (lc107b) | ~52.0 (-7.3 %) |
| x95k (95,497) | 37.5 | 31.2 - 0.30 | 173.8 (lc107b) | ~142.8 (-17.8 %) |

Per piece at 32K: 138.6 ms of 856 -> ~115 ms saved (-13.5 %); the whole 34K read averages over shorter contexts.

List gather cost: per (layer, half) each card sends its share (42-43 tokens x 512 ints = 86 KB) to each of 5 peers (430 KB
out per card, 2.5 MB in all); on the copy engine (~30 GB/s per card, bcs bench) that is ~15 us plus latency, queued right
after the selects and running beside the attention's q_b rows (~0.6 ms) and rope.

## 2. Design

Opt-in `OWN_IDX_SPLIT` (default 0: nothing changes, not even the arena layout).

* `OWN_IDX_SPLIT=1`: in prompt blocks (OWN_PX: halves) of at least `OWN_IDX_SPLIT_MIN` tokens (default 32; not checks),
  card c computes the index only for its tokens [t0[c], t1[c]) (`ix_split`, a fixed partition of the block's / half's
  tokens, the same at every index layer; equal shares, or `OWN_IDX_SPLIT_W="w0,...,w5"` weights): the indexer's q_b rows,
  their rope, the proj rows, the scores and the selects (and at layer 20 the candidate masks and block lists, which only
  the same token reads again at layers 24-36, so they stay local).
* `OWN_IDX_SPLIT=2`: only the scores and selects are split (q_b / rope / proj for every token as before).
* The lists live in the arena (`cidxm[c][slot] = arena + xidxM + slot * 512 * TB`, 8 slots, 8 MiB per card; the old
  separate 8 MiB allocation is not made then). After its selects, each card sends its share to every peer at the same
  offsets:
  * halves on the copy engines (OWN_PX + OWN_PX_BCS, production): `bcs_push` (as X1..X4), waited for by `XchgWaitB`;
  * plain blocks (blocks of 64 / 256, a prompt's odd tail block): `XchgPull` mode 1 (publish) after the selects, mode 2
    (wait + copy) before the attention;
  * OWN_PX without the copy engine: not split.
* Order in `tpm_layer` (split layers only): q_a / kv rows and norms, then **the publish and this card's index (+ push)**,
  then the attention's q_b rows and rope, then `ix_wait` (the lists' wait), then the attention. The publish / index read
  xn, qn and the published rows; q_b / rope read qn and write q, kvn: no shared buffer, so only the queue order moves and
  the exchange runs beside q_b + rope.
* Short tokens (<= 512 rows: CidxFill) of a split layer: each card fills its own tokens' lists, the rest arrive with the
  exchange (no 64-byte line written by two engines).
* `OWN_IDX_SPLIT_CHECK=1` (diagnostic): each split layer also runs the full index of every token into separate lists
  (and, with =1, the card's own q / proj rows into separate buffers); after the exchange the host compares every token's
  gathered list with the full one and the card's own q / proj rows with the full ones, bitwise. Totals at exit.

Files: `backend/backend_sycl_v41_mt.inc` (tpm_index's split path, `IxPend` / `ix_split` / `ix_on` / `ix_pull` /
`ix_wait` / `ix_check`, the arena region, tpm_layer's order), `backend/backend_sycl_v41.hpp` (options, BCS alignment
check, check totals), `planning/dsv41-fixtures/own_run_v41.cpp` (env parsing).

## 3. Why the bits stay the same

* Every token's list comes from the same kernels with the same per-token inputs. The index kernels (IndexerScoreBM /
  BCM / BMR, TopKSelM / MQ / MBQ / MC / MCQ, CidxFillM) give token t its own work-groups (t * gpt .. for the scores, one
  work-group per token in the selects) and read only token t's query rows, weights, score row, candidate row and block
  list, plus the key mirror, which every card holds whole and identical (every card publishes every row). A share is
  the whole block's launch with the token pointers moved to the share's first token and `m` = the share's count. The
  forms (lmax -> gpt, IDX_CAND's ccm, OWN_TOPK_Q's qb / qr) are still chosen from the whole block.
* OWN_IDX_SPLIT=1 runs gemv_m / RopeRows for 42-43 tokens instead of 256: every dense form computes each token's row with
  the same sums whatever the token count (the property every block size already relies on: tail blocks of any size give
  identical traces); RopeRows is per row. OWN_IDX_SPLIT_CHECK compares these rows bitwise too.
* The exchanges copy bytes. The queue reorder (publish + index before q_b + rope) changes no kernel's inputs.
* So every card ends with exactly the lists it computed before, and everything after them is unchanged.

Hazards (each list region is written once per block per half and read by that half's attention at the index layer and
the layers up to the next index layer):
* BCS push: starts after the selects (own event on qs), lands before the peer's XchgWaitB passes (rows, then flag, one
  in-order copy list). The next push into the same region is a block later; every block ends with all queues and copy
  lists drained. Push numbers stay equal on every card: every card pushes at the same host-order places (also with no
  tokens of its own: flags only).
* Pull: XchgPull's rule (a card rewrites its slice only after later exchanges whose flags every peer raised after its
  copy); exchange numbers stay equal on every card. In split blocks (>= 32 tokens) no store-form exchange (XchgP /
  XPUSH2) is used, and every reader of the regions exchanged before the publish ran before it.

## 4. Decode (one token) at long context: design note only

lp107: index + top-k +0.57 ms per step at 69K (8 index layers, ~70 us each). A row split would score rows [r0, r1) of
the one token on each card, gather the scores (46 KB per card at 69K, a pull ~10-15 us) and run the unchanged top-k on
every card over all rows (same list). Saving ~5/6 of the score (~50 us per layer) against ~15 us of exchange on the
step's critical path: ~0.2-0.3 ms per step (~2 %). Splitting the top-k too (local top-512 per range + an exact merge)
needs the merged list in exactly TopKSelP's order and tie rule: more work, more risk. Not done.
Draft checks (blocks of 2-6 tokens) at long context are a better target for the token split itself (one token per card;
"check 15.6-16.2 ms per cycle" at 19K-69K, lc107b), but those blocks use the XPUSH2 store exchanges; left for later.

## 5. Reset audit (2026-11-13, after the 06:02 host reset during `runs/lg/x34k_on`)

Why: the host reset about 70 s into `lg/x34k_on` (the first long document with `OWN_IDX_SPLIT=1`; `runs/lg/x34k_on.log`
ends after the weight load). Evidence: `/home/steve/dsv41-work/faults/reset-20261113T0602/` (MCA bank 30, "data fabric
sync flood"; the ten earlier resets were bank 5 core watchdogs without idxsplit). A copy-engine or kernel access outside
a valid allocation is one way to get such an error, so every idxsplit-1 read and write was checked before any rerun.

Method: read every changed line (`git -C b diff` == `idxsplit-1.patch`; `snap-is1/` == `b/`, so the binary is this
code) and every kernel the split path launches; recomputed every offset with `tools/reset_audit.py` (the engine's own
formulas + the admitted geometry of `model/directory_v41.hpp`), output in `runs/audit/reset_audit.txt`. The script's
arena layout reproduces the flag words the binaries printed (production 62133808 in `runs/lc107b/x34k_px.log`; idxsplit
64230976 in `runs/tr/k512.log` and `runs/lg/x34k_on.log`), so the numbers below are the binaries' numbers.
Code lines below: `b/experiments/own-xpu-runtime/engine/src/stage2/packet3/` (`mt` = backend_sycl_v41_mt.inc,
`hpp` = backend_sycl_v41.hpp, `k` = kernels/sycl_v41.hpp).

**Result: no defect found.** No idxsplit-1 read or write can leave its allocation at x19k / x34k / x95k (or any length up
to max_seq): every offset is bounded by the block's token count (at most 512 = mtb_n(), halves at most 256), not by the
context length, and every buffer that does scale with the context is indexed exactly as the production launch indexes it.

| what (code) | offsets (floats unless noted) | largest at x34k (33,815) | largest at x95k (95,497) | allocated |
|---|---|---|---|---|
| idx region in the arena (mt 374-399, hpp 4172-4203) | [xidxM, xidxM + 8 x 512 x 512) | 62,133,792 .. 64,230,944 | same (no context term) | arena 64,231,088 floats; copy flags at 64,230,976 (32 floats past the region) |
| slot choice (mt 1403; hpp index_slot) | slot = index_slot(L) in 0..7 (layers 2, 8, 14, 20, 24, 28, 32, 36); half at + px_tok x 512 (0 or half size x 512) | slot 7, half B: + 7 x 262,144 + 256 x 512 | same; tail halves 128 (x95k), 130 (x19k) | 262,144 per slot |
| bcs_push of the lists (mt 1408, hpp 1677) | dst/src = arena + q.off + ua[c] x 512 .. ub[c] x 512, one copy per peer (5), then the flag word xbf + 16 c | end 64,230,944 = region end; <= 88,064 bytes per peer (43 tokens) | same; tail shares 21-22 tokens (45,056 bytes) | inside the region; all edges multiples of 16 floats (64-byte lines) |
| XchgPull of the lists, plain blocks (mt 1411, 1479) | b0/b1 = a[d] x 512 .. b[d] x 512 at q.off, nslot 1 | not used: the long runs' plain blocks (x34k: 23 tokens; x95k: 9) are below OWN_IDX_SPLIT_MIN (32) | not used | (3K k256 used it: identical) |
| CidxFillM, own short tokens (mt 1237-1244, k 7456) | out + t x 512 + i, t < M, lens[t] = -1 for other cards' tokens | (px_tok + M) x 512 <= 262,144 ints | same | 262,144 ints per slot |
| selects' lists (TopKSelM / MQ / MC / MCQ, k 7542-7621) | out + u0 x 512 + t x 512, t < un, outn = 512 entries | 262,144 ints | same | same |
| scores (IndexerScoreBM / BCM, k 7467, 7623) | b.score + u0 x SS + t x SS + j, j < round32(len) | SS 34,880; largest 17,857,503 | SS 96,320; largest 49,315,039 | SS x 512 = 17,858,560 / 49,315,840 |
| layer-20 masks, bytes (TopKSelM<true>, MBQ) | b.cand + (u0 + t) x SS + r, r < len | 17,857,494 | 49,315,016 | 17,858,560 / 49,315,840 bytes |
| layer-20 block lists (blm, 2,112 ints per token) | blh + (u0 + t) x 2,112 + [0, 2,048]; BCM reads b[1 + i/8], i < 16,384 | 1,081,280 | same | 1,081,344 ints |
| q_b / rope / proj rows of the share (mt 1258-1269) | b.qn / b.xn + u0 x stride, un tokens (+ at most 8 spare token reads, as every dense form) | tokens <= px_tok + M + 8 = 520 | same | mtba_n() = 520 tokens |
| rope tables | (pos + u0 + t) x 32, pos + M <= n | 1,082,079 | 3,055,903 | max_seq x 32 = 1,114,112 / 3,080,192 |
| OWN_IDX_SPLIT_CHECK buffers (mt 464-469, 1506) | ixl2 / ixq2 / ixw2 + (px_tok + t) x 512 / 4096 / 32 | <= 512 tokens | same | 512 tokens each (diagnostic, not in the long runs) |

The share's kernels (`score_sel`, mt 1271-1378): every launch is the whole block's launch with each per-token pointer
moved by u0 x its stride (queries 4096, weights 32, scores SS, masks SS, block lists 2,112, lists 512), `lens` moved by
u0 (ln = lens + u0) and `m` = the share's count. Every kernel finds token t as its work-group (selects) or work-group /
gpt (scores) and reads only `lens[t]` and pointer + t x stride; none reads a position or another token's row (checked:
CidxFillM, IndexerScoreBM, IndexerScoreBMR, IndexerScoreBCM, TopKSelM<true/false>, TopKSelMQ, TopKSelMBQ, TopKSelMC,
TopKSelMCQ). So a share touches a subset of what the whole launch touches. The forms (gpt from the block's longest row
count, ccm, qb, qr) come from the whole block, as before: x34k qr 40, qb 8; x95k qr 96 (TopKSelMQ<96>), qb 16
(`runs/audit/reset_audit.txt`). 32-bit: arena offsets are unsigned floats (largest 64,231,087 < 2^32; bytes
256,924,352 < 2^31); push length (r1 - r0) x 4 <= 88,064; score / mask strides are size_t; row index j int <= 95,615.

What the 3K traces had not exercised (the only paths new at long context): the register selects (qr > 0 from 4,096 rows),
layer 20's register block select (qb > 0 past 16,384 rows) and the candidate-only scores + selects past layer 20 (ccm,
past 16,384 rows). All three are the production kernels on the production buffers, launched over a share as above.

Ordering / hazards re-checked (not out-of-bounds, but they would give wrong lists): push numbers are the same on every
card (ix_on depends only on options, the block and the layer; nlong comes from mlen, which every card computes the same);
each push is waited for at the same layer (ix_wait right before the attention), so a copy list never runs more than a few
pushes behind (the 64 reused events are safe); at block end every card's queue has passed every peer's last flag, so all
pushes have landed before the next block rewrites any slot; a card writes only its own tokens' lines of a split slot.

OWN_IDX_SPLIT=0 (production): the off path issues the same launches with the same arguments (tpm_index's `!split`
branch: qrows(0, M) = gemv_m(.., mt = M) as before, TokRows{rope, M, {4096, 32}} = tokr(rope, 4096, 32), score_sel(0, M)
= the old ccm / idx_r / BM / L20 / rows code with pointers + 0; tpm_layer's `else` branch is the old code); no arena
region (mt_arena_floats + 0, xidxM 0), the eight list buffers allocated as before (same dalloc calls, same order), no
CHECK buffers. The `x34k_off` run below also prints the flag word, which must read 62,133,808.

So the code gives no reason to blame idxsplit-1 for the reset; per the main thread's rule the long documents run next,
the control (OWN_IDX_SPLIT=0) first.

## 6. Results: long documents (runs/lg2, 2026-11-13 09:47-11:50)

Six runs, one per six.sh call (`plan_lg2.sh` -> `drive.sh lg2`), control first; px-512 + copy engine, 256 answer tokens,
the same binary `bin/own_run_v41_is1` with OWN_IDX_SPLIT=0 / 1. Every run exited 0, every wrapper log ends "journal
clean" (`logs/lg2-*.txt`), no STOP, no host reset. Read times from `runs/lg2/summary.txt` ("prompt: ... read on the
cards in"); answers vs `runs/e82/<doc>_plain-ids.txt` (one.sh) and off vs on by `cmp runs/lg2/<doc>_off-ids.txt
<doc>_on-ids.txt` (identical for all three).

| document | read, split off (s) | read, split on (s) | change | answer (256 tokens) | min card GiB free after load |
|---|---|---|---|---|---|
| x19k (18,692) | 28.47 | 26.64 | -1.83 s (-6.4 %) | same (off = on = reference) | 3.03 / 3.03 |
| x34k (33,815) | 53.48 | 48.57 | -4.91 s (-9.2 %) | same | 2.95 / 2.95 |
| x95k (95,497) | 166.34 | 140.72 | -25.62 s (-15.4 %) | same | 2.59 / 2.59 |

Flag words: the =0 runs print 62133808 (production layout), the =1 runs 64230976 (`grep "flags at arena word"
runs/lg2/*.log`), as section 5 computed. Section 1 predicted ~-7.3 % at x34k and ~-17.8 % at x95k against lc107b's reads
(56.1 s / 173.8 s); against today's controls the split saves 4.91 s and 25.62 s.

So: the x34k run with OWN_IDX_SPLIT=1 that was cut by the 06:02 reset completed this time (as did x19k and x95k), with
the same answers; together with the audit (section 5) nothing points at idxsplit-1 as the reset's cause, but one clean
pass does not prove it was not a trigger. Left: the uneven shares (`plan2.sh`, OWN_IDX_SPLIT_W), and adoption into the
production launch (the main thread's call).

## 7. Uneven shares at x34k (tp111, runs/lw, 2026-11-13 12:15-12:55)

Binary: `/home/steve/dsv41-work/own_run_v41_tp111` (lab 912ac0900, idxsplit-1 default on; `build-tp111.log` exit 0).
Weights: each card's share ~ 1 / its index time per piece in the tp109 34K prompt timeline (`runs/tlpx109/tlpx_34k.txt`
blocks 62-63, `tools/idx_ledger.py`: cards 0-5 123.53 / 135.67 / 138.72 / 126.19 / 132.91 / 135.78 ms, means of the two
pieces) -> `OWN_IDX_SPLIT_W=107,97,95,105,99,97` = shares 46 / 41 / 41 / 44 / 43 / 41 of a 256-token half (equal: 43 / 42
/ 43 / 43 / 42 / 43). Computed from those timings: the slowest card's share per piece 23.30 -> 22.32 ms at blocks 62-63 (about
-0.1 % of the piece; the pre-index work between the last sync and the index is ~1.7 ms per (layer, half) on card 0 in
that timeline, so the cards' arrival skew at the index is ~0.1-0.2 ms and cannot hide more). Predicted: no 1 % win.

Runs (one.sh long:x34k, px-512 + copy engine, 256 answer tokens, A/B/A; `runs/lw/summary.txt`; journals clean):

| run | shares | read (s) | answer | decode tok/s |
|---|---|---|---|---|
| lw_eq1 | equal | 48.62 | same | 97.43 |
| lw_w1 | 107,97,95,105,99,97 | 48.52 | same | 97.37 |
| lw_eq2 | equal | 48.67 | same | 97.27 |

W1 vs the equal runs' mean (48.645 s): -0.125 s (-0.26 %); the two equal runs differ by 0.05 s. Below the 1 % bar, as
predicted: no weight vector to recommend; defaults unchanged. All three answers identical to each other and to e82's.

## 8. Part 2: the index in decode steps and guessing checks at long context (resumed 2026-11-13 19:40)

State (resume here): the 13:20 host reset (bank 5 core watchdog, `../faults/reset-20261113T1320/`) cut `plan_dl.sh`'s
first run `runs/dl/tl34` after the weight load (no timeline written). Part 2 restarted with `plan_dl2.sh` (unit
idxsplit-plan-dl2, 19:41): `runs/dl2/` tl95 (x95k plain decode, OWN_TIMELINE steps 20-27), ck95 (x95k guessing,
OWN_TIMELINE_CHECKS=20-35), tl34 (x34k plain, steps 20-27), sc95 (x95k guessing unprofiled). Binary tp111 (lab HEAD's
engine == 912ac0900's). Unprofiled plain decode after x34k / x95k is taken from tg111 (98.26 / 91.49 tok/s,
`round19-tg111/tg111-summary.txt`) and `runs/lw/summary.txt` (97.43 / 97.37 / 97.27 at x34k), not rerun.

Patch drafted while the ledger runs wait for the cards (19:50-20:00): tree `b2/` (git: commit `base` = lab d64c1ae62's
engine == tp111's sources; working changes = idxsplit-2), build script `build2.sh` (build111.sh's flags; output
`bin/own_run_v41_<name>`). `OWN_IDX_DSPLIT` (default 0 = nothing changes, not even the arena): bit 1 one-token steps
(dev_index), bit 2 blocks of 1-6 tokens outside prompt halves (checks, tpm_index); layers that score all rows (2, 8, 14,
20; not the candidate-only layers past 20) from `OWN_IDX_DSPLIT_MIN` rows (default 8192). Each card runs the unchanged
score kernel (IndexerScoreB / IndexerScoreBM, same struct) over its rows [r0, r1) (32-row shares in card order) with the
key and score pointers moved by r0 rows, an XchgPull (mode 0) gathers every card's rows into the arena (xscD / xscM),
and the unchanged selects read them there. `OWN_IDX_DSPLIT_CHECK=1` also runs the full score and compares every row
bitwise (totals at exit). Not built yet (no icpx while six.active exists).

20:02 `runs/dl2/tl95` done (x95k, answer SAME as e82, journal clean; profiled decode 82.59 tok/s). Index per step on
every card 1.236-1.253 ms (`tools/dl_ledger.py runs/dl2/tl95.txt`). 20:03 build `is2` started (`build2.sh is2`, unit
idxsplit-build-is2, log `logs/build-is2.log`); the ledger's next runs (ck95, tl34, sc95) wait for its lock.
20:05 is2 syntax ok. 20:07 unit idxsplit-plan-chain (`plan_chain.sh`): after DL2DONE and the build's exit 0 it runs
`plan_ab.sh` (gate: traces h1 / h5 / h64 / t3kc (px-512, MIN=513 + CHECK) / t3k256 (MIN=513), x34k guessing with
OWN_IDX_DSPLIT=3 + CHECK; then decode A/B x95k off/on/on/off, x34k on/off; `runs/ab/`).

### 8.1 Ledger at 95K (one-token answer steps 20-27, `runs/dl2/tl95.txt`, `tools/dl_ledger.py`; per-kernel GPU times)

Every card runs the same index work; per card and step (us, mean of 8 steps): card 0 1236.5, 1 1245.4, 2 1242.0,
3 1236.7, 4 1252.1, 5 1253.0 (of a 10.72 ms profiled step span). Card 2 by layer:

| layer (rows scored) | indexer q_b | rope + proj | score | selects | total |
|---|---|---|---|---|---|
| 2, 8, 14 (ratio 2: ~47,760 rows) | 20.0-20.3 | 5.7-5.9 | 109.4-109.9 (IndexerScoreB) | 49.9-53.6 (TopKSelQ<64>) | 185.6-189.4 each |
| 20 (ratio 1: ~95,520 rows) | 20.1 | 5.8 | 189.5 (IndexerScoreB) | 122.3 (TopKSelBQ<16> + TopKSelQ<96>) | 337.6 |
| 24, 28, 32, 36 (layer 20's 16,384 candidate rows) | 19.7-20.0 | 6.2-7.6 | 36.0-36.2 (IndexerScoreBC) | 21.9-25.2 (TopKSelCQ<16>) | 84.1-88.9 each |
| all 8 | 160.0 | 51.4 | 662.8 | 367.8 | 1242.0 |

The rest of the step is the same kernels as at short context (XchgP 1234.8 us / 160 launches, SparseOutF<..., 640, ...>
701.0 us / 38: the attention reads the window + 512 listed rows at any length).
20:26 build is2 exit 0 (1306 s), bin/own_run_v41_is2.

### 8.2 Ledger at 95K, guessing checks (`runs/dl2/ck95.txt`, checks 20-35, M from `ck95-spec.txt` column 6 + 1)

ck95: x95k, BEST guessing, SAME AS the plain run, answer SAME as e82, journal clean; spec decode 96.25 tok/s (profiled
window), 127 cycles: M = 1 / 2 / 3 / 4 / 5 / 6 in 49 / 38 / 18 / 9 / 5 / 8 checks (check ms in the spec log, typical:
10.5-10.9 / 13.2-13.9 / 15.8-16.6 / 18.4-19.0 / 21.6-22.1 / 23.3-24.2). Checks of one token run the one-token path
(IndexerScoreB, same costs as 8.1). Card 2, index per check (us; the indexer q_b / rope / proj of blocks are other
kernel names and not counted here):

| M (checks in window) | scores: layers 2, 8, 14 (IndexerScoreBM) | layer 20 | layers 24-36 (IndexerScoreBCM) | selects (all 8) | index total |
|---|---|---|---|---|---|
| 1 (7) | 110.3-113.0 each | 193.4 | 36.2-36.4 each | 363.4 | 1250.5 (+ q_b / rope / proj) |
| 2 (5) | 189.6-190.6 each | 353.1 | 72.2-74.7 each | 374.4 | 1590.7 |
| 3 (2) | 264.0-265.7 each | 500.4 | 110.5-112.6 each | 376.0 | 2117.1 |
| 6 (2) | 491.5-505.9 each | 966.6 | 188.6-200.6 each | 408.3 | 3644.6 |

Cards 0 / 5: M = 2 1587.4 / 1619.1, M = 3 2109.4 / 2168.2, M = 6 3540.5 / 3792.6. The scores grow ~linearly with
M x rows (~78-80 us per extra token at 47,760 rows, ~150-160 at 95,520); the selects (one work-group per token) do not.

### 8.3 Ledger at 34K and what grows with context (`runs/dl2/tl34.txt`; `tools/fam_diff.py tl34 tl95 <card>`)

tl34: x34k, answer SAME as e82, journal clean (profiled decode 88.52 tok/s). Index per step: cards 0-5 793.1 / 801.4 /
792.1 / 801.2 / 804.7 / 797.5 us. Card 2: layers 2, 8, 14 (~16,920 rows): score 39.2-39.6 + select 27.3-28.6
(TopKSelQ<32>); layer 20 (~33,840 rows): score 79.9 + selects 63.4 (TopKSelBQ<16> 19.1 + TopKSelQ<64> 44.5); layers
24-36: 36.0-36.3 + 22.0-24.9 (the same as at 95K); indexer q_b 160.0, rope + proj 49.9 per step (the same as at 95K).

34K -> 95K, card 2 (card 0 alike): step span 9951.2 -> 10720.2 us (+769.0), busy +592.1, of which IndexerScoreB
+320.7, the rows' selects +119.8 (TopKSelQ<32>/<64> -> <64>/<96>), TopKSelBQ +8.5, XchgP +119.6 (exchange waits;
the host's engram rows took 456.5 us per step in tl95 vs 165.5 in tl34, same answers), every other kernel family within
+-8.5 us. So: the attention (SparseOutF over the window + 512 listed rows: 700.8 -> 701.0 us) and the indexer's q / proj
rows do not grow; the index scores and the selects do.

IndexerScoreB, one token, card 2 (us): 39.2-39.6 at ~16,920 rows (2.33 ns per row), 79.9 at ~33,840 (2.36), 109.4-109.9
at ~47,760 (2.30), 189.5 at ~95,520 (1.98); lp107 (tp107, 3K): 20.63 per launch at ~1,660-3,330 rows (a floor).

### 8.4 Prediction (stop line: under 0.2 ms per one-token step at 95K)

Row split (idxsplit-2): each card scores 1/6 of the rows (32-row shares), one XchgPull per split layer gathers them,
the unchanged selects run on every card. Share times from 8.3 (2.33-2.36 ns per row, floor ~20.6 us); pulls from
`xchg2/logs/xlat2-table.txt` column "pull" at the nearest payload (ACT M slots = 2,688 x M floats per card).

| context | layer | rows (share) | score now -> share | pull (payload per card) | saved |
|---|---|---|---|---|---|
| 95K | 2, 8, 14 | 47,760 (7,968) | 109.4-109.9 -> ~20.6-23 | 14.3 (31.9 KB ~ ACT 3, 32.3 KB) | ~72-75 each |
| 95K | 20 | 95,520 (15,936) | 189.5 -> ~37.1 (16,920 rows' 39.4 x 15,936 / 16,920) | 21.5 (63.7 KB ~ ACT 6, 64.5 KB) | ~131 |
| 34K | 2, 8, 14 | 16,920 (2,848) | 39.4 -> ~20.6 | 10.9 (11.4 KB ~ ACT 1) | ~8 each |
| 34K | 20 | 33,840 (5,664) | 79.9 -> ~20.6 | 12.6 (22.7 KB ~ ACT 2) | ~47 |

One-token step: **~0.35 ms saved at 95K** (10.93 ms at 91.49 tok/s, tg111 -> ~10.58 ms, ~94.5 tok/s, +3.3 %),
~0.07 ms at 34K (+0.7 %). Above the stop line: built (section 8 patch, `bin/own_run_v41_is2`). Break-even per layer:
2.35 ns x rows > ~20.6 (floor) + ~11 (pull) at ~13,000 rows, so OWN_IDX_DSPLIT_MIN=16384 would leave the 19K
document's ratio-2 layers (9,400 rows) unsplit; the default 8192 splits them at a small loss (~-10 us each).

Checks (bit 2), 95K: the scores grow with M x rows (8.2). With share times ~2.3 ns per token-row (floor ~20) and pulls
of M x the one-token payload (~4 us + ~17.5 KB/us inbound, from ACT 6's 322 KB in 21.5 us): M = 2 ~0.62 ms saved per
check (layers 2/8/14: 190 -> ~37 + ~24 pull; layer 20: 353 -> ~75 + ~44), M = 3 ~0.86, M = 6 ~1.67 (M = 4 / 5 ~1.1 / 1.4
by interpolation), M = 1 checks take the one-token path (~0.35). Over ck95's mix (49 / 38 / 18 / 9 / 5 / 8 of 127):
~0.68 ms per check (~4 % of a ~17-19 ms cycle).

Not split: the candidate-only layers 24-36 (IndexerScoreBC, 36 us; constant past 16,384 rows: they would need a
compact score layout + a scatter, new kernels) and the selects. A split select (each card's top-512 of its rows,
gathered as (score, row) pairs, then the unchanged select over 6 x 512 candidates: the same list, provably, ties by row)
saves little: TopKSelQ<16> over a share plus the merge select are near the ~15-20 us one-work-group floor, so at 95K
~10-15 us per ratio-2 layer and ~50 at layer 20 (which also needs every row for its block select): <= ~0.1 ms per step
for two new kernels. Not done.

sc95 (unprofiled guessing after x95k, tp111): **124.59 tok/s**, 127 cycles, draft 1.73 + check 14.38 ms per cycle,
SAME AS the plain run, answer SAME as e82; check ms medians by M (`runs/dl2/sc95-spec.txt`): 10.79 / 13.60 / 16.29 /
18.76 / 22.16 / 24.15 for M = 1-6 (49 / 38 / 18 / 9 / 5 / 8 checks). Predicted with both bits: ~0.68 ms off the check
-> cycle 16.11 -> ~15.43 ms, ~130 tok/s (+4.4 %).
20:41 DL2DONE; plan_chain starts plan_ab.sh (gate, then the A/B).

**Power cap (coordinator, 20:4x): all six cards capped at 200 W since 2026-11-13 20:44:12** (before: 275 W on the cards
at buses 03 and 83, 230 W on the other four; log `../faults/powercap-20261113.txt`). Everything in 8.1-8.4 (tl95, ck95,
tl34, sc95, and the tg111 / lw speeds quoted) ran BEFORE the cap; the prediction's ms are pre-cap. Every run of
`plan_ab.sh` (gate from h1, launched 20:41:56, first engine start after 20:44) runs under the cap, so its off / on arms
compare only with each other; no pre-cap speed is compared with a post-cap one.
20:50 `idxsplit-2.patch` (b2's `git diff`, 375 lines) applies to lab HEAD 630371f1b (tp112 sources) too (`git apply
--check`). The main thread's build112 (HOLD_BUILDS, locks/build-tp112), pc200 and tg112 share the cards with plan_ab.
21:10 build112 done (tp112 build exit 0, `../build-tp112.log`); the main thread's pc200.sh / tg112.sh hold the cards in turn (each takes six.active as soon as the other's gap frees it), so ab-h1 (six.sh, 195 s rule) waits until one of them ends.
22:08 ab-h1 (is2, blocks of 1, OWN_IDX_DSPLIT=3, MIN=513): TRACE_IDENTICAL, IDS40_SAME, journal clean; 0 layers split
(as designed: <= 76 rows) (`runs/ab/summary.txt`). six.sh's "other driver alive" hold does not see top-level queues
(tg112.sh takes six.active within 5 s and starts at once), so `gaphold.sh` (unit idxsplit-gaphold-h1) held
locks/idxsplit-gap for 210 s after h1's exit, but it came ~5 s late: tg112's x95k (`runs/tg112/marks.txt`) started
seconds after h1's exit (h1 ran 22:08:19-22:08:49), journal clean since 22:08. For later transitions start gaphold.sh
before the run ends.

### 8.5 Gate 1 result: t3kc failed (22:24), cause and fix (`runs/ab/summary.txt`, `runs/ab/t3kc.log`)

h1 / h5 / h64 (is2, OWN_IDX_DSPLIT=3, MIN=513): TRACE_IDENTICAL + IDS40_SAME, 0 layers split (<= 76 rows), journals
clean. **t3kc** (3K, px-512, MIN=513 + CHECK, traced): exit 1, TRACE_DIFFERS, IDS40_DIFFER, "card 0000:03:00.0:
card-to-card exchange timed out waiting for card 5"; the check counted 21,632 rows on every card (one decode step: 8
index layers, 3 x 1,664 + 5 x 3,328), 17,868 differ on cards 0-4, 14,976 on card 5. Journal clean (software fault).
Cause: the check (`ixd_check`) waited on the host (`memcpy(..).wait()`) right after the card's pull. A traced step
runs phase by phase from ONE host thread, card after card (`tp_step_serial`), so card 0's host wait held back the
submission of cards 1-5: card 0's waiting exchanges ran into the 0.9 s spin limit (XSPIN), poisoned and went on
with missing rows, and so on card by card. The counts are consistent with that: cards 0-4 kept only their own rows
(3 x 288 + 5 x 576 = 3,744, + 20 -inf rows), card 5 (submitted last) also matched one peer's share (3,744; my reading,
not checked: card 4's queries were complete if the qkv-split gather ran before the index, as card 4 then missed only
card 5's kv rows [1488, 1792) of OWN_QKV_SPLIT's split). Not shown to be a fault of the split: A below tests that. Fix (b2, is3): the check compares on the card (`ixd_cmp`: one launch, differing rows counted in a device word,
read at exit), no host wait anywhere; also the block pull's offset from the token's score pointer and a stride check.
Syntax ok (`logs/syn3.log`). is2's split and default paths are unchanged in is3.
22:35 `plan_g2.sh` (unit idxsplit-plan-g2, `runs/ab2/`): A t3k256 on is2 (traced, no check); B build is3; C gate on is3
(t3kc, p3kc = 3K threads + check, s3kc = 3K guessing bits 1+2 + check, ck34c); D the A/B on is3. six.sh v3: holds
six.active 210 s after a run while any other queue script (also top-level ones like tg112.sh) is alive.
22:39 A: **t3k256_is2** (traced 3K, blocks of 256, MIN=513, no check): TRACE_IDENTICAL, IDS40_SAME, 312 one-token index layers split per card (39 steps x 8 layers), journal clean (`runs/ab2/summary.txt`): the split is bit for bit in traced steps. B (build is3) next.
23:02 B: is3 built (`logs/build-is3.log`: idxsplit build exit 0 in 1309 s); C (gate on is3) started.
23:06 C: **t3kc on is3** (traced 3K, px-512, MIN=513 + check on the card): TRACE_IDENTICAL, IDS40_SAME, 312 one-token layers split per card, check 852,576 score rows compared per card (312 token-layers), 0 differ on all six, journal clean.
23:10 C: **p3kc on is3** (3K, threads, px-512, MIN=513 + check): ANSWER256_SAME (vs e52), 2,040 one-token layers split per card (255 steps x 8), check 5,751,552 rows per card, 0 differ on all six; decode 97.78 tok/s (with the check's extra launches).
23:44 C: **s3kc on is3** (3K guessing BEST, bits 1+2, MIN=513 + check): ANSWER256_SAME, SAME AS the plain run, 144 one-token + 616 block (check) index layers split per card, check 6,903,840 rows (2,448 token-layers) per card, 0 differ on all six.
00:39 C: **ck34c on is3** (x34k guessing BEST, bits 1+2, MIN 8192 + check): ANSWER256_SAME (e82), SAME AS the plain run, 120 one-token + 308 block index layers split per card, check 24,879,392 rows (1,172 token-layers) per card, 0 differ on all six, journal clean. Gate C passed; D (A/B, all under the 200 W cap) next.
