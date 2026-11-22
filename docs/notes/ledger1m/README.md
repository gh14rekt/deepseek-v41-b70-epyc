# ledger1m: where the time goes at 1M context (2026-11-17, read-only study)

No GPU runs, no builds. Every number names its file. **measured** = read from a run or bench output;
**inferred** = scaled or subtracted from measured numbers (method given). Paths: `runs/` = /home/steve/dsv41-work/runs,
`R19P` = b70-optimization-lab/experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-privmem.

## In plain words

- The 1M read (993,166 tokens in 1764.6 s, `runs/c127-*/s1m_dk.log`) is **85 % a fixed cost per 512-token block**
  (0.776 s, the speed at the start of the same read) and **15 % (~260 s) that grows with the context**. Of the
  growing part, the index scores of layers 2/8/14/20 are ~214 s (82 %).
- The 1M setup carries two fixed extras: kvshard ~20 ms per block (~38 s) and the draft's prompt work ~9 ms per
  block (~18 s). Without them the core is ~0.747 s per block (~1449 s, i.e. the ~685 tok/s short rate).
- Checks at 1M cost ~1.9 ms more **per checked token** than short prompts (~0.85 ms more than 194K). Half of the
  194K -> 1M cycle growth (16.9 -> 22.4 ms) is not context at all: the 1M answer is easier to guess, so cycles check
  more tokens (3.63 vs 2.80). Per written token 1M is cheaper (7.65 ms) than 194K (7.84 ms).
- Biggest levers: idxfilt-2 in the prompt (~130-140 s of the read), the draft injecting only the last 128 prompt
  positions (~18 s, exact by construction, not yet tried), then kvshard bytes, selects, layers 24-36. Writing: the
  checks' index scores (~2 ms per cycle), the dtopk-2 selects (~1.4), kvshard pulls (~1.0-1.3), first-cycle warm-up.

## 1. The 1M read: 1764.6 s (c127 s1m_dk: tp127, kvshard, draft loaded, 1939.8 blocks of 512)

| Part | Seconds | Kind | How / file |
|---|---|---|---|
| Core per-block work (no shard, no draft) 1939.8 x ~0.747 s | ~1449 | inferred | start-of-read block time minus the two extras below |
| kvshard fixed cost, ~19.3-20.0 ms per block | ~38 | measured A/B | x200k_ks 302.90 vs x200k 295.59 s (`runs/c127-*/summary.txt`); x700k_ks 1218.57 (`runs/ck1m2-*2344`) vs x700k_rd 1191.08 (`runs/c125-*`) |
| Draft's prompt work (capture layers 37-39 + inject every position), ~9.3 ms per block | ~18 | measured A/B | s200k 306.44 vs x200k_ks 302.90 s (c127); start blocks 0.7750 vs 0.7657 s |
| First block's kernel build | 0.2 | measured | 0.98 s vs 0.78 |
| **Fixed subtotal** = 1939.8 x 0.7756 s + 0.2 | **1504.7** | measured | mean of blocks at 512..15,872 from the `tpd: slow block` lines of s1m_dk.log (31 blocks) |
| Index scores, layers 2/8/14 (half the rows) + 20 (all rows), prompt halves | ~214 | bench, integrated | IndexerScoreBMS S2 rmaj 43.46 + 3 x 22.33 = 110.45 ms per half and card at 993K (`R19P/c126-tsx3-idxbc.log`), linear in rows (95K..993K within 3 %), x 3879.6 halves x 1/2 |
| Candidate scores of layers 24-36 (IndexerScoreBCM, fixed 16,384 rows past 16K) + its select | ~18 | measured step | blocks jump +8.9 ms at position 16,384 (s1m_dk), +9.9 (x200k_ks); tlp2 at 189K: BCM +9.0, MCQ +0.47 ms per block (`R19P/tlp2-cmp-p3k-x200k.txt`) |
| Selects of the halves' row / block lists (TopKSelMQ/M/MBQ) | ~14 (bench bound 35) | inferred | tlp2 189K: +2.74 ms per block, scaled linearly; bench "sel on LO" 8.97 + 3 x 3.09 ms per half at 993K (`runs/tif0/p1m.log`) gives 35 s, which the total cannot hold |
| Sparse attention growth, kvshard growth (17.7K vs 12.9K distinct rows per half-list), exchange waits | ~14 | residual | tlp2: attention +4.1 ms, XchgWaitB +4.6 ms per block at 189K |
| **Total** | **1764.6** | | |

Cross-checks that the bench integration is right: (1) tlp2 at 189K, engine IndexerScoreBM +62.2 ms per block (card
mean) vs bench BM form 2 x (12.87 + 3 x 6.24) = 63.2; (2) idxbc-1 on/off at 194K: measured 1.24 s saved (x200k vs
x200k_b0, c127), bench predicts 1.35; (3) at 1M: ck1m3 s1m (tp126) 1829.0 s -> s1m_dk (tp127) 1764.6 = -64 s,
bench predicts -52 s for idxbc-1. Engram rows (~15 ms per block on the host) are NOT on the path: prompt halves read
them after layer 0's launches (`eng_late` default true, `src127/.../backend_sycl_v41_mt.inc:3101`).

## 2. The check cycle at 1M (22.38 ms) vs 194K (16.89) vs short (13.45 code / 15.19 analysis)

Median check ms by guesses per cycle (`runs/c127-*/{code,s200k_dk,s1m_dk}-spec.txt`, tool
`engine/tools/perf/dsv41_spec_log_stats.py`; one-token steps at 0 guesses):

| guesses (tokens checked) | 0 (1) | 1 (2) | 2 (3) | 3 (4) | 4 (5) | 5 (6) | cycles at 0..5 | tokens checked per cycle |
|---|---|---|---|---|---|---|---|---|
| short, code | 9.46 | 13.23 | 13.66 | 15.92 | 17.51 | 20.12 | 65 64 41 21 14 20 | 2.62 |
| 194K | 10.99 | 15.67 | 16.94 | 20.20 | 23.19 | 26.20 | 113 107 79 52 40 38 | 2.80 |
| 1M | 11.69 | 17.24 | 19.38 | 23.39 | 27.16 | 31.18 | 54 61 51 33 22 98 | 3.63 |

The same medians weighted by one guess mix (measured medians, computed here):

| | at short mix | at 194K mix | at 1M mix |
|---|---|---|---|
| short | 13.35 | 13.65 | 15.35 |
| 194K | 16.38 | 16.86 | 19.30 |
| 1M | 18.46 | 19.08 | 22.24 |

- **194K -> 1M (+5.5 ms per cycle)**: context +2.2 ms (at 194K's mix) to +2.9 ms (at 1M's mix); the rest (+2.4 to
  +3.2 ms) is the mix: 31 % of 1M cycles check 6 tokens vs 9 % at 194K (83.8 % vs 77.2 % of guesses kept).
  On 194K's mix the 1M context would write ~114 tok/s ((19.08 + 1.83) / 2.39 tokens), not 130.7.
- **short -> 1M (+8.9 ms vs code)**: context +6.9 ms (at 1M's mix), mix +2.0 ms. Per checked token: +1.85-2.0 ms
  vs short (slope of the per-guess rows), +0.85 vs 194K; the one-token step +2.2 ms (11.69 vs 9.46).
- Draft: median 1.83 ms at every length; the 1M mean 2.16 holds two warm-up cycles (5.2 and **102.1 ms**, and
  checks of 31.3 / 37.8 ms in cycles 1-2): ~0.14 s per answer, 1.7 % of the 7.83 s. ck1m3 s1m shows the same
  (draft 67.0 ms, check 66.2 ms in cycle 2, `runs/ck1m3-*/s1m-spec.txt`); 194K and short runs do not.

What the +1.9 ms per checked token is made of (**measured at 194K**, lp1p GPROF=2 card 2, per check token vs the
code prompt, `R19P/README.md` "ab2p and lp1p"; **1M column inferred**: row-dependent parts scaled by 993/194, fitted to
the measured +0.85 ms 194K -> 1M):

| Kernel family | 194K ms/token | 1M ms/token (inferred) | 1M ms per cycle (x 3.63) | grows with rows? |
|---|---|---|---|---|
| Index scores of the split layers (IndexerScoreBM) | 0.15 | ~0.75 | ~2.7 | yes |
| dtopk-2 stage-1 selects + merges (TopKSelD1/DQ/DQB) | 0.19 | ~0.35 | ~1.3 | partly |
| kvshard pulls of the listed rows (KvGather) | 0.32 | ~0.35 | ~1.3 | slightly (more rows on peers) |
| Attention output over 512 + window rows (SparseOutF) | 0.29 | 0.29 | ~1.05 | no (fixed past 512) |
| Candidate scores, layers 24-36 (IndexerScoreBCM) | 0.13 | 0.13 | ~0.47 | no (fixed past 16K) |
| Candidate exchange (XchgPull2) | 0.13 | 0.13 | ~0.47 | no |
| Sum | 1.21 | ~2.0 | ~7.3 (measured context growth 6.9) | |

There is no profiled (GPROF / timeline) guessing run at 1M yet; this column is the weakest part of the ledger.

## 3. Levers, ranked by what they can recover

Excluded: lossy changes, stable mode (OWN_PX_SERIAL=1, Gen4, SMT off), power. 1 ms per cycle at 1M = ~4 % writing.

**(a) The 1M read (1764.6 s)**

| # | Lever | Recoverable | Evidence / status |
|---|---|---|---|
| 1 | idxfilt-2 in the prompt halves (layers 2/8/14/20) | ~130-140 s (to ~1630 s, ~610 tok/s) | `runs/tif0/p1m.log` (idxfilt-1 bench, 05:17): filter pass F2 11.56 / 5.79 ms vs exact 43.46 / 21.47 at 993K; layers 2/8/14 with X 1.67 ms -> ~14 ms saved each per half (~81 s); layer 20 ~27-30 ms per half (~52-58 s) **only if IdxFiltX2 is a few ms**. idxfilt-1 as benched would LOSE: X at layer 20 = 118.8 ms (2.7x the exact score) + selects on LO 8.97 ms -> ~+96 ms per half, ~-120 s net at 1M. idxfilt-2 (f5f7041c74) drops the select on LO and rewrites X; not benched yet (c129). In progress |
| 2 | Draft: capture + inject only the prompt's last 128 positions (its window ring holds positions p-128..p-1, `backend_sycl_v41_draft.inc` header; prompt blocks inject every position, `src127/.../backend_sycl_v41_mt.inc:3432-3442`) | ~18 s (1 % of every read with guessing) | measured 9.3 ms per block (A/B above). Same ring contents -> same guesses, exact by construction. Not on the scoreboard; new |
| 3 | kvshard bytes: share staged / pushed rows across a block's two halves and neighbouring blocks | ~10-20 s of ~38 | fixed ~20 ms per block, not growing (194K and 705K A/B); 432 GiB pushed out of card 0 at 1M (s1m_dk.log `OWN_KV_PUSH`). Split push / stage / pull unmeasured: needs a kvshard prompt-block timeline first |
| 4 | Selects over the filter's survivors only (rows with HI >= threshold; the rest provably cannot be kept) | ~10-25 s of ~14-27 | tlp2 selects +2.74 ms per block at 189K; bench 18.2 ms per half at 993K. Needs idxfilt-2's thresholds |
| 5 | The same pre-filter for layers 24-36's 16,384 candidate rows (BCM) | ~10-12 s of ~18 (also ~3.6 s at 194K) | +9-10 ms per block step at 16K (tpd lines), tlp2 BCM 9.0 ms per block |

The core 1449 s is untouched by these; its levers are the general prompt ones (experts ~51 % of a block at ~31 % of the
FP32 floor, strategy note 2026-11-13 04:30).

**(b) Writing at 1M (24.54 ms per cycle = 2.16 draft + 22.38 check, 3.21 tokens, 130.66 tok/s)**

| # | Lever | Recoverable, ms per cycle | Evidence / status |
|---|---|---|---|
| 1 | Checks' index scores: idxbc-2 (`OWN_IDX_CK_R=4`) then idxfilt-2c (`OWN_IDX_FILT_CK`, a16a2b5f18) | ~1.8-2.0 of ~2.7 | r4 at 194K: -0.18 on the 1M mix (c128b s200k_r4 vs c128 s200k_d), ~-0.5 expected at 1M (scores 5x); filter at ~27 % of the exact time (tif0). r4 in c128b s1m_all (running); idxfilt-2c in c129 |
| 2 | dtopk-2 selects: batched launches (`OWN_IDX_DTOPK_MB`, default tp129), then stage-1 selects over idxfilt-2c survivors | ~1.2-1.5 of ~1.3 + launches | MB at 194K: -0.61 on the 1M mix (k5 26.28 -> 25.05, c128 s200k_mb). Survivor selects: new |
| 3 | kvshard pulls: kvdedup-2 (`OWN_KV_DEDUP_CK`), then a small cross-step cache of pulled rows (rows never change once written) | ~1.0-1.3 of ~1.3, + ~0.4 per one-token step | kd at 194K: -0.53 on the 1M mix (c128 s200k_kd); kvshard costs one-token steps 0.46 ms (95.56 -> 91.51 tok/s, c126). Cache limited by memory: cards 2/5 have ~0.07 GiB free at 1M with guessing (s1m_dk tpd-mem) |
| 4 | Warm the check / draft kernels at the context's sizes before the first answer step | ~0.43 (0.14 s per answer, 1.7 %) | cycles 1-2: draft 102.1 ms, checks +32 ms (s1m_dk-spec.txt); also ck1m3. Likely first-launch private memory on near-full cards |
| 5 | Layers 24-36 candidate scores (BCM) with the same filter | ~0.3 of ~0.47 | lp1p: +0.13 ms per check token, fixed past 16K |

c128 levers 1-3 together predict ~1.7 ms per cycle at 1M (-> ~140 tok/s); `runs/c128b-*/s1m_all.log` (MB + R4 +
kvdedup-2 at 1M) was still reading at 05:40 and will say. SparseOutF (~1.05 ms per cycle) is attention over 512 rows:
no lever claimed.

**Already done or closed (do not re-propose):** dtopk-1 (one-token, c122), dtopk-2 (checks, +25 % at 1M, c127),
idxbc-1 (prompt scores -18..-21 %), idxrp-1, idxsplit-1/2, kvdedup-1 (prompt pushes 736 -> 61 GiB at 194K),
ropedev-1, idxrows-1/2, eng-warm/spread, engram rows after layer 0 (`eng_late`, prompt too), hl232 heads, PRT /
DSPLIT splits (ab2p: defaults best), guess count / TAU, XL2 / XPF prefetches. Gated and opt-in in tp128, at 1M in
c128b: MB (default tp129), idxbc-2, kvdedup-2. In progress: idxfilt-2 / -2c (c129).

## What would firm this up

1. `runs/c128b-*/s1m_all` result (check per cycle with MB + R4 + kvdedup-2 at 1M) against the ~1.7 ms prediction.
2. c129's idxfilt-2 bench at 993K: IdxFiltX2 + IdxFiltT time at layer 20 decides whether lever (a)1 is 80 or 140 s.
3. An lp1p-style GPROF=2 guessing profile at 1M (the 1M column of section 2 is inferred).
4. A kvshard prompt-block timeline (tlp2-style, OWN_KV_SHARD=1, ~200K) to split the ~20 ms per block.
