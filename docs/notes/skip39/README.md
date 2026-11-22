# skip39-1: skip the last layer's dead work while reading a prompt (OWN_SKIP39, opt-in)

Helper skip39, 2026-11-14. Patch `skip39-1.patch` against lab HEAD 543b796ca (tp113 sources). No build and no GPU run
yet (the main thread's tp113 build and gate were running).

## In plain words

- While the model reads a prompt, its last layer (39 of 0..39) does its full work for every prompt token. But only the
  prompt's very last token needs that layer's result (it picks the first answer word). For every other token the only
  thing layer 39 leaves behind that anything reads later is a short "key row" (512 numbers) in its window memory, and
  that window keeps only the last 128 tokens.
- With `OWN_SKIP39=1`, every prompt piece except the final one runs only those key rows for its last 128 tokens in
  layer 39 and skips the rest of the layer (attention, mixing, the expert network and the layer's six-card exchanges).
  The final piece runs exactly as today. The answers must stay bit-identical; nothing is approximated.
- Expected gain: about 20-21 ms of each ~813 ms 512-token piece, **about 2.5 % of prompt reading** (section 9). It
  removes work, which is what pays under the 200 W cap.
- Proof of exactness: `OWN_SKIP39_CHECK=1` runs the full layer and the skip's shortcut side by side and compares the kept
  rows bit for bit on the cards (one count printed after the prompt). The end-to-end gates (traces, answers, guess logs)
  then show that nothing else depended on the skipped work (section 8).

## 1. Layer 39 in this engine (from the code)

- `cr_of(39) = 1` (ratio 1, yarn rope), `src_index(39) = 3` (it reads layer 20's compressed rows), `isrc_for(39) = 7` (it
  reads the index lists made at layer 36). `is_kv_source(39)` is false (sources 2, 8, 14, 20) and `index_slot(39) = -1`
  (index layers 2, 8, 14, 20, 24, 28, 32, 36): **layer 39 publishes no compressed rows, no indexer keys, no ratio-2
  state, no row counts (`tlen` / `mlen`) and makes no index lists.** (`backend_sycl_v41.hpp` `src_index`,
  `is_kv_source`, `index_slot`, `isrc_for`, `cr_of`.)
- Not an engram layer (1, 14). The DSpark draft captures the streams at the INPUTS of layers 37, 38, 39
  (`dr_capture`, first launch of `tpm_layer`'s phase 0a, before the layer touches the streams).
- Its q_a / kv matrices are Q6_K at 5,120 columns (the profile's `WsQ6S<20>`), so tp113's prt-1 bit 2 (q_a + kv by
  tokens) is on at layer 39.

## 2. Dataflow of layer 39 in production prompt mode

Production: `OWN_PROMPT_BLOCK=512 OWN_PX=1 OWN_PX_BIG=1`, tp113 defaults (`OWN_PX_BCS=1` copy-engine pushes, `OWN_PRT=3`,
`OWN_MT_DSPLIT`, `OWN_IDX_SPLIT`, `OWN_MT_SKDOTS=8`). A 512-token piece runs as halves A (tokens 0..255) and B
(256..511), each a block of 256 at its own positions (`px_layers`, `backend_sycl_v41_mt.inc`). Iteration L = 39 of
`px_layers` (prt bit-2 order), then the loop's tail:

| step | what runs (half) | writes | read later by | skip? |
|---|---|---|---|---|
| X4(A, 38) wait + P5(38) A | layer 38's stream post + layer 39's collapse x (HcPostPrePMG, mx_ready) | strm, cur_pre, x | layer 39 | **kept** (layer 38's) |
| P0A(39) A | `dr_capture(39)`; pre-norm x -> xn + attention-mix dot rows (SkDotsWM, DSPLIT partials); prt bit 2: A's share of q_a + kv rows -> arena slots, copy-engine push | dfeat[2]; xn, d25 / arena | dfeat: `dr_inject` at the block end; rest: layer 39 only | capture **kept**; rest skipped |
| fire X4(B, 38), X4(B, 38) wait + P5(38) B | layer 38's post of half B | strm, x | layer 39 | **kept** |
| P0A(39) B | as A | | | capture **kept**; rest skipped |
| P0B(39) A, B | gather wait (XchgWaitB), q / kv norms (SkNormPairWM), q_b rows, rope of q and kv (no publish, no index at 39) | qn, kvn, q | the attention | kv norm + rope **kept for the kept tokens** |
| P1(39) A, B | WindowAppendM (key rows -> ring block area, attention lists), ScoreM / SoftmaxM / OutM, RingCommitM (block area -> ring slots, last 128 of the half) | ring block area, idxs_cat, attn_w, of, obuf; **ring slots** | ring slots: every later step's layer-39 window | ring slots **kept** (kept tokens) |
| P1B(39) A, B | output-a rows (+ OWN_TP_HEADS pair swaps), X1 push | arena oaM | output-b | skipped |
| P2(39) | X1 waits, attention-mix finish (DSPLIT), output-b rows, X2 push | pre_a/post_a/comb_a, arena obM | phase 3 | skipped |
| P3A(39) A, B | X2 waits, post + FFN collapse (HcPostPrePMG), FFN norm + dots, router share (prt bit 1) + push | strm, x, xn, router, ids / prob (arena), pre_f.. | phase 3b / 4 / 5 | skipped |
| P3B(39) A, B | router gather wait, expert groups, shared gate / up, routed gate / up, SwiGLU, X3 push | egrp, shg/shu, expg/expu, arena act | phase 4 | skipped |
| P4(39) A, B | X3 waits, routed down, FFN-mix finish, shared down, combine, X4 push | expd, shd, arena obM | P5(39) | skipped |
| X4 waits + P5(39) A, B (after the loop) | stream post + the head's collapse | strm, cur_pre, x | **the head only** | skipped |

Persistent state written by layer 39: **only the window ring's 128 slots** (`ring[c][39]`, 128 x 512 bf16 per card, the
same on every card). RingCommitM commits only a block's last `min(128, M)` rows (`t + win >= m`), so after a 512-token
piece the slots hold half B's last 128 rows; half A's commit is overwritten by half B's. Everything else above is
block scratch: the next block starts from `tpm_embed` (streams and `cur_pre` set per token), `mx_ready` is reset at step
start, the ring's block area is written by `WindowAppendM` before any attention reads it and the lists name block-area
rows only for the block's own tokens, the arena regions are rewritten by their next producer after the block's join.

## 3. Who reads layer 39's outputs (checked)

- **The head**: `decode_block_tp` runs `tp_head` only `if (o.head && !skip_head)`; the runner sets
  `be.skip_head = i + m < prompt.size()` (own_run_v41.cpp prompt loop), so only the final piece. A skip_head block ends
  with `twait` (and `dr_inject` + `twait` with the draft).
- **The next block / answer steps**: fresh embed; they read layer 39's ring slots only (window attention).
- **The draft (DSpark)**: `dr_inject` reads `dfeat` (layer 37..39 INPUT features) and its own buffers only; draft steps
  and checks (`mt_heads`, `ck1_run`, `dr_step`) never qualify.
- **MTP**: none in this engine (the DSpark draft is the only guesser).
- **Engram, hc streams**: engram at layers 1 / 14 only; the streams after layer 39 feed only the head's collapse.
- **Logging**: `OWN_TRACE` records answer steps only (`be.trace_on = false` before every prompt block; section 8).
  `OWN_MT_IDSTAT` / `OWN_MT_IDDUMP` count / dump every layer's expert ids: the skip is off while `OWN_MT_IDSTAT` is on.
  `OWN_GPROF` / `OWN_TIMELINE` record fewer launches (timing only). `OWN_PX_CHECK` stays valid (section 6).

## 4. What the patch runs (non-final pieces)

`s39_ok()` (main thread, before the card threads start; host state only): `OWN_SKIP39` or `OWN_SKIP39_CHECK`, the head
on, `skip_head`, not a check / one-token check / draft step, `mt_small`, every layer in range (`layer_begin == 0`,
`layer_end == g.layers`), the last layer neither a kv source nor an index layer nor an engram layer, no `OWN_MT_IDSTAT`.

- **px halves** (`px_layers`, iteration L = 39 replaced): per half h: X4(h, 38) wait + P5(38) (layer 38's, unchanged),
  then `s39_layer`: `dr_capture(39)` (every token) and `s39_rows` for the half's kept tokens; X4(B, 38) fired between the
  halves as before; the loop ends; the tail (X4(B, 39) and P5(39)) does not run.
- **plain blocks** (non-final blocks without halves: the 256-token piece before the final one in 10K / 95K, every
  non-final block of OWN_PROMPT_BLOCK=5 / 16 / 64 / 256 runs): `tpm_layer(39)` replaced by `s39_layer`.
- **`s39_rows`**: kept tokens = the block's tokens `k0 .. MB - 1`, `k0 = max(0, MB - 128)` (px-512: half A none, half B
  its tokens 128..255). For them, in tpm_layer's forms: the collapse only if layer 38's post did not run it (never with
  the default options), the pre-norm (`SkNormWM` up to 64 tokens, else `NormRows<5120, 4>` rows, as tpm_layer at 256),
  the kv rows (`gemv_m attn_kv` for n tokens: each card computes all kept tokens itself, no prt exchange), the kv norm
  (`NormRows<512, 2>`), the rope (`RopeRows`, yarn tables at the tokens' positions), and `RingRowsM`: the bf16 key row
  straight into slot `(pos + t) % 128` (WindowAppendM's `bf16b(rd(kv))` store and RingCommitM's copy in one launch).
- Exactness argument: every kernel's per-token sums do not depend on the block's token count (the engine's block-size
  invariant; prt-1 already computes q_a + kv for token subsets of 32-48 tokens). The check mode proves it on real data.
- New kernels (`kernels/sycl_v41.hpp`): `RingRowsM`, `Skip39CmpM` (check only).

## 5. The final piece

Runs as today (`skip_head` is false, so `s39_ok()` is false). Not in the patch: in the final piece only the last token
needs layer 39's full work, the others the kept rows only. That would save ~1/40 of one piece per prompt, but it would
run layer 39's exchanges at M = 1 inside a 2 x 256 block (different exchange forms); left out.

## 6. Exchanges stay matched on all six cards

- The decision (`s39_blk`) is made once per block on the main thread from host state, so all six card threads take the
  same branch: none of layer 39's sites runs anywhere (X1..X4 of both halves, the OWN_TP_HEADS pair swaps, prt bit 2's
  q_a + kv push and wait, prt bit 1's router push and wait, the DSPLIT second regions). The pull numbers (`xseq`) and
  copy-engine push numbers (`bseq`) advance by the same amounts on every card; `OWN_PX_CHECK`'s checks (rising numbers,
  the same pulls on every card, every flag = the peer's last number) still hold.
- Every push still has its waiter: X4(A, 38) and X4(B, 38) are awaited by P5(38) in the new branch; nothing of layer
  39 is pushed.
- Region reuse (prt README section 3: the next producer of a card's slice runs after a wait for an exchange that every
  peer pushed after reading it): after layer 38's X4 the block writes no exchange region except `dr_inject`'s feature
  rows (its own region `xfcM`); the block ends with every card's `twait` and `tp_join`, so the next block's producers
  start with every card idle, as today.

## 7. The check mode (OWN_SKIP39_CHECK=1)

- The full layer 39 runs as without the skip (same launches and exchanges: outputs as with the skip off).
- In phase 0a of layer 39 (each half; after the collapse, before anything rewrites x) `s39_rows(.., shadow)` runs the
  skip's exact launches into shadow buffers (x read only; ~3.3 MB per card).
- After the layer loop, `Skip39CmpM` compares on the card, bitwise: the shadow ring slots against `ring[c][39]`'s slots
  after the full commit, and the shadow normalized + roped key rows against the full layer's `kvn` rows of the kept
  tokens. Differing words are counted atomically in `s39_bad[c]` (no host wait inside a step).
- After the prompt the runner prints one line, e.g.
  `OWN_SKIP39_CHECK: layer 39, 6 prompt blocks, 768 kept rows per card; differing ring / key-row words per card: 0/0 ... -> ALL SAME`.
  With `OWN_SKIP39=1` alone: `OWN_SKIP39: layer 39 ran only its kept key rows in N prompt blocks (R rows per card)`.

## 8. Traces and how the gate should compare

- What `OWN_TRACE` holds: answer steps 1..`OWN_TRACE_STEPS` (the gate: 3), every layer's traced tensors (q, kv,
  attention, mixes, FFN, streams, logits) of those one-token steps. Prompt blocks are never traced
  (own_run_v41.cpp sets `be.trace_on = false` before every prompt block; `trace_on = step <= trace_steps` only in the
  answer loop). So a trace never records layer-39 values of skipped tokens.
- What it still tests: the answer steps' layer-39 attention reads the window slots of the last 128 prompt positions.
  Those come from skipped blocks whenever the final block holds fewer than 128 tokens:
  - gate 1 traces on prompt1 (36 tokens): h5 (blocks of 5: 7 skipped blocks, final 1 token) and h16 (16, 16 skipped,
    final 4): every window row of layer 39 at answer step 1 comes from skipped blocks or the 1-4-token final block
    (plain-block path). h64 / h256: one block, nothing skipped (unchanged path).
  - 3K traces (3,323 tokens, final piece 251): the window holds final-piece rows only, so they test that nothing else
    changed (the six skipped px pieces' other state), not the kept rows themselves.
  - px-path kept rows: a 3K prompt cut to 3,080 tokens (6 x 512 + 8: final piece 8 tokens, 120 window rows from the
    skipped piece's half B). Answers: 10K (final piece 125 tokens), x34k (23), x95k (9) read skipped pieces' rows in
    every answer step.
- Proposed gate (one build with the patch):
  1. Skip off (default): gate 1 + 3K traces identical to `runs/ab1/base.trc` / `runs/gm64/t3k_ref.trc` (the patch
     changes nothing with the switch off).
  2. `OWN_SKIP39_CHECK=1`: 3K b512, the 3,080-token cut, 10K, prompt1 at OWN_PROMPT_BLOCK=5 / 16 -> every line
     `ALL SAME`, `OWN_PX_CHECK` no BAD, answers as today.
  3. `OWN_SKIP39=1`: gate 1 traces (h5, h16, h64, h256) and 3K traces (b512, b256) identical to the same references +
     IDS40 same; the 3,080-token cut traced with the skip off and on: the two traces identical (`cmp`), ids same;
     `OWN_PX_CHECK=1` no BAD.
  4. `OWN_SKIP39=1`: 3K / 10K 256 / 64 answers same as today (e52 / tg107 references), x34k + x95k 256 answers same as
     e82; guessing code + analysis: GLOG_SAME against tg105v (prompt reading with the draft's capture).
  5. Speed: 3K and 10K reads alternated skip off / on x2 (unprofiled), then x34k once each.
- Pieces for a gate script in tg113.sh's terms (`TB`, `PB`, `PL`, `P5`, `t3k`, `run_exp.sh`):
  - the cut prompt: `head -n 3080 $W/prompts/p3k-ids.txt > $W/prompts/p3080-ids.txt` (6 x 512 + 8 tokens);
  - check runs: `... $TB OWN_PROMPT_BLOCK=512 $PB OWN_SKIP39_CHECK=1` (and `$T5` / `$TB OWN_PROMPT_BLOCK=16` on prompt1);
    pass = `grep -q "OWN_SKIP39_CHECK: .*-> ALL SAME" log` and no `OWN_PX_CHECK: block .* BAD`;
  - skip runs: the same lines with `OWN_SKIP39=1` (log line `OWN_SKIP39: layer 39 ran only its kept key rows in N prompt
    blocks`; N = 6 for p3k at 512, 7 for prompt1 at 5, 2 at 16, 0 at 64 / 256).

## 9. Expected saving (from the tlpx112 profiles; tp112 sources, 200 W cap)

Per-piece times: `data/dsv41-bringup-20261109/round19-tlpx112/b3.txt` (card 2: busy 806.59 ms, span 812.72 ms per
512-token piece, 4,000 launches; 1,024 of them the embed, so ~74 per layer). Layer 39's own launches cut out of the same
timelines (`dsv41-work/runs/tlpx112/tlp_3k.txt`, `tlpx_95k.txt`) by `tools/l39.py` (CPU only; layer 39 = half A's
P0A..P1B between the two P5(38) launches, then everything after P5(38) B), means of the two recorded pieces:

| card | 3K: layer-39 kernel time (no exchange kernels) | 3K: tail after layer 38's last post | 95K late: layer-39 time (no exchanges) | kv rows at 256 tokens (one half) |
|---|---|---|---|---|
| 0 | 17.60 ms | 20.74 ms | 17.79 ms | 224.6 us |
| 1 | 17.90 | 20.73 | 17.95 | 212.0 |
| 2 | 18.14 | 18.59 | 18.11 | 223.3 |
| 3 (slow card under the cap) | 21.22 | 17.95 | 21.53 | 238.2 |
| 4 | 15.96 | 21.45 | 16.01 | 202.4 |
| 5 | 16.58 | 21.37 | 16.54 | 230.2 |

(Layer-39 kernel time including exchange waits: 21.4-23.6 ms = 2.65-2.93 % of each card's piece busy time.)

- Card 3 never waits (it is the critical card, README of tlpx112): its 21.2 ms of layer-39 work per piece sets the
  layer's wall time; the other cards fill it with waits. With the skip the piece ends ~0.3-0.5 ms after card 3's layer
  38 (its post, the other cards' wait for its X4(B, 38) push that today hides behind half A's layer 39, the kept rows).
- Kept rows per piece: the kv rows for 128 tokens (~half of the 202-238 us at 256) + the pre-norm, kv norm, rope and
  ring launches: ~0.15 ms.
- tp113's prt-1 splits layer 39's q_a + kv and router by tokens too, so its layer 39 is ~1-1.5 ms cheaper than in this
  tp112 profile, and its pieces ~6.5 % shorter (prt ab1/ab3, 3K 5.24-5.31 -> 4.90-4.94 s, the OWN_PRT comment in
  backend_sycl_v41.hpp): the ratio stays about the same.
- **Per non-final 512-token piece: ~20-21 ms of ~813 ms = ~2.5 %** (late in 95K: ~21 of 895.5 ms = ~2.3 %).
- Per prompt (`tools/pieces.py`: the px-512 pieces; `tools/estimate.py`: piece time 812.8 ms early, 895.5 ms at ~94K
  tokens, linear between; per skipped 512 piece card 3's layer 39 (21.2 / 21.5 ms) + its two posts (~0.16 ms) - the
  exposed X4(B, 38) wait and post (~0.4 ms) - the kept rows (~0.15 ms); the final piece gains nothing). The model's
  prompt times match tp112's measured ones at the cap (3K 5.28 vs 5.24-5.31 s, 10K 16.95 vs 17.24, x34k 54.65 vs
  56.06, x95k 159.4 vs 162.42), so the scale is right:

| prompt | tokens | pieces | skipped (non-final) | final piece | saving (estimate) | tok/s as printed (first piece left out) |
|---|---|---|---|---|---|---|
| p3k | 3,323 | 7 | 6 halves | 251 | 0.125 s = 2.36 % | x 1.024 |
| p10k | 10,621 | 22 | 20 halves + 1 plain 256 | 125 | 0.43 s = 2.52 % | x 1.026 |
| x34k | 33,815 | 67 | 66 halves | 23 | 1.38 s = 2.52 % | x 1.026 |
| x95k | 95,497 | 188 | 186 halves + 1 plain 256 | 9 | 3.9 s = 2.45 % | x 1.025 |

These are estimates from profiled timelines (per-kernel times valid, overlap not) on tp112; on tp113 (prt-1) both the
pieces and layer 39 are shorter, the share about the same. The unprofiled A/B decides.

## Files

- `skip39-1.patch`: against lab HEAD 543b796ca; `git apply --check` passes. Touches
  `engine/src/stage2/packet3/backend/backend_sycl_v41.hpp` (Options `skip39`, `skip39_check`; one start-up line),
  `backend_sycl_v41_mt.inc` (section "skip39-1", px_layers' iteration 39, the plain loop, decode_block_tp, mt_alloc's
  shadow buffers, the phase-0a check hook), `kernels/sycl_v41.hpp` (RingRowsM, Skip39CmpM),
  `planning/dsv41-fixtures/own_run_v41.cpp` (OWN_SKIP39 / OWN_SKIP39_CHECK, the report after the prompt).
- `orig/`, `new/`: the four files at HEAD and patched.
- `tools/l39.py` (layer 39's share of a profiled piece), `tools/pieces.py` (a prompt's px-512 pieces), `tools/seq.py`
  (a piece's launch sequence).
- `syntax.log`: the icpx -fsyntax-only result (build113.sh's line on a patched copy `syn/`): exit 0 in 44 s on 2026-11-14 01:59 (only the usual -ffp-model / -ffp-contract override warning).
