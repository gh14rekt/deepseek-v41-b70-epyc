# rux7: prompt routed-expert kernels that do less work (2026-11-13, under the 200 W cap)

## In plain words (kept current)

- Goal: the prompt-reading expert kernels (blocks of 256 tokens, ~51 % of a 512-token piece on card 2) do less work per
  weight and token, bit for bit the same answers, measured under the owner's 200 W power cap (since 20:44 the cards are
  power-limited in prompt reading, so removing waits no longer pays; removing work should).
- Two parts: (1) layer 0's Q2_K expert down rows run a slow generic kernel (one sub-group per token-slot and row,
  4.67 ms per launch vs ~1.55 ms for the other downs); a grouped form that reads and decodes each weight once per
  expert group and shares x reads between rows; (2) re-rank the existing forms that cut work (4-row tiles, x-stationary
  tiles) under the cap.
- STATUS 00:04: **only the Q2_K down pays under the cap.** Q2_K: RoutedQ2KF -> RoutedQ2KG (2 rows, x prefetch) 4856 ->
  1624 us at 256 tokens (-66.6 %), 9968 -> 3088 us at 512 (-69.0 %), every float equal (out/run-q2a.txt, q1a, w1*);
  energy 1075.6 -> 352.2 mJ per launch (out/run-w1e0, w1e1; no prefetch 385.3, w1e2). Predicted card 2: -43.6 ms per 3K
  read (tools/gain7.py on q2a + w1a + w1d). IQ formats: every 3- / 4-row tile and x-stationary form is SLOWER than
  production under the cap (R4 pairs +2 .. +31 %, R4 downs +7 .. +72 %, R3 +6 .. +122 %; out/run-p1ba, d1ba, p2ba, d2ba,
  p3a, d3a), all bit-identical. x-stationary R8 x S6: bit-identical, 19-35x slower (out/run-s8a; ~100 KB spill at 128
  regs, ~92 KB at 256, isa/s8) -> moved to tools/bench/rux7_us.hpp (bench only). XWARM (out/run-w1a..d): rux6's
  prefetch gain in the bench shrinks only a little with x hot in cache, so it does not explain the engine's ~2 %.
- Patch: `rux7-1.patch` (8 files, `git apply --check` OK on 602717457): OWN_RUX7=1 = the Q2_K form, OWN_RUX7=3 = the same
  without its x prefetch (to A/B the prefetch in the engine). Syntax check OK before bit 2 was added (logs/syncheck-b.log, engine + bench); the engine build re-checks.
- Engine: bin/own_run_v41_rux7 built 00:29 (lab HEAD 602717457 + rux7-1.patch, build112 flags, sendcheck PASS,
  logs/build-eng.log; both Q2_K forms in isa/eng, no spills). Running: unit rux7-drive = six-card batches ex1
  (exactness), ab1 (3K 0/1/1/0 + 10K 1/0), ab2 (3K 3/1/1/3/0), each as systemd-run --user --unit rux7-<batch> six.sh
  <batch> one.sh <batch>; results runs/summary.txt, logs/drive.txt. After a host restart: check runs/summary.txt for the
  last finished batch and start the rest with the same command (drive7.sh re-runs all three; edit its batch list first).

## Files

- `b/` = lab HEAD 466cd9f0a's `engine/src` + `engine/tools/bench` (b.BASE) + rux7 files:
  `src/stage2/packet3/kernels/sycl_v41_routed_rux7.hpp` (RoutedQ2KG), `tools/bench/rux7_us.hpp` (RoutedUS), `tools/bench/bench_rux7.cpp` (made from
  bench_rux6.cpp by `tools/mkbench7.py` + `tools/bench/q2k_section.inc`), `rux7_tags.inc`, `rux7_cands.inc`.
- Scripts (copies of rux6's): `bld7.sh` (bench build, waits for quiet, sendcheck), `r7.sh` (one run, card CARD=1, lock
  locks/rux7-card1, journal check), `q7.sh` (180-s quiet), `runq7.sh` (step queue: steps/todo.txt -> steps/done.txt).
- Runs: `out/run-TAG.txt`; machine code `isa/TAG/`; build logs `logs/build-TAG.log`; queue log `logs/queue.txt`.
- Six-card: `six.sh` (copy of prt/six.sh), `one.sh` (batches ex1 / ab1 / ab2), `drive7.sh` (runs them after the engine
  build), `tools/chain7.sh` (syntax check -> bench builds -> engine build, one compiler at a time).
- Patch: `tools/mkpatch7.sh` (tree/ = HEAD + tools/plumb7.py + the rux7 files from b/), `tools/syncheck7b.sh`.
- bench_rux7.cpp is now edited by hand (defaults: RUX4_FMT 0xff, Q2_K pick; RoutedUS include); mkbench7*.py are stale.

## Bench method

- Real GGUF rows of all 384 experts (card 2's rows), real 3K-prompt picks (u84), blocks of 256 / 512 tokens, 4 sets.
- Timing reference = production (tp112, OWN_RUX6=1: Rux6Q where rux6 has a form, else rux4's pick); Q2_K: RoutedQ2KF.
- Bitwise: every output float of every form against ship6 (IQ) / RoutedQ2KF (Q2_K), real 16 / 64 / 256 / 512-token
  blocks x 2 sets + tpe 4 / 8.
- Energy: EFORM=j times one form for ESEC s and reads the card's hwmon energy1_input once before, once after.

## Restart notes

- Nothing keeps running across a host restart. `systemctl --user status rux7-queue`; restart:
  `systemd-run --user --unit=rux7-queue --collect -p StandardOutput=append:/home/steve/dsv41-work/rux7/logs/queue.txt
  -p StandardError=append:/home/steve/dsv41-work/rux7/logs/queue.txt /home/steve/dsv41-work/rux7/runq7.sh`
  (steps not yet done stay in steps/todo.txt; a STOP file means a fault: read FAULT-*.txt first).
