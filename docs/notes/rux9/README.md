# rux9: prompt expert kernels with x staged once in local memory (2026-11-17, source only)

**Not built, not run** (as asked); nothing outside this folder touched. `rux9_s9.hpp` (kernel `RoutedS9`), `bench_rux9.cpp`
(rux8's harness + the new forms), `rux6_cands.inc` / `rux6_tags.inc` / `rux6_diag.hpp` (unchanged copies it includes).

## In plain words

- Target: **IQ2_S gate+up**, the biggest prompt expert kernel: 15 layers x 13 launches x 2.63 ms = ~513 ms per 3K read
  on card 2 (26 % of the routed time; IQ2_XXS gate+up 455 ms, IQ1_S gate+up 310 ms). It runs at 74 clocks per
  (row-block, slot) against a ~38-41 clock floor. Its biggest wait: every sub-group reads every slot's x itself.
- New form: the work-group copies each x block once into local memory (two buffers: the next blocks load while the
  current ones are used); all rows read x from there. Same values, same multiplies and adds, same order.
- Expected -25 .. -35 % on that kernel if it fits in 128 registers. The kernel takes any decoder, so the same build can
  also time IQ1_S and IQ2_XXS gate+up. Stop rule: under ~15 % faster at 256 tokens on IQ2_S gate+up -> close.

## Production forms today (OWN_MT_RUX=1 cap 6, OWN_RUX4=1, OWN_RUX6=1, OWN_RUX7=1; prompt blocks >= 16 tokens)

Selection: `backend_sycl_v41_mt.inc` `routed_m` (X6 -> `Rux6Q` where `rux6_has`, else XP -> `RoutedIQ*SUP`); same in
tp121 and src129.

| format (layers, card 2) | kernel | tile, registers, work-groups | x reads |
|---|---|---|---|
| IQ2_S gate+up NB 20 (15) | `Rux6Q` = `RoutedUX<RU3IQ2S<20>,6, R2 E8 XA0 PF0 LV0, G128 W0, XP4 XW1 WP0 PK2>` | 2 rows/sub-group, 128, 128 x 512 | each slot's 1 KB read just before its products; sub-group s block-prefetches slot s % cnt 4 blocks ahead into L1 |
| IQ1_S gate+up NB 20 (10) | same parameters on `RU3IQ1S<20>` | same | same |
| IQ2_XXS gate+up NB 20 (15) | `RoutedIQ2XXSUP<20,6>` = `RoutedUP<RU3IQ2XXS<20>,6, R4 E8 XA1 PF0 LV0, G256 W64>` (no rux6 form) | 4 rows, 256, 64 x 512 | slot i+1's read before slot i's products |
| IQ3_XXS down NB 9 (15) | `Rux6Q` R4 E8 XA1 G256 W64 + XP2 XW1 PK0 | 4 rows, 256, 64 | + L3 prefetch 2 blocks ahead |
| IQ2_S / IQ2_XS down NB 9 (15 / 6) | `Rux6Q` R2 E8 XA0 G128 + XP1 XW2 PK0 | 2 rows, 128, 128 | + L3 prefetch 1 block ahead |
| IQ2_XXS down NB 9 (3) | `Rux6Q` R4 E8 XA1 G256 W64 + XP1 XW1 PK0 | 4 rows, 256, 64 | + L3 prefetch 1 ahead |
| Q2_K down, layer 0 | `Rux7Q2K<9>` (RoutedQ2KG, rux7) | | |

**Summation order (every form above, and RoutedS9).** Each (slot, row) is summed by one sub-group. Lane l keeps one
float per (row, slot), starting at 0, and adds `sum = sum + v * x` (multiply, then add; no fused multiply-add) for
segment S ascending, block bb ascending, element g = 0..7 ascending, at column 256 (4S+bb) + 32g + l; v =
`Dec<F>::wb(wa)` (= `F::wv`). Then `R2_XSUM` (OWN_R2_XORP: xor 16, 8, 4, 2, 1 lowered as halving adds) and lane 0
stores. Tiles (R), E, XA and prefetches only interleave DIFFERENT accumulators or move reads. RoutedS9 keeps all of it:
same `F::row/unit/seg` calls, same table at local offset 0, same `wa/wb<M = 8bb + e0 + g>`, x = a bitwise copy (float
load, float store), same order; full argument in the header comment.

## Design (RoutedS9<F, MT, RR, E, EX, XA, XB, WGS, LV, WP>)

- Work-group of 1024 items (32 sub-groups) = one job: one expert group, gate OR up, 64 consecutive rows (RR = 2 per
  sub-group). Two work-groups per Xe-core at 128 registers (8 threads per engine, as today).
- x slab after the grid table: 2 buffers x 6 slots x 2 blocks (24 KB; table 32 KB; 56 KB per work-group, 112 KB per
  Xe-core). Per stage (2 blocks): every sub-group issues its 3 x 128-byte global block reads of the NEXT stage, the rows
  compute this stage from SLM, store the next stage, ONE barrier with an SLM-only fence. 10 barriers per 64-row job.
  The x global traffic falls 32x (once per work-group instead of per sub-group); its latency runs under a stage.
- Decode unchanged (rux4 phases: all RR x E gathers, then values), shared by the group's slots as today. E = 4 (8 gathers
  in flight instead of 16) is what frees the registers the slab path needs.
- Estimated registers (GRF of 64 B): A1 ~106, A3 ~114, B1 ~104, A2 ~122 (production's own pair form spills 768 B in
  rux8's bench build). No new inline asm; no matrix engines.

Candidates (bench order after `prod`): **A1** R2 E4/4 x0 xb2 wg1024 (primary); **A1w** A1 + prefetch of the next job's
rows and of the next segment's quant bytes (barriers line the sub-groups up, so their segment-start row reads would wait
together); **A2** E8 with x read in halves; **A3** slot i+1's SLM read before slot i's products; **B1** one row per
sub-group (1 KB of SLM x per (row-block, slot): low-register fallback, likely port-bound); **P1** 512-item work-groups
with 44 KB local (probe: if P1 ~ A1, four such work-groups fit per Xe-core and the engine's 512-item launch works).

## Expected clocks per (row-block, slot), IQ2_S gate+up, 256 tokens (4.28 slots per group)

| | x data | gathers | fill + rows | port total | float pipe | expected | vs 74.2 today |
|---|---|---|---|---|---|---|---|
| today (Rux6Q) | 24 (L1, 512 B) | 10 | ~1 | ~35 | ~38-41 | 74.2 measured | |
| A1 / A3 | 20 (SLM, 512 B) | 10 | ~3 | ~33 | ~37 | 46-55 | -26 .. -38 % |
| B1 | 41 (SLM, 1 KB) | 10 | ~5 | ~56 | ~37 | 58-66 | -11 .. -22 % |

(port rates from rux6 out/run-port2a.txt: L1 block reads 21 B/clock, SLM reads 25-26, gathers 23.5; float floor 32 + decode.)

## Risks

- Spills: the gate rejects any S9 form with spills (A2 likely). The text is RoutedUP's; its arrays are smaller.
- Local memory: the card reports 128 KB per work-group; per-Xe-core capacity is not known here. A forms are sized for
  2 x 56 KB. P1 measures it.
- 1024-item work-groups are new in this engine (the backend's `launch_rows` already takes a WG template parameter). The
  bench prints the device limit and catches a refused launch (FAIL, exit 2).
- Barrier skew: the slowest of 32 sub-groups sets each stage; the other work-group on the Xe-core fills the gap.
- The compiler could sink a stage's fill loads down to their stores (latency exposed): check the ISA order below.
- Unbuilt code: a compile fix must not touch the product loop (order).

## Build (bench only; no GPU; take the normal build lock / HOLD_BUILDS / memory checks first)

src129 and src128 hold identical copies of every header this bench includes (only `sycl_v41_idxfilt.hpp` differs).
src129's `build-tp129.log` has no exit line yet: if tp129 is rebuilt, its script re-exports src129, so use src128 then.

```bash
cd /home/steve/dsv41-work/rux9
test ! -e /home/steve/dsv41-work/six.active && test ! -e /home/steve/dsv41-work/HOLD_BUILDS || exit 2
mkdir -p isa
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$PWD/isa" \
/opt/intel/oneapi/compiler/latest/bin/icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 \
  -Xsycl-target-backend=intel_gpu_bmg_g31 '-options -ze-intel-enable-auto-large-GRF-mode' \
  -O2 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations \
  -DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 \
  -I /home/steve/dsv41-work/src129/src -I . bench_rux9.cpp -o bench_rux9 -lze_loader > build.log 2>&1; echo exit $?
python3 -I /home/steve/dsv41-work/rux6/tools/sendcheck6.py isa --quiet > isa/sendcheck.txt; tail -1 isa/sendcheck.txt
for f in isa/*_simd32_entry_*.asm; do k=$(sed -n '1s#//.kernel ##p' $f); case $k in *Routed*) ;; *) continue;; esac
  s=$(grep -m1 '^//.spill size' $f | grep -o '[0-9]*$'); echo "spill ${s:-0} B | sync.bar $(grep -c 'sync.bar' $f) |" \
  "fence.ugm $(grep -c 'fence.ugm' $f) | $(basename $f) ${k:0:150}"; done
```
(`-DRUX4_FMT=7` adds IQ2_XXS / IQ1_S gate+up. Name arguments: `RoutedS9<F, MT, RR, E, EX, XA, XB, WGS, LV, WP, G>`.)

## Gate (card `level_zero:1`, via the usual guard: six.active / locks / journal fault check / STOP, as rux8's run.py)

1. Build exit 0; `isa/sendcheck.txt` ends in PASS; every RoutedS9 kernel `spill 0 B` (A2 may spill: drop it if so);
   stage barriers should carry SLM fences only (`fence.ugm` 1 = the table barrier; more = note the cost, not a stop);
   in a stage of the hot loop (`python3 -I ../rux6/tools/mix6.py isa/<file>.asm`, and the asm) the fill's global
   block reads (`load.ugm.d32x32t`, 3 per stage) come before that stage's `load.slm` gathers.
2. One small shape, once:
```bash
P="env LD_LIBRARY_PATH=/opt/intel/oneapi/umf/latest/lib:/opt/intel/oneapi/compiler/latest/lib ONEAPI_DEVICE_SELECTOR=level_zero:1 ZES_ENABLE_SYSMAN=1 ONLY=s20 RUX_IDS=/home/steve/dsv41-work/runs/u84/p3k-ids-per-layer.txt"
$P CHECKM=16 CHECK1=1 NOTPE=1 NOTIME=1 ./bench_rux9 | tee small.log
```
3. Exactness: `$P CHECKM=16,64,256,512 NOTIME=1 ./bench_rux9 | tee exact.log` (2 sets each + tpe 4 / 8; must print
   `bitwise ... PASS` and a last line `PASS`; any FAIL stops everything).
4. Timing: `$P RM=256 ROUNDS=3 NOCHECK=1 ./bench_rux9 | tee time.log` (percent per form against `prod`; repeat 3 runs).
5. Stop if the best S9 form is not >= ~15 % faster than prod on IQ2_S gate+up at 256 tokens. Read-outs: A1w - A1 =
   cost of lined-up row reads; A3 - A1 = SLM x latency; B1 - A1 = value of two rows per x read; P1 - A1 = SLM room.

If it passes: `ROUNDS=5` x 3 (prod + winner only), `-DRUX4_FMT=7` + `ONLY=xxs20,1s20`, then an OWN_RUX9 engine patch
(`launch_rows<K::TAB, K::WG>(c, npos, K::WGCAP, ...)`) and the six-card trace / 3K A/B gate as rux6 / rux7.
