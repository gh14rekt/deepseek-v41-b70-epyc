# rux-1: two-row tiles for the routed-expert kernels in prompt blocks (2026-11-11)

Patch: `rux-1.patch` (apply with `patch -p1` in the engine dir). Bench: `tools/bench/bench_rux.cpp`.

## In one paragraph

In a prompt block every routed-expert row is multiplied with the activations ("x") of each token slot that picked
that expert. Today one sub-group does one row: for every slot it reads that slot's whole x (20 KB for gate + up,
9 KB for down) from the cache and runs the multiply-adds. Reading x through the cache port is the main per-slot
cost: about 1 KB of x per row, 256-column block and slot. rux-1 gives a sub-group two neighbouring rows of the
same expert (four for two down formats), so each x read feeds two (four) rows: x traffic per row halves (quarters).
The two-row form is pinned to 128 registers (the build's automatic mode picks 256 for it, which halves the
threads and loses); the four-row form runs at 256 registers and asks for the next slot's x before the current
slot's multiplies. Every output float is the same bits as today's: the same decoded weights, the same x
addresses, the same multiply-then-add order per output, the same final butterfly.

A side finding that needs no new kernel: from 128 tokens today's cap of 16 slots per expert group is slower than
cap 6 for every format (bench, today's kernels at 128 / 256 tokens: 2-11 % faster at cap 6 for IQ2_S, IQ1_S and
IQ3_XXS, 28-32 % for IQ2_XXS and IQ2_XS, whose cap-6 kernel already pairs rows). With cap 6 and the new kernels,
blocks of 128 and 256 tokens become cheaper per token than blocks of 64.

## Recommended setting for the gate

`OWN_MT_RUX=1 OWN_MT_RUX_CAP=6` on top of the gate's usual settings (`OWN_MT_EU` on, as in tp92): cap 6 at every
block size, new kernels from 16 tokens. Then the 3K read at blocks 64, 128 and 256. `OWN_MT_EU_BIG=0` alone
(today's kernels, cap 6 everywhere) isolates the cap part.

## Switches (all off by default)

| switch | default | what it does |
|---|---|---|
| `OWN_MT_RUX=1` | off | With `OWN_MT_EU`, blocks of at least `OWN_MT_RUX_MIN` tokens run the `RoutedIQ*SUX` selectors (`ops41sycl::RoutedUT`, kernels/sycl_v41_routed_rux.hpp) in place of `RoutedIQ*SU` for the routed gate + up and down rows. Where `RuxPick` says R = 0 the selector is today's kernel. |
| `OWN_MT_RUX_MIN=m` | 16 | Smallest block (tokens) that uses them. Checks of 2-6 tokens keep today's kernels. |
| `OWN_MT_RUX_CAP=c` | 0 (off) | In those blocks the expert groups' cap is lowered to c slots (recommended 6: from 128 tokens the cap is 16 today, 8 for IQ2_S gate + up). Groups change, no output does. Like `OWN_MT_EU_BIG=0`, but only with `OWN_MT_RUX`. |

## Why it is bit-identical

For one output (slot i, expert row r) today's kernel (`RoutedU3`, `RoutedU`) computes, in lane `l` of a 32-lane
sub-group:

    sum = 0
    for each 256-column block b, ascending; for g = 0..7:
        sum = sum + v(r, b, g) * x_i[256 b + 32 g + l]      (a multiply, then an add: -ffp-contract=off)
    sum = butterfly(sum)   (xor 16, 8, 4, 2, 1 via select_from_group; lane 0 stores out[slot * rows + r])

`RoutedUT<F, MT, NoRows, 6, R=2, E=8, XA=0, G=128>` (the main shipped form) runs exactly this for rows r and r + 1
in the same sub-group (R=4: rows r .. r + 3):

- `v(r, b, g)` is the same `F::wv<8 bb + g>` call on the same per-row state from the same `F::row / unit / seg`
  calls (the RU3 decoders of sycl_v41_routed_r2.hpp, not modified). Row r + 1 has its own state.
- `x_i[...]` is the same `sg_bloadN<8>` from the same address (`x + xo(slot i) + 256 b`), so lane l holds the same
  float; it is now used for row r and row r + 1.
- Each accumulator `sum[h][i]` (row r + h, slot i) gets the same multiply and add in the same (b, g) order. What
  changes is only the interleaving of updates of *different* accumulators (other row, other slot), which cannot
  change any one of them.
- The same butterfly and the same store per (row, slot). Which sub-group runs which row (pairs first, then single
  rows, as `RoutedU3`'s PAIRS schedule) changes nothing: every output is whole inside one sub-group.
- `XA=2` (the four-row form) only issues slot i + 1's x load before slot i's multiplies; the loaded floats and
  every accumulator's sequence of operations are unchanged.
- `G=128` / `G=256` only tells the compiler which register mode to use (at 128 it keeps a few values in scratch
  memory); it does not change the instructions' arithmetic.
- `OWN_MT_RUX_CAP` changes how a block's slots are grouped by expert; an output's sum runs over the columns of
  one (row, slot) only, so no output depends on the grouping (today's code already relies on this: cap 6 below
  128 tokens, 16 above). The bench checks it directly: production on cap-16 groups against production and every
  new form on cap-8 groups.

Checked by `tools/bench/bench_rux.cpp`: every output float compared with `memcmp` against the production selector
(`RoutedIQ*SU`, what `routed_m` launches today) on the same groups, for random rows and real GGUF rows of one
layer (24 experts), random / repeated / distinct / pooled picks at 1-64 tokens, real 3K-prompt picks (the u84 dump)
at 16-256 tokens, uniform groups of 1-16 slots, caps 6 / 8 / 16.

## Measurements (card 5, one card, us per launch, 3 rounds alternated)

Source of every number: `out/run-fin2-main-c5.txt` (bench `bin/bench_rux_fin2`, the patch's final source, built
with the engine's flags; `RUX_VARS=VarShip` = the backend's `RoutedIQ*SUX` selectors exactly as patched). Shapes as
card 2: gate + up 384 rows x 5,120 cols per expert (pair launch, 768 rows), down 864 x 2,304, 384 experts.
"Production" = the `RoutedIQ*SU` selector `routed_m` launches today on the same groups. Real picks = blocks of
consecutive tokens of the 3K prompt's routing (u84 dump, 40 layers).

**Real 3K picks, production -> rux-1, us per launch.** 16-64 tokens at cap 6 (today's cap there); 128 and 256 tokens:
today's cap 16 (8 for IQ2_S gate + up) against rux-1 at cap 6 (`OWN_MT_RUX_CAP=6`):

| format | 16 tok | 32 tok | 64 tok | 128 tok | 256 tok |
|---|---|---|---|---|---|
| IQ2_S gate+up | 297 -> 284 (-4 %) | 579 -> 518 (-11 %) | 1109 -> 937 (-16 %) | 2115 -> 1578 (-25 %) | 4129 -> 2967 (-28 %) |
| IQ2_XXS gate+up | 270 -> 272 (+1 %) | 503 -> 504 (+0 %) | 922 -> 923 (+0 %) | 2165 -> 1573 (-27 %) | 4089 -> 2939 (-28 %) |
| IQ1_S gate+up | 273 -> 272 (-0 %) | 526 -> 491 (-7 %) | 1011 -> 888 (-12 %) | 2112 -> 1510 (-29 %) | 4059 -> 2839 (-30 %) |
| IQ3_XXS down | 197 -> 170 (-14 %) | 385 -> 310 (-19 %) | 714 -> 546 (-23 %) | 1414 -> 942 (-33 %) | 2552 -> 1712 (-33 %) |
| IQ2_S down | 182 -> 162 (-11 %) | 357 -> 297 (-17 %) | 671 -> 531 (-21 %) | 1353 -> 914 (-32 %) | 2459 -> 1722 (-30 %) |
| IQ2_XS down | 152 -> 153 (+1 %) | 287 -> 288 (+0 %) | 527 -> 528 (+0 %) | 1328 -> 907 (-32 %) | 2439 -> 1712 (-30 %) |
| IQ2_XXS down | 154 -> 149 (-3 %) | 294 -> 281 (-5 %) | 531 -> 502 (-5 %) | 1336 -> 877 (-34 %) | 2439 -> 1615 (-34 %) |

**The cap part and the kernel part separately (128 and 256 tokens):**

| format | 128 tok: today (cap 16) | today's kernels, cap 6 | rux-1, cap 6 | 256 tok: today (cap 16) | today's kernels, cap 6 | rux-1, cap 6 |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_S gate+up (today cap 8) | 2115 | 2023 (-4 %) | 1578 (-25 %) | 4129 | 3961 (-4 %) | 2967 (-28 %) |
| IQ2_XXS gate+up | 2165 | 1565 (-28 %) | 1573 (-27 %) | 4089 | 2923 (-29 %) | 2939 (-28 %) |
| IQ1_S gate+up | 2112 | 1870 (-11 %) | 1510 (-29 %) | 4059 | 3709 (-9 %) | 2839 (-30 %) |
| IQ3_XXS down | 1414 | 1302 (-8 %) | 942 (-33 %) | 2552 | 2513 (-2 %) | 1712 (-33 %) |
| IQ2_S down | 1353 | 1238 (-9 %) | 914 (-32 %) | 2459 | 2416 (-2 %) | 1722 (-30 %) |
| IQ2_XS down | 1328 | 900 (-32 %) | 907 (-32 %) | 2439 | 1698 (-30 %) | 1712 (-30 %) |
| IQ2_XXS down | 1336 | 919 (-31 %) | 877 (-34 %) | 2439 | 1732 (-29 %) | 1615 (-34 %) |

**Uniform groups at 64 tokens (every expert in groups of exactly c slots; cap 6 for c <= 6), production -> rux-1:**

| format | 1 slot | 2 | 4 | 6 | 8 (cap 8) | 16 (cap 16; IQ2_S gate+up cap 8) |
|---|---|---|---|---|---|---|
| IQ2_S gate+up | 1862 -> 1662 (-11 %) | 1472 -> 1139 (-23 %) | 1269 -> 871 (-31 %) | 946 -> 668 (-29 %) | 1095 -> 743 (-32 %) | 946 -> 665 (-30 %) |
| IQ2_XXS gate+up | 1575 -> 1603 (+2 %) | 1132 -> 1135 (+0 %) | 878 -> 876 (-0 %) | 652 -> 653 (+0 %) | 968 -> 696 (-28 %) | 755 -> 662 (-12 %) |
| IQ1_S gate+up | 1641 -> 1580 (-4 %) | 1361 -> 1099 (-19 %) | 1175 -> 848 (-28 %) | 872 -> 650 (-26 %) | 869 -> 682 (-22 %) | 712 -> 713 (+0 %) |
| IQ3_XXS down | 1018 -> 1110 (+9 %) | 770 -> 730 (-5 %) | 630 -> 545 (-13 %) | 587 -> 475 (-19 %) | 564 -> 479 (-15 %) | 537 -> 457 (-15 %) |
| IQ2_S down | 895 -> 893 (-0 %) | 707 -> 651 (-8 %) | 613 -> 513 (-16 %) | 581 -> 473 (-19 %) | 566 -> 452 (-20 %) | 479 -> 435 (-9 %) |
| IQ2_XS down | 834 -> 846 (+1 %) | 619 -> 624 (+1 %) | 497 -> 495 (-0 %) | 468 -> 466 (-0 %) | 532 -> 427 (-20 %) | 469 -> 404 (-14 %) |
| IQ2_XXS down | 868 -> 991 (+14 %) | 625 -> 652 (+4 %) | 487 -> 469 (-4 %) | 441 -> 398 (-10 %) | 507 -> 421 (-17 %) | 459 -> 410 (-11 %) |

Where rux-1 equals production within noise (IQ2_XXS gate + up and IQ2_XS down at up to 6 slots) the selector *is*
production's kernel (`RuxPick` R = 0: today's RoutedU3 already pairs rows there). Groups of one slot (the shape of
short guess checks) can be slower with the four-row form (IQ3_XXS / IQ2_XXS down, +9 / +14 %), which is one reason
blocks below 16 tokens keep today's kernels (`OWN_MT_RUX_MIN=16`).

**Guess checks (2-6 tokens) with tiles forced on** (`out/run-fin2-chk-c5.txt`, `TILE_NSL=12`, what
`OWN_MT_RUX_MIN=2` would do): bitwise PASS, but 0-17 % slower per launch (IQ1_S down +12-18 %, IQ2_S gate + up
+4-11 %). Not recommended; the default leaves checks untouched.

Machine code (IGC dumps, `isa-fin`): the two-row forms run at 128 registers with 192-1,152 bytes of scratch per
thread at MT 6 / 8 (3.5-9 KB at MT 16, used only when a cap above 8 is kept); the four-row forms at 256 registers,
no scratch. Production's RoutedU3 runs at 128 registers.

How the forms were chosen (exploration runs `out/run-e4-*`, `e5`, `e7`, `e8`; all bitwise PASS): two rows at the
build's automatic register mode (256) lose up to +40 %; at 128 they win. Two rows with 4- or 2-element x loads stay
spill-free at 128 but lose to 8-element loads (more waited loads per row). Four rows win only for the IQ3_XXS /
IQ2_XXS downs in groups of up to 6 and only with the next slot's x requested early (256 registers). Asking for all
of a sub-block's slot loads first makes the compiler spill tens of KB per thread (+50-150 %).

## Expected 3K read gain

From the pp92 profiles (3,323-token prompt, `OWN_GPROF=2`): each routed launch's ms per read times
(1 - rux-1 us / production us) from the table above (rux-1 at cap 6 from 128 tokens; `gain.py --plan=... --pcap=6`,
outputs `out/gain-fin2-*.txt`). This is card time saved; it comes off the read only as far as the routed kernels are
on the critical path (card 2's kernel time is 7.0 of 7.55 s, so most of it should). Card 0's profiles give the same.

| block | routed kernels per read (card 2) | saved | read (profiled) | read with rux-1 | today's kernels, cap 6 only |
|---|---:|---:|---:|---:|---:|
| 64 | 3,023 ms | 391 ms | 7.55 s | 7.16 s (-5.2 %) | (cap is 6 already) |
| 128 | 3,327 ms | 970 ms | 7.83 s | 6.86 s (-12.4 %) | 7.35 s |
| 256 | 3,213 ms | 953 ms | 7.70 s | 6.75 s (-12.3 %) | 7.32 s |

In unprofiled terms (tg92: 469 tok/s at blocks of 64; the profiled runs read 443 / 428 / 438 tok/s at 64 / 128 /
256): about 495 tok/s at blocks of 64, about 515 at 128 and about 530 at 256, i.e. bigger blocks would now pay. Estimates from one-card kernel times; the
six-card read decides.

## What the gate must cover

1. Build the engine with the patch; one run with nothing set must be today's engine (all switches off).
2. 3K prompt read on six cards, `OWN_MT_RUX=1`, at blocks 64, 128 and 256, the latter two also with
   `OWN_MT_RUX_CAP=8`: first token, the logits of the read and the whole answer bitwise equal to the same run
   without `OWN_MT_RUX`.
3. A guessing (draft) run: checks of 2-6 tokens are below `OWN_MT_RUX_MIN` and keep today's kernels; answers and
   step times must not move. A tail block of 16-63 tokens does use the new form (bench-checked at 16, 17, 32, 33).
4. `OWN_GPROF=2` profile of one read: the `RoutedUT<...>` names replace the `RoutedU3` names they should, and their
   ms per read match the table above (the bench is one card in isolation).
5. Fault check after each run (`journalctl -k`): the two-row kernels are pinned to 128 registers and keep a few
   values in scratch memory (192-1,152 bytes per thread at MT 6 / 8); the four-row ones run at 256 registers (two
   register-mode changes around each such launch, ~1 us each by the backend's own note on XPullK128).
6. The patch was made against the repo tree as of 2026-11-11 ~11:45 (with attn-a1, ck, skn); it applies with
   `patch -p1` there and the engine driver and the bench pass `icpx -fsyntax-only` on a patched copy. The engine
   itself was not built here.
