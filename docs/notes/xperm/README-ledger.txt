xperm ledger: where the routed expert kernels' time goes (card 5, 2026-11-11 evening)
=====================================================================================

Short answer
------------
- The one-token IQ2_S gate+up launch (29.6 us on the bench) is mostly instructions: with the weight and table
  loads removed it still takes ~22.6 us, while its weight bytes alone need 12.6 us. On top of that, 6.7 us of
  weight loading is not hidden behind the math.
- The weight loads wait in lockstep. Each sub-group loads its row words just before it uses them: three
  dependent DRAM round trips per row pair, and four for the third row a quarter of the sub-groups run at the end.
  All threads do the same work, so they load together and compute together.
- A 512-row tail costs 5-6.6 us. The engine adds +6 us per launch over the bench. The cause is not the weight
  pages: a TLB-walk neighbour costs production +9 us but the weights-only control only +0.5 us.
  [22:15, section 7: the gap was the cold cache at kernel start, mostly in the table fill. tp101's table copy
  already took most of it in the engine (IQ2_S gate+up 34.1 -> 30.6 us, -200 us of routed time per step per card).
  ~245 us per step is left on card 5.]
  [23:15, sections 8-9: L1 (prefetch) is exact but slower in every form and cache state: closed. The patch to gate
  is xperm-3.patch, the table copy for IQ2_XXS / IQ3_XXS (OWN_R2_TAB_COPY_XXS), ~-13 us per one-token step.]
- Checks: each extra token adds ~18 us per IQ2_S<20> launch. Of that, ~80 % is new experts, which cost the same as
  in one-token launches. The check-specific part is x traffic: 472 MB of x reads per 5-token launch (23 us
  exposed).
- Build first: L1, prefetching the weight rows ahead of use. It is a cache prefetch issued by the sub-group that
  will read the rows. It is exact by construction.
- A bug in my bench faulted card 5 (section 6). The bug is fixed. No GPU work since.

Sources: bench out/led-led1-a.txt (bin/bench_led_led1, src/bench_led.cpp, probes from led/gen_probe.py and
led/extra.hpp.in, 128 x 512 launches as Backend41::launch_rows, real blk.30 picks for checks), machine code
isa/led1 (led/isa_mix.py), engine timelines /home/steve/dsv41-work/runs/tg99c/tl_ck.txt (card 5, steps 10021 = 1
token, 10020 = 2, 10023 = 5). The rates for the lab perf model come from engine/tools/perf/README.md (calib.json).
They are fitted effective values, not measurements: 0.735 instructions issued per clock per XVE, and 92.4 load
bytes per clock per Xe core (7.4 TB/s at 2.5 GHz).

How to read the probes: "X exposed" = production minus the probe without X, at the same schedule. A probe keeps
the schedule, the register mode (128) and the remaining code; its output is wrong (timing only). The ALU-only and
"no weights, no x" probes spill and read high, so the clean compute number is "no weights, no table" (x + ALU).
Clock: the bench drifts 2800 -> ~2400 MHz over long blocks (the column in the out file); the engine runs ~2620-2680.


1. One-token IQ2_S gate+up: RoutedIQ2SPe<20>, 128 registers (xperm-1), 4,608 rows (2 x 6 experts x 384)
------------------------------------------------------------------------------------------------------------
engine (tg99c, 15 per step): 35.64 us (35.31-36.35)
bench, production, alone:   29.58 us at 2500 MHz (29.30 back to back)

floors per launch
  weight bytes             7.59 MB at 604 GB/s = 12.6 us (weights-only with the production schedule: 14.87)
  instruction issue        8.51 M instructions (per pair 2 x 1393 + 862, per single 2 x 758 + 514) = 33.2 K per
                           XVE = 45 K clocks at 0.735/clock = 18.1 us at 2.5 GHz (+ 3.3 head = 21.4)
  load port (L1)           x 52.4 MB + weights 7.6 MB = 60 MB = 8.1 us at 7.4 TB/s

ledger (bench, us)                                            how measured
  (c) launch                              0.82                empty kernel
  (c) table fill (32 KB grid per WG)      2.49                fill-only launch 3.31 - empty; DRAM idle meanwhile
      dispatch ramp beyond these          ~0                  1 / 2 / 3 pair rounds: 23.02 / 42.89 / 62.65 =
                                                              3.2 + 19.8 per round (intercept = launch + fill)
  ALU (dequant, multiply-add, addresses)  ~15.5               no-weights-no-table 22.56 - head 3.3 - x 2.4 - red 1.4
  (b) x reads                             2.4 exposed         29.58 - no-x 27.17; bytes: 20 KB per row pair and per
                                                              single = (2048 + 512) x 20 KB = 52.4 MB from L1 per
                                                              launch (7x the weight bytes) = 7.1 us of port time
      grid table (local memory) reads     0.8 exposed         29.58 - no-table 28.74
  (e) reduction + write                   1.4                 29.58 - no-reduction 28.15
  (a)+(d) weights not hidden              6.7                 29.58 - no-weights 22.85 (1-pair schedule: 5.6)
  sum                                     30.1                (29.58 measured; overlap / noise -0.5)
  (c) tail, inside the sum                5.0-6.6             production 29.58 - 1-pair schedule 23.02 (6.6 raw;
                                                              5.0 if the 2800 MHz 1-pair run is scaled to 2500);
                                                              2 pairs + 1024 singles - 2 pairs: 6.9 raw / 5.1
  environment (engine - bench)            +6.0                bench neighbours below

(d) loads in flight and occupancy. The source is RoutedIQ2SPe::rowrun / sprep. A row pair loads its d values,
then per T iteration (2, plus a compile-time tail segment) the meta words, then per segment two row words per
lane per row. The segment's dequant uses them right away. So a pair makes 4 dependent DRAM round trips and keeps
at most ~0.6-1.3 KB in flight per thread. At 128 registers there are 8 threads per XVE, so 5-10 KB per XVE and
1.3-2.6 MB on the card. That is plenty for Little's law (~0.25 MB at 387 ns x 604 GB/s). The loss comes from
lockstep: every thread does the same work, so all of them request a segment at once (1.3 MB = 2.2 us at full
bandwidth), all wait, then all compute. The DRAM idles during compute and the XVEs idle during loads. Weights-only
reaches only 510 GB/s for the same reason. 256 registers (tp99, 4 threads per XVE): 27.62 us at 2800 MHz after a
small kernel. The 128-register production run was 29.52 at 2533.

(c) the tail. 4,608 rows on 2,048 sub-groups gives 2,048 pairs plus 512 single rows. The singles run as a third
row on a quarter of the sub-groups. In instructions, a single is 0.56 of a pair, so at full occupancy 512 singles
would take ~2.8 us of issue. They take 5.0-6.6 us. The difference (~2-4 us) is latency: each single makes the same
4 dependent round trips with 1-2 threads per XVE to cover them. The tail cannot be balanced away (rows are atomic,
2.25 rows per sub-group), and nothing independent is ready to fill it in a one-token step. The shared down needs
SwigluBothS and the expert-act exchange first.

Environment (production, same bench, us): alone 29.30; after a small kernel 29.52; after a 12 MB stream read
31.61; after an 8 GiB TLB walk (one dword per 64 KiB page) 39.14, and 38.41 with a small kernel between. The
weights-only control after the TLB walk is 15.34 (alone 14.87). So the +9 us is not the weight pages: it is the
code, x, table or start chain (ids -> row address -> first touch). The engine (35.6) sits between the stream case
and the TLB case.


2. Checks of 2 tokens: RoutedU3<RU3IQ2S<20>, 6, NoRows, 6, false>, 128 registers, single rows
------------------------------------------------------------------------------------------------
engine (tg99c step 10020, 15 per step): 54.08 us (43.54-70.11)
bench, blk.30 real picks, 16 sets: 46.78 us at 2685 MHz. 10.4 experts, 12 slots, 7,987 rows, 9,216 slot-rows,
13.21 MB of weight rows.

floors   weights 21.9 us (weights-only 21.46) | issue: ALU-only 37.63 at 2517 (~35 at 2685) | load port: x 189 MB
         + 13 MB = 202 MB = 27 us
ledger   head (launch + fill) 3.3 | weights exposed 6.7 (46.78 - 40.04) | x exposed 6.6 (46.78 - 40.21) | table ~0
         | reduction ~1 (inside clock drift) | extra slots on shared experts (1.6 slots) 0.44 (real 46.78 - one
         slot each 46.34) | tail small (3.9 rows per sub-group; last round ~90 % full)
         environment: engine 54.1 - bench 46.8 = +7.3


3. Checks of 5 tokens: the same kernel
--------------------------------------
engine (tg99c step 10023, 15 per step): 100.24 us (86.77-123.54; picks differ per layer)
bench: 101.95 us at 2480 MHz. 20.3 experts, 30 slots, 15,590 rows, 23,040 slot-rows, 25.71 MB.

floors   weights 42.6 us (weights-only 43.07 = 597 GB/s) | issue: ALU-only 74.61 at 2391 (~72 at 2480) | load port:
         x 472 MB + 26 MB = 498 MB = 67 us at 7.4 TB/s (an effective rate, not measured here)
ledger   head 3.3 | weights exposed 18.5 (101.95 - 83.44) | x exposed 23.4 (101.95 - 78.60; 25.5 clock-corrected)
         | table ~0 (raw -2.3, clock drift) | reduction 1-3 (clock-corrected) | extra slots on shared experts
         (9.7 slots) 9.3 (real 101.95 - one slot each 92.68) = 0.96 us per slot (the multiply-add floor ~0.7)
         all distinct (6M experts, one slot each): 139.47 -> 4.8 us per extra distinct expert

per extra token (M = 1 -> 5, bench; 1 token = 29.24): +18.2 us per launch (engine: +16.2)
  by probe:   ALU +12.4-13.0 | weights-only +7.9 (mostly hidden) | weights exposed +3.3 | x exposed +5.0
  by content: 3.6 new experts x ~4.3-4.8 us (the same work an expert costs in a one-token launch) + 2.4 extra
              slots on experts already decoded x 0.96 us
  x per extra token: +4,608 slot-rows x 20 KB = +94 MB of L1 reads (+12.7 us of port time) per launch


4. Card 5 totals the levers scale to (tg99c timelines, engine)
--------------------------------------------------------------
one-token step: 80 routed launches = 2,185 us
  gate+up 40 = 1,308: IQ2_S Pe 15 x 35.6, IQ2_XXS Pe 15 x 27.3, IQ1_S Pb 10 x 36.4
  down 40 = 877: IQ2_S Pd 15 x 22.9, IQ3_XXS Pb 15 x 22.2, IQ2_XS Pb 6 x 20.6, IQ2_XXS Pd 3 x 17.9, Q2_K 1 x 22.5
per extra check token (M = 1 -> 5): +1,039 us = gate+up +631 (IQ2_S<20> 15 x 16.2 = 242) + down +409
Only the IQ2_S kinds were measured here. The other kinds are scaled by their share of time, and marked
"extrapolated" below.


5. Levers, ranked (all bit for bit: same sums, same order)
-----------------------------------------------------------
                                              per one-token step          per extra check token
L1 prefetch weight rows ahead of use          -45..-75 us measured basis   -25..-37 us (IQ2_S<20> only)
                                              ~-210 (-120..-300) extrap.   ~-100 (-70..-160) extrapolated
L2 find + fix the environment gap             up to -90 (IQ2_S launches)   ~0 (a per-launch cost)
                                              up to ~-240 if all gate+up
L3 x read once for two rows in the checks     ~0                           ~-100 extrapolated (if it doesn't
                                                                           lose again, see below)
L4 one butterfly for both rows of a pair      -20..-30                     -10..-20
L5 tail as row triples (no single round)      +-1 us per launch, sign unknown; not before L1
(already in tp101: xperm-2 fill copy, predicted -73 us per step)

L1. Prefetch the weight rows ahead of use: cache-only prefetch (ex::prefetch, the L3 hint as in L2PfK128),
    issued by the sub-group that will read the rows.
    What: before the table fill, prefetch the first segments (+ d and meta words) of this sub-group's first item.
    The fill is 2.5 us with the DRAM idle, so ~1 MB of first segments arrives during it. At each item start,
    prefetch the rest of the item's rows behind the first segment's demand loads, plus the next item's rows (the
    single after the pair). That is a few send instructions per item, no registers, and no extra work-groups.
    Where: RoutedIQ2SPe first (then IQ2XXSPe, IQ1SPb, the Pd / Pb downs) and RoutedU3's row loop.
    Ledger basis: weights exposed 6.7 us of 29.6 at one token and 18.5 of 102 at 5 tokens (+3.3 per extra
    token); the tail's ~2-4 us of latency; the idle-DRAM fill window. The lockstep pattern above means a prefetch
    one segment or item ahead lets the DRAM work during the compute phases.
    Prediction: one-token IQ2_S -3 to -5 us per launch (15 per step: -45 to -75 us). If the other routed
    launches gain the same share (gate+up ~12 %, downs ~6 %): ~-210 us per one-token step (~2 % of 10.0 ms).
    Checks: half to three quarters of the +3.3 us exposed weights per token = -1.7 to -2.5 us per extra token
    per IQ2_S<20> launch; ~-100 us per extra token over all routed check launches (~10 % of +1.04 ms).
    Why it differs from what lost before: XL2 / XPF were separate launches or extra work-groups that held an
    exchange or a launch end. K2's PF was early loads into registers. This adds neither.
    Risk: prefetches queued ahead of demand loads could delay the first segment, so keep segment 0 a demand load
    and prefetch behind it.

L2. The environment gap: +6.0 us per one-token IQ2_S launch, +7.3 at 2 tokens. A single run on card 5 (~3 min)
    tells which stall grows: the stall sampler on production alone vs after the TLB walk vs after the 12 MB
    stream. The fix depends on what it shows. If it is the start chain or first touches, L1's before-fill
    prefetch already covers part of it. Up to -90 us per step on the IQ2_S launches; up to ~-240 if all 40
    gate+up launches carry it.

L3. Check x traffic: 472 MB of L1 reads per 5-token launch (~2/3 of the load port at the model rate), 23.4 us
    exposed, +5.0 us per extra token. Row pairs (one x block read feeds both rows of an expert, the e forms'
    trick) halve it. RoutedU3 has PAIRS for >= 16 tokens, but at 1-6 tokens pairs lost (bench_routed_u2, before
    the 128-register pin). If halving x costs nothing else: -2.5 us per extra token per IQ2_S<20> launch, ~-100
    us per extra token over the 40 gate+up check launches. Re-test after L1 with this bench's probes.

L4. Reduction: 1.4 us per one-token launch. Shuffle both rows' partial sums together (float2 select_from_group,
    the same xor 16..1 order per row, so the same bits). Saves ~0.5-0.7 per pair-form launch.

L5. Row triples (1,536 sub-groups x 3 rows): no single round, x shared by 3 rows, but 6 threads per XVE to hide
    latency. 1 us better or worse per launch; not before L1.

To re-open after L1: the T forms (-22 % instructions). They lost while these kernels were latency-exposed. Once
the latency is hidden, the issue floor (18.1 of 29.6 us) is the limit.

The one to build first: L1 as a compile switch (OWN_R2_PF, default 0 = today's text). Start with RoutedIQ2SPe and
RoutedU3/RU3IQ2S in this bench: production vs PF at the production, 2-pair and 2x-row schedules; the small /
12 MB / TLB-walk neighbours; checks at 1, 2 and 5 tokens; a bitwise compare on random and real rows (the xperm-2
harness). Then the other forms, then an engine A/B.


6. Card 5 fault at 21:24:59 from my bench (stall sampler run, led/run_pcs.sh)
-----------------------------------------------------------------------------
What happened: bench_led_led1pcs [71280], ONLY=pcs, under sudo, ZE_AFFINITY_MASK=5. The kernel log shows 184
"Fault response: Unsuccessful -EINVAL" (read, ccs, ASID 460, 0x80b07b308000 ..), then an engine memory CAT error,
an engine reset (ccs, guc_id 3), a timed-out job in bench_led_led1p, and an Xe device coredump. The process got
UR_RESULT_ERROR_DEVICE_LOST (exit 134), saved in out/led-pcs.txt and out/FAULT-led-pcs.txt. No wedged message;
no xe line since 21:28. GPU work stopped at the first fault, per the rules.

Likely cause, my bug (src/bench_led.cpp): the group tables were copied with async q.memcpy from temporary host
vectors (`const auto h = groups(...)`), with q.wait() only after the loop. The last set's vectors were freed
before their copies ran. glibc writes free-list pointers into a freed block's first 16 bytes, which is word 0 of
the table: the expert count. A huge count sends the kernel reading rows far past the bank. The ru block had the
same pattern without a fault: there each table's memory was reused at once by the next set, and its last table
(M = 6) was never launched. Fixed: every such copy now waits before the vector dies (3 sites, comment "h is a
temporary"). Not rebuilt or re-run. The ru numbers above came from tables that may sometimes have held a
neighbouring set: they are valid picks, and the timings are consistent across modes, but they are not
guaranteed to be the exact intended sets. The sampler itself (PTI) ran cleanly on card 5 earlier (run-v2pcs,
run-v3pcs).


7. L2 result (22:15): the engine gap is the cold cache at kernel start, and tp101 already removed most of it
--------------------------------------------------------------------------------------------------------------
Plain answer: in the engine, every routed launch starts on a cache that the rest of the layer has just filled with
other weights. The bench ran on a warm cache. The parts of a kernel that are a chain of small dependent reads pay
one full memory round trip per link when the cache is cold. The biggest such chain was the table fill: it reads
the grid a byte at a time in 16 rounds per item for IQ2_S. The xperm-2 table copy (tp101) replaced that chain with
8 loads in flight per item. In the engine it gained 2.7 times what the warm bench had predicted. So the "+6 us per
gate+up launch" in the ledger was mostly already taken by tp101. What is left is ~1.6-3.8 us per launch, ~245 us
per step on card 5. The launch environment itself (queueing, gaps, host waits, clocks) is not the cause, and there
is nothing to change there: the engine has to stream far more than the 24 MiB L2 per layer.

Evidence
a) Engine timelines, same gate run (tg101, one-token steps 20-27, card 5, mean us; A = tp100, B = tp101 = A + the
   xperm-2 copy only; dsv41-work/runs/tg101/tl_one_ag.txt / tl_one_bg.txt, led/tl_env.py):
     IQ2_S gate+up (128 reg)  34.09 -> 30.55     IQ1_S gate+up   35.37 -> 26.32
     IQ2_S down               24.17 -> 20.48     IQ2_XS down     19.95 -> 18.47
     IQ2_XXS gate+up          27.04 -> 26.66     IQ3_XXS down    21.71 -> 21.68   (no copy in tp101)
   Routed time per step: -180..-230 us on every card (card 5: 2,152 -> 1,942); busy 9.51 -> 9.33 ms; step 9.72 ->
   9.55 ms. The warm bench had predicted -73 us per step (ledger section 5).
   Every routed launch in the engine is queued right behind its producer (gate+up behind RoutePRows, downs behind
   XchgPull), gap < 2 us, never after a host wait; its times are tight (min within 3 % of the mean). No sign of an
   idle clock drop or a launch-order effect.
b) Bench timing, production IQ2_S gate+up with the computed fill (tp100 code), 128 registers, card 5 at 2,800 MHz
   (out/led-led2-env2.txt), us:
     alone 27.32 | after a small kernel 27.91 | after another kernel of the same code size (code cold) 28.24
     after a 12 MB stream 29.92 | after a 48 MB stream (whole L2 replaced) 39.44
     after a 2 GiB TLB walk 28.33 | after an 8 GiB TLB walk (8 MB of lines) 37.81
     8 GiB walk, then a one-work-group kernel that touches x, ids, grid and outputs: 32.93 (half of it comes back)
     8 GiB walk, then a fill-only launch: 34.23 | 8 GiB walk + 48 MB stream: 39.49
   Controls: fill-only launch 3.29 -> 6.30 after the 8 GiB walk; weights-only 14.48 -> 15.37 (48 MB) / 15.36
   (8 GiB walk). The weight rows themselves cost +0.9 at most; the rest is the small shared reads at the start.
c) Stall sampler, production after each neighbour (out/led-led2pcs.txt; samples are proportional to time):
     alone 36,477 | small 36,456 | same-size code 36,558 | 12 MB 36,872 (+1 %) | 48 MB 38,705 (+6 %)
     2 GiB walk 37,597 (+3 %) | 8 GiB walk 51,311 (+41 %)
   The biggest single growth is the table fill's grid byte load (+0x1a0, `load.ugm.d8u32` then convert and SLM
   store, isa/led1): 1,507 -> 5,865 samples after the walk, 3,058 after the 48 MB stream. The rest spreads over the
   first row loads, plus a new 9.6 % "send queue full" share after the walk. Code-cold and small-kernel neighbours
   look exactly like alone.

What is left after tp101 (engine B vs the warm bench with the copy where it exists, us per launch, card 5)
   IQ2_S gate+up 30.55 vs 28.96 (+1.6)   IQ1_S gate+up 26.32 vs 23.50 (+2.8)   IQ2_S down 20.48 vs 16.88 (+3.6)
   IQ2_XS down 18.47 vs 15.39 (+3.1)     still computing their tables: IQ2_XXS gate+up 26.66 vs 23.5 (+3.2),
   IQ3_XXS down 21.68 vs 17.9 (+3.8), IQ2_XXS down 18.35 vs 12.3 (+5-6)
   ~245 us per one-token step on card 5. The engine also runs ~5 % lower clock than this bench (2,620-2,680 vs
   2,800 MHz), which accounts for up to ~1 us of the compute-bound launches.

What this changes
- No launch-environment change to build. The fix is in the kernels: no long dependent read chains at kernel start.
- New small lever (L2b): the copy fill for IQ2_XXS (gate+up and down) and IQ3_XXS (down). xperm-2 dropped them on
  the warm bench (neutral / +0.3 us), and the warm bench under-predicted the copied kinds by ~2.7 times. Their
  fills are short (IQ2_XXS 4 rounds per item, IQ3_XXS 2, against IQ2_S's 16 worth 3.5 us in the engine), so the
  prediction is IQ2_XXS -0.6..-1.2 us and IQ3_XXS -0.3..-0.6 us per launch: -15..-30 us per step on card 5 (33
  launches). Exact (same images, checked word by word on the CPU). Test: bench_xdq after a 48 MB stream; trust it
  only if the same neighbour reproduces tp101's engine gains for IQ2_S / IQ1_S / IQ2_S down / IQ2_XS down.
- L1 (prefetch) must be judged cold, not warm: its first prefetches are issued before the fill, which is exactly
  where the cold cost sits. bench_pf's env block measures production vs prefetch alone, after a small kernel, after
  a 12 MB stream and after the 8 GiB walk.
- Correction to section 1: the engine's IQ2_S gate+up at 128 registers was 33.9-34.1 us on tp100 (tg100 tl_one_g,
  tg101 tl_one_ag), not 35.6 (that was the 256-register build in tg99c); on tp101 it is 30.55.


8. L1 (prefetch) round 1, 22:18-22:23: exact, but slower in every form
-----------------------------------------------------------------------
Built as planned: OWN_R2_PF (compile switch, default 0; with 0 the header is the original text, checked line by
line, p3/check/strip_pf.py). Bench: bin/bench_pf_pf2 (src/bench_pf.cpp + src/pf_probe.hpp generated from the
patched header by pf/gen_pf.py), card 5, tp101 code (-DOWN_R2_TAB_COPY=1), production = RoutedIQ2SPe at 128
registers and RoutedU3<RU3IQ2S<20>, 6>.
Bit for bit: every candidate PASS (one-token e form: 5 launch shapes, 12 slots, wide-exponent x, real blk.30 rows;
check kernel: 1 / 2 / 5 / 6 tokens x 3 shapes, wide x, real blk.30 rows; tables bounds-checked on the host before
every launch and read back).
Speed (us per launch; whole items prefetched before or after the table fill, L3 or L1 hint):
  one token, alone:            prod 27.7-28.1, prefetch +5.9 .. +9.5
  one token, cold (TLB walk):  prod 35.79, prefetch 41.30 (+5.5); after a 12 MB stream 28.97 vs 37.10
  checks (whole rows, also 2 or 4 rounds ahead in the row loop): M 1 +6.1..+9.2, M 2 +12.5..+15.9, M 5 +15.8..+28.1
Why, from the machine code and the numbers:
  1. The barrier after the table fill (sycl::group_barrier) is compiled with a global-memory fence
     (`fence.ugm.none.group` before `signal barrier`, isa/pf2). A fence waits for every load the thread still has
     in flight, prefetches included. So a prefetch issued before the fill makes the whole work-group wait for it.
  2. Prefetching whole items asks the DRAM for all 7.6 MB at once. The DRAM then serves lines in arbitrary order,
     while the kernel needs segment 0 of every row first. Production's lockstep loads at least arrive in the order
     they are needed. That is why the after-the-fill variant is just as slow.
Round 2 (pf3, built 22:2x, queued): prefetch only the head lines of the first item, the lines a row reads first
(segment 0 = bytes 0-255, meta register 0, the d words: 10 lines per row, ~2.6 MB at one token), and a barrier
that fences local memory only (`nd_item::barrier(fence_space::local_space)`: the fill writes only the work-group's
table, so nothing global needs ordering there). Arms: local barrier alone; head 1 / head 2, L3 / L1 hint, early /
late, local vs group barrier; a whole-item variant with the local barrier; checks with and without the row-loop
lookahead.


Note on builds during gate tg102 (coordinator, 22:3x): my icpx runs overlapped six.active: bench_xdq xdq6 (22:28:19-
22:28:49, started 4 s before six.active appeared), bench_pf pf3 (22:28:55-22:29:11) and three engine syntax checks
(~22:33-22:35, MemAvailable 5.3 GiB at the start). They are a likely part of the host-memory dip that aborted 5 gate
runs. Fixed in every build script of mine (led/build.sh, pf/build.sh, l2b/build.sh, p3/check/syn*.sh): no start
while six.active exists, MemAvailable >= 6 GiB, one icpx at a time, and the build is stopped (by pid) if six.active
appears while it runs.


9. Round 2 (23:08-23:11, card 5, no fault lines): L1 closed; L2b is the patch
------------------------------------------------------------------------------
L1 prefetch, round 2 (bin/bench_pf_pf3; every candidate bit-identical on all the round-1 checks):
  one token, us per launch vs production (alone | between small kernels):
    local-fence barrier alone (no prefetch)        -0.57 | +0.17
    head lines of item 1, before the fill          +1.63 | +1.72   (same with the group barrier: +1.62 | +1.69)
    head lines of items 1-2                        +1.75 | +1.69   L1 hint: +1.56 | +1.46
    head lines of item 1, after the fill           +0.32 | +0.22
    whole items 1-2, local barrier                 +6.15 | +6.04
  one token, cold (head 1 early | local barrier alone): after 12 MB +1.78 | -0.81; after 48 MB + small +1.71 | -0.12;
    after the 8 GiB walk +1.79 | +0.00
  checks (head 1 | head 2 | head 2 + row-loop lookahead | local barrier alone): M 1 +1.41 | +2.58 | +3.00 | +0.11;
    M 2 +2.03 | +3.46 | +8.63 | +0.31; M 5 +2.17 | +3.53 | +12.93 | +0.65
  So the barrier fence was not the cause (local and group barriers give the same numbers). What remains is the cost
  of the prefetch messages themselves: one line per lane, 32 separate lines per message, so ~10 lines per row cost a
  core's load pipeline as much as the row's own block loads, and they compete with the demand loads that need the
  same DRAM. These kernels have no idle DRAM window worth filling. L1 is closed; the round-1 ledger prediction
  (-3 to -5 us) was wrong. The code is kept for the record only (xperm-3-pf-record.patch, default 0, not for the
  tree). Re-open only with a block-form prefetch (one address per sub-group for 256 B), which SYCL does not offer
  here.

L2b, the copy fill for IQ2_XXS / IQ3_XXS, judged cold (bin/bench_xdq_xdq6, ONLY=cold; each launch after a small
kernel = warm, or after a 48 MB stream + a small kernel = cold; computed fill = tp100 code vs copy; us per launch):
                     warm: prod  copy  (diff)  | cold: prod  copy  (diff)  | engine tp100 -> tp101
  IQ2_S gate+up 128       28.50 27.12 (-1.38)  |       39.10 36.13 (-2.97) | 34.09 -> 30.55 (-3.54)
  IQ1_S gate+up           28.62 23.79 (-4.83)  |       37.63 29.14 (-8.49) | 35.37 -> 26.32 (-9.05)
  IQ2_S down              17.50 16.12 (-1.38)  |       26.73 23.42 (-3.31) | 24.17 -> 20.48 (-3.69)
  IQ2_XS down             15.13 14.71 (-0.42)  |       22.28 20.37 (-1.91) | 19.95 -> 18.47 (-1.48)
  IQ2_XXS gate+up         23.28 22.83 (-0.45)  |       29.99 29.57 (-0.42) | 26.66, not copied yet
  IQ3_XXS down            18.18 18.40 (+0.22)  |       23.20 22.94 (-0.26) | 21.68, not copied yet
  IQ2_XXS down            13.62 13.74 (+0.13)  |       19.50 18.64 (-0.86) | 18.35, not copied yet
  The cold bench reproduces the engine's tp100 -> tp101 gains within 0.6 us for all four copied kinds, so it is the
  right predictor. For the two kinds still computing their tables the copy is small but positive.
  Prediction, one-token step, card 5 (launch counts from tg101 tl_one_bg): IQ2_XXS gate+up 15 x -0.42, IQ3_XXS down
  15 x -0.26, IQ2_XXS down 3 x -0.86 = ~-13 us per step (range -5..-20; ~0.13 % of 9.55 ms). The check kernels'
  RU3IQ2XXS / RU3IQ3XXS fills are the same code and get the same per-launch saving (per launch, not per token):
  ~-10 us per check step (tg101 tl_ck: ~9 RU3IQ2XXS<20>, ~9 RU3IQ3XXS<9>, ~2 RU3IQ2XXS<9> per step on card 5). All cards run the same kinds, so the step should gain about the same.
  The patch: xperm-3.patch (OWN_R2_TAB_COPY_XXS, default 0, needs OWN_R2_TAB_COPY=1): two images in r2_tab_img.hpp
  and r2::tab_copy at the 6 fill sites (IQ2_XXS Pb / Pd / Pe and RU3IQ2XXS::fill, IQ3_XXS Pb and RU3IQ3XXS::fill).
  With the switch at 0 both files are the original text (p3/check/strip_all.py); the images equal the fill loops
  word for word (p3/check/imgcheck_xxs.cpp: 2048 + 1024 words, 0 differ). The bench's copy forms were bit-identical
  on random and real rows in xperm-2 (IQ2_XXS gate+up blk.12, IQ3_XXS down blk.25, IQ2_XXS down blk.3).
  Gate arms: A = tp102 as built (-DOWN_R2_TAB_COPY=1), B = A + -DOWN_R2_TAB_COPY_XXS=1, both with the gate's usual
  runtime flags (OWN_PAIR_G128=1 etc.).
    bitwise: traces at the defaults 1 / 4 / 5 / 6 / 64 / 128 / 256 (TRACE_IDENTICAL, IDS40_SAME), the 3K read
      (ANSWER256_SAME), guessing runs with OWN_VERIFY_REF (code, prose)
    speed: one-token timelines A / B (expect on every card IQ2_XXS gate+up ~-0.4 us, IQ3_XXS down ~-0.3, IQ2_XXS
      down ~-0.9; nothing else moves), a check timeline B, plain decode A / B x2, guessing A / B x2
  Low risk, small gain; worth folding into the next build that is gated anyway rather than a gate of its own.

What is left of the cold-start cost after tp101 (~245 us per step on card 5) is in the copied kinds too: in the cold
bench the copy forms still lose 7-9 us against warm (IQ2_S gate+up 27.12 -> 36.13), while the weights-only control
loses 0.9. The next measurement (not built): what a small kernel that touches the table image, x and the ids right
before the routed launch recovers, cold, and what it costs itself. If it recovers most of it, the router / exchange
kernel that runs just before could do those touches inside its own run (they do not depend on the routing).


10. Pre-touch (coordinator 23:1x, (a)): what touching the table image, x and the ids right before recovers
---------------------------------------------------------------------------------------------------------------
Bench: bin/bench_xdq_xdq7, ONLY=touch (src/bench_xdq.cpp "touch" block), card 5, 23:29, out/run-xdq7-touch.txt, no
fault lines. The copy forms (tp103's tables), 512 x 128, us per routed launch, 3 alternating rounds. cold = a 48 MB
stream first (the predictor that matched the engine's tp100 -> tp101 gains within 0.6 us). touch = 4 work-groups of
512 items, one dword per 64-byte line (x: 20 KB gate+up / 55 KB down; ids; image 4-32 KB from the same module's
device symbol). fill = a launch of the same kernel with no rows (its table fill only).

                warm  | cold  | cold, touch x+ids | + image | image only | x+ids touch + fill launch | engine (tp101, tg99c)
IQ2_S g+u 128   26.95 | 36.09 | 30.36 (t 1.61)    | 30.34   | 36.10      | 29.01 (fill 3.42)          | 30.55
IQ1_S g+u       24.18 | 29.28 | 27.39 (t 1.56)    | 27.52   | 28.37      | 25.19 (fill 3.70)          | 26.32
IQ2_XXS g+u     22.86 | 28.65 | 25.61 (t 1.54)    | 25.74   | 28.70      | 25.56 (fill 2.09)          | ~26.2 (26.66 - copy 0.42)
IQ2_S down      16.06 | 22.89 | 19.88 (t 1.57)    | 19.88   | 22.94      | 18.15 (fill 4.20)          | 20.48
IQ3_XXS down    19.38 | 23.09 | 21.50 (t 1.58)    | 21.55   | 22.50      | 21.16 (fill 1.68)          | ~21.4
IQ2_XS down     14.29 | 20.40 | 18.84 (t 1.58)    | 18.80   | 20.15      | 17.38 (fill 2.63)          | 18.47
IQ2_XXS down    12.69 | 18.34 | 16.95 (t 1.57)    | 17.10   | 18.37      | 16.07 (fill 2.24)          | ~17.5
(warm with an image-only touch before: 27.03 / 21.91 / 22.87 / 15.89 / 18.22 / 14.35 / 12.62; touch 0.5-0.7 us)

Reading:
- x + ids are most of the bench's cold cost (-1.4 to -5.7 us). The image adds nothing (+image = touch x+ids within
  0.15 us; image alone -0.9 .. +0.05).
- The engine already has x and ids warm: RoutePRows' other work-groups read x for the shared expert's rows and its
  work-group 0 writes the ids; XchgPull writes the downs' x into the local arena. And the engine's per-launch times
  sit where the bench's "cold, x+ids touched" condition is: engine - (cold, touch x+ids) = +0.2, -1.1, +0.6, +0.6,
  -0.1, -0.4, +0.5 us. So the engine pays the bench's cold cost minus the x/ids part; touching x/ids again recovers
  nothing there, and the image touch recovers nothing anywhere.
- What is left in the engine (2-4.5 us per launch over warm) is the routed kernel's own start: a rows-0 launch of the
  same kernel right before recovers 0.05-2.2 us more (IQ2_S g+u 1.35, IQ1_S 2.2, IQ2_XXS g+u 0.05, IQ2_S down
  1.73, IQ3_XXS 0.34, IQ2_XS 1.46, IQ2_XXS down 0.88; its code and constants, since the image touched from another
  kernel does nothing), and 1-3.4 us stays even then. A preceding kernel cannot warm another kernel's code.
Cost: a separate touch kernel = 1.5-2.0 us of device time + one launch gap (~1-2 us in the engine) per routed
launch; 80 launches = +200-300 us per one-token step for ~0 recovered. Router / exchange doing the touches: x/ids
are already theirs, the image gains nothing, so there is nothing to fold in (and nothing that could lengthen them).
Upper bound of the one thing that does help (the kernel's own warm start, if it were free): 15 x 1.35 + 10 x 2.2 +
15 x 0.05 + 15 x 1.73 + 15 x 0.34 + 6 x 1.46 + 3 x 0.88 = ~86 us per step, not reachable by touches.
Verdict (a): closed, ~0 us per step available from pre-touches; do not build.


11. L3 / L4 for the check kernels at 2-6 tokens (coordinator (b))
-----------------------------------------------------------------
Already measured today by the rux lane (dsv41-work/rux/README.md, out/run-fin2-chk-c5.txt): RoutedUT two-row tiles
(R2 E8, 128 registers) forced on at checks (TILE_NSL=12 = OWN_MT_RUX_MIN=2): bitwise PASS, 0-17 % SLOWER per launch.
So L3 in that form is closed; here: the forms it did not cover, and L4.
Bench: src/bench_l34.cpp = tools/bench/bench_rux.cpp + the check kernel's knobs (src/l34_probe.hpp: RoutedU3L from
the live RoutedU3 by l34/gen_l34.py: PN pair threshold, RED butterfly packing, HX x halves, G registers), built
against p4/b with tp103's switches (l34/build.sh), real 3K picks per check size (16 sets), cap 6, MT 6, 3 rounds.
L4 packed butterfly: CPU model l34/cpu/tred_sim.cpp: 2 and 4 sums, 20,000 random cases each, 0 differ from
production's lane-0 butterfly in every holder lane.

Pilot p1 (23:33, card 5, no fault lines). us per launch, production -> variant (%):
IQ2_S gate+up      M2     M3     M4     M5     M6
  production       49.34  66.65  85.59  103.11 121.77
  L4 2 slots/row   +1.6   +1.3   +1.0   +0.9   +0.9
  L4 4 slots/row   +4.2   +2.6   +1.8   +1.8   +2.2
  no butterfly*    -0.2   -1.5   -1.7   -1.9   -1.1      (* probe, wrong outputs: the most any L4 can take)
  pairs (auto=256) +18.6  +21.0  +17.9  +16.8  +18.3
  pairs 128        +11.9  +8.1   +7.0   +2.9   +5.3      (192 B scratch)
  pairs+L4 128     +10.6  +6.5   +4.9   +1.2   +4.0
  pairs+L4+HX 128  +7.5   +6.7   +3.7   -0.1   +2.5
  RoutedUT R2E4    +8.2   +7.9   +5.6   +1.8   +4.1
IQ2_XXS gate+up    45.54  62.43  78.79  96.43  113.54
  L4 2 slots/row   -0.7   -0.7   -0.9   -1.1   -1.0
  L4 4 slots/row   +1.6   +1.0   +0.5   +0.3   +0.7
  no butterfly*    -3.9   -4.1   -4.2   -4.3   -3.4
  pairs (128, no scratch) +12.2 +9.8 +13.1 +8.7 +12.0
  pairs+L4+HX 128  +2.2   +1.5   +0.3   -1.5   +1.5
  RoutedUT R2E4    +4.0   +3.1   +2.6   +0.3   +3.8
IQ3_XXS down       33.17  44.57  57.22  66.35  80.29
  L4 2 slots/row   +1.8   +1.5   +1.1   +1.1   +0.9
  L4 4 slots/row   +5.0   +3.9   +3.1   +2.8   +2.7
  no butterfly*    -2.7   -3.3   -3.4   -3.4   -3.4
  pairs (auto=256) +16.9  +18.8  +16.8  +18.1  +17.9
  pairs 128        +10.0  +10.9  +5.9   +6.6   +3.4      (576 B scratch)
  pairs+L4 128     +5.9   +6.1   +1.6   +1.0   -1.5      (448 B scratch)
  pairs+L4+HX 128  +4.3   +6.1   +3.2   +2.5   +1.2
  RoutedUT R2E4    +6.7   +8.2   +5.6   +5.1   +3.8
Bitwise in p1: FAIL counted over all variants together (~1/3 of compared floats); p2 prints per variant. The
packed butterfly itself is exact on the CPU model, so the failing variant(s) are being located.
Reading: row pairs lose at 2-6 tokens in every form, even where they need no scratch (IQ2_XXS +9-13 %), so the x
reads are not what limits these launches. The whole butterfly is worth 0.2-4.3 % (the probe); packing slots of one
row cannot take it because most check rows have one slot (cnt 1: nothing to pack, and the selects cost). Next: RED 3,
a single row's slot-0 sum waits for the sub-group's next row and both share one butterfly (half the chains when
cnt = 1).

p2 (00:37): per-variant counts located the FAIL: only the packed-butterfly variants (L4 2 slots/row 625,001 of
1,022,976 differ, RED 3 358,560, pairs+L4 625,001); pairs alone and RoutedUT R2E4 0 differ. Cause (ISA isa/l34-p1,
L4 kernel): after my first packed step (xor 16), IGC recognised the remaining four float shuffle-adds of one value as
a 16-lane clustered reduction and emitted its own order (neighbouring lanes first: r8.0<2;1,0> + r8.1<2;1,0>, ...),
not the butterfly's. The tree logic itself is exact (CPU model). Fix: shuffle the bits as uint32 (no match). p3
(00:40): all L4 variants bitwise PASS (0 differ, random + real picks + wide x + GGUF rows), but slower or no better
than simply building the kernel without the pair code (below): L4 closed.

The two findings that do pay (p4-p6, 00:41-00:44, card 5, no fault lines, all bitwise PASS on random ids at M 1-6
and 15, real 3K picks M 2-6, wide-exponent x, real GGUF rows):

A. "no pair code below 16 tokens": production's IQ2_XXS (gate+up and down) and IQ2_XS (down) check kernels are
   RoutedU3<..., PAIRS=true>; at checks (nsl < 96) the pair branch never runs, but compiled in it costs 1.0-2.1 %.
   PAIRS=false = the same single-row code: IQ2_XXS g+u -1.4..-2.1 %, IQ2_XS down -1.5..-2.1 %, IQ2_XXS down
   -1.0..-1.6 % (M 2-6). Kinds without pairs (IQ2_S, IQ1_S, IQ3_XXS): +-0.5 % (noise), as expected.

B. "xorP": the lane-sum butterfly written with sycl::permute_group_by_xor instead of select_from_group(lane ^ w).
   IGC recognises the five permute-adds as a full sub-group reduction and lowers it to halving adds: lanes 0-15 +
   16-31 (16 wide), then + 8, + 4, + 2, + 1, which is exactly the butterfly's tree at lane 0, operand order
   included (isa/l34-p5 entry_0011: add(16) r5+r6, add(8), add(4), add(1) x3). The select form instead does the
   xor-16 step by indirect register moves (a0) and full-width adds at every level. Same bits (bench PASS) and
   nearly all of the reduction's cost back (the no-butterfly probe is the ceiling):
                      M2     M3     M4     M5     M6      probe (ceiling) M2..M6
   IQ2_S g+u          -1.8   -1.7   -1.9   -2.7   -2.3 %  -1.5 .. -2.6
   IQ2_XXS g+u (A+B)  -2.9   -4.3   -4.5   -4.9   -4.4    -3.8 .. -5.0
   IQ1_S g+u          -0.9   -1.7   -2.4   -2.4   -2.8
   IQ2_S down         -3.3   -3.4   -3.9   -4.3   -3.9
   IQ3_XXS down       -2.8   -2.7   -3.0   -4.0   -3.6    -2.7 .. -4.1
   IQ2_XS down (A+B)  -6.0   -5.8   -6.4   -6.5   -6.5    -5.6 .. -7.2
   IQ2_XXS down (A+B) -5.5   -4.9   -5.4   -5.9   -5.9    -5.3 .. -6.6
   Caveat: B's bits rest on IGC's lowering of the recognised reduction (today: halving, xor 16 first = the
   butterfly). A compiler that lowered it in another order would change bits; the gate's trace identity would catch
   it (the dense-WS lane saw exactly that for an 8-sum form: sycl_v41.hpp ws_tree32 note, "(a_l + a_l+16) + ...").
   For the 32-lane xor-16-first tree the reduction order and the butterfly agree.
Per check step, card 5 (tg101 tl_ck launch counts: 15 IQ2_S g+u, 15 IQ2_XXS g+u, 10 IQ1_S g+u, 15 IQ2_S down, 15
IQ3_XXS down, 6 IQ2_XS down, 3 IQ2_XXS down; checks average 2.5 tokens): bench deltas at M2 -78 us, M3 -122 us,
M5 -247 us; engine means x % at M 2-3: ~-115 us per check (~0.7 % of the 16.2 ms check cycle). All cards run the
same kinds.

12. xorP on the one-token routed kernels (2026-11-12, card 5, no fault lines)
xdq.hpp: both butterflies (XD_PAIR_SCHED red, XD_ROWS_END) go through XD_RED; -DXD_XORP=1 = permute_group_by_xor
form. bin/bench_xdq_xdq8a (XD_XORP=0) vs bin/bench_xdq_xdq8b (XD_XORP=1), two runs each (out/run-xdq8{a,b}-x{1,2}.txt).
All 7 copy forms bitwise PASS vs production in both builds (random, 12-slot, wide x, real GGUF rows + 16 tokens'
real picks). Copy-form kernel us, mean of 2 runs, XD_XORP 0 -> 1 (production's own times move < 0.5 us = noise):
                      warm                    cold (after a 48 MB stream)
   IQ2_S g+u 128      26.84 -> 25.79 (-1.05)  36.25 -> 34.51 (-1.74)
   IQ1_S g+u          23.91 -> 23.76 (-0.15)  28.16 -> 28.08 (-0.08)
   IQ2_S down         16.46 -> 15.64 (-0.82)  23.17 -> 22.02 (-1.16)
   IQ2_XS down        15.27 -> 14.01 (-1.26)  20.45 -> 20.92 (+0.47, noisy)
   IQ2_XXS g+u        22.92 -> 21.12 (-1.80)  28.94 -> 28.01 (-0.93)
   IQ3_XXS down       19.08 -> 18.17 (-0.92)  22.76 -> 22.51 (-0.26)
   IQ2_XXS down       13.50 -> 11.73 (-1.77)  18.49 -> 18.19 (-0.31)
Per one-token step, card 5 (15 IQ2_S Pe, 15 IQ2_XXS Pe, 10 IQ1_S Pb, 15 IQ2_S Pd, 15 IQ3_XXS Pb, 6 IQ2_XS Pb,
3 IQ2_XXS Pd): warm -83 us, cold -60 us; engine sits between: ~-70 us per step (~0.7 % of a ~9.9 ms step).
Same caveat as 11.B (bits rest on IGC's halving lowering; gate trace identity catches a change).

Ranking for patches (predicted, card 5):
  1. B xorP at the three routed_r2 butterflies (R2_ROWS_END :290, R2_PAIR_SCHED red :669, RoutedU3 :1606):
     ~-70 us per one-token step and ~-115 us per check (-80 at 2 tokens .. -250 at 5).
  2. A PAIRS=false for checks (< 16 tokens) on IQ2_XXS (20, 9) and IQ2_XS (9): ~-20 us per check (inside the
     check numbers above; separate arm).
  closed: (a) pre-touch (~0 available, separate kernel +200-300 us/step), L3 pairs (+3..+21 %), L4 packed (exact
  with the uint32 fix, not faster).
Unmeasured same-form sites: sycl_v41.hpp 1543, 1884, 3924, 3970, 4006, 5602, 5904, 6174, 8583 and
sycl_v41_routed_rux.hpp 206 (prompt / shared / dense kernels); each needs its own bitwise check.
