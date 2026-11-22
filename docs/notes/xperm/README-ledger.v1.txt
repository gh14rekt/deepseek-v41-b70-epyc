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
