Private arrays in global memory: what moves them, which kernels pay, how to get them back (2026-11-11)
=================================================================================================
In plain words (updated 20:15)
------------------------------
SCOREBOARD gp-1 img7 (20:16): CLOSED - placement effect mixed-sign, one-token step none, check cycle <0.05 ms; dropped from tp101, IR trigger hunt stopped.
Bottom line for decode: moving these arrays back to fast memory does not speed up the one-token step (no measurable
change) and changes a check cycle by well under 0.05 ms. It matters for the 6-bit prompt matrices (+23 %), which
pb-1's bit 8 now avoids. The module with those prompt matrices (img8) went to global memory at tp97 exactly when the
qb-off kernels joined it; tp100 builds without them (the qb-off guard), so img8 may be back in scratch there (to be
read from the tp100 binary). The original note follows.

Kernels with a small per-thread array (the 6-bit scale arrays, the HcFinishRows rider's 512 B, the check forms'
4-8.7 KB) keep it either in fast per-thread scratch memory or in ordinary global memory. The compiler decides this for
a whole module (a group of kernels compiled together), not per kernel. In our engine six of the thirteen modules,
including the one that holds the one-token decode and check kernels, have it in global memory. Measured cost, with
identical kernel code and only the placement changed: the 6-bit o_b kernel is 23-24 % slower.
The size of the arrays is not the cause (my earlier "8 KB x SIMD32 = 256 KB" claim was wrong: zeinfo's private_size
is per hardware thread, not per lane). The cause is how the compiler handles generic pointers: one kernel in the
module that reaches memory through a pointer whose address space the compiler cannot prove (a "generic" pointer) moves
every private array of that module to global memory.

Bench proofs (pb256/bench_pb.cpp, compile-only test kernels added to the bench's dense module; tools/privaudit.py)
  build      extra kernel in the module                                         module's 27 private kernels
  priv2048   2,048 floats/lane = 262,144 B per thread                            scratch
  priv2240   2,240 floats/lane = 286,720 B per thread                            GLOBAL (a size limit exists, >256 KB/thread)
  pt70       70 floats/lane = 8,960 B per thread (qb-off's QbmHeavyK size)       scratch
  pqb1       QbmHeavyK<RowsPair<NoRows, DenseRowsWS<WsQ8<40>,6,4,1,0,0>>>        scratch
  pqb2       QbmPullK                                                            scratch
  pqb3       system-scope atomic spin + fence                                    scratch
  pg0        control: plain kernel + a mate with an 8,192 B private array        scratch (mate too)
  pg1        p = (g[0] > 0 ? local : global) pointer, load/store through p       GLOBAL (the mate too)
  pg2        p = (g[0] > 0 ? private array : global) pointer                      GLOBAL (the mate too)
  Placement cost (priv2048 vs priv2240, same code, card 2, us per launch, two runs each, bitwise as before):
    Q6 o_b 864x8192 (WsQ6<32> K4R2/K8R2, private scale array): 247 -> 304 at 64 tokens (+23 %), 468 -> 582 at 128 (+24 %)
    Q8 o_b 864x8192 (no private array): 149-151 both, 395-397 both
  The IGC library has the switch ForcePrivateMemoryToGlobalOnGeneric (default on). Diagnostic only, never for builds:
  turning it off is unsafe whenever a generic pointer can point to private memory.

Engine audit (tp99 binary own_run_v41_tp99; per image: kernels with private memory, where it sits)
  img   kernels  private  placement  what is in it
  4     55       4        GLOBAL     XPull K128 / K128x2 (4.6-6.7 KB) + SparseOutFK; scratch in tp92 (XPull alone)
  5     96       25       GLOBAL     HcFinishRows family (512 B rider), incl. the one-token RowsPair<HcFinishRows,
                                     DenseRows<GemvH16P<160>>>; HcDotsRows, NormRows, RopeRows
  7     1064     598      GLOBAL     the decode / check module: routed decode kernels (RoutedIQ*Pb/Pe, RoutedU, route
                                     with shared, RoutePMRows) with the 512 B HcFinishRows rider, the check forms
                                     DenseRowsWS<WsQ6<32>,3-8,2>, DenseRowsGR<GemvQ6KP,1-4,4>, GemvQ8P<480> GR
                                     (4-8.7 KB); already global in tp92
  8     800      92       GLOBAL     dense prompt forms (WsQ6 K4R2/K8R2 ...); scratch in tp96, global from tp97
  10    230      15       GLOBAL     TopKSel (35 KB), xchg / pair_x / xchg_pull2, QbmPullK, SparseOutJB
  12    8        5        GLOBAL     tpm_index / idx_score_r / idx_cand_check_m (17.9 KB, SIMD16)
  11    96       4        scratch    CidxFillM, RingCommitN, the small launch_xt kernels
  0-3, 6, 9: no private arrays

The construct found so far (SPIR-V scan tools/spvgen.py + IGC IR dump of the tp96 XPull module)
  sycl::address_space_cast<global_space, ...>(p) is a DYNAMIC cast in this DPC++ (detail::dynamic_address_cast ->
  __spirv_GenericCastToPtrExplicit_ToGlobal, a run-time check). sg_bload / sg_bloadN (sycl_v41.hpp:1497-1504) and the
  sg.store<8> sites (sycl_v41.hpp:4012, 5631, 5678, 6165) use it. Where p comes straight from a kernel argument the
  compiler folds the check away. Where p was rebuilt from an integer that went through a sub-group shuffle
  (row_addr(...) -> uintptr_t -> sycl::select_from_group(sg, ra, u) -> reinterpret_cast<const T *>) it cannot:
    SparseOutF (sycl_v41_attn.hpp:227, 565) -> SparseOutFK: moved img4 to global at tp96 (28-50 kernels)
    SparseOutJB / JQ / JP (sycl_v41.hpp:4652-4850): img10 (9 kernels with shuffle-made pointers)
  img5, img7, img8: the SPIR-V scan finds no shuffle-made pointers; their trigger is being bisected with ocloc on the
  extracted modules (pb256/igc/tp99_img*.spv, tools/spvsub.py keeps a subset of kernels) - see below.

Fixes (same arithmetic, same loads; outputs bit for bit)
  F1 explicit address space where the code already relies on global memory: sg_bload / sg_bloadN / the sg.store<8>
     sites through sycl::ext::oneapi::experimental::static_address_cast<global_space> (OpGenericCastToPtr, no run-time
     check; block reads and writes only work on global memory anyway), and row_addr pointers kept as global pointers.
  F2 one module per kernel (-fsycl-device-code-split=per_kernel): a kernel's placement then depends on itself only.
     No source change; costs build time and one module load per kernel used. [bench test pending]

Expected gain
  Prompt dense forms with private arrays (img8): ~+23 % on those launches (tp92 -> tp97 data: ~0.06 s per 3K read at
  64, ~0.1 s at 128 / 256; pb-1's S picks already avoid most of it).
  Check forms with 4-8.7 KB arrays (img7): the same order, ~20-25 % on those launches.
  One-token decode kernels with the 512 B rider array: no measurable change (below).

Decode / check kernels in both placements (2026-11-11 20:05-20:10, card 2; bench_pb.cpp PART_DEC + pbflip.hpp: build A
-DPBFLIP=2048 keeps every module's private arrays in scratch, build B -DPBFLIP=2240 moves them to global memory, as the
engine's img5 / img7 / img8; placement read back from zeinfo; two runs of each build; 99 configurations; every output
hash identical across all four runs; logs/run-decA1/A2/B1/B2.log, run-finA1/A2/B1/B2.log, tools/deccmp.py)
  one-token launches with the stream-mix finish rider (us per launch, A runs / B runs):
    Q8 q_b 6144x1280 + finish + rope     22.0 18.8 / 17.7 17.6   (control without rider 18.7 18.5 / 17.7 17.7)
    Q6 q_b 6144x1280 + finish + rope     16.5 16.4 / 16.5 16.5
    Q6 o_b 864x8192 + finish             16.7 16.4 / 16.4 15.9   (control 15.7 15.5 / 15.5 15.1)
    Q8 o_b 864x8192 + finish             15.8 15.5 / 15.5 15.5
    route_with_shared Q8 / Q5            10.4 9.7 / 10.4 10.4;  14.5 10.7 / 13.4 13.1 (controls move the same way)
    the finish alone after a matrix launch (form 1): 14.7 14.0 / 12.8 12.5 (single sub-group: clock-bound, noisy)
  => per one-token step: no measurable effect (the rider's 512 B array is off the critical path)
  check blocks (M tokens): mixed sign - the placement changes the generated code of every kernel in the module
  (machine code differs for all 279 kernels, ~1-2 % in size), not just the cost of the array accesses:
    WsQ6<32> T3 R2 (o_b, 6 tokens)        22.9 -> 25.1  (+9.5 %)
    DenseRowsGR<GemvQ6KP, G, R4>          +7 to +13 %;  R2 forms 0 %
    DenseRowsGR<GemvQ8P<480>, 1, 4>       +31 %;  but DenseRowsGR<GemvQ8P<256 / 480>, 2, 4> -40 to -50 % (faster)
    engram WsQ6<24> 2 / 4 tokens          -5 to -8 % (faster)
  => per check cycle (tg96b counts: the WsQ6<32> check forms ~4 per cycle; GR forms not on that path): ~+0.01 ms in
     global placement; upper bound under 0.05 ms of a ~14 ms cycle.
  Routed IQ2_XXS / IQ2_S: the down kernels have no private memory; the gate + up kernels only the same 512 B finish
  rider (OWN_HC_FIN) - not rebuilt for this, the rider showed no effect in any launch above.
