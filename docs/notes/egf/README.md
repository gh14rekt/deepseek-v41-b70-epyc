# eg-fold: the expert grouping without its own launch (DeepSeek V4.1, B70)

2026-11-11. Follow-up to the check-path analysis (`/home/steve/dsv41-work/ck2tok/README.md`, item 3 / item C).

**Outcome: closed (coordinator, 14:35).** eg-fold-1, the fold the task asked for, is slower. eg-fold-2, the
fold into the router launch, passed its bitwise check but was not timed when the idea was closed. Even a free
grouping saves only 0.11-0.30 ms per check. `eg-fold-2.patch` stays here as a record; nothing has been applied.

## The question

In a block of M tokens (a guess check is 2-6 tokens) every layer runs `ExpertGroupM`, a small launch of its own
that sorts the block's 6M expert picks into groups (one per expert, at most 6 slots each). The expert gate + up
launch and the down launch then read that table. The one-token path has no such launch. The bench's ceiling,
the time per layer with the grouping made for free (`RoutedU3 alone` against `ExpertGroupM + RoutedU3`), is
**0.114 ms per 2-token check** (40 layers), 0.17 at 3 tokens, 0.22 at 4, 0.27 at 5, 0.29 at 6.

## eg-fold-1: the grouping inside the gate + up launch (asked for; does not pay)

`RoutedUF` (`kernels/sycl_v41_routed_egf.hpp`) forms the groups in every work-group of the gate + up launch and
runs RoutedU3's rows on them (RoutedU3's code copied, RoutedU3 untouched); work-group 0 also writes
ExpertGroupM's table for the down launch. Two forms:

- MODE 1: sub-group 0 writes a small group table into local memory, after the format's lookup table.
- MODE 2: every sub-group keeps the groups in its own registers and reads them by shuffles.

Per check, ms saved against ExpertGroupM + RoutedU3 (card 5, 15 IQ2_S + 15 IQ2_XXS + 10 IQ1_S layers, real 3K
picks, two runs: `out/run-v3-t1-c5.txt`, `out/run-v3-t2-c5.txt`; negative = slower):

| tokens | MODE 1 | MODE 2 | grouping for free |
|---|---|---|---|
| 1 | -0.037 / -0.044 | +0.030 / +0.014 | 0.119 / 0.101 |
| 2 | -0.347 / -0.352 | -0.036 / -0.034 | 0.115 / 0.114 |
| 3 | -0.682 / -0.683 | -0.043 / -0.038 | 0.172 / 0.176 |
| 4 | -0.911 / -0.919 | -0.014 / -0.013 | 0.220 / 0.220 |
| 5 | -1.078 / -1.080 | +0.002 / +0.010 | 0.267 / 0.273 |
| 6 | -1.584 / -1.587 | -0.261 / -0.254 | 0.292 / 0.297 |
| 8 | -2.077 / -2.096 | -0.294 / -0.281 | 0.358 / 0.368 |
| 10 | -2.473 / -2.480 | -0.304 / -0.303 | 0.451 / 0.453 |

Why:

- **MODE 1** adds 1-2 KB of local memory to kernels whose lookup tables already fill it. The IQ2_S and IQ1_S
  launches then fit fewer work-groups per core: +14 / +16 us per layer at 2 tokens, +45 / +42 at 5. IQ2_XXS (an
  8 KB table) gains 1.2-2.0 us at 1-5 tokens.
- **MODE 2** forms the groups at the start of every sub-group. That costs about what ExpertGroupM's whole launch
  costs: 3.6 us per IQ2_S launch at 2 tokens, against ExpertGroupM's 3.5. The cost is now on the critical path of
  every sub-group.

So the cost of ExpertGroupM is mostly the grouping's own latency (loading the ids, then the scans), not the launch.
Moving it into a launch that waits for it saves nothing.

## eg-fold-2: the grouping in the router launch (in the patch)

With `OWN_MT_RFUSE` (on in BEST) the router pick of all M tokens is one launch: work-group t picks token t's six
experts, and the other work-groups compute the FFN mix's finish and the shared expert's gate + up rows (13.5 us at
2 tokens in the tp95 check timeline). `RoutePMRowsG` is that launch plus one step. Each router work-group counts
itself in a counter after its ids are written (a device-scope atomic). The last one forms the groups of all 6M
slots in one sub-group's registers and writes ExpertGroupM's table. The grouping thus runs beside the shared rows,
which take longer, not on any critical path. The gate + up and down launches read the table as before, and the
ExpertGroupM launch is dropped. `OWN_MT_EGF=m` (off by default, m <= 10) turns it on for blocks of at most m
tokens. Without `OWN_MT_RFUSE`, or when the shared rows cannot share the launch, ExpertGroupM runs as today.

Not timed (closed before a free card window).

## Why the answers stay bit-identical

- **The groups.** `egf_group` applies ExpertGroupM's integer rules to the same ids. Per slot it finds how often
  its expert occurs before it, the expert's total and the first slot of its chunk. Per chunk head it finds the
  count and the rank (light or heavy order). Per slot: group = its head's rank, index = occurrences modulo the
  cap. `egf_store` makes ExpertGroupM's writes, the same nu, EXP, CNT and SLOT words.
- **The router launch.** RouteP's pick and the rows are the same code. Only after a router work-group's pick do
  the count and, in the last one, the grouping run. `RoutePMRows` itself is not edited.
- **The expert launches.** They are unchanged and read the same table. A slot's sums never depend on its group.

## Checks (card 5, all PASS)

- Groups: 7,808 id sets (1-64 slots, caps 1-16, light and heavy order, expert pools of 1-384 with repeats inside a
  token, real 3K picks), 35,136 whole tables against ExpertGroupM: 0 differ.
- eg-fold-2 (`out/run-v4-r1chk-c5.txt`): M = 1-10, 4 sets each. Compared against RoutePMRows + ExpertGroupM:
  ids, probabilities, the whole group table, the IQ2_S gate + up outputs, and the counter back at 0 after every
  launch: 0 of 2,119,960 differ.
- eg-fold-1 (`out/run-v3-t*-c5.txt`): IQ2_S, IQ2_XXS and IQ1_S gate + up, M = 1-10, both modes, random and real
  picks, caps 6 / 4 / 2 / 1, heavy order: 0 of 12,258,240 differ per format; real GGUF rows 0 of 276,504.
- Machine code: the production RoutedU3 kernels built from the patched sources have the tp96 tree's register mode
  and instruction counts (`isa-v2`, `isa-chk/a`). RoutePMRowsG<BusyRows>: 128 registers, no spill (`isa-v4`).
- `eg-fold-2.patch` applies to the current repo tree (tp97 sources: tp96 + qb-off-2 + k7-2, new defaults) and the
  patched copy passes the syntax check of `own_run_v41.cpp` and of the bench (`repo-now/`).

## Files

- `eg-fold-2.patch`: `patch -p1` from the engine directory. It adds `src/stage2/packet3/kernels/sycl_v41_routed_egf.hpp`
  (egf_group / egf_store, RoutePMRowsG, and eg-fold-1's RoutedUF kept for the bench) and `tools/bench/bench_egf.cpp`,
  and edits `backend_sycl_v41_mt.inc` (OWN_MT_EGF, the counter, `eu_cap_of`, the router launch, ExpertGroupM
  skipped when folded), `backend_sycl_v41.hpp` (include) and `own_run_v41.cpp` (OWN_MT_EGF, at most 10).
- `eg-fold-1-draft.patch`: the gate + up fold as a backend switch (12:38, superseded; do not apply).
- `tools/bench/bench_egf.cpp`: build line and switches in its header (`ROUTER=1` for eg-fold-2).
- `out/`: runs; `out/fault-20261111T1236/`: the 12:36 card 5 copy-engine fault (my run, SIGTERMed mid-copy).
- `queue.sh`, `run.sh`, `build.sh`: under the 12:48 card rules (3 minutes free; jobs are never killed; the bench
  stops itself between steps while six.active exists).

## Gate suggestion

None (closed).
