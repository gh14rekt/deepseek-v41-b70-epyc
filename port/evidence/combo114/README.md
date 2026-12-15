# STEVE-114 · 1214 TP8 residual DPAS with the STEVE-112 compiler settings

One ordered screen on the same local Q4 model. G31 AOT, automatic large GRF, O2 and compiler-default unrolling. Routed and shared residual DPAS in prefill only. FP32 and FP16 denote the exchanged expert activations. Each task ran FP32 first, FP16 second, with both 4K/96 primes excluded. The [aggregate table](results.csv) reports input tokens divided by time to first token, post-first decode and total request time on a loaded offline worker.

## Same arithmetic across builds

Relative to the earlier FP32 build (111) and FP16 build (108), respectively, input rates increased 14.1–15.8% and post-first rates 7.1–10.9%. Each of the six comparisons matched all 129280 final prompt logits byte for byte, the generated token sequence, draft widths, round boundaries, expert bytes and applicable grades. Single order, separate builds. These measurements do not isolate individual compiler flags.

## Relative to Exact

The 112 full compiler build has a matching coding measurement only. Its final logits are identical to the archived 108 Exact coding logits. Exact needed 49.008 s to first token and 97.286 s for the full request. The FP32 exchange variant finished in 83.274 s and FP16 in 84.384 s. FP16 returned the first token 0.990 s earlier than FP32. FP32 needed fewer rounds (858 versus 905, compared with 983 Exact). Mean round time did not improve relative to Exact. Adaptive draft acceptance and differing outputs affect decode throughput.

KL is from Exact to candidate at the final prompt position only, using the matching 108 Exact fixture. All six kept the first choice and top-ten set. FP32 had lower KL on each task. Coding KL was 0.0000570 for FP32 and 0.0009902 for FP16. Neither mode matched the full Exact coding or review output. The 4096-token coding completion has no functional grade. Both repair outputs matched Exact and passed 5562 checks, with only 129 generated tokens. Both reviews passed 8/8 structural checks with no extra lines, with different output lengths. These checks do not establish general quality parity.

## Coverage and health

Per rank, coding / repair / review used 7680 / 1920 / 15360 routed and 2560 / 640 / 5120 shared DPAS launches. FP16 wire counts matched shared counts for FP16 only. No DPAS decode. All eight ranks passed Engram, routing, pair, tile and guard checks. Across the worker including primes, each rank recorded 469785 direct exchanges and zero host fallbacks. 256 health samples, peak 72 °C and 31448.6 MiB, CPUs 32–63. Corrected PCIe bridge counters +12/+6. No increase in fatal or nonfatal AER counters, no GPU reset or worker error. The audit was reproduced offline from the receipts.
