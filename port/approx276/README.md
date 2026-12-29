# Kernels that are not bit-exact

Part of the engine since release 276, off until `build/mode276` is written. The [live guide](../LIVE.md#release-277) says how to switch them. The branch [`exact`](https://github.com/gh14rekt/deepseek-v41-b70-epyc/tree/exact) has none of this code.

This page covers the dense rows (bit 1) and was written while the work went on. The [exchange page](exchanges/README.md) covers the other bits and has the results of the final build. Builds named here by a commit are test builds of a private branch.

**Why dense rows and not the attention kernels.** In the trace of a 12K prompt (release 273) scoring, softmax and output of the sparse attention take about 4% of the wall time. The dense Q8_0 rows of the model take about 17%, more than half of it in the attention half of the layers. They run in FP32 on the vector units, because the exact reference fixes the order and rounding of every sum.

**What changes.** `engine/src/stage2/packet3/kernels/dense276.hpp` runs the same rows on the matrix units (XMX), for blocks of 17 to 256 tokens:

- the weights stay as they are stored; value times scale is rounded once to FP16;
- activations are rounded to FP16;
- sums are FP32, in another order.

**Switch.** Compiled with `-DOWN_LAB_APPROX276=1`. `build/mode276` in the run directory chooses per request: absent or 0 = exact kernels, 1 = XMX, 31 = XMX and all FP16 exchanges. The start proofs run without the file, so on the exact kernels.

| File | Purpose |
| --- | --- |
| `bench.sh`, `bench.cpp` | one card, made-up data: time against `dense269` and error against sums in FP64 on the host |
| `best.py` | summary of a bench log |
| `ab276.py` | whole engine: prompt times, and greedy continuations of public Python files, both modes on one start |

## One card, 256 tokens

Median of 7, microseconds, packing of the activations included. "Error" is the root mean square of the difference from the FP64 sums, relative to the result.

| Rows x columns of one card | `dense269` | XMX | Factor | Error |
| --- | ---: | ---: | ---: | ---: |
| 4096 x 1280 | 315 | 94 | 3.4 | 3.1e-4 |
| 640 x 8192 | 287 | 91 | 3.2 | 3.1e-4 |
| 1024 x 4096 | 227 | 62 | 3.6 | 2.9e-4 |
| 640 x 2304 | 103 | 41 | 2.5 | 3.0e-4 |
| 160 x 5120 | 101 | 37 | 2.7 | 2.9e-4 |
| 288 x 5120 | 83 | 47 | 1.8 | 2.9e-4 |
| 64 x 5120 | 42 | 32 | 1.3 | 2.9e-4 |

The exact kernel has an error of about 2e-7 on the same data. A second FP16 plane with the rest of the activations lowers the XMX error only to about 2e-4, because the rounding of the weights remains, and costs up to half of the gain. So it is not used.

## Whole engine, eight cards

Time to the first token, exact against XMX on one start. Synthetic text, nothing reused except in the addition.

| Prompt | Build | Pairs | Exact | XMX | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,858 | `5145756` | 2 | 4.69 s | 4.26 s | -9% |
| 11,644 | `5145756` | 3 | 8.03 s | 7.09 s | -12% |
| 29,048 | `5145756` | 2 | 17.09 s | 15.20 s | -11% |
| 29K + 3.9K | `5145756` | 2 | 6.18 s | 5.68 s | -8% |
| 116,143 | `76aefe1` | 1 | 64.71 s | 56.66 s | -12% |

`76aefe1` read `mode276` only at fresh prompts that use the span path; `5145756` reads it at every admission and refuses a change beside a running request.

**Greedy answers** (`76aefe1`): 24 public Python files, up to 160 tokens each. 17 continuations equal, 7 with a first difference, 3,052 equal tokens in all, and 4 of 4 repeats of the exact version equal. The answers were encoded again from text, so these are not the engine's own token IDs. Margins and KL are not measured. This is not a quality result.

**Range:** FP16 overflows from 65,520 on, and dense276 has no guard of its own. The weights are safe: every Q8_0 block of the target widths was scanned. The largest input activation seen in a separate test was 116.5.

## Side finding, exact kernels

The shortest prompt that uses spans has 4,096 tokens. Two runs each, build `76aefe1` in mode 0:

| Prompt | 2,048 | 3,000 | 4,095 | 4,096 | 4,097 | 4,352 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token, s | 5.3 | 6.1 | 7.0 | 3.5 | 3.5 | 3.7 |

Fresh prompts of 1,281 to 4,095 tokens now use one short span too, with the exact kernels available: [measurements](../evidence/short276/README.md).
