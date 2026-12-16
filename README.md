# DeepSeek V4.1 Flash 1214 on 8 Intel Arc Pro B70 GPUs

This experimental SYCL port builds on [Steve Seguin’s tp135 engine](https://github.com/steveseguin/deepseek-v4.1-flash-b70/tree/3c50ad6e724853d9bca567157d480b8fe6054ac7). It targets two AMD EPYC processors, eight 32 GB B70 cards and the [Unsloth 1214 UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) with Q8_0 DSpark. The model exceeds aggregate VRAM. A fixed subset of experts stays on the GPUs while the rest stream from host memory.

## Fresh prompts on a loaded eight-card worker

The largest prefill gain came from identifying which earlier layer outputs can affect the first answer and subsequent decode. Every input token contributes to long-range memory. For older groups of 4,096 tokens, computation can stop once layer 20 publishes the last compressed source. Upper layers need only a suffix of the final group. This avoids most of the trips to host RAM for late expert weights.

The table shows the combined schedule in **STEVE-177**. It also overlaps GPU transfers with projection work, splits Engram rows across the eight GPUs and keeps recently frequent experts in VRAM. Every timed request started with zero reused prefix tokens.

| Input | Output tokens | Input through first, tok/s | First token, s | Decode, tok/s | Total, s |
|---:|---:|---:|---:|---:|---:|
| 16K | 4,096 | **900.81** | 18.188 | 107.06 | 56.439 |
| 32K | 903 | **965.48** | 33.940 | 103.90 | 42.621 |
| 64K | 910 | **993.40** | 65.971 | 101.21 | 74.953 |
| 128K | 910 | **1000.30** | 131.033 | 105.90 | 139.617 |

The 128K result is one observation only 0.03% above 1,000 tok/s. That margin is smaller than the differences between repeated builds of earlier controls. Each length has one matched pair. The faster schedule matched the control on all final prompt logits, generated tokens and adaptive verification decisions. Both use residual DPAS during prefill and FP32 exchange. The comparison covers one fresh offline request at a time. It does not evaluate arbitrary prompt logits, multiuser serving or quality against full-precision weights.

Input rate is the input count divided by time from submission through the first generated token. Decode measures the remaining output. Load, warmup and diagnostic requests are excluded. At 128K the input has 131,072 tokens and the output budget is 1,024. The example uses a neutral bank of 150 experts per late layer. The measured bank was calibrated, so results on other inputs and placements can differ.

[How it works and matched controls](port/evidence/solo177/README.md) · [Aggregate timings in CSV](port/evidence/solo177/results.csv) · [Reproduce the comparison](port/SOLO.md)

## Combined Engram and adaptive verification

Both arms used the copy engines, paired shared Q8 and residual DPAS with FP32 exchange. One worker ran a warmup, then the same 16,384-token coding input twice in the order shown. Each response contained 4,096 tokens. Input rate includes time through the first token. Decode rate covers the remaining 4,095 tokens.

| Engram KV | Proposals | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---|---:|---:|---:|---:|
| G8 | 5/7 | 415.05 | 39.475 | 94.76 | 82.688 |
| X8R2L chunk 32 | 3/5/7 | 418.74 | 39.127 | 99.00 | 80.491 |

Both arms reproduced the full output and final prompt logits of the earlier FP32 profile. This is a single coding example with no independent quality grade. The order can affect timing. [Build and protocol](port/README.md#steve-130-combined-comparison) · [Aggregate CSV](port/evidence/combo130/results.csv)

## A single coding request

One loaded offline worker processed 16,384 input tokens and generated 4,096 tokens. Input rate includes time through the first token. Decode rate excludes that token. Model load and warmup are excluded.

| Profile | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---:|---:|---:|---:|
| Exact reference | 334.31 | 49.01 | 84.82 | 97.29 |
| Residual DPAS with FP32 exchange | 408.04 | 40.15 | 94.96 | 83.27 |
| Residual DPAS with FP16 exchange | 418.36 | 39.16 | 90.55 | 84.38 |

We use FP32 exchange for further coding experiments. It had the shortest total time and less divergence at the final prompt position than FP16. Both variants changed the generated coding sequence relative to Exact. The coding answer was ungraded. The test used a single order and a separate reference build. Draft acceptance varies with the generated text.

[Measurements and limitations](port/evidence/combo114/README.md) · [Aggregate CSV](port/evidence/combo114/results.csv)

## TP8 copy engine comparison

The follow-up used residual DPAS with FP32 exchange on the same coding task. It includes exchange setup in time to first token. The four measured requests ran in the order shown, after a separate 4,096-token warmup.

| Transport | Input, tok/s | First token, s | Decode, tok/s | Total, s |
|---|---:|---:|---:|---:|
| Rotation | 408.06 | 40.15 | 95.09 | 83.22 |
| X3 copy | 414.00 | 39.57 | 95.38 | 82.51 |
| X3 and X4 copy | 414.97 | 39.48 | 95.38 | 82.41 |
| X3 and X4 copy with paired shared Q8 | 415.52 | 39.43 | 95.38 | 82.36 |

All four matched the earlier FP32 run on all final prompt logits, all 4,096 generated tokens and every adaptive draft decision. Small timing differences may reflect run order. [Protocol](port/README.md#steve-120-transport-comparison) · [Aggregate CSV](port/evidence/confirm120/results.csv)

## Implementation

- [TP8 prompt and decode paths](engine/src/stage2/packet3/backend/backend_sycl_v41_mt.inc) and [peer exchange](engine/src/stage2/packet3/backend/xchgp8.hpp)
- [Residual MXFP4](engine/src/stage2/packet3/kernels/dpas42.hpp) and [shared Q8 projections](engine/src/stage2/packet3/kernels/shared56.hpp). The measured profiles apply DPAS during prefill and preserve the target verifier during decode.
- [Adaptive draft verification](engine/planning/dsv41-fixtures/live86.hpp), [slot scheduler](port/slots74/scheduler.hpp) and [KV pool](engine/src/stage2/packet3/backend/kv83.hpp)
- [Host Engram decoder](engine/src/stage2/packet3/backend/engram1214.hpp) and [1214 model manifest](port/manifest1214.json)

## Build and validation

Run on Linux from the repository root. CPU checks use Python 3.10 or later and a C++20 compiler. The GPU build requires Intel oneAPI DPC++ with the BMG G31 target, device compiler and Level Zero development files. The benchmark used icpx 2026.1.0.

```bash
bash port/check-cpu.sh
bash port/check-solo.sh
python3 port/profile.py --version 1214 /absolute/path/to/model-root
SYCL_JOBS=16 bash port/compile-solo.sh 177
```

The model root contains the UD-Q4_K_XL directory and the draft GGUF listed in the manifest. Verify the SHA-256 values before use. The generator checks file sizes, tensor geometry, offsets and tokenizer assumptions, then writes four local tables. The 177 build produces `build/bin/own_run_v41_177`. The [solo guide](port/SOLO.md) covers local inputs, host memory, runtime settings and the fixed comparison order.

For the earlier builds, see the [TP8 worker notes](port/README.md). This is a research snapshot. Private prompts, generated text, site-specific launchers, access settings and model weights are excluded.

## Upstream

The [original README](README-upstream.md), six-card installation scripts, host settings and original server describe Steve’s 1017 IQ2_XXS setup. Those installation scripts can change host configuration. Use the build steps above for this port. See the [upstream research lab](https://github.com/steveseguin/b70-optimization-lab) and [license](LICENSE).
