# Release 271 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## One build, old and new kernels in turns

A lab build of the first version, before the correction for infinities described below, could pick the kernels of release 269 or 271 per request. Each text ran once with each, in alternating order, and nothing was reused between the two. All answers were the same.

| | 269 kernels | 271 kernels | Mean paired change | Each pair |
|---|---:|---:|---:|---|
| First token, fresh prompt of 29K tokens, two clients in turns | 22.33 s | 22.10 s | -0.6% | -10.1, +9.4, -8.9, +7.3 |
| First token after adding 7.8K tokens, two clients in turns | 8.58 s | 8.45 s | -1.3% | -8.1, +5.1, -6.7, +4.3 |
| First token, fresh prompt of 13.6K tokens, one client | 11.72 s | 11.59 s | -0.8% | -9.1, +7.4, +6.3, -7.9 |
| First token after adding 15.5K tokens, one client | 13.64 s | 13.49 s | -0.9% | -8.4, +6.5, +6.2, -7.7 |
| Writing | 103.1 tok/s | 103.0 tok/s | -0.1% | -0.4, -0.3, +1.3, -0.9 |

The second reading of a text is 7 to 9% faster with either kernel. That is much more than the difference between the kernels, so single pairs say nothing. The order is balanced within each row. Compared at the same place in the order, the mean of the new kernels was lower in all eight comparisons, by 0.2 to 1.8%. [All 32 rows as CSV](paired.csv).

The routed-expert change alone, tested earlier as release 270 in four pairs, gave +0.3% for fresh prompts, -0.5% for additions and -0.2% for writing: no measurable gain.

## The two releases, each straight after its start

The release builds read six new texts, each once, right after a start. The answers were the same.

| | 271 | 269 | 271, second start |
|---|---:|---:|---:|
| First token, fresh prompt of 29K tokens | 23.28 s | 23.70 s | 23.57 s |
| First token after adding 3.9K tokens | 5.65 s | 5.71 s | 5.66 s |

In every run the first text after a start took 1.3 to 2.3 s longer than the last. An earlier comparison ignored this: 271 had been busy for a long time, 269 had just started, and 271 looked 3% slower (23.00 s against 22.27 s). The state of the host matters more than these kernels do. [All readings](starts.csv).

## Checks

- **Kernels alone:** the same results as an independent reference on all cases and three fresh seeds. The stream mix took about half the time on 256 tokens and the same time on 32. The expert kernel was 1.1 to 1.4 times as fast on full tiles, but slower (0.74 to 0.93) on launches with few groups.
- **Special values:** infinities, NaNs, zeros beside them, the largest floats and denormals, with 64 to 256 tokens: 17,800 results, of which 7,701 are not finite in the reference. The first version of the stream mix got 6,911 of them wrong, because its fallback turned infinities into finite numbers. A review found this before any deployment. The corrected kernel and the old one have none. NaNs count as equal to each other. [Test](../../../engine/tools/bench/check_mix271.cpp).
- **Old and new side by side:** a lab build ran the old form after every launch of the new stream mix and expert kernels and compared the results: 30 billion words per card, no difference. That covers the short boot checks, 11 requests from 250 to 33K tokens, additions beside a second client, and min-p sampling.
- **Release build:** the short boot checks, the functional checks, a concurrency check, the sampling checks and 13 answers that matched release 269.

## Limits

- Eight texts on one machine. A gain of 1% is smaller than the variation between single runs and between starts.
- The complete boot checks were not run for this release.
- Why a second reading of the same text is faster is not known yet.

[Live guide](../../LIVE.md)
