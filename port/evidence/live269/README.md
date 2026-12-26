# Release 269 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## One build, old and new kernels in turns

A lab build could pick the dense kernels per request. Four fresh prompts of 29K tokens, each followed by an addition of 3.9K tokens and an answer of 200 tokens, ran once with each. The order alternated, the texts were the same, and nothing was reused between the two. All answers were the same.

| | Old kernels | New kernels | Mean paired change | Each pair |
|---|---:|---:|---:|---|
| First token, fresh prompt of 29K tokens | 23.56 s | 21.93 s | -6.7% | -13.5, -1.3, -12.3, +0.3 |
| First token after adding 3.9K tokens | 6.04 s | 5.57 s | -7.6% | -11.0, -4.4, -10.6, -4.5 |
| Writing | 96.1 tok/s | 97.8 tok/s | +1.8% | +3.8, +0.8, +2.2, +0.5 |

The pairs differ by their order: the second request of a pair is faster with either kernel. An equal number of pairs ran in each order. [All 16 rows as CSV](paired.csv).

## Checks

- **Kernels alone:** the same bytes as an independent reference on 72 cases and three fresh seeds. For 256 tokens they took 1/1.6 to 1/3.3 of the baseline's time, depending on the matrix. For 4 to 8 tokens the factor was 1.9 to 3.9 on the two widths they serve. The time covers the whole launch, not only the event it returns.
- **Old and new side by side:** a lab build ran the old form after every launch of the new kernels and compared each output word. It passed the short boot checks and 17 requests with 24 billion words per card and no difference. The 17 answers matched release 268.
- **Release build:** the short boot checks, the functional checks, a concurrency check, the sampling checks and 10 answers that matched release 268.

## Limits

- Four pairs on one machine with synthetic text. The gain in writing is close to the variation between runs.
- The complete boot checks were not run for this release.
- Launches of 2, 3 and 9 to 16 tokens keep the old forms.

[Live guide](../../LIVE.md)
