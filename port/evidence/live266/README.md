# Release 266 on eight Arc Pro B70 cards

These measurements compare release 266 with release 263, tested on 24 and 25 December 2026. Both used the same machine, the same DeepSeek V4.1 Flash 1214 UD-Q4_K_XL weights with Q8_0 DSpark, the same settings and the same 47 synthetic requests. Each release ran each request once, through the HTTP adapter, with greedy selection and no other user.

## Result

| | Release 263 | Release 266 |
|---|---:|---:|
| Reading, 11 fresh prompts of 29K to 310K tokens | 1,112 tok/s | 1,306 tok/s |
| Writing, 23 answers of 300 or more tokens | 78.8 tok/s | 79.7 tok/s |
| Answers identical to release 263 | | 47 of 47 |

Reading speed is the number of new tokens divided by the time to the first token, so it includes the adapter and the first step of the answer. Writing speed excludes the first token. Both combined figures divide the sum of tokens by the sum of times.

## Fresh prompts

| Prompt tokens | 263, first token | 266, first token | 263 | 266 |
|---:|---:|---:|---:|---:|
| 1,959 | 7.18 s | 6.82 s | 273 tok/s | 287 tok/s |
| 19,382 | 20.10 s | 17.21 s | 964 tok/s | 1,126 tok/s |
| 29,047 | 27.49 s | 23.60 s | 1,057 tok/s | 1,231 tok/s |
| 58,079 | 53.31 s | 46.01 s | 1,089 tok/s | 1,262 tok/s |
| 96,796 | 85.73 s | 73.52 s | 1,129 tok/s | 1,317 tok/s |
| 116,148 | 104.78 s | 89.92 s | 1,109 tok/s | 1,292 tok/s |
| 309,685 | 275.50 s | 237.48 s | 1,124 tok/s | 1,304 tok/s |

## Adding to a conversation

| Already held | New tokens | 263, first token | 266, first token |
|---:|---:|---:|---:|
| 315,456 | 306 | 1.96 s | 1.90 s |
| 313,699 | 1,458 | 4.40 s | 4.20 s |
| 309,748 | 3,888 | 8.06 s | 7.67 s |
| 40,864 | 9,684 | 13.97 s | 13.34 s |
| 67,126 | 30,002 | 38.17 s | 36.64 s |

In a separate traced run, 41% of the time for the 306-token case went into the first 64 tokens. The engine reads them eight at a time until it reaches a multiple of 128.

Over all 30 additions the first token came 0 to 6% sooner.

## Limits

- One run per case on one machine. Small differences can be noise. The shortest prompt, 267 tokens, varied between 1.11 and 1.36 s across three releases.
- A build with only the kernel and copy changes read the same prompts at 1,269 tok/s. The step to 1,306 has no known cause in the code and may be run-to-run variation.
- Identical answers show that the change is exact on these inputs. They do not grade the quality of the answers.
- Speed depends on the placement of experts, the PCIe layout, warm caches and the text itself.
- Simultaneous requests were not compared in this run.

[All 47 rows as CSV](results.csv) · [Live guide](../../LIVE.md)
