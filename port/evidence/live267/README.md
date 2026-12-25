# Release 267 on eight Arc Pro B70 cards

Measured on 25 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## The lead-in tile, with and without

One conversation of about 310K tokens received 31 additions. For every other one the new tile was switched off. The whole conversation then ran again from a cold start with the settings swapped. Each addition was therefore measured both ways, on the same build and with the same held and new tokens. All 31 pairs gave the same answers.

The table groups the 29 short additions of 252 to 342 tokens by the distance to the next multiple of 128.

| Tokens to the next block | Additions | Without | With |
|---|---:|---:|---:|
| 1 to 13 | 3 | 1.68 s | 1.68 s |
| 28 to 41 | 6 | 1.83 s | 1.69 s |
| 50 to 79 | 8 | 1.99 s | 1.67 s |
| 92 to 108 | 7 | 2.22 s | 1.66 s |
| 113 to 125 | 5 | 2.48 s | 1.79 s |
| **All** | **29** | **2.06 s** | **1.70 s** |

The two longer additions, 1,458 and 3,888 tokens, started 29 and 12 tokens before a block and gained 0.07 and 0.04 s. No tile ran in the second case, so its 0.04 s is noise. [All pairs as CSV](paired.csv).

This experiment used a lab build with a switch. The release build has none.

## The release against release 266

The same 47 synthetic requests ran once on each release.

| | Release 266 | Release 267 |
|---|---:|---:|
| Answers identical to release 266 | | 47 of 47 |
| First token, 14 additions of 305 or 306 tokens to 4,096 or more | 2.03 s | 1.78 s |
| Reading, 11 fresh prompts of 29K to 310K tokens | 1,306 tok/s | 1,288 tok/s |
| Writing, 23 answers of 300 or more tokens | 79.7 tok/s | 79.8 tok/s |

Fresh prompts took up to 2.4% longer than in the run of release 266. The code that reads them did not change, and an earlier build with the same code was slower than both. We treat this as variation between runs, but have not proved it. [All 47 rows as CSV](results.csv).

## Checks

- The complete boot checks passed on the exact release source. For every width from 24 to 120 rows they compare the tile with the verifier: window rows, draft rows, compressed rows and indexes, carried state, all 129,280 logits and 48 further tokens. Some widths were sampled, the others greedy.
- The same append beside a writing neighbour does not use the tile and returns the same answer.
- Isolation between workspaces, cancellation, tool calls, sampling and min-p passed their functional checks.

## Limits

- One long conversation on one machine, one run per setting. The 29 pairs are not 29 independent conversations.
- How often a real conversation ends far from a block edge was not measured.
- Identical answers show that the change is exact on these inputs. They do not grade the quality of the answers.

[Live guide](../../LIVE.md)
