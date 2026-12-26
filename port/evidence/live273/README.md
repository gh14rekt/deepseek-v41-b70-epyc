# Release 273 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## The card of every tile

In a prompt block every card sends a part of its results to the seven others, several times per layer. Release 266 ordered these copies so that two cards on one adapter do not use it in the same direction at once. The order relies on tile numbers. The driver numbers cards by PCI address, and an adapter that moved to another slot got lower addresses. Five tiles changed cards, and the copies collided.

| One exchange between all eight cards | Time |
|---|---:|
| Engine, driver order | 2.41 ms |
| Engine, `OWN_CARDS` | 1.80 ms |
| Separate copy test, right order | 1.81 ms |

A typical expert step of a long prompt went from 3.83 to 3.16 ms (medians of 84 traced steps on eight cards).

## A faster start of a block

A lab build could run the old or the new code per request, on one engine start. The answers are the same.

| | Old code | New code | Change |
|---|---:|---:|---:|
| Fresh prompt, 6K tokens | 5.982 s | 5.765 s | -3.6% |
| Fresh prompt, 14K tokens | 11.041 s | 10.636 s | -3.7% |
| Fresh prompt, 29K tokens | 21.997 s | 21.208 s | -3.6% |
| 4,000 tokens added | 5.155 s | 5.054 s | -2.0% |
| 300 tokens added | 1.334 s | 1.334 s | 0% |

These runs still had the wrong card order, so the seconds are higher than in the next table. [Every pair as CSV](paired.csv).

## The same 20 requests as before

"Old slot" is release 272 before the adapter moved. "New slot" is release 272 after the move, with the wrong card order. Every column is one engine start, and starts differ by a few percent. All 20 answers are the same in every column.

| Time to first token | 272, old slot | 272, new slot | 273, new slot |
|---|---:|---:|---:|
| Fresh prompt, 4.5K to 5.8K tokens | 5.79 s | 5.75 s | 4.92 s |
| Fresh prompt, 13.6K tokens | 11.41 s | 11.50 s | 9.43 s |
| Fresh prompt, 29K tokens | 22.85 s | 22.93 s | 18.84 s |
| Fresh prompt, 116K tokens | 86.54 s | 87.61 s | 72.10 s |
| 306 tokens added to a 29K conversation | 1.53 s | 1.51 s | 1.49 s |
| 3.9K tokens added | 5.37 s | 5.27 s | 4.83 s |
| 14.5K tokens added | 13.08 s | 13.04 s | 11.20 s |
| Writing, 14 answers | 120.8 tok/s | 121.6 tok/s | 124.3 tok/s |

A second start, of a build with measuring switches, was within 1% of the last column. The difference in writing is within the range between starts. [Every request as CSV](releases.csv).

## Checks

- **Old and new side by side:** a lab build compared the results of the new block start with the old one: 2.8 billion words, no difference.
- **Release build:** the short boot checks, the functional checks, a concurrency check and the sampling checks passed. The 20 answers above and 13 more match releases 272 and 271.
- **Tool calls:** CPU tests cover values with every tag of the block, a whole block inside a value, 4,000 random values, answers cut at every position, and the same tokens whole and in pieces.

## Limits

- The gain of 17 to 18% needs both the new slot and the right order. They were not measured apart.
- The complete boot checks were not run for this release.
- `OWN_CARDS` protects against a changed order of cards. It does not find the best order for another board.

[Live guide](../../LIVE.md)
