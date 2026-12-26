# Release 274 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## Where the time went

A trace of release 273 showed that the first two layers of every prompt block took about 28 ms, although the card computed for less. Layer 1 needs 12.6 MB of Engram rows per card, and the engine sent them from ordinary host memory. The trace showed a gap of 3 to 4 ms before layer 1 and about 4.5 ms after the last kernel of the step.

## Four ways to send the rows, one build

A lab build could change the way per request, on one engine start. Each value is the mean of three fresh prompts of 11.6K tokens, in changing order.

| Host memory | Sent | First token |
|---|---|---:|
| ordinary | at layer 1 (273) | 8.837 s |
| ordinary | during layer 0 | 8.880 s |
| pinned | at layer 1 | 8.595 s |
| pinned | during layer 0 (274) | 8.571 s |

Pinning is what helps. The earlier start alone does nothing, and on top of pinning it is within the noise. The first two layers of a block went from about 28 to 23 ms. [Every prompt as CSV](modes.csv).

## The same 20 requests as before

Every column is one engine start, and starts differ by a few percent. All 20 answers are the same in both columns.

| Time to first token | 273 | 274 | Change |
|---|---:|---:|---:|
| Fresh prompt, 4.5K to 5.8K tokens | 4.92 s | 4.81 s | -2.2% |
| Fresh prompt, 13.6K tokens | 9.43 s | 9.13 s | -3.2% |
| Fresh prompt, 29K tokens | 18.84 s | 18.28 s | -3.0% |
| Fresh prompt, 116K tokens | 72.10 s | 69.60 s | -3.5% |
| 306 tokens added to a 29K conversation | 1.49 s | 1.49 s | 0% |
| 3.9K tokens added | 4.83 s | 4.78 s | -1.0% |
| 14.5K tokens added | 11.20 s | 10.89 s | -2.8% |
| Writing, 14 answers | 124.3 tok/s | 122.0 tok/s | -1.9% |

The difference in writing did not repeat. Seven other answers of about 300 tokens, run on both releases a few minutes apart, gave 103.7 tok/s on 273 and 103.6 tok/s on 274, with the same text ([CSV](writing.csv)). [Every request as CSV](releases.csv).

## Checks

- **On the card:** the lab build read the rows back from the cards and compared them with the source: 503 million words, no difference.
- **Complete boot checks:** the lab build passed the whole suite, which also covers what 273 added.
- **Release build:** the short boot checks, the functional checks, a concurrency check and the sampling checks passed. The 20 answers above and 13 more match releases 273 and 271.
- **Adapter:** CPU tests cover an answer cut inside a tool call in the loose format.

## Limits

- Additions of exactly 0 to 3, 127 to 131 and 255 tokens past a block edge were not tested one by one, nor was cancelling and resuming a parked request.
- Why ordinary memory costs that much was not traced inside the driver. The four rows above are the evidence.

[Live guide](../../LIVE.md)
