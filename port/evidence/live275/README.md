# Release 275 on eight Arc Pro B70 cards

Measured on 27 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## The idea

A long prompt is read in blocks of 256 tokens, up to 16 blocks per layer. In each layer the cards exchange data twice per block: once in the middle of the expert step and once at its end. Until now a card waited for each of these exchanges before it went on with the next block.

In 15 of the layers whose experts all stay on the cards (3 to 19 without 8 and 14), a block now sends its mid-step data together with the finished result of the block before it. One exchange carries both, and the cards compute the next block in the meantime. The order of the work changes, the calculations do not. The code is [wave275.inc](../../../engine/src/stage2/packet3/backend/wave275.inc).

## Old and new order, one build

A lab build could change the order per request, on one engine start. Both orders got the same text. All 37 pairs gave the same answer, and the new order was faster in each of them, by 2.8 to 6.9%.

| Request | Pairs | Old order | New order | Change |
|---|---:|---:|---:|---:|
| Fresh prompt, 11.6K tokens | 4 | 8.561 s | 8.026 s | -6.2% |
| Fresh prompt, 29K tokens | 2 | 18.300 s | 17.121 s | -6.4% |
| Fresh prompt, 116K tokens | 1 | 69.719 s | 64.939 s | -6.9% |
| 3.9K tokens added to 29K | 2 | 5.056 s | 4.903 s | -3.0% |
| 14.5K tokens added to 33K | 2 | 11.104 s | 10.614 s | -4.4% |

The other 26 pairs cover every number of blocks from 1 to 16 in the first group, and prompts that end 0 to 3, 127 to 131 or 255 tokens past a block edge. [Every pair as CSV](orders.csv).

## The same 20 requests as before

Every column is one engine start, and starts differ by a few percent. All 20 answers are the same in both columns.

| Time to first token | 274 | 275 | Change |
|---|---:|---:|---:|
| Fresh prompt, 4.5K to 5.8K tokens | 4.81 s | 4.66 s | -3.1% |
| Fresh prompt, 13.6K tokens | 9.13 s | 8.66 s | -5.1% |
| Fresh prompt, 29K tokens | 18.28 s | 17.18 s | -6.0% |
| Fresh prompt, 116K tokens | 69.60 s | 65.05 s | -6.5% |
| 306 tokens added to a 29K conversation | 1.49 s | 1.50 s | +0.5% |
| 3.9K tokens added | 4.78 s | 4.67 s | -2.4% |
| 14.5K tokens added | 10.89 s | 10.48 s | -3.7% |
| Writing, 14 answers | 122.0 tok/s | 123.4 tok/s | +1.1% |

Short additions and writing do not use the new order. Their differences are noise. [Every request as CSV](releases.csv).

## Checks

- **Start checks:** both builds compare the engine's results bit for bit on all eight cards, for fresh prompts and for additions.
- **Cancelled requests:** a client that left at five points of a fresh prompt, or at three points of a long addition, did not change the answer to the next request. After a cancelled addition the conversation is read again from its start.
- **Parked conversations:** a conversation that made room for three others and then grew by 14K tokens gave the same answer as without the interruption.
- **Several clients, tools, sampling:** the functional and concurrency checks passed.

## Limits

- The prompt of 116K tokens was compared once.
- One client leaving while the engine reads a long addition of another was not tested.
- After a cancelled addition the engine finishes the group of blocks it is working on. In the test it stayed busy for up to 8 s. This code is the same as in 274.
- A conversation read again from its start can be worded differently than one that was continued, because additions use the exact kernels and fresh prompts faster ones. This was seen on one text.

[Live guide](../../LIVE.md)
