# Release 272 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## The change

A fresh prompt of 4,096 or more tokens is read in blocks of 256. The 1 to 255 tokens after the last whole block run as one or two launches of up to 128 tokens. Their experts used the oldest kernel, one token and expert at a time. Launches of 3 and more tokens now use the grouped kernel of release 268. Shorter prompts and additions do not take this path.

## One build, old and new kernels in turns

A lab build could pick the old or the new path per request. Eight texts ran once with each, in alternating order, and nothing was reused between the two. Both runs gave the same answer for every text.

| Tokens after the last whole block | Old path | New path |
|---:|---:|---:|
| 20 | 0.193 s | 0.134 s |
| 32 | 0.302 s | 0.215 s |
| 102 | 0.767 s | 0.435 s |
| 123 | 0.860 s | 0.453 s |
| 146 | 1.064 s | 0.587 s |
| 164 | 1.204 s | 0.678 s |
| 198 | 1.439 s | 0.784 s |
| 250 | 1.736 s | 0.907 s |

Together that is 45% less time. The first token of these prompts, 4.4K to 7K tokens long, came after 5.72 s instead of 6.14 s, a mean paired change of -6.3%. Single pairs range from -18.8% to +6.8%, because the second reading of a text is faster with either path. The order is balanced. [All 16 rows as CSV](rest.csv).

## Six releases on the same texts

Each release was started, read five warm-up texts and then answered the same 20 requests. All 20 answers are the same on all six releases. The [main page](../../../README.md#the-live-worker-today) shows the summary, and [this CSV](releases.csv) has every request.

Release 272 was 6 to 9% slower than 271 on long prompts and long additions, although both run the same code there except for the last incomplete block of a fresh prompt. So a difference of that size can come from the start alone. The cause is not known. A later start with all weights in the memory of the processor next to most cards was no faster.

## One adapter in another slot

After the comparison, the adapter with two of the cards moved from slot 5 to slot 4. Before, it shared a PCIe root with another pair of cards. Slot 4 belongs to the other processor. The host was restarted for this. Release 272 then answered the 20 requests again, and 13 shorter ones that release 271 had answered before. All answers are the same.

| | Before | After |
|---|---:|---:|
| Upload to all eight cards at once, host memory of processor 1 | 67 GB/s | 89 GB/s |
| Upload to all eight cards at once, host memory of processor 0 | 41 GB/s | 66 GB/s |
| All 56 card-to-card copies at once | 46 to 50 GB/s | 59 GB/s |
| First token, prompts of 0.3K to 2K tokens (before: release 271) | 0.89 to 5.28 s | 0.85 to 5.06 s |
| First token, fresh prompt of 29K tokens | 22.85 s | 22.93 s |
| First token, fresh prompt of 116K tokens | 86.54 s | 87.62 s |
| First token after adding 306 tokens to a 29K conversation | 1.54 s | 1.51 s |
| First token after adding 3.9K tokens | 5.37 s | 5.27 s |
| Writing, 14 answers | 120.8 tok/s | 121.6 tok/s |

Short prompts were 3 to 5% faster and small additions about 2%, in one start each. The change of 272 does not touch such short prompts, so the older reading is a fair comparison. Long prompts did not gain.

**Correction, release 273:** the "After" column was measured with a fault. The move changed the numbers of five tiles, and the copy order between cards no longer fitted the slots. [Release 273](../live273/README.md) fixes this, and long prompts then gain 17 to 18%.

## Checks

- **Old and new side by side:** a lab build ran both paths for every such launch and compared the results: 676 million words per card, no difference.
- **Release build:** the short boot checks, the functional checks, a concurrency check, the sampling checks and 13 answers that matched release 271.

## Limits

- Eight texts for the paired comparison and one start per release for the table, on one machine.
- The complete boot checks were not run for this release.
- 250 remaining tokens still take about 0.9 s, about three times as long as a whole block of 256.

[Live guide](../../LIVE.md)
