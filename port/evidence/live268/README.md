# Release 268 on eight Arc Pro B70 cards

Measured on 26 December 2026 with DeepSeek V4.1 Flash 1214 UD-Q4_K_XL and Q8_0 DSpark, through the HTTP adapter, with synthetic text, greedy selection and no other user.

## One build, old and new kernel in turns

A lab build could pick the routed expert kernel per request. Eight fresh prompts of 29K tokens, each followed by an addition of 3.9K tokens and an answer of 200 tokens, ran once with each kernel. The order alternated, the texts were the same, and nothing was reused between the two. All answers were the same. The last column is the mean of the eight paired changes.

| | Old kernel | New kernel | Paired change |
|---|---:|---:|---:|
| First token, fresh prompt of 29K tokens | 23.94 s | 23.84 s | flat |
| First token after adding 3.9K tokens | 7.74 s | 6.03 s | -22.1% |
| Writing | 81.5 tok/s | 96.1 tok/s | +17.8% |

The second request of a pair read its fresh prompt about 9% faster than the first, whichever kernel it used. The two requests also came from different owners and workspaces, so the test does not say why. Because the order alternates, this cancels out in the average. It can mislead a comparison of single runs. [All 32 rows as CSV](paired.csv).

## The release against release 267

The same 47 synthetic requests ran once on each release, on different days.

| | Release 267 | Release 268 |
|---|---:|---:|
| Answers identical to release 267 | | 47 of 47 |
| First token, 14 additions of 305 or 306 tokens to 4,096 or more | 1.78 s | 1.55 s |
| Reading, 11 additions of 1,458 to 30,002 tokens | 711 tok/s | 909 tok/s |
| Reading, 11 fresh prompts of 29K to 310K tokens | 1,288 tok/s | 1,277 tok/s |
| Writing, 23 answers of 300 or more tokens | 79.8 tok/s | 92.6 tok/s |

[All 47 rows as CSV](results.csv).

## Checks

- **Kernel alone:** the same bytes as an independent reference on 22 cases, with the slot map and all three weight banks, on the fixed data and on fresh seeds. 3.0 to 3.6 times as fast as the old kernel on one card.
- **Both kernels side by side:** a lab build ran the old kernel after every launch of the new one and compared each output word. It passed the complete boot checks, the functional checks and 22 of the 47 requests without a different word. That was more than 60 billion words per card.
- **Release build:** the short boot checks and the functional checks.

## Limits

- One machine and synthetic text. The writing speed of a real conversation depends on how well the draft model predicts it.
- The new kernel covers grouped launches with an even number of rows, a multiple of 256 columns and six experts per token. That is every such launch of this model on eight cards. Other shapes keep the old kernel.
- Identical answers show that the change is exact on these inputs. They do not grade the quality of the answers.

[Live guide](../../LIVE.md)
