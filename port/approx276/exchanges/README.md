# Card-to-card exchanges in FP16

In span visits every value that travels between the cards is rounded once to FP16; the kernels keep working in FP32. All cards, the sender too, unpack the same eight strips. Everything outside span visits, writing included, stays FP32.

`build/mode276` is a sum:

| Bit | Exchanges |
| ---: | --- |
| 1 | none; dense rows on the matrix units (see `../README.md`) |
| 2 | middle activations of the overlapped expert layers |
| 4 | expert outputs that ride with them |
| 8 | everything a span visit sends on the compute queue: output-a and output-b outside the carried layers, first spans, direct expert exchanges |
| 16 | carried attention exchanges |

## Speed

Eight cards, one start, engine `b0f94bd`, 2026-12-28. First token in seconds, synthetic text, nothing reused, order of the modes rotated. Mode 0 is release 275 plus the exact change for short prompts.

| Prompt tokens | Runs | 0 | 6 | 24 | 30 | 31 | 31 against 0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,050 | 3 | 2.63 | 2.58 | 2.37 | 2.32 | 2.03 | -23% |
| 3,418 | 3 | 4.37 | 4.31 | 4.01 | 3.96 | 3.49 | -20% |
| 4,858 | 3 | 4.70 | 4.53 | 4.36 | 4.19 | 3.67 | -22% |
| 11,642 | 3 | 8.03 | 7.63 | 7.31 | 6.92 | 5.84 | -27% |
| 29,049 | 2 | 17.01 | 16.01 | 15.61 | 14.65 | 12.13 | -29% |
| 116,143 | 1 | 64.72 | 60.91 | 59.71 | 56.06 | 46.09 | -29% |

- A second 116K text: 64.65 s in mode 0, 45.92 s in mode 31.
- The final build `7f42691` (rows divided by 8), third 116K text: 64.57 s in mode 0, 46.02 s in mode 31.
- 3,877 new tokens on a kept conversation of 29K: 4.49 s in mode 0, 3.50 s in mode 31 (-22%, 2 pairs).
- Every request: [first-token.csv](first-token.csv).

## Range

Largest values, all cards, both starts: activations 150 (their bound), output-a 106, expert outputs and output-b 24,278. Nothing was out of range. FP16 ends at 65,504, so 24,278 would leave a factor of 2.7 only. Since `527ac9c` these rows are divided by 8 before they travel, which leaves a factor of 21. What happens beyond that is described in the next section.

The counters of `b0f94bd` ran on from request to request. Its zero is a statement about the whole start. The final build counts per request.

## A value out of range

Up to `7f42691` such a value ended the whole engine for every client. An earlier version of this page said that it stops one request; that was wrong.

Now the prompt is read again:

1. The pack counts the value and sends +-65504 in its place, also for a NaN, so the layers behind it stay finite.
2. When the prompt is complete, the engine reads the counters of all eight cards. Nothing of the answer has been sent at that point.
3. The request ends inside the engine without a frame, its rows are forgotten, and the counters are read back as zero.
4. The same request line is admitted once more in mode 0, from the first token. Older copies of the conversation in RAM are not used, since they may have been read with FP16.

The client sees one start and one answer, that of the exact mode, after about the sum of both reading times. Its usage numbers still show the reuse of the first reading, and progress frames start again from the first token; the adapter ignores those below the last one. Prompts that wait keep their order. Clients admitted beside the repeated one run in mode 0 until all of them have ended; the next request is on FP16 again.

Bit 1 has no counters of its own. It rounds the inputs of dense rows to FP16: the activations above (150 at most) and values behind a normalization, whose range was not measured here.

`port/test_live276.cpp` runs the real scheduler against the host double through these cases. `../repeat.py` does it on eight cards with a build that has `-DOWN_LAB_FORCE276=1`: there `build/force276` lowers the limit for one admission. The normal build does not contain this switch.

Eight cards, 2026-12-28, engine `3a2c79a`, limit lowered on one card or on all ([repeat.txt](repeat.txt)). Every answer below equals that of mode 0, and the next prompt was on FP16 again with its usual answer:

| Prompt tokens | Mode 0 | Mode 31 | Out of range, read again |
| ---: | ---: | ---: | ---: |
| 2,050 | 2.6 s | 2.0 s | 4.6 s |
| 4,858 | 4.6 s | 3.6 s | 8.3 s |
| 11,644 | 8.0 s | 5.8 s | 13.8 s |
| 29,049 | 17.0 s | 12.2 s | 29.3 s |

An append, a prompt that waits, a client beside the repeated one and a conversation from RAM passed as well. In the first run two cases failed because of the test: a limit that the prompt did not reach, and an append that ran in ordinary tiles, where nothing travels as FP16.

A second set of cases on the same start covered cancellation, streaming, sampling and strict continuations. Without a lowered limit nothing has been out of range so far.

## Checks

- One card: all 2^32 FP32 patterns rounded as the processor's F16C does, all 2^16 back, the engine's three shapes.
- `port/test_wave275.cpp`: no unordered access with the FP16 planes for 2 to 16 slots. With one plane instead of two it finds 3,752.
- An independent model of the attention and expert visits: 276,736 ordering checks, none failed.
- Mode 0 of this build: 12 of 12 short-prompt lengths give the answers of the exact build with the same change for short prompts.
- Four users at once for 8 minutes in mode 31: 69 requests, 24 repeated texts, no difference between repeats, no error.

## Coding tasks with unit tests

Final build, 140 MBPP tasks behind other solved tasks, 4,581 to 7,206 prompt tokens, greedy (`../tasks.py`, [tasks.csv](tasks.csv)). Plain MBPP prompts are shorter than 1,281 tokens and never use these exchanges, hence the long prompts.

| Mode | Passed | First token |
| ---: | ---: | ---: |
| 0 | 120 of 140 | 4.93 s |
| 31 | 120 of 140 | 3.89 s |

The same 120 tasks pass in both modes. 125 answers are equal to the letter, the other 15 have the same verdict in both modes.

## Answers

Greedy continuations of 48 public Python files, up to 160 tokens each. Equal to mode 0: mode 1 33 of 48, mode 31 38 of 48. On the first 24: mode 6 20, mode 30 17. **This is a quick signal, not a quality result.** Margins on a forced history, long conversations with tool calls and a run of several hours are still open for modes 30 and 31.
