# Drafts copied from the conversation

Part of release 277, off until `build/copy277` is written. The reference service has used `3 16 1` since 2026-12-29. A copy changes the draft only, so the answers stay those of the target model.

For one client the scheduler looks up the longest earlier occurrence of the last tokens in the prompt and the answer so far. When it is long enough, the seven tokens after it are checked by the target instead of the DSpark guesses, as a block of eight. The target checks them the same way, so a wrong copy costs time only.

Compiled with `-DOWN_LAB_COPY277=1`, nothing changes without it. `build/copy277` is read at the start of an answer: `<mode> <min> [<cache>]`.

| Mode | |
| ---: | --- |
| 0 or no file | off |
| 1 | only look up and count |
| 2 | a match of `min` tokens (4 to 256) replaces the draft step |
| 3 | as 2; a shorter match also replaces a draft of less than eight whose first two guesses are the copied tokens |

A third number, `1`, gives answers of 128 tokens or more behind short prompts the verifier cache of long conversations (`resume217`), for a client alone on the cards in lane zero. Without it that cache needs 4,096 kept positions. The setting in use is `3 16 1`.

A copy that keeps at most two tokens doubles the length needed next time (up to 64, never below `min`), a complete one halves it again (down to `min`). With several clients nothing is copied. The lookup takes 0.8 us a round on 8K tokens of history, 12 us on 128K and 38 us on 400K, and 20 ms once per answer on 400K (`lookup.cpp`, host only). `-DOWN_LAB_TRACE277=1` logs token numbers of every round: test builds with public text only.

## Speed

Eight cards, driver 26.35, `mode276` = 31, greedy, 2026-12-29, one start. Tokens per second after the first token.

`writing.py`, 13 tasks behind 5,000 tokens of other text, up to 450 tokens each, settings in turns:

| Task | off | `2 16` | `3 16` | `3 16` against off |
| --- | ---: | ---: | ---: | ---: |
| change a file, return all of it | 145.2 | 174.7 | 177.3 | +22% |
| JSON records | 159.4 | 165.0 | 168.4 | +6% |
| search/replace blocks | 161.5 | 165.8 | 168.8 | +5% |
| quote notes | 122.2 | 122.4 | 125.2 | +3% |
| new text and code | 95.6 | 95.2 | 95.4 | 0% |
| with reasoning | 92.6 | 92.1 | 91.1 | -2% |
| all | 121.8 | 126.5 | 127.4 | +5% |

`turns.py`, a file changed three times in one conversation, up to 700 tokens, two passes: 104.5 to 120.9, 110.5-111.5 to 136.0, 112.8-114.3 to 130.2-130.5 (+14% to +23%). `3 8` gives the same as `3 16`.

All answers of all settings were equal (13 tasks in 3 settings, 9 turns in 3).

Why not more: the draft is already good in repeated text. At matches of 40 tokens and more it keeps 6.2 of 8 tokens, the copy 7.7. Blocks end at eight tokens and a round of eight takes about 40 ms, so 200 tokens a second is the limit. Blocks of 16 or more for long copies would be the next step; they need new row shapes in the target step.

The width rule of the draft was replayed on the same rounds (`mode 1`): choosing the width by expected tokens per time gives 1 to 2%, a perfect choice 6%. Not changed.

## Driver 26.44

The same engine in a second image: NEO 26.44.40734.8, IGC 2.43.9, gmmlib 22.10.2 against NEO 26.35.39758.10, IGC 2.41.5, gmmlib 22.10.0. The Level Zero loader (1.32.0), the kernel driver and the firmware are the same. Copies off.

| | 26.35 | 26.44, start 1 | 26.44, start 2 |
| --- | ---: | ---: | ---: |
| first token, 2K | 2.041 s | 2.041 s | 2.054 s |
| first token, 12K | 5.877 s | 5.889 s | 5.945 s |
| first token, 29K | 12.194 s | 12.365 s | 12.522 s |
| first token, 116K | 46.140 s | 46.845 s | 47.359 s |
| writing, short prompts | 83.9 | 78.8 (-6%) | 80.0 (-5%) |
| writing, 5K prompts | 121.4 | | 109.4 (-10%) |

Every block width is slower on 26.44 (eight rows 47.1 against 42.7 ms). Starts passed, answers were equal (16 of 16 and 13 of 13 on both starts, 13 of 13 on 5K prompts), no card reset was logged. The runs were short, so this says nothing about the reset reports of 26.44. No reason to update.

## Verifier cache behind short prompts

`accept.py short`, 300 greedy tokens per answer, one coding and one prose task per size. Tokens per second after the first token; the first token did not change.

| Prompt | off | `0 16 1` | `3 16 1` |
| ---: | ---: | ---: | ---: |
| 18 | 78.3 | 112.1 | 112.1 |
| 257 | 75.9 | 107.9 | 107.4 |
| 689 | 77.0 | 109.0 | 108.2 |
| 1,265 | 74.8 | 103.9 | 104.4 |
| 2,435 | 75.5 | 105.8 | 106.0 |
| 3,695 | 75.6 | 106.7 | 106.8 |
| 5,819 (had it before) | 101.0 | 100.6 | 100.9 |

That is 38 to 43% more, with equal answers. The first run on the cards stopped the engine with `162 widths`: the checks of the borrowed verifier counted only rounds from 4,096 positions on. Rounds below keep the ordinary index lists and are now counted too (`Token159::below`).

## Acceptance

`accept.py`, build of `92190b4`, driver 26.35, one start, 2026-12-29:

| Part | Result |
| --- | --- |
| `short` | 42 answers equal in three settings; the cache taken where expected |
| `tools` | 8 greedy file edits equal without copies, with them, streamed and through the sampler; 119.1 to 181.5 tok/s. At temperature 0.7 all 16 edits apply with copies, all 16 without |
| `many` | three clients at once answer as alone, also after clients that left |
| `long` | two passages of 30 entries, cold and in three later turns: all exact at 145K and 387K tokens; 102.5-105.3 to 202.3-203.5 and 76.8-82.9 to 144.6-146.9 tok/s |
| `soak` | 15 minutes and, with the exact answers as reference, 3 more: 170 requests in the first run, 34 clients left early, no error; differences explained below |

The 15 minutes of `soak` first reported five differences, all the same edit beside other clients. The cause is `mode276`, not the copies: a fresh prompt is read in spans with FP16 exchanges when its client is alone, and in ordinary tiles without them beside others. The rounded dense kernels (bit 1) are not limited to spans. With copies and cache off mode 31 gives the same two answers; in mode 0 all six cases (alone, beside readers, beside writers, copies off and on) are equal. The five answers are those of mode 0. `soak` now takes the answers of mode 0 first and accepts them beside other clients. A third wording from the dense kernels alone would be reported as a difference; none came up. An independent review found the same cause, compared the 273 engine files with the build, and replayed 194,432 verifier rounds on the CPU. Its two findings in `accept.py` (`soak` ignored whether an edit applies, the counter of copies also added `kept_copied`) are fixed after these runs; the corrected script has run only against a stand-in server, good and with planted faults.

## Limits

The cache and the copies need a client alone in lane zero with no parked neighbours on the cards. After several clients the first short prompt may land in another lane and gets neither: seen once at the opening, 43 tokens a second. A prompt of 4,096 tokens or more, or one that clears the cards, brings it back.

## Not done

A short prompt that moves parked conversations off the cards first. Blocks above eight tokens for long copies. Copies for several clients at once.
