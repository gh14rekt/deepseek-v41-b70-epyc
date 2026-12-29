# Short fresh prompts in one span (`OWN_LAB_SHORT276`)

Part of the engine since release 276. Measured on a build of release 275 (`aea3bf3`) plus this change alone, called "this branch" below. It returns the same bits as release 275.

## The change

Release 275 reads a fresh prompt below 4,096 tokens as single blocks of 256 rows and uploads the host experts again for each block. The end of the prompt goes through verifier groups of 8 rows.

- A fresh prompt of 1,281 to 4,095 tokens now starts with one span of 5 to 15 blocks, provided no other request is running. The span shares the expert uploads. Idle conversations are parked first, as for longer prompts.
- A rest of 97 to 128 rows runs as one partial block, not as verifier groups. This also helps prompts of 500 to 1,024 tokens.
- The span uses the exact kernels that long additions already use.

## First token

Mean of three different prompts per length, greedy, one user, both engines on the same host on 2026-12-28.

| Prompt | Release 275 | This branch | Change |
|---:|---:|---:|---:|
| 300 | 1.09 s | 1.09 s | 0% |
| 500 | 2.03 s | 1.62 s | -20% |
| 760 | 2.52 s | 2.19 s | -13% |
| 1,024 | 2.87 s | 2.55 s | -11% |
| 1,300 | 3.82 s | 2.17 s | -43% |
| 1,536 | 4.71 s | 2.82 s | -40% |
| 2,048 | 5.26 s | 3.21 s | -39% |
| 2,700 | 5.58 s | 3.40 s | -39% |
| 3,400 | 6.38 s | 4.03 s | -37% |
| 4,095 | 6.92 s | 4.66 s | -33% |
| 4,096 | 3.48 s | 3.48 s | 0% |
| 4,352 | 3.64 s | 3.64 s | 0% |

A prompt of 4,095 tokens is still slower than one of 4,096, which gets a full span of 16 blocks.

Three prompts of 116K tokens took 64.7, 65.0 and 64.7 s on release 275 and 64.5, 64.6 and 64.5 s here. An earlier single 116K prompt took 64.5 s on release 275 and 69.1 s here. That engine start also had five blocks that took 1.25 to 1.78 s. The next start had none, so the slow result is attributed to the start, not to the change.

## Several users and returning conversations

One run per engine, `multi276.py` and `idle276.py`, 2026-12-28.

| Case | Release 275 | This branch |
|---|---:|---:|
| Fresh prompt of 1,280 tokens (old path) | 3.76 s | 3.49 s |
| Fresh prompt of 1,281 tokens (new path) | 3.49 s | 2.01 s |
| 1,959 tokens beside an idle conversation of 97K | 5.12 s | 3.42 s |
| 3,506 tokens beside an idle conversation of 97K | 6.72 s | 4.71 s |
| Return to the idle 97K conversation, three times | 1.15, 1.34, 1.02 s | 1.27, 1.46, 1.16 s |
| Four fresh prompts at once, mean | 15.3 s | 14.9 s |

- The new path needs the cards alone. With several requests at once the gain mostly disappears: the four prompts of the burst arrived in a different order on each engine, so only their mean is comparable, and one run does not show a difference.
- A returning long conversation waited 0.12 to 0.14 s longer in this run, because the short prompt parks it first.

## Equality

- Full boot comparison on the cards (`BOOT_CHECKS=full`): fresh prompts of 1,281, 1,537, 2,048, 2,305, 2,700, 3,329 and 4,095 rows give the same KV rows, state, logits and next token as the block path. The eight long additions and the partial blocks pass too, including three new ones after 128, 640 and 1,408 rows. The run was stopped by hand after that, during the `proof267` checks, so the later boot checks have not run in the full build. The short boot passes completely.
- All 42 measured answers (39 from `short276.py`, 3 from `long276.py`, up to 24 tokens each) equal those of release 275.
- All 41 answers of `multi276.py` and `idle276.py` (up to 700 tokens) equal those of release 275.
- The same text gives the same answer alone, in a burst of four and beside a writing conversation. A conversation continued over three turns gives the same answer as the whole text read fresh.
- `port/check262.sh` and `port/check250.sh` pass.

## Load

Two runs of `load276.py` on 2026-12-28, four users, prompts of 350 to 60,000 tokens, returning conversations and answers of up to 900 tokens in random order.

| Run | Requests | Short texts repeated | Different answers | Errors | Blocks above 1.2 s |
|---|---:|---:|---:|---:|---:|
| 36 minutes, all four users at once | 267 | 138 | 0 | 0 | 0 |
| 10 minutes, one request at a time | 76 | 27 | 0 | 0 (see below) | 0 |

With four users at once the new path ran only once, because it needs the cards alone. In the second run it ran 33 times. The 11 short texts that occur in both runs have the same answers in both. I stopped the engine by hand while the last requests of the second run were still open. The client therefore recorded three connection errors after the stop, which are not counted.

Still to do: a run of several hours, as in service.

## Engine stops on the same day

Release 275, without this change, stopped in its first two starts after a power loss and a host restart: a card waited for card 0 longer than the limit of about 0.9 s. Eight more starts in this test series (six of this branch, two of release 275) ran without a stop. The first of these eight had five blocks of 1.25 to 1.78 s, the later ones had none above 1.2 s. The cause is not known.

Files: [first-token.csv](first-token.csv), [multi-user.csv](multi-user.csv), [load.csv](load.csv), [short276.py](../../short276.py), [long276.py](../../long276.py), [multi276.py](../../multi276.py), [idle276.py](../../idle276.py), [load276.py](../../load276.py).
