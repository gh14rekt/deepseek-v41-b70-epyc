# Keeping a conversation across TP8 requests

The live worker serves up to four owners in one process. It uses the 1214 UD-Q4_K_XL weights, a Q8_0 DSpark, 150 fixed experts in each of layers 22–39, residual DPAS prompt computation and FP32 exchange. Each owner can resume one conversation. Profile **262** is the default live build. It adds the [changes below](#profile-262) to profile 250. For isolated prompt comparisons use the [offline profiles](SOLO.md).

## What to measure

Measure time from request submission to first token, including time queued. For a tool call, record how many rows the worker actually reused and how many it had to process. While another owner decodes, measure the gaps between visible frames in that stream too.

On the reference TP8 machine, extending a 16K prefix by 4,097 tokens took 9.245 s solo and 18.078 s beside a decoder. In the mixed case the other stream's p95 gap was 0.670 s and its largest gap was 1.008 s. The [profile 250 results](evidence/live250/README.md) include controls, a growth test beyond 256K and measurement limitations.

## Release 277

Releases 276 and 277 still run profile 262. `bash port/compile-live.sh` compiles both sets of changes in. Two small files in `build/` of the running checkout switch them on. Without the files prompts are read with the exact kernels and nothing is copied.

| File | Content | Effect | Changes answers |
| --- | --- | --- | --- |
| `build/mode276` | `31` | Prompts are read with rounded XMX kernels and FP16 exchanges between the cards | It can |
| `build/copy277` | `3 16 1` | Drafts copied from the conversation, and the larger verifier cache for answers to short prompts | No |

Write them after `@@READY`, so that the start checks run on the exact kernels, and make them readable for the user of the worker:

```bash
echo 31 > build/mode276
echo "3 16 1" > build/copy277
chmod 444 build/mode276 build/copy277
```

Remove them before the next start. The worker reads `mode276` at every admission. It refuses a request that would change the mode while another one is running, so change the file only on an idle worker. `copy277` counts from the next answer on. The numbers are explained on the pages for [`mode276`](approx276/exchanges/README.md) and [`copy277`](copy277/README.md).

- **When they work.** The FP16 exchanges, the copies and the cache need a request that has the cards to itself. The rounded dense kernels run in every prompt block of more than 16 tokens, also beside other users. So the same prompt can get one wording alone and another beside others. Writing never uses `mode276`.
- **Out of range.** If a value in an exchange does not fit into FP16, nothing of that answer reaches the client. The engine reads the prompt again with the exact kernels, which takes about as long as both readings together. This has not happened yet without a limit lowered on purpose. The dense kernels have no such check. Their largest input in a test was 116, and FP16 ends at 65,504.
- **Known gap.** After several users a short prompt can land beside parked conversations and then gets neither the cache nor the copies, until a prompt of 4,096 or more tokens clears the cards.
- **Checks.** The short start and the [acceptance run](copy277/README.md#acceptance) passed on the reference machine. The complete boot comparison of 277 has not run. For the short prompts of 276 it ran up to the checks of release 267 and found no difference.

**The exact variant** is the branch [`exact`](https://github.com/gh14rekt/deepseek-v41-b70-epyc/tree/exact): release 275, without any of this code.

Release 276 also reads fresh prompts of 1,281 to 4,095 tokens in one short span. This is always on, returns the same bits as before and brings the first token 33 to 43% sooner. [Measurements](evidence/short276/README.md).

## Release 275

Release 275 still runs profile 262. It adds to release 274:

- **Overlapped expert exchanges.** In layers 3 to 19 without 8 and 14, whose experts all stay on the cards, one exchange carries the mid-step data of a block and the finished output of the block before it. Groups of 2 to 16 blocks use it, in fresh prompts and in long additions. The code is [wave275.inc](../engine/src/stage2/packet3/backend/wave275.inc).
- **Tool calls only from answers the model ended.** The adapter delivers no call when the token limit or a stop string of the client cut the answer. Its reader also needs far less memory for long arguments.
- **Refusals before any move.** A request that does not fit into the shared context pool is refused before the scheduler parks or restores a conversation.
- **Engram copies are tracked** from their submission and finished before their memory is freed.
- **The chat template in the repository** is now the one that has been served since profile 260.

After a cancelled long addition the owner stays busy until the running group of blocks ends, up to 8 s in the test.

On long prompts the first token came 5 to 6.5% sooner than on release 274. [Measurements](evidence/live275/README.md).

## Release 274

Release 274 still runs profile 262. It adds to release 273:

- **Engram rows from pinned memory.** The rows of a prompt block sit in host memory that all cards of the context can read directly, and go out on the copy queue while layer 0 runs. Layer 1 waits for them behind a barrier. The code is [pinned274.hpp](../engine/src/stage2/packet3/backend/pinned274.hpp).
- **Cut answers stay text.** The adapter reads tool calls in a loose format only from an answer that ended by itself.

Text that can be read as a tool call in more than one way is not proven to give the call the model meant. The tests show that a call written by the adapter's own template is read back unchanged.

On long prompts the first token came about 3% sooner than on release 273. [Measurements](evidence/live274/README.md).

## Release 273

Release 273 still runs profile 262. It adds to release 272:

- **`OWN_CARDS`, the card of every tile.** The driver lists cards by PCI address, so a card in another slot renumbers the tiles. The [pairwise copy order](../engine/src/stage2/packet3/backend/order265.hpp) expects tiles 0 and 1, 3 and 4, and 5 and 6 to share an adapter or root port. Set `OWN_CARDS` to the eight PCI bus numbers in tile order, in hexadecimal and separated by spaces. The engine refuses a missing, repeated or extra card. Without the variable it keeps the driver's order. After any change to the slots, read the `tile N -> card` lines in the worker log. The code is [cards273.hpp](../engine/src/stage2/packet3/backend/cards273.hpp).
- **A faster start of a block.** One launch computes the embeddings of 256 tokens, and a small crew of host threads copies the Engram rows.
- **Tool calls read by their grammar.** The [adapter](live86/server.py) used to end a text argument at the first closing tag inside it. Now a value ends where the rest of the answer still reads as a tool-call block. A block that was cut off returns no call. [Tests](live86/test_calls273.py).

On long prompts the first token came 17 to 18% sooner than on release 272. [Measurements](evidence/live273/README.md).

## Release 272

Release 272 still runs profile 262. It adds one change to release 271:

- **A faster end of a fresh prompt.** The engine reads prompts of 4,096 and more tokens in blocks of 256. The 1 to 255 tokens after the last whole block run as one or two launches of up to 128 tokens. Their experts still went through the oldest kernel, one token and expert at a time. Launches of 3 and more tokens now use the grouped kernel that additions use, with the same results. The condition is `grouped272` in [extend195.inc](../engine/src/stage2/packet3/backend/extend195.inc).

With old and new kernels in one build, this last part took 45% less time and the first token of prompts of 4.4K to 7K tokens came 6.3% sooner. [Measurements](evidence/live272/README.md).

## Release 271

Releases count the whole package, profiles describe the engine settings. Release 271 still runs profile 262. Release 270 was a test version and is part of it. It changes three kernels of release 269, all with the same results as before:

- **Stream mix for 64 and more tokens.** [mix271.hpp](../engine/src/stage2/packet3/kernels/mix271.hpp) forms the dot products in fixed point on the systolic arrays and bounds the error. Where the bound does not settle the final float, it computes the reference sum. The partial sums differ from the old form, the 25 floats per token that the engine uses do not.
- **Experts of prompt tiles.** `Wide` in [dpas42.hpp](../engine/src/stage2/packet3/kernels/dpas42.hpp) now decodes the weights into the packed operand and spreads large groups over the launch.
- **Small groups of experts.** The kernel of release 268 prefetches its rows and reads them in a better order.

With old and new kernels in one build, the first token came 0.6 to 1.3% sooner and writing did not change. [Measurements](evidence/live271/README.md).

**Host setting:** set `kernel.numa_balancing = 0` when the container may use the memory of both processors. Otherwise Linux keeps moving the engine's pages between them. With it off, fresh prompts of about 16K tokens were read about 1% faster, in 8 of 8 paired runs on the reference machine ([readings](evidence/live271/numa.csv)).

## Release 269

Release 269 still runs profile 262. It adds one change to release 268:

- **Two faster kernels for dense rows.** Projections in Q8_0 that run as a launch of their own use the kernels in [dense269.hpp](../engine/src/stage2/packet3/kernels/dense269.hpp): one for launches of 17 to 256 tokens, one for launches of 4 to 8 tokens on matrices of 5,120 or 8,192 columns. They return the same bits as the old forms. Those stay in place for other shapes and for rows that share a launch with other work.

With old and new kernels in one build, the first token of a fresh 29K prompt came 6.7% sooner, after an addition of 3.9K tokens 7.6% sooner, and writing was 1.8% faster. [Measurements](evidence/live269/README.md).

`-DOWN_LAB_SHADOW269=1` makes a lab build that runs the old form too and stops at the first different output word.

## Release 268

Release 268 still runs profile 262. It adds one change to release 267:

- **A faster kernel for small groups of experts.** Writing and additions to a conversation compute their experts with an [ESIMD kernel](../engine/src/stage2/packet3/kernels/routed268.hpp). It returns the same bits as the old one, which stays in place for shapes the new one does not cover. Fresh prompts mostly use the XMX kernel and do not change.

With both kernels in one build, writing rose from 81.5 to 96.1 tok/s and the first token after an addition of 3.9K tokens came after 6.03 s instead of 7.74 s. [Measurements](evidence/live268/README.md).

`-DOWN_LAB_SHADOW268=1` makes a lab build that runs the old kernel too and stops at the first different output word. It needs about an hour to start.

## Release 267

Release 267 still runs profile 262. It adds one change to release 266:

- **One tile for the lead-in.** Native tiles start at multiples of 128 rows. An append rarely does, and its first rows used to go through the verifier eight at a time. From the first multiple of eight a [single tile](../engine/src/stage2/packet3/backend/extend195.inc) now covers them. It always runs all 40 layers and leaves the same logits, KV rows and draft state.

It runs once per request, and only if the request is alone, holds at least 4,096 rows, has 24 or more such rows and a native tile follows them. Otherwise the append runs as in release 266. `HEAD_ROWS` sets the shortest lead-in at build time, as a multiple of 8.

In 29 paired turns at about 320K rows of context the first token came after 1.70 s instead of 2.06 s on average, with the same answers. [Measurements](evidence/live267/README.md).

## Release 266

Release 266 runs profile 262 with these changes since release 263:

- **Groups of 16 prompt rows.** In prompt tiles the [XMX expert kernel](../engine/src/stage2/packet3/kernels/dpas42.hpp) unpacks a block of weights once for up to 16 rows and splits each row once. The arithmetic is unchanged. `OWN_DP42`, which covered only the gate and up projections, is retired and refused.
- **Pairwise copy rounds.** The cards visit their peers in the [order](../engine/src/stage2/packet3/backend/order265.hpp) 3, 7, 6, 1, 2, 5, 4, combined with the card number by exclusive or. In every round the cards form pairs. On the reference board this avoids copies that share a PCIe root port. Bytes and destinations stay the same. Another board may prefer another order, and only speed depends on it.
- **Shelf moves at admission.** See the conversation shelf below.
- **min-p sampling.** See [requests and sampling](#requests-and-sampling).

Fresh prompts of 29K to 310K tokens were read at 1,306 tok/s, up from 1,112. Appends of 306 to 30,002 tokens reached the first token 0 to 6% sooner. Decode speed did not change noticeably. All 47 answers matched release 263. [Measurements](evidence/live266/README.md).

## Profile 262

- **Conversation shelf.** A conversation that loses its owner slot can stay in host RAM and return bit for bit, in any slot. The pool takes 96 GiB of pinned memory at start. Set another whole number of GiB with `SHELF_GIB` at build time. The adapter keeps a conversation only when a trusted gateway sends `X-B70-Space`, a workspace number of 15 lowercase hexadecimal characters. A prompt never finds a conversation of another workspace. Without the header nothing is shelved. The shelf changes only when a request is admitted: one that is refused or cancelled while it waits leaves every conversation where it was.
- **Shared index scoring.** In native tiles each card scores an eighth of the rows and the cards exchange the lists.
- **A free pool for a sole request.** Idle neighbours move to host RAM, so the only active request gets the larger verifier cache.
- **Exact wide appends.** A sole request with at least 4,096 held rows reads a long append in spans of up to 4,096 rows. They use the arithmetic of native tiles, so logits and state stay identical.
- **A correction.** For fresh prompts of 16,640 to 18,431 tokens profile 250 let the last span overwrite some index selection marks. Profile 262 restores them. Logits of such prompts can therefore differ slightly from profile 250.

On the reference machine appends reached their first token 17 to 33% sooner than in the release before spans. Decode speed did not change. Most large fresh prompts took 1 to 2% longer, for a reason not yet known. These are observations on one machine.

## Build and run

Use the [solo prerequisites and model preparation](SOLO.md) with all nine matching model shards, DSpark and the Engram preparation table. Verify the [weight manifest](manifest1214.json). Run from the checkout root as the unprivileged user that will read the generated files. Use Python 3.10 or later with the [adapter dependencies](live86/requirements.txt) installed in a virtual environment. Host tests use a C++20 compiler and synthetic inputs. The GPU build requires oneAPI with Battlemage support.

```bash
bash port/check-cpu.sh
bash port/check-solo.sh
bash port/check-live.sh
python3 -B -m unittest discover -s port/live86 -p 'test_*.py'
python3 port/profile.py --version 1214 /absolute/path/to/model-root
python3 port/solo.py 182 demo
python3 port/solo.py 182 check
SYCL_JOBS=16 bash port/compile-live.sh
```

The demo prepares a neutral expert bank and synthetic inputs. The number 182 here selects compatible input files. The [live compiler](compile-live.sh) produces `build/bin/own_run_v41_262` with a 0.45 draft cutoff, attention mask 1 and verifier mask 3276. Lower `SYCL_JOBS` to reduce peak build memory, or omit it to use the compiler default. Valid explicit values are 1–32.

Follow the [isolated runtime setup](SOLO.md#isolated-run) through step 3. Use [the complete environment file](solo177.env.example) with `OWN_TP_PIN` set for your CPU topology. Keep `OWN_LAB_1214=1`, `OWN_MODES108=1214`, `OWN_LIVE86=solo57`, `OWN_CACHE93=lab`, `OWN_SPAN98=1` and `OWN_EXACT108=2`. Mount the prepared checkout at `/src` and the model at `/weights` read-only. Reserve private writable storage for `/out`, `/tmp` and the driver cache. Check the [RAM budget](#limits-and-failure-behaviour) before starting. The reference host has 512 GiB of RAM.

In that runtime, connect stdin and stdout to a trusted protocol client. Start the live executable directly. The final argument selects the pooled layout. The worker derives its 524,288-token context limit from that layout.

```bash
python3 -B /src/port/solo.py 182 check --weights /weights
cd /src/engine
exec /src/build/bin/own_run_v41_262 - 4096 /out/ids.txt 526336 2>/out/worker.log
```

Wait for `@@READY`. If the worker exits before that, inspect the private log for the first failed check.

Profile 262 has two kinds of start:

| Build | Checks before `@@READY` | Use |
| --- | --- | --- |
| `bash port/compile-live.sh` | One comparison per important path: a fresh prompt, native tiles against spans, a shared tile beside a decoder, the sampled verifier, the shelf and a move between slots. About 4 minutes on the reference machine | Every normal start |
| `BOOT_CHECKS=full bash port/compile-live.sh` | Every shape, timing gate and promotion. Took about 40 minutes on the reference machine | Once per new release, driver, kernel or card |

The full build is `build/bin/own_run_v41_262_full`. The short start does not choose settings. It uses the ones that the full checks confirmed on the reference machine, and any mismatch stops it. Run the full build first on your own hardware. On the reference machine the short start reached `@@READY` in 233 s. All 47 requests of our benchmark then returned the same answers as the fully checked build, and median time to first token and decode rate were within 1%. Profiles 195 to 250 always run their complete checks.

## Requests and sampling

Send newline-terminated, space-separated frames. Use decimal integers except for the sampling parameters. In the grammar below, replace `body` with the fields on the first line. Only the remaining lines are wire commands.

```text
body = capacity owner output_budget stop_count [stops...] input_count input_tokens...
D  request_number body
D+ request_number body
D! request_number required_held_rows body
S  request_number temperature top_p body
S+ request_number temperature top_p body
S! request_number temperature top_p required_held_rows body
N  request_number temperature top_p min_p body
N+ request_number temperature top_p min_p body
N! request_number temperature top_p min_p required_held_rows body
C  request_number
```

- Use unique positive request numbers and owners 0–3. Supply the entire input on every turn. Choose 65,536, 131,072, 262,144 or 524,288 as the combined input and output budget. Allow at least one output token.
- `D` uses greedy selection. On profiles 250 and 262, `S` samples from the global distribution with temperature in (0, 2] and top-p in (0, 1]. `N` adds min-p in (0, 1]: it keeps only tokens whose probability, after temperature, is at least that share of the most likely token's. With top-p, the shorter of the two lists counts. Send `N` only to a worker that announces `minp=1` on `@@READY`. The offline benchmark assigns a different meaning to `S`. Keep the two clients separate.
- A `+` asks for progress. A `!` requires an exact resident continuation with the specified held row count and an idle worker. Failure returns `continuation_unavailable` without starting a cold prefill. The final emitted token is evaluated again on extension. Use the committed held count, which excludes that token.
- `C` cancels a queued or active request. The worker reports actual prefix reuse in `@@P`, generated tokens in `@@T` and completion in `@@END`. Wait for the terminal frame before reusing the owner.

### HTTP adapter

Keep the worker protocol, model logs and credentials private. Run the [adapter](live86/server.py) on loopback with `--config` pointing to a private JSON file. Supply `gguf` (first shard), `tokhelper`, `libdir` and `keys`. Choose a worker connection via `--worker-cmd`, `--worker-unix` or `--worker-fifo`. The latter two require a private directory with mode 0700. The keys file must be private (mode 0600) with a `keys` array of entries carrying an integer `owner` and a distinct random `key` of at least 16 characters. Authorize each owner on the server. Provide your own tokenizer helper, its libraries and credentials.

For profiles 250 and 262 set `"sampling231": true` in the local adapter config to enable sampling. Verify the advertised settings at `/v1/models` after readiness. An absent or zero `temperature` keeps greedy selection. Positive values must be normal binary32 numbers. `top_p` defaults to 1. `min_p` defaults to 0, which switches it off; a worker without it refuses a positive value. The adapter ignores `seed` and `top_k`. Leave sampling disabled with older workers.

A successful chat completion may advertise `X-B70-Continuation: 1`. For a retry that is useful only on a strict hit, send `X-B70-Require-Continuation: 1`. Handle a refused continuation explicitly. The adapter checks whether a prepared prompt still belongs to the current session when its turn arrives, and preserves a previous valid answer when a queued request is cancelled before admission.

## Optional progress

For the HTTP adapter, generate a fresh random 128-bit handle for each completion. Supply it as 32 lowercase hexadecimal characters in the `X-B70-Progress` header of the authenticated POST. While the completion is running, issue an authenticated `GET /v1/progress` with that same header and owner credential, without a query string. Keep the handle private. A missing, unknown or expired handle returns `{"phase":"idle"}`. Reusing an active handle on another request from that owner produces HTTP 409.

The response reports `preparing`, `queued`, `prefill` or `generating` while active. During prefill the adapter can include `done`, `total` and `reused`. The completed count includes the reused prefix. Divide `done` by `total` for progress and show an indeterminate indicator if the counters are absent. A client may miss the last update if generation starts between polls. The request entry disappears at completion or cancellation.

With the native protocol, look for `progress=1` on `@@READY` before using `D+` or `S+`. Opted-in requests receive `@@J request_number done` after committed prompt slices. The worker limits intermediate updates to one per 250 ms and sends the final count before generation.

## Cold prompts during decode

A cold prompt using wide kernels needs the shared workspace. The scheduler queues it until the active decoders finish. A capacity waiter can proceed sooner, as soon as the active leases leave enough space. Pending clients reserve no GPU pages. The worker rechecks each request at admission. Later requests wait in arrival order, and cancellation bypasses the queue. The worker queue holds four pending frames. Overflow returns `busy`.

For an eligible extension with no earlier waiter, profiles 250 and 262 can run a prompt tile alongside active decoding. After a contended tile the scheduler gives the other streams matching decode time before another tile, up to two seconds of accumulated debt. This limit applies to scheduling credit. It sets no bound on a single pause. A solo request incurs no such delay.

## Limits and failure behaviour

- [Worker admission](../engine/planning/dsv41-fixtures/live184.hpp) reuses the saved prefix only for a strict extension by the same owner with a compatible lease. An edit, a change in declared capacity, eviction or a process restart can require full prefill. Cancelling a queued request leaves the previous state intact. Interrupting an active prefill discards the incomplete prefix.
- [Elastic leases](../engine/src/stage2/packet3/backend/shape184.hpp) let two 512K clients share the pool when both fit in 262,144 tokens each. An eligible solo request just above that boundary can reserve 263,168 tokens. Both input and promised output count. Growth can promote a validated prefix to the whole pool, otherwise a rebuild may be needed. Two full 512K histories cannot reside together.
- [Suffix scheduling](../engine/src/stage2/packet3/backend/suffix195.hpp) checks the prefix, alignment, available rows and startup results. It can use 128- or 256-row visits, short windows below 4,096 held tokens and eligible tail tiles of 96, 104, 112 or 120 rows. The verifier handles remaining rows and the output decision.
- [Host snapshots](../engine/src/stage2/packet3/backend/park198.inc) are process-local. Allow up to 14 GiB per owner and [56 GiB in total](../engine/planning/dsv41-fixtures/admit198.inc) for saved payloads. Storage grows on demand. Reserve additional RAM for model pages, the expert bank, pinned and temporary buffers, metadata and the OS. Profile 262 replaces this budget with its shelf pool. Under pressure the scheduler can evict idle records. A failed transfer or corrupt guard stops the worker.
- For an earlier control, use `LIVE_PROFILE=250`, `LIVE_PROFILE=198` (host parking with a 32 GiB combined budget) or `LIVE_PROFILE=195` (no host parking) before `bash port/compile-live.sh`. Launch the matching `own_run_v41_250`, `own_run_v41_198` or `own_run_v41_195`. The old explicit selector `PARK_HOST_KV=1` or `0` still selects 198 or 195 respectively. Use only one selector. The last two lack profile 250 sampling and elastic leases.

## Earlier measurements with the 198 worker

The following example used synthetic conversations on a loaded eight-card worker with a warm driver cache. All four owners received their expected response on the initial request and on ten continuations in total. The first three requests illustrate the cost of switching owners.

| Request | Input tokens | Rows reused | New rows | Seconds to first token |
| --- | ---: | ---: | ---: | ---: |
| A starts | 47,629 | 0 | 47,629 | 43.399 |
| B starts and displaces A | 23,917 | 0 | 23,917 | 24.294 |
| A continues | 47,646 | 47,631 | 15 | 0.916 |

B spent 944 ms saving A, including 708 ms allocating host storage. A spent 688 ms restoring its state. The held prefix includes committed output. The pending last token is evaluated again. These measurements include different amounts of new work. They describe one sequence of requests and cannot estimate a general throughput gain.

Two separate startup comparisons timed only the worker's prefill loop through the first generated token of an extension. Each used the same deterministic input in both arms, with another owner parked. The two shapes used opposite orders.

| Held prefix | New rows | Order | Original path (s) | Tiled path (s) | Time saved |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4,097 | 1,540 | Original first | 18.120 | 13.774 | 24.0% |
| 16,384 | 3,072 | Tiled first | 37.045 | 26.674 | 28.0% |

These are single comparisons. The tests check final logits, history, rings, pending state, draft proposals and continuation against the original path. Both comparisons must pass parity and save more than 10% for the worker to enable tiling. This result applies to eligible prompt extensions. It does not measure decode speed.

In a three-owner test, one decoder was already producing a 200-token answer. A new 16,431-token prompt waited 2.232 s, used the wide path and reached its first token in 18.613 s including the wait. The short request behind it took 19.393 s to reach its first token. The next turn of the longer prompt processed only 15 new rows in 0.164 s. These are individual observations on a loaded worker. Waiting for the wide path protects long prompts from falling back to small verifier batches, but it can increase latency for later short requests.
