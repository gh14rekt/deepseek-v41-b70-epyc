# Keeping a conversation across TP8 requests

This optional worker serves up to four owners in one process. It uses the 1214 UD-Q4_K_XL weights, a Q8_0 DSpark, 150 fixed experts in each of layers 22–39, residual DPAS prompt computation and FP32 exchange. A parked conversation can resume after another owner uses the fast prompt path. A long tool result can also use larger prompt tiles on a strict cache hit.

## What to measure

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

## Cold prompts during decode

A long uncached prompt can use wide prompt kernels only when the shared workspace is available. If a decoder is active, the worker now lets it finish and queues the cold prompt. Subsequent requests stay in arrival order behind it. Cancellations bypass this queue. The scheduler checks the lease again at admission. A compatible strict extension can still run alongside a decoder when no earlier request is waiting.

In a three-owner test, one decoder was already producing a 200-token answer. A new 16,431-token prompt waited 2.232 s, used the wide path and reached its first token in 18.613 s including the wait. The short request behind it took 19.393 s to reach its first token. The next turn of the longer prompt processed only 15 new rows in 0.164 s. These are individual observations on a loaded worker. Waiting for the wide path protects long prompts from falling back to small verifier batches, but it can increase latency for later short requests.

## Build and run

Use the [solo prerequisites and model preparation](SOLO.md). Run from the checkout root with a C++20 compiler and Python 3.10 or later. The template checks need an environment with the [adapter dependencies](live86/requirements.txt).

```bash
bash port/check-cpu.sh
bash port/check-solo.sh
bash port/check-live.sh
python3 -B port/live86/test_seam191.py
python3 -B port/live86/test_progress207.py
python3 port/profile.py --version 1214 /absolute/path/to/model-root
python3 port/solo.py 182 demo
SYCL_JOBS=16 bash port/compile-live.sh
```

The demo prepares a neutral bank and synthetic inputs. Prepare the checkout as the unprivileged user that will read it. Use the same mounts, GPU access, local CPU pinning and environment as [the isolated 182 run](SOLO.md#isolated-run), including `OWN_LIVE86=solo57`, `OWN_SPAN98=1` and `OWN_EXACT108=2`. Reserve a private writable output directory. In that runtime use the following command to start the worker with stdin and stdout connected to a protocol client.

```bash
python3 -B /src/port/solo.py 182 check --weights /weights
cd /src/engine
exec /src/build/bin/own_run_v41_198 - 4096 /out/ids.txt 526336 2>/out/worker.log
```

The process runs six fresh-prompt controls, the two extension comparisons and a displacement test before sending `@@READY`. The last test queues a cold prompt during decode, cancels the active request, verifies wide admission, displaces two owners, restores the shorter one first and compares the longer owner's state and 129,280 final logits with the uninterrupted control. Allow time for this step. On the reference machine, the worker took about 8 min 22 s from service start to readiness. Startup time depends on file and driver caches.

The live worker accepts ordinary requests, including the adapter's `D` frame. Do not send the offline benchmark's `S` frames. The frame fields are space-separated base-10 integers after the verb. Terminate each frame with a newline.

```text
D request_number capacity owner output_budget stop_count [stops...] input_count input_tokens...
C request_number
```

Use a unique positive request number, owners 0–3 and a capacity of 65536, 131072, 262144 or 524288 tokens including the answer budget. The pool is shared. A 524288-token lease is exclusive. It does not imply a validated 512K prompt measurement. Send the entire input on each turn. The worker reports actual reuse in `@@P`, generated tokens in `@@T` and completion in `@@END`. Use the adapter's held-token count only as a record of prior history. The worker decides whether it can reuse the state.

Keep the worker protocol and model logs private. Bind the [HTTP adapter](live86/server.py) to loopback, supply your own tokenizer helper and keys, and bind authenticated clients to owners on the server. These deployment-specific inputs are outside this repository.

## Optional progress

For the HTTP adapter, generate a fresh random 128-bit handle for each completion. Supply it as 32 lowercase hexadecimal characters in the `X-B70-Progress` header of the authenticated POST. While the completion is running, issue an authenticated `GET /v1/progress` with that same header and owner credential, without a query string. Keep the handle private. A missing, unknown or expired handle returns `{"phase":"idle"}`. Reusing an active handle on another request from that owner produces HTTP 409.

The response reports `preparing`, `queued`, `prefill` or `generating` while active. During prefill the adapter can include `done`, `total` and `reused`. The completed count includes the reused prefix. Divide `done` by `total` for progress and show an indeterminate indicator if the counters are absent. A client may miss the last update if generation starts between polls. The request entry disappears at completion or cancellation.

With the native protocol, look for `progress=1` on `@@READY` before using `D+` in place of `D`. Only opted-in requests receive `@@J request_number done` messages after a committed prompt slice. The worker limits intermediate updates to one per 250 ms, and sends the final count before generation. Ordinary `D` and `G` keep their existing output formats. The build without host parking does not advertise this extension.

## Limits and failure behaviour

- [Worker admission](../engine/planning/dsv41-fixtures/live184.hpp) reuses a prefix only for a strict extension by the same owner with a compatible lease. An edit, a different capacity, eviction or a process restart can require full prefill. The HTTP adapter keeps previously issued tool answers only while the matching history and rendering settings are unchanged.
- [Suffix scheduling](../engine/src/stage2/packet3/backend/suffix195.hpp) requires at least 4,096 held tokens and 512 new ones. It starts at a 256-row boundary, works in 128-row tiles and leaves the end for ordinary verification. Contention disables the remaining tiles.
- [Host storage](../engine/src/stage2/packet3/backend/park198.inc) is process-local. Its per-owner bound is 14 GiB and the [combined payload budget](../engine/planning/dsv41-fixtures/admit198.inc) is 32 GiB. Reserve additional RAM for model pages, metadata, runtime buffers and the OS. The budget covers saved state, not total process RSS. On pressure the scheduler drops older idle records first. The log reports evictions and missed snapshots. A failed transfer or corrupt guard stops the worker.
- For a machine without that RAM headroom, build with `PARK_HOST_KV=0 SYCL_JOBS=16 bash port/compile-live.sh` and use `own_run_v41_195`. This retains strict extensions and omits the host snapshots and their startup test. Displaced sessions can require full prefill.
