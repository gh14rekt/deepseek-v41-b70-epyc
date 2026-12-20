# TP8 offline worker

For the latest single-request benchmark, start with [the 165–182 guide](SOLO.md) and [measured results](evidence/solo182/README.md). These profiles use their own build command, bank and runtime options.

## Earlier comparisons

The compiler flags in [compile114.sh](compile114.sh) match the 1214 residual DPAS comparison. The [environment example](tp8.env.example) is for a container with eight B70 render devices in a shared Level Zero context. Select eight worker CPUs and a coordinator on distinct physical cores near the GPUs. Set OWN_TP_PIN in a local copy of the environment file. Use a container environment file parser because the affinity value contains a semicolon.

Mount this checkout read-only at `/src`, the verified model root read-only at `/weights`, and private writable output and compiler cache directories at `/out` and `/neo`. Run from `/src/engine`. Keep output private because it may contain logits and tokens.

The fixed bank file `build/bank23.tsv` contains one row per layer from 22 through 39. Each starts with the layer number followed by 144 distinct expert indices from 0 through 383. For a neutral starting placement use the following command. The measured placement used a workload-specific selection, so timings can differ.

```bash
mkdir -p build
python3 -c 'for layer in range(22,40): print(layer,*range(144))' > build/bank23.tsv
```

Provide your own whitespace-separated input token numbers in `build/input.txt`. With the environment configured, the lab worker command inside the container is

```bash
/src/build/bin/own_run_v41 - 4096 /out/ids.txt 526336
```

Wait for `@@READY` on standard output. The last command argument is the aggregate pool with guard space. A benchmark request uses a single 131072-token lease. Send one line on stdin using the format below, with the input count followed by exactly that many integers. Use a multiple of 4096 for this profile.

```text
S <request> 131072 0 <output-budget> 0 <input-count> <tokens...>
```

The [lab selector](../engine/src/stage2/packet3/backend/modes108.inc) accepts request numbers 19, 29, 39 and 49 for FP32 exchange, or 14, 24, 34 and 44 for FP16. These are control values in the experimental binary. Wait for the matching `@@END` before submitting another request. Discard warmups, time through the first `@@T` separately and check output quality against a reference.

For interactive use, follow the [live worker guide](LIVE.md). The default live build is profile 250 with elastic leases, optional sampling, shared prompt extensions and an updated [HTTP adapter](live86/server.py). It has a separate protocol and startup checks. The offline profiles below remain available for paired comparisons.

## STEVE-120 transport comparison

Build with `bash port/compile120.sh`. With icpx 2026.1, the optional `SYCL_JOBS=16 bash port/compile120.sh` uses the experimental parallel device link option. The reference build used the default serial device link. The parallel option acts on independent kernel images during the build. It does not set the number of GPU workers.

Use the same environment and input format as above. Start the new binary with the following command.

```bash
/src/build/bin/own_run_v41_120 - 4096 /out/ids.txt 526336
```

Submit these five requests in order, waiting for each to finish. Use the same input for all four measured requests.

| Request | Input / output tokens | FP32 exchange path |
|---|---|---|
| 10 | 4096 / 96 | Warmup with both copy paths and paired shared Q8 |
| 20 | 16384 / 4096 | Rotation control |
| 30 | 16384 / 4096 | Copy engine at X3 |
| 40 | 16384 / 4096 | Copy engine at X3 and X4 |
| 50 | 16384 / 4096 | Both copy paths plus paired shared Q8 gate and up |

Copy paths operate on the first 15 slots of each 16-slot span at layers 15 through 39. The final slot retains the original exchange. Setup time for peer checks, command lists and events belongs in time to first token. Reject runs with missing coverage or mismatched output. This diagnostic binary expects the fixed sequence above.

## STEVE-130 combined comparison

Run `SYCL_JOBS=16 bash port/compile130.sh` from the repository root. The script sets both experimental flags together. The Engram dispatch in this build requires the draft comparison worker. Use the same model tables, bank, environment and stdin protocol as above.

```bash
/src/build/bin/own_run_v41_130 - 4096 /out/ids.txt 526336
```

Submit the three requests in order in one worker. These numbers select paths inside the diagnostic binary. Wait for the end of each response before sending the next one.

| Request | Input / output tokens | Prompt Engram KV | Verified DSpark proposals |
|---|---|---|---|
| 10 | 4096 / 96 | X8R2L, chunk 32 | 3 for warmup |
| 20 | 16384 / 4096 | G8 | 5 or 7 |
| 30 | 16384 / 4096 | X8R2L, chunk 32 | 3, 5 or 7 |

Use the same input for both timed requests. Keep the STEVE-120 X3 and X4 copy paths and paired shared Q8 enabled in both. The Engram kernel operates on full 256-token blocks of the Q8 projection at layers 1 and 14. Check 64 calls per layer on every rank for each timed request.

The [width selector](../engine/src/stage2/packet3/backend/gate88.hpp) keeps seven-proposal rounds intact. For a five-proposal round it can verify three when all four initial scores are valid and at least one falls below 0.5. The verifier also processes an anchor, so these choices correspond to four, six or eight rows. Draft generation stays the same.

Measure from submission to first token and from first to last token separately. Check the full generated sequence and final prompt logits for equality. The number of rounds and the token boundaries can change with verification width. Keep raw tokens, logits and traces local.
