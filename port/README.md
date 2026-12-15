# TP8 offline worker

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

The [loopback adapter](live86/server.py) illustrates the separate multi-session protocol. It needs a compatible worker, a tokenizer helper, its libraries and local configuration including the model path and keys. The adapter is outside the single-request measurement path.
