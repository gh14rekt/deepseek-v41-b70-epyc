# Where the engine source comes from

`engine/` is a copy of the lab's build **tp135**: commit `702af143ee28715c3f1b9c3144f1325db637b0e4` of
[steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab), made 2026-11-17. It is
taken from `experiments/own-xpu-runtime/engine/`. Every file in `engine/` is byte-for-byte the same as in that
commit. That is the source of the engine binary that served this model on the reference host (sha256 of that
binary: `492fd68312f4f168efb7c4c0a8d21bda6f4430cde8bcb88e57c78d701a18a87b`).

The lab's engine folder also holds other models' work. Only what this model uses is copied here:

- `planning/dsv41-fixtures/` contains:
  - the program `own_run_v41.cpp`,
  - the CPU reference runner `cpu_run_v41.cpp`, which was checked against llama.cpp on the real weights,
  - the CPU decoders and their tests,
  - `data/`, holding the tensor directory and the shard table.
- `src/stage2/`: the 32 headers that `own_run_v41.cpp` includes. That means:
  - the SYCL backend, in `packet3/backend/`,
  - the kernels, in `packet3/kernels/`,
  - the model and step plans.

  This list was found by following every `#include "..."` from the program, the tests and the benches.
- `tools/bench/`: the kernel benches. Each one checks a kernel bit for bit against the production form and times
  it. Some need Intel PTI (`pti/pti_view.h`).
- `profiles/dsv41-iq2xxs/` and `profiles/dspark-q8/`: where each tensor of the model and of the draft goes (which
  card, which split).

## The two fixed paths

The reference build reads its data from two fixed paths:
- `std::string root = ".../engine"` (the data folder: placement, directory, shard table, and `../data/` for
  `engram_prep.bin`),
- `const char *eng_path = ".../UD-IQ2_XXS/...-00006-of-00006.gguf"` (the engram table).

`scripts/build-engine.sh` copies `engine/` to `build/src` and checks that each of those strings is there exactly
once. It points them at `build/src` and at your `MODEL_DIR`, writes your model folder into the shard table, and
then compiles. No other line changes. The compile flags are the ones the lab used for tp135
(`/home/steve/dsv41-work/build135.sh` on the reference host):

```
-DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 -fsycl -O2 -std=c++20 -fp-model=precise
-ffp-contract=off -Wno-deprecated-declarations -fsycl-targets=intel_gpu_bmg_g31
-Xsycl-target-backend=intel_gpu_bmg_g31 "-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode" -lze_loader
```

`-fp-model=precise -ffp-contract=off` matter: the engine's answers are checked bit for bit, and the compiler must
not fuse or reorder float math.

## What changed after tp135 in the lab

The lab made one more commit after tp135: `267262e9db` uppar-1 (`OWN_UP_PAR`, at most N cards upload weights at
once; the default of 6 is unchanged). It is not used here. Both starts with fewer than 6 froze the host (see
[STABILITY.md](STABILITY.md)).

The commits from tp130 to tp135 are:
- `688f7bbcb2` rux9-1 (opt-in)
- `b956f44c23` idxfilt-3 (opt-in)
- `029e51952b` idxfilt-4 (opt-in)
- `45387d19dc`, `1aa7220758` rux9-2 (opt-in)
- `fd8d238cd4`, `a00da671bf`, `0c13b65e7e` ifldiag (diagnostic)
- `f85cac083c` pb-2 (opt-in)
- `0c13b65e7e` obpad-1 (opt-in)
- `c518f25807` klazy-1 (opt-in; do not use)
- `a87c5c0498` serve-1, the server mode: requests on stdin, tokens on stdout, one conversation kept
- `702af143ee` reset-1, a new conversation without a reload

None of them changes a default, so the 1M speed measured on tp130 (gate c130) holds for tp135 with the same
settings.

## The data files

- `data/dsv41-reference/engram_prep.bin` is the engram prep table: the token map for the model's 129,280-token
  vocabulary and the engram hashing constants. It was made with DeepSeek's official `engram.py` and the model's
  tokenizer. Its sha256 is in `engram_prep.sha256.json`, and the engine reads it at start.
- `data/draft-vocab/cand-c32k-dict.txt` is the list of likely tokens that the draft model's last step scores,
  instead of all 129,280 (`OWN_DR_VOCAB`, with `OWN_DR_VOCAB_N=60000`). It saves time per guess and never changes
  an answer, because the full model checks every guess. See `docs/notes/draft/README`.
- `server/tests/data/` holds the code prompt's token ids and the engine's plain answer to it (512 tokens). The web
  test checks the server's answer against it token for token.
