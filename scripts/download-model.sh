#!/bin/bash
# download-model.sh: the model from Hugging Face (Unsloth's GGUF, the exact revision this repo was tested with):
#   UD-IQ2_XXS/ (6 shards, ~300 GB; shard 6 is the 135 GB engram table) and the DSpark Q8_0 draft (~8 GB) used for
#   guessing (speculative decoding). Needs the `hf` command (pip install -U huggingface_hub). Safe to re-run: it
#   resumes and skips finished files.
set -eu
. "$(dirname "$0")/common.sh"
command -v hf > /dev/null || { echo "need the hf command: pip install -U huggingface_hub"; exit 2; }
mkdir -p "$MODEL_DIR"
free_gb=$(df -BG --output=avail "$MODEL_DIR" | tail -1 | tr -dc 0-9)
echo "model folder $MODEL_DIR ($free_gb GB free; about 310 GB needed)"
F=""
for i in 1 2 3 4 5 6; do F="$F UD-IQ2_XXS/$(basename "$(SHARD $i)")"; done
hf download "$HF_REPO" $F dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --revision "$HF_REV" --local-dir "$MODEL_DIR"
for i in 1 2 3 4 5 6; do ls -la "$(SHARD $i)"; done
ls -la "$DSPARK"
echo "sizes on the reference host (bytes): 5780923 49955895008 49950675200 48971469632 16419622240 135172021792; draft 7976914240"
