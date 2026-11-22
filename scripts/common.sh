# common.sh: sourced by the scripts. KIT = this repo's root; settings.env holds the machine's choices.
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ ! -f "$KIT/settings.env" ]; then
  echo "no settings.env: cp $KIT/settings.env.example $KIT/settings.env and edit it first"; exit 2
fi
. "$KIT/settings.env"
: "${MODEL_DIR:?set MODEL_DIR in settings.env}"
MAX_CTX=${MAX_CTX:-994304}
NCARDS=${NCARDS:-6}
ONEAPI=${ONEAPI:-/opt/intel/oneapi}
HF_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF
HF_REV=2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba     # the revision the reference host downloaded on 2026-11-08
LLAMA_CPP_COMMIT=7d7f02875                           # llama.cpp used for the tokenizer helper (vocabulary only)
SHARD() { printf '%s/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-%05d-of-00006.gguf' "$MODEL_DIR" "$1"; }
DSPARK=$MODEL_DIR/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
