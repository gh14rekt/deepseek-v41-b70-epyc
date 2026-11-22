#!/bin/bash
# build-engine.sh: builds the engine (build/own_run_v41) from engine/ with Intel's oneAPI 2026.1 compiler (icpx).
# About 25 minutes and up to ~8 GB of host memory on the reference host (one compile, no parallel jobs).
# The source is the lab's tp135 build unchanged (docs/SOURCE.md). Two paths in it were fixed for the reference
# host; this script copies engine/ to build/src and points those two paths at this machine:
#   - the engine's data folder (weight placement, tensor directory, engram prep table): build/src
#   - the engram table, shard 6 of the model: $MODEL_DIR/UD-IQ2_XXS/...-00006-of-00006.gguf
# and writes build/src/planning/dsv41-fixtures/data/shards.tsv with this machine's model folder.
# Do not run it while an engine runs on the cards.
# --prepare-only: make build/src with this machine's paths and stop before the compiler (nothing touches the cards).
set -eu
PREP=0; [ "${1:-}" = --prepare-only ] && PREP=1
. "$(dirname "$0")/common.sh"
B=$KIT/build
ICPX=$ONEAPI/compiler/latest/bin/icpx
[ $PREP = 1 ] || [ -x "$ICPX" ] || { echo "no icpx at $ICPX (install the Intel oneAPI Base Toolkit 2026.1, or set ONEAPI in settings.env)"; exit 2; }
[ $PREP = 1 ] || ! pgrep '^own_run_v41' > /dev/null || { echo "an engine runs on the cards: stop it first"; exit 3; }
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ $PREP = 1 ] || [ "$avail" -ge 8 ] || { echo "only $avail GiB host memory available; the build needs about 8"; exit 3; }
for i in 1 2 3 4 5 6; do [ -f "$(SHARD $i)" ] || { echo "missing $(SHARD $i) (scripts/download-model.sh)"; exit 2; }; done
export PATH=$ONEAPI/compiler/latest/bin:$PATH
mkdir -p "$B"; L=$B/build-engine.log; : > "$L"
rm -rf "$B/src"; cp -r "$KIT/engine" "$B/src"; ln -sfn ../data "$B/data"
M=$B/src/planning/dsv41-fixtures/own_run_v41.cpp
OLD_ROOT=/home/steve/b70-optimization-lab/experiments/own-xpu-runtime/engine
OLD_MODEL=/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1017-GGUF
[ "$(grep -c "\"$OLD_ROOT\"" "$M")" = 1 ] && [ "$(grep -c "\"$OLD_MODEL/UD-IQ2_XXS/" "$M")" = 1 ] || { echo "the two path strings are not where expected in $M"; exit 4; }
sed -i "s|\"$OLD_ROOT\"|\"$B/src\"|; s|\"$OLD_MODEL/UD-IQ2_XXS/|\"$MODEL_DIR/UD-IQ2_XXS/|" "$M"
sed -i "s|$OLD_MODEL|$MODEL_DIR|" "$B/src/planning/dsv41-fixtures/data/shards.tsv" "$B/src/planning/dsv41-fixtures/data/shards.json"
grep -n "std::string root = \|const char \*eng_path = " "$M"
cut -f2 "$B/src/planning/dsv41-fixtures/data/shards.tsv"
cmp -s "$B/data/dsv41-reference/engram_prep.bin" "$KIT/data/dsv41-reference/engram_prep.bin" || { echo "build/data does not reach data/"; exit 4; }
[ $PREP = 1 ] && { echo "prepared $B/src (stopping before the compiler: --prepare-only)"; exit 0; }
F="-DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations"
GPU="-fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31"
cd "$B/src"
echo "syntax check ..."
icpx $F -I planning/dsv41-fixtures -I src -fsyntax-only planning/dsv41-fixtures/own_run_v41.cpp >> "$L" 2>&1 || { echo "syntax check failed: $L"; exit 7; }
echo "compiling (about 25 minutes; log $L) ..."
t0=$(date +%s)
nice -n 5 icpx $F -I planning/dsv41-fixtures -I src $GPU "-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode" \
  planning/dsv41-fixtures/own_run_v41.cpp -o "$B/own_run_v41" -lze_loader >> "$L" 2>&1 || { echo "build failed: $L"; exit 8; }
echo "built $B/own_run_v41 in $(( $(date +%s) - t0 )) s ($(stat -c %s "$B/own_run_v41") bytes; the reference tp135 binary is 233204544 bytes)"
