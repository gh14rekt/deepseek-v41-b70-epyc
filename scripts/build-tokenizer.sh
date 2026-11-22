#!/bin/bash
# build-tokenizer.sh: the server's tokenizer helper (server/bin/tokhelper + server/lib/*.so). It is llama.cpp's
# tokenizer for this model (vocabulary only, no weights, CPU only), so the server turns text into exactly the token
# ids the model was checked with. Clones llama.cpp at the commit the reference host used, builds its libraries,
# then compiles server/src/tokhelper.cpp against them. Needs git, cmake, g++ (Ubuntu: build-essential cmake git).
set -eu
. "$(dirname "$0")/common.sh"
S=$KIT/build/llama.cpp
if [ ! -d "$S/.git" ]; then git clone https://github.com/ggml-org/llama.cpp "$S"; fi
git -C "$S" fetch -q origin
git -C "$S" checkout -q "$LLAMA_CPP_COMMIT"
git -C "$S" log --oneline -1
cmake -S "$S" -B "$S/build-cpu" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF > "$KIT/build/llama-cmake.log"
cmake --build "$S/build-cpu" --target llama -j "$(nproc)" > "$KIT/build/llama-build.log"
mkdir -p "$KIT/server/lib" "$KIT/server/bin"
for l in libllama.so.0 libggml.so.0 libggml-base.so.0 libggml-cpu.so.0; do
  cp -L "$S/build-cpu/bin/$l" "$KIT/server/lib/$l"
done
g++ -O2 -std=c++17 -I "$S/include" -I "$S/ggml/include" "$KIT/server/src/tokhelper.cpp" \
  -L "$KIT/server/lib" -l:libllama.so.0 -Wl,-rpath,"$KIT/server/lib" -o "$KIT/server/bin/tokhelper"
echo "built $KIT/server/bin/tokhelper"
# quick check: the vocabulary loads from the first model shard and has the model's size
n=$(printf 'V\n' | "$KIT/server/bin/tokhelper" "$(SHARD 1)" | head -1)
echo "tokhelper: $n (want N 129280)"
[ "$n" = "N 129280" ]
