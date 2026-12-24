#!/bin/bash
# Host-side profile 262 tests. No weights, network, GPU or SYCL compiler needed.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
mkdir -p build/log build/native262
h=engine/src/stage2/packet3/backend
g=engine/planning/dsv41-fixtures
flags=(-I"$h" -I"$g" -std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers
       -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -fno-omit-frame-pointer
       -fno-pie -no-pie -DOWN_LAB_CAP183=1)
for d in LONG215 SERVE184 SLOTS157 CACHE163 CARRY216 BORROW217 TILE220 SUFFIX218 SMALL228 \
         SPAN171 FFN103 DRAFT128 SHORT138 TAIL170 PROFILE141 PAIR101 TILE106 JOINT182 \
         UNION177 SUFFIX195 PARK198 ELASTIC234
do
    flags+=("-DOWN_LAB_$d")
done
flags+=(-DOWN_LAB_SHELF260=96 -DOWN_LAB_SHARE261=1 -DOWN_LAB_WIDE262=1)
sed '/^long complete170=0;$/,$d' "$h/native170.inc" > build/native262/native-head195.inc
grep -q 'void bind170(' build/native262/native-head195.inc
run_test() {
    local name=$1
    shift
    g++ "${flags[@]}" "$@" "port/test_$name.cpp" -pthread -o "build/test-$name-262"
    "build/test-$name-262" </dev/null > "build/log/$name-262.log" 2>&1
    echo "$name OK"
}
# Independent programs, run together.
pids=()
for t in shelf260 park198 suffix195 alone261 cone261 wide262; do run_test "$t" & pids+=($!); done
run_test native195 -Ibuild/native262 -DOWN_LAB_CONFIRM169 & pids+=($!)
run_test live262 -DOWN_LAB_SAMPLE231 -DOWN_LAB_SHARE233 -DOWN_LAB_CONE235 -DOWN_LAB_PROMOTE234 \
         -DOWN_LAB_SHORT241 -DOWN_LAB_BLEND242 -DOWN_LAB_RAGGED245 -DOWN_LAB_ROWS250=3276 & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
