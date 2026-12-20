#!/bin/bash
# Host-side profile 250 tests. No weights, network, GPU or SYCL compiler needed.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
mkdir -p build/log build/native250
h=engine/src/stage2/packet3/backend
g=engine/planning/dsv41-fixtures
flags=(-I"$h" -I"$g" -std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers
       -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -fno-omit-frame-pointer
       -fno-pie -no-pie -DOWN_LAB_CAP183=1 -DOWN_LAB_LONG215 -DOWN_LAB_SERVE184
       -DOWN_LAB_SLOTS157 -DOWN_LAB_CACHE163)
defs=(-DOWN_LAB_SPAN171 -DOWN_LAB_FFN103 -DOWN_LAB_DRAFT128 -DOWN_LAB_SHORT138
      -DOWN_LAB_TAIL170 -DOWN_LAB_PROFILE141 -DOWN_LAB_PAIR101 -DOWN_LAB_TILE106
      -DOWN_LAB_JOINT182 -DOWN_LAB_UNION177 -DOWN_LAB_SUFFIX195 -DOWN_LAB_SUFFIX218
      -DOWN_LAB_TILE220 -DOWN_LAB_SMALL228)
shared=(-DOWN_LAB_CARRY216 -DOWN_LAB_BORROW217 -DOWN_LAB_PARK198)
run_test() {
    local src=$1 name=$2
    shift 2
    g++ "${flags[@]}" "$@" "port/$src.cpp" -o "build/test-$name"
    "build/test-$name" </dev/null > "build/log/$name.log"
    echo "$name OK"
}
run_test test_sampling231 sampling250
run_test test_live250 live250 "${defs[@]}" "${shared[@]}" \
    -DOWN_LAB_SAMPLE231 -DOWN_LAB_SHARE233 -DOWN_LAB_CONE235 -DOWN_LAB_ELASTIC234 \
    -DOWN_LAB_PROMOTE234 -DOWN_LAB_SHORT241 -DOWN_LAB_RAGGED245 -DOWN_LAB_ROWS250=3276
for defect in 0 1 2 3; do
    build/test-live250 "$defect" </dev/null > "build/log/verifier250-$defect.log"
done
echo "250 target rows and injected distribution, RNG and prediction faults OK"
run_test test_suffix195 boundaries250 "${defs[@]}"
run_test test_shape184 shape250 "${defs[@]}" "${shared[@]}" -DOWN_LAB_ELASTIC234
run_test test_cache163 cache250
sed '/^long complete170=0;$/,$d' "$h/native170.inc" > build/native250/native-head195.inc
grep -q 'void bind170(' build/native250/native-head195.inc
run_test test_native195 native250 "${defs[@]}" -Ibuild/native250 -DOWN_LAB_CONFIRM169
run_test test_transport184 scheduler250 "${defs[@]}" "${shared[@]}" -DOWN_LAB_ELASTIC234
