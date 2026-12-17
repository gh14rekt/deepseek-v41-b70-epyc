#!/bin/bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
mkdir -p build/log
h=engine/src/stage2/packet3/backend
g=engine/planning/dsv41-fixtures
flags=(-I"$h" -I"$g" -std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie -no-pie -DOWN_LAB_CAP183=1)
defs=(-DOWN_LAB_SPAN171 -DOWN_LAB_FFN103 -DOWN_LAB_DRAFT128 -DOWN_LAB_SHORT138 -DOWN_LAB_TAIL170 -DOWN_LAB_PROFILE141 -DOWN_LAB_PAIR101 -DOWN_LAB_TILE106 -DOWN_LAB_JOINT182 -DOWN_LAB_UNION177 -DOWN_LAB_SERVE184)
check195() {
    local src=$1 name=$2
    shift 2
    g++ "${flags[@]}" "$@" "port/$src.cpp" -o "build/test-$name"
    "build/test-$name" </dev/null > "build/log/$name.log"
    echo "$name OK"
}
check195 test_suffix195 boundaries
check195 test_transport184 scheduler "${defs[@]}" -DOWN_LAB_SUFFIX195
check195 test_transport184 original "${defs[@]}"
check195 test_shape184 shape
sed '/^long complete170=0;$/,$d' "$h/native170.inc" > build/native-head195.inc
grep -q 'void bind170(' build/native-head195.inc
check195 test_native195 native "${defs[@]}" -Ibuild -DOWN_LAB_CONFIRM169 -DOWN_LAB_SUFFIX195
