#!/bin/bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
mkdir -p build/log
h=engine/src/stage2/packet3/backend
g=engine/planning/dsv41-fixtures
flags=(-I"$h" -I"$g" -std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie -no-pie -DOWN_LAB_CAP183=1)
defs=(-DOWN_LAB_SPAN171 -DOWN_LAB_FFN103 -DOWN_LAB_DRAFT128 -DOWN_LAB_SHORT138 -DOWN_LAB_TAIL170 -DOWN_LAB_PROFILE141 -DOWN_LAB_PAIR101 -DOWN_LAB_TILE106 -DOWN_LAB_JOINT182 -DOWN_LAB_UNION177 -DOWN_LAB_SERVE184 -DOWN_LAB_SUFFIX195 -DOWN_LAB_PARK198)
run198(){
    local f=$1 n=$2
    g++ "${flags[@]}" "${defs[@]}" "port/$f.cpp" -o "build/test-$n"
    "build/test-$n" </dev/null > "build/log/$n.log"
}
run198 test_transport184 scheduler198
run198 test_park198 transfer198
