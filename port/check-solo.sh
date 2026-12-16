#!/bin/bash
# Host-only tests. All buffers and arithmetic fixtures are synthetic.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
tmp=$(mktemp -d build/solo.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
base=engine/src/stage2/packet3/backend
tests=(token159 skip161 cone164 mhc162 cache163 matrix165 band166 publish167 retained168 confirm169
       tail170 span171 x1173 x1_copy173 history174 owner176 packets176 union177
       plan178 copy178 visits178 plan179 ff179 plan181)
for name in "${tests[@]}"; do
    opts=(-I. "-I$base" -std=c++20 -O1 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math
          -fsanitize=undefined -fno-sanitize-recover=all)
    case "$name" in
        history174) opts+=(-DOWN_LAB_CACHE163 -DOWN_LAB_RESIDENT153) ;;
        union177) opts+=(-DOWN_LAB_OWNERS176=1 -DOWN_LAB_RETENTION174=1) ;;
    esac
    echo "$name"
    "${CXX:-g++}" "${opts[@]}" "port/test_$name.cpp" -o "$tmp/probe"
    "$tmp/probe"
done

python3 -B port/test_solo.py
