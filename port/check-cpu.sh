#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
tmp=$(mktemp -d build/cpu.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
for src in port/test_engram1214.cpp port/test_crew273.cpp port/test_cards273.cpp port/check120.cpp port/check128.cpp port/slots74/{test,test_fair,check76,check82,check83,check87}.cpp; do
    echo "$src"
    "${CXX:-g++}" -std=c++20 -O2 -ffp-contract=off -fno-fast-math -DOWN_RT_HOST_ONLY -Iengine/src "$src" -o "$tmp/test"
    "$tmp/test"
done
