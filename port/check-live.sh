#!/bin/bash
# Host-side checks only. The optional HTTP/template tests use the adapter environment.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
mkdir -p build/log
g++ -DOWN_LAB_CAP183=1 -Iengine/src/stage2/packet3/backend -std=c++20 \
    -Wall -Wextra -Werror -O1 -fsanitize=undefined -fno-sanitize-recover=all \
    port/test_cap183.cpp -o build/test_cap183
build/test_cap183
python3 -B port/test_packed187.py
bash port/check195.sh
bash port/check198.sh
bash port/check250.sh
bash port/check262.sh
