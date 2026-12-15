#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../engine"
mkdir -p ../build/bin
opts=(-O2)
backend="-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode"
icpx --version
set -x
exec icpx -DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 -fsycl "${opts[@]}" -DOWN_Q4_XL -DOWN_LAB_PAIR101=1 -DOWN_LAB_FFN103=1 -DOWN_LAB_TILE106=1 -DOWN_LAB_MODES108=1 -DOWN_LAB_COMBO114=1 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations -I planning/dsv41-fixtures -I src -fsycl-device-code-split=per_kernel -fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31 "$backend" planning/dsv41-fixtures/own_run_v41.cpp -o ../build/bin/own_run_v41 -lze_loader
