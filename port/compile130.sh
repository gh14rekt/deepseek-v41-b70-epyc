#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../engine"
mkdir -p ../build/bin
opts=(-O2 -DOWN_LAB_DRAFT128=1 -DOWN_LAB_KV129=1)
if [[ -n ${SYCL_JOBS:-} ]]; then
    [[ $SYCL_JOBS =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo "SYCL_JOBS must be 1..32" >&2; exit 2; }
    opts+=("-fsycl-max-parallel-link-jobs=$SYCL_JOBS")
fi
backend="-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode"
icpx --version
set -x
exec icpx -DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 -fsycl "${opts[@]}" -DOWN_Q4_XL -DOWN_LAB_PAIR101=1 -DOWN_LAB_FFN103=1 -DOWN_LAB_TILE106=1 -DOWN_LAB_MODES108=1 -DOWN_LAB_BCS115=1 -DOWN_LAB_BCS116=1 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations -I planning/dsv41-fixtures -I src -fsycl-device-code-split=per_kernel -fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31 "$backend" planning/dsv41-fixtures/own_run_v41.cpp -o ../build/bin/own_run_v41_130 -lze_loader
