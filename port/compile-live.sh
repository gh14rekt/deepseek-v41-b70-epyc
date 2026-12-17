#!/bin/bash
# Optional multi-owner worker. Keep the offline profiles unchanged.
set -euo pipefail
cd "$(dirname "$0")/../engine"
mkdir -p ../build/bin
case ${PARK_HOST_KV-1} in
    1) profile=198; opts=(-DOWN_LAB_PARK198=1) ;;
    0) profile=195; opts=() ;;
    *) echo "PARK_HOST_KV must be 0 or 1" >&2; exit 2 ;;
esac
opts+=(-DOWN_LAB_SUFFIX195=1 -O2)
if [[ -n ${SYCL_JOBS:-} ]]; then
    [[ $SYCL_JOBS =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo "SYCL_JOBS must be 1..32" >&2; exit 2; }
    opts+=("-fsycl-max-parallel-link-jobs=$SYCL_JOBS")
fi
for feature in DRAFT128 KV129 SHORT138 PROFILE141 OWNER146 INDEX147 CARRY148 RESIDENT153 \
               SCRATCH154 KEEP150 SLOTS157 TOKEN159 SKIP161 CONE164 MHC162 MATRIX165 \
               BAND166 PUBLISH167 RETAINED168 CONFIRM169 FF179 POST181 JOINT182 CAP183 \
               TAIL170 SPAN171 SERVE184 COLLAPSE182
do
    opts+=("-DOWN_LAB_$feature=1")
done
opts+=(-DOWN_LAB_CARRY181=2 -DOWN_LAB_SCHEDULE179=2 -DOWN_LAB_X2178=1 \
       -DOWN_LAB_UNION177=1 -DOWN_LAB_X1173=1 -DOWN_LAB_OWNERS176=1 \
       -DOWN_LAB_RETENTION174=1 -DOWN_LAB_CACHE163=1 -DOWN_LAB_AHEAD152=1 \
       -DOWN_LAB_FLOOR141=45)
backend="-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode"
icpx --version
set -x
exec icpx -DOWN_R2_TAB_COPY=1 -DOWN_R2_TAB_COPY_XXS=1 -DOWN_R2_XORP=1 -fsycl "${opts[@]}" \
    -DOWN_Q4_XL -DOWN_LAB_PAIR101=1 -DOWN_LAB_FFN103=1 -DOWN_LAB_TILE106=1 \
    -DOWN_LAB_MODES108=1 -DOWN_LAB_BCS115=1 -DOWN_LAB_BCS116=1 \
    -std=c++20 -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations \
    -I planning/dsv41-fixtures -I src -fsycl-device-code-split=per_kernel \
    -fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31 "$backend" \
    planning/dsv41-fixtures/own_run_v41.cpp -o "../build/bin/own_run_v41_$profile" -lze_loader
