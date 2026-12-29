#!/bin/bash
# Optional multi-owner worker. Keep the offline profiles unchanged.
set -euo pipefail
cd "$(dirname "$0")/../engine"
mkdir -p ../build/bin
# Preserve explicit PARK_HOST_KV selection for the two older controls.
if [[ -v PARK_HOST_KV && -v LIVE_PROFILE ]]; then
    echo "Select either LIVE_PROFILE or PARK_HOST_KV" >&2
    exit 2
fi
if [[ -v PARK_HOST_KV ]]; then
    case $PARK_HOST_KV in
        0) profile=195 ;;
        1) profile=198 ;;
        *) echo "PARK_HOST_KV must be 0 or 1" >&2; exit 2 ;;
    esac
else
    profile=${LIVE_PROFILE-262}
fi
# short: one comparison per path on every start. full: every proof, for a new
# release, driver, kernel or card. Older profiles always run every proof.
boot=${BOOT_CHECKS-$(<../port/boot-checks)}
opts=()
case $profile in
    250|262)
        if [[ $profile == 262 ]]; then
            # Shortest lead-in that runs as one tile, a multiple of 8 up to 120.
            [[ ${HEAD_ROWS:-24} =~ ^[1-9][0-9]{0,2}$ ]] || { echo "HEAD_ROWS must be a number" >&2; exit 2; }
            opts+=(-DOWN_LAB_HEAD267=${HEAD_ROWS:-24})
            opts+=(-DOWN_LAB_SHELF260=${SHELF_GIB:-96} -DOWN_LAB_SHARE261=1 -DOWN_LAB_WIDE262=1 -DOWN_LAB_SHORT276=1)
            # Compiled in, off until build/mode276 and build/copy277 exist: see LIVE.md, release 277.
            opts+=(-DOWN_LAB_APPROX276=1 -DOWN_LAB_COPY277=1)
        fi
        opts+=(-DOWN_LAB_ELASTIC234=1 -DOWN_LAB_HEAD236=1 -DOWN_LAB_CONE235=1
               -DOWN_LAB_SERVICE238=1 -DOWN_LAB_ROWS250=3276 -DOWN_LAB_ATTN246=1
               -DOWN_LAB_C16_236=1 -DOWN_LAB_RAGGED245=1 -DOWN_LAB_SHORT241=1
               -DOWN_LAB_PROMOTE234=1 -DOWN_LAB_SHARE233=1 -DOWN_LAB_SAMPLE231=1
               -DOWN_LAB_SMALL228=1 -DOWN_LAB_SUFFIX218=1 -DOWN_LAB_TILE220=1
               -DOWN_LAB_BORROW217=1 -DOWN_LAB_CARRY216=1 -DOWN_LAB_LONG215=1
               -DOWN_LAB_PARK198=1)
        ;;
    198) opts+=(-DOWN_LAB_PARK198=1) ;;
    195) ;;
    *) echo "LIVE_PROFILE must be 195, 198, 250 or 262" >&2; exit 2 ;;
esac
[[ ${SHELF_GIB:-96} =~ ^[1-9][0-9]{0,3}$ ]] || { echo "SHELF_GIB must be a whole number of GiB" >&2; exit 2; }
name=own_run_v41_$profile
case $boot in
    short) ;;
    full)
        if [[ $profile == 262 ]]; then opts+=(-DOWN_LAB_FULLBOOT=1); name+=_full; fi
        ;;
    *) echo "BOOT_CHECKS must be short or full" >&2; exit 2 ;;
esac
opts+=(-DOWN_LAB_SUFFIX195=1 -O2)
if [[ -n ${SYCL_JOBS:-} ]]; then
    [[ $SYCL_JOBS =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo "SYCL_JOBS must be 1..32" >&2; exit 2; }
    opts+=("-fsycl-max-parallel-link-jobs=$SYCL_JOBS")
fi
for feature in DRAFT128 KV129 SHORT138 PROFILE141 OWNER146 INDEX147 CARRY148 RESIDENT153 \
               SCRATCH154 KEEP150 SLOTS157 TOKEN159 SKIP161 CONE164 MHC162 MATRIX165 \
               BAND166 PUBLISH167 RETAINED168 CONFIRM169 FF179 POST181 JOINT182 CAP183 \
               TAIL170 SPAN171 SERVE184 COLLAPSE182 WAVE275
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
    planning/dsv41-fixtures/own_run_v41.cpp -o "../build/bin/$name" -lze_loader
