#!/bin/bash
# bench.sh build | run BDF RENDERNODE [REPS]   one-card test of the kernels that are not bit-exact; needs W and IMAGE, DOCKER if it is not plain docker
set -eu; : "${W:?work directory outside the repository}" "${IMAGE:?build image}"; R=$(cd "$(dirname "$0")/../.." && pwd); I=$IMAGE; D=${DOCKER:-docker}
S="--rm --pull never --no-healthcheck --network none --read-only --cap-drop ALL --security-opt no-new-privileges --user 977:975 --memory 32g --memory-swap 32g --pids-limit 512 --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp"
mkdir -p $W/bin; chown 977:975 $W/bin
case $1 in
build) rm -rf $W/src; mkdir -p $W/src/port; cp -a $R/engine $W/src/; cp -a $R/port/approx276 $W/src/port/; chmod -R u=rwX,go=rX $W/src; $D run $S --name approx276-build --cpuset-cpus 0-15 -v $W/src:/src:ro -v $W/bin:/out:rw $I bash -c 'command -v icpx >/dev/null || source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec icpx -std=c++20 -O2 -fp-model=precise -ffp-contract=off -fsycl -fsycl-device-code-split=per_kernel -fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31 "-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode" -I /src/engine/src -I /src/engine /src/port/approx276/bench.cpp -o /out/bench' ;;
run) $D run $S --name approx276-run --cpuset-cpus 0-15 --group-add "$(stat -c %g $3)" --device $3 -v $W/bin:/out:ro $I bash -c "command -v sycl-ls >/dev/null || source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; export ONEAPI_DEVICE_SELECTOR=level_zero:gpu; exec /out/bench $2 ${4:-9}" ;;
esac
