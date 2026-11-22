#!/bin/bash
# check-host.sh: read-only report of what this repo needs, next to what the reference host runs.
# Safe to run any time except while an engine runs (the link-speed check reads PCI config space).
set -u
KIT=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$KIT/settings.env" ] && . "$KIT/settings.env"
row() { printf '%-26s %-46s %s\n' "$1" "$2" "$3"; }
row "item" "this host" "reference host"
row "OS" "$(. /etc/os-release; echo "$PRETTY_NAME")" "Ubuntu 24.04.4 LTS"
row "kernel" "$(uname -r)" "7.0.0-38-generic (xe driver)"
row "CPU" "$(lscpu | sed -n 's/^Model name: *//p' | head -1)" "AMD EPYC 9015 8-Core"
row "SMT active" "$(cat /sys/devices/system/cpu/smt/active)" "0 (off in the BIOS)"
row "host memory" "$(free -g | awk '/Mem:/ {print $2 " GiB"}')" "15 GiB (+36 GB swap)"
n=$(ls -d /sys/bus/pci/drivers/xe/0000:* 2>/dev/null | wc -l)
row "cards on xe" "$n" "6 x Arc Pro B70 (32 GB each)"
g=$(journalctl -k -b -o cat 2>/dev/null | grep -o 'Using GuC firmware from [^ ]* version [0-9.]*' | awk '{print $NF}' | sort | uniq -c | xargs)
row "GuC firmware" "${g:-unknown (no kernel log access?)}" "70.83.0 on all 12 GTs"
row "oneAPI icpx" "$(${ONEAPI:-/opt/intel/oneapi}/compiler/latest/bin/icpx --version 2>/dev/null | head -1 | grep -o '20[0-9.]* ([0-9.]*)' || echo missing)" "2026.1.1 (2026.1.1.20260724)"
row "compute runtime" "$(dpkg-query -W -f '${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)" "26.22.38646.7-1~24.04~ppa1"
row "level zero loader" "$(dpkg-query -W -f '${Version}' libze1 2>/dev/null || echo unknown)" "1.28.6-1~24.04~ppa1"
row "kernel options" "$(grep -o 'iommu=[a-z]*' /proc/cmdline || echo none)" "iommu=pt"
if [ -n "${MODEL_DIR:-}" ]; then
  row "model folder free" "$(df -BG --output=avail "$MODEL_DIR" 2>/dev/null | tail -1 | xargs) at $MODEL_DIR" "~310 GB needed, fast NVMe"
fi
row "groups of $(id -un)" "$(id -nG | tr ' ' ',')" "needs render and adm"
if [ "$n" -ge 1 ] && ! pgrep '^own_run_v41' > /dev/null; then
  echo; "$KIT/host/gen4.sh" || true
fi
