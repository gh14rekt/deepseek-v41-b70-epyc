#!/bin/bash
# install-host.sh [--watchdog]: run with sudo, once. Installs the host half of the stable mode (docs/STABILITY.md):
#   - b70-stable-boot.service: at every boot, every card's root link at Gen4 x16 and the cards' audio functions
#     kept awake (/usr/local/lib/b70-stable/).
#   - with --watchdog: the board's BMC hardware watchdog (ipmi_watchdog) pinged by systemd, so a hung host resets
#     itself after 3 minutes, and a reboot 10 s after a kernel panic. Needs a board with a BMC (IPMI).
# It does not change the BIOS: turn SMT off there yourself (see the README).
# Undo: sudo host/uninstall-host.sh
set -eu
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 2; }
H=$(cd "$(dirname "$0")" && pwd)
install -d /usr/local/lib/b70-stable
install -m 0755 "$H/b70-stable-boot.sh" "$H/gen4.sh" /usr/local/lib/b70-stable/
install -m 0644 "$H/cards.sh" /usr/local/lib/b70-stable/
install -m 0644 "$H/systemd/b70-stable-boot.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable b70-stable-boot.service
echo "installed b70-stable-boot.service (runs at the next boot; it puts the links at Gen4 x16)"
if [ "${1:-}" = --watchdog ]; then
  W=$H/watchdog
  install -m 0644 "$W/modules-load.d-ipmi-watchdog.conf" /etc/modules-load.d/ipmi-watchdog.conf
  install -m 0644 "$W/modprobe.d-ipmi-watchdog.conf" /etc/modprobe.d/ipmi-watchdog.conf
  install -d /etc/systemd/system.conf.d
  install -m 0644 "$W/system.conf.d-watchdog.conf" /etc/systemd/system.conf.d/watchdog.conf
  install -m 0644 "$W/sysctl.d-90-panic-reboot.conf" /etc/sysctl.d/90-panic-reboot.conf
  modprobe ipmi_watchdog || { echo "ipmi_watchdog did not load (no BMC?): remove the four files or run uninstall-host.sh"; exit 3; }
  [ -e /dev/watchdog ] || { echo "no /dev/watchdog after loading ipmi_watchdog"; exit 3; }
  sysctl -q -p /etc/sysctl.d/90-panic-reboot.conf
  systemctl daemon-reexec
  sleep 2
  systemctl show -p RuntimeWatchdogUSec -p WatchdogDevice
  command -v ipmitool > /dev/null && ipmitool mc watchdog get | head -8
  echo "watchdog on: a hung host resets after 3 minutes; a kernel panic reboots after 10 s"
fi
echo
echo "checks:"
echo "  SMT active: $(cat /sys/devices/system/cpu/smt/active) (want 0: turn SMT off in the BIOS)"
echo "  kernel command line: $(cat /proc/cmdline | grep -o 'iommu=[a-z]*' || echo 'no iommu= option (the reference host boots with iommu=pt)')"
echo "  cards on the xe driver: $(ls -d /sys/bus/pci/drivers/xe/0000:* 2>/dev/null | wc -l)"
echo "Reboot when the BIOS is set, then check: $H/gen4.sh"
