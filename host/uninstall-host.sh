#!/bin/bash
# uninstall-host.sh: run with sudo. Removes what install-host.sh installed. The Gen4 link setting and the watchdog
# end at the next reboot.
set -u
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 2; }
systemctl disable b70-stable-boot.service 2>/dev/null
rm -f /etc/systemd/system/b70-stable-boot.service
rm -rf /usr/local/lib/b70-stable
rm -f /etc/modules-load.d/ipmi-watchdog.conf /etc/modprobe.d/ipmi-watchdog.conf \
      /etc/systemd/system.conf.d/watchdog.conf /etc/sysctl.d/90-panic-reboot.conf
systemctl daemon-reload
echo "removed; reboot to return the links to their normal speed and to stop the watchdog"
