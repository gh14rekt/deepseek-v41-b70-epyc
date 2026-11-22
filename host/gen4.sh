#!/bin/bash
# gen4.sh [--apply]: every card's CPU root link at PCIe Gen4 x16 (part of the stable mode, see docs/STABILITY.md).
# The link speed is set through the kernel's PCIe link-speed cooling device of each root port (cur_state 1 = one
# step below Gen5). The setting is lost at every reboot; b70-stable-boot.service applies it at boot.
# Without --apply: check only (exit 0 = every card at 16 GT/s x16 at both ends of its root link).
# --apply needs root. Never while an engine or a compiler runs: a speed change retrains the links, and even the
# check reads PCI config space.
set -u
H=$(cd "$(dirname "$0")" && pwd)
. "$H/cards.sh"
LOG=${GEN4_LOG:-/var/log/b70-gen4-links.txt}
want="16.0/x16 peer 16.0/x16"
st() { local p=/sys/bus/pci/devices/$1 ch=/sys/bus/pci/devices/$2
  echo "$(cut -d' ' -f1 $p/current_link_speed)/x$(cat $p/current_link_width) peer $(cut -d' ' -f1 $ch/current_link_speed)/x$(cat $ch/current_link_width)"; }
cd_of() { for c in /sys/class/thermal/cooling_device*; do [ "$(cat $c/type)" = "PCIe_Port_Link_Speed_$1" ] && echo $c; done; }
C=$(b70_cards); n=$(echo "$C" | grep -c .)
[ "$n" -ge 1 ] || { echo "gen4: no card bound to the xe driver"; exit 2; }
bad=0
while read card root up a ab; do s=$(st $root $up); [ "$s" = "$want" ] || bad=1; echo "card $card root $root: $s"; done <<< "$C"
[ $bad = 0 ] && { echo "gen4: all $n root links Gen4 x16"; exit 0; }
[ "${1:-}" = --apply ] || { echo "gen4: NOT all at Gen4 x16 (run 'sudo $0 --apply' when no engine runs)"; exit 1; }
[ "$(id -u)" = 0 ] || { echo "gen4: --apply needs root"; exit 2; }
pgrep '^own_run_v41' > /dev/null && { echo "gen4: an engine runs: not now"; exit 3; }
{ pgrep -x icpx || pgrep -x ocloc; } > /dev/null && { echo "gen4: a compiler runs: not now"; exit 3; }
echo "== $(date '+%F %T') gen4 --apply (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), BIOS $(cat /sys/class/dmi/id/bios_version))" >> $LOG
t0=$(date '+%F %T')
while read card root up a ab; do
  c=$(cd_of $root); [ -n "$c" ] || { echo "$root: no link-speed cooling device" | tee -a $LOG; exit 4; }
  b=$(st $root $up); cs=$(cat $c/cur_state)
  if [ "$b" != "$want" ]; then echo 1 > $c/cur_state; sleep 0.2; fi
  echo "card $card root $root before $b (state $cs) after $(st $root $up) (state $(cat $c/cur_state))" | tee -a $LOG
done <<< "$C"
f=$(journalctl -k --since "$t0" -o cat | grep -iE 'AER:|PCIe Bus Error|Hardware Error|fault response|reset started')
[ -n "$f" ] && { echo "gen4: kernel lines after the change:" | tee -a $LOG; echo "$f" | head -5 | tee -a $LOG; exit 5; }
while read card root up a ab; do [ "$(st $root $up)" = "$want" ] || { echo "gen4: $root not Gen4 x16 after apply" | tee -a $LOG; exit 6; }; done <<< "$C"
echo "gen4: applied, all $n Gen4 x16" | tee -a $LOG
