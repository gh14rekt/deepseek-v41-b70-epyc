#!/bin/bash
# preflight.sh: read-only checks before the engine starts on the cards. Exit 0 = go.
# The stable mode (docs/STABILITY.md): SMT off in the BIOS, every card's root link at Gen4 x16 (gen4.sh), the
# engine's OWN_PX_SERIAL=1 (the shipped default), the cards' own power limits, no fault line in this boot's kernel
# log, enough free host memory. Settings: settings.env (EXPECT_BIOS, NCARDS, ALLOW_SMT).
set -u
KIT=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$KIT/settings.env" ] && . "$KIT/settings.env"
ST=${STATE_DIR:-$KIT/state}; mkdir -p "$ST"
ok=0
b=$(cat /sys/class/dmi/id/bios_version)
if [ -n "${EXPECT_BIOS:-}" ] && [ "$b" != "$EXPECT_BIOS" ]; then echo "preflight: BIOS $b (settings.env expects $EXPECT_BIOS)"; ok=1; fi
if [ "$(cat /sys/devices/system/cpu/smt/active)" != 0 ] && [ "${ALLOW_SMT:-0}" != 1 ]; then
  echo "preflight: SMT is on (the stable mode turns it off in the BIOS; ALLOW_SMT=1 in settings.env skips this check)"; ok=1; fi
pgrep '^own_run_v41' > /dev/null && { echo "preflight: an engine runs"; exit 3; }
n=$(ls -d /sys/bus/pci/drivers/xe/0000:* 2>/dev/null | wc -l)
[ "$n" -ge "${NCARDS:-6}" ] || { echo "preflight: $n cards on the xe driver (need ${NCARDS:-6})"; ok=1; }
"$KIT/host/gen4.sh" > /dev/null || { echo "preflight: root links not all Gen4 x16 (sudo $KIT/host/gen4.sh --apply)"; ok=1; }
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = xe ] || continue
  c=$(cat $h/power1_cap); case $c in 230000000|275000000) ;; *) echo "preflight: $(basename $(readlink -f $h/device)) power1_cap $c (the B70 defaults are 230 / 275 W)"; ok=1;; esac; done
J='fault response|cat error|engine reset|coredump has been created|gt reset|timedout job|exec queue reset|suspend fence|vm worker error|reset started|PCIe Bus Error|AER:|Machine check|watchdog: BUG|rcu_sched self-detected|AMD-Vi: Event'
# Acknowledged faults ($ST/faults-acked.txt, one line "YYYY-MM-DD HH:MM:SS boot-id-8 reason"; only a fault that is
# understood, e.g. a freeze's record replayed at the next boot, which preflight-serve.sh acknowledges by itself):
# this boot's kernel log is read from the newest acknowledgment of this boot on; any fault line after it blocks.
bid=$(cut -c1-8 /proc/sys/kernel/random/boot_id); since=$(awk -v b=$bid '$3 == b {t = $1 " " $2} END {print t}' $ST/faults-acked.txt 2>/dev/null)
if [ -n "$since" ]; then f=$(journalctl -k -b --since "$since" -o cat | grep -iE "$J" | grep -v '^\[Hardware Error\]' | head -3)
else f=$(journalctl -k -b -o cat | grep -iE "$J" | grep -v '^\[Hardware Error\]' | head -3); fi
[ -n "$f" ] && { echo "preflight: fault lines in this boot's kernel log${since:+ since the acknowledgment at $since}:"; echo "$f"; ok=1; }
[ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -ge 7 ] || { echo "preflight: MemAvailable < 7 GiB"; ok=1; }
[ $ok = 0 ] && echo "preflight: ok (BIOS $b, SMT $(cat /sys/devices/system/cpu/smt/active), Gen4 x16 x$n, default power, clean kernel log${since:+ since $since})"
exit $ok
