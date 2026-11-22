#!/bin/bash
# b70-stable-boot.sh (root, at every boot, from b70-stable-boot.service): the host half of the stable mode.
# 1. Waits until the xe driver has bound all cards (NCARDS, default 6), then 10 s more, so the links retrain while
#    the cards sit idle, and puts every card's root link at Gen4 x16 (gen4.sh --apply).
# 2. Keeps each card's audio function and the bridge above it awake (runtime power "on"). Asleep, the kernel polls
#    them for wake-up events (~6 config reads per second through the cards); that polling was the stuck CPU access
#    in most of the host-freeze records on the reference machine.
set -u
H=$(cd "$(dirname "$0")" && pwd)
. "$H/cards.sh"
N=${NCARDS:-6}
for i in $(seq 1 180); do
  n=$(ls -d /sys/bus/pci/drivers/xe/0000:* 2>/dev/null | wc -l)
  [ "$n" -ge "$N" ] && break
  sleep 1
done
echo "xe cards bound: $n of $N (after ${i} s)"
sleep 10
"$H/gen4.sh" --apply; rc=$?
[ $rc = 0 ] && echo "stable-boot: Gen4 x16 on every card" || echo "stable-boot: gen4.sh exit $rc"
while read card root up a ab; do
  for d in $ab $a; do
    [ "$d" = - ] && { echo "card $card: no audio function found"; continue; }
    f=/sys/bus/pci/devices/$d/power/control
    if [ -w $f ]; then echo on > $f; echo "$d power/control $(cat $f) $(cat /sys/bus/pci/devices/$d/power/runtime_status)"
    else echo "$d missing"; rc=7; fi
  done
done <<< "$(b70_cards)"
exit $rc
