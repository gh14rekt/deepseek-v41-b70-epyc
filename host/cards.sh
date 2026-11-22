# cards.sh: sourced by the host scripts. Lists every card the xe driver has bound, with its PCIe path, read from
# sysfs links and the cached class attribute only (no PCI config reads, so it is safe while an engine runs).
# One line per card: <card> <CPU root port> <card's upstream port> <card's audio function> <audio function's bridge>
# Example (one of six on the reference host): 0000:03:00.0 0000:00:01.1 0000:01:00.0 0000:04:00.0 0000:02:02.0
b70_cards() {
  local d p root up c a ab
  for d in /sys/bus/pci/drivers/xe/0000:*; do
    [ -e "$d" ] || continue
    p=$(readlink -f "$d")              # /sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0
    root=$(echo "$p" | cut -d/ -f5)    # 0000:00:01.1  (CPU root port)
    up=$(echo "$p" | cut -d/ -f6)      # 0000:01:00.0  (the card's own upstream switch port)
    a=-; ab=-
    for c in $(find /sys/devices/*/"$root" -name class 2>/dev/null); do
      case $(cat "$c") in 0x0403*) a=$(basename "$(dirname "$c")"); ab=$(basename "$(dirname "$(dirname "$c")")");; esac
    done
    echo "$(basename "$p") $root $up $a $ab"
  done
}
