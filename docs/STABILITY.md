# Keeping the host stable

Six B70 cards that read from each other's memory over PCIe push this platform hard. On the reference host the
machine sometimes froze. This page says what we saw, what we changed, and how to run so that a freeze costs a few
minutes instead of a trip to the power button. The full record is the lab log `chainq118.txt` and the lab's
`docs/host-stability-and-fault-diagnosis.md` in the [lab repo](https://github.com/steveseguin/b70-optimization-lab).

## What a freeze looks like

The whole machine stops: no network, no keyboard, nothing in the log. After a reset, the firmware's error record
(BERT) is printed at the next boot. In most of our records it was a CPU core's watchdog error in bank 5, caught in
the middle of a PCI config-space read (`CPU N Bank 5 bea0000000000108 ... Perr S0:T0xx:B05`). One idle freeze left
PCIe error records instead, at the upstream switch port of one card.

They were not caused by power. A power-cap test at 200 W and at 175 W still reset, and the cards run at their
default limits again. They were not caused by firmware version either: freezes kept happening after the GuC 70.83.0
update.

## The stable mode

These three settings run together and are checked before every start (`host/preflight.sh`):

1. **SMT (hyper-threading) off in the BIOS.**
2. **Every card's root link at PCIe Gen4 x16 instead of Gen5.** `host/gen4.sh` does this through the kernel's
   link-speed cooling devices. The setting is lost at every reboot, so `b70-stable-boot.service` applies it at boot,
   before the server starts. The same service keeps each card's audio function awake. Asleep, the kernel polls those
   functions with config reads several times a second, and that polling was the stuck CPU access in most freeze
   records.
3. **Card-to-card exchanges one at a time** (`OWN_PX_SERIAL=1`). This is the engine's default since build tp115.

Build tp115 was checked in the stable mode with 23 fresh starts, and every output was identical to its reference
(lab record `round19-c115/README.md`). The stable mode costs some prompt-reading speed against Gen5 with overlapped
exchanges. The speeds in the README are all measured in the stable mode.

The stable mode made freezes rarer but did not end them.

## Load the model once per boot

This is the most important rule:

- **Every load at boot passed: 5 of 5**, on 2026-11-17 16:33 and 19:01, 2026-11-18 22:16, and 2026-11-22 10:56
  and 16:02.
- **Every test load started while the machine had been up for a while froze it: 3 of 3.** These were
  2026-11-17 13:30 with `OWN_UP_PAR=2`, 2026-11-17 18:59 with `OWN_UP_PAR=3` and `OWN_PREBUILD=0`, and
  2026-11-22 10:54 with `OWN_PREBUILD=0`, started 7 s after the previous engine stopped. Each froze during the
  weight upload.

So restart the model by rebooting the machine, not with `dsv41 restart`. A warm reload at 1M context can also fail
for a second reason: the host-memory floor check (`OWN_HOST_FLOOR_MIB=1600`). On a 15 GiB host, the driver has not
yet handed back the previous engine's memory.

## Self-recovery

- **The server starts at boot.** It waits for `b70-stable-boot.service`, runs the checks (`server/preflight-serve.sh`
  and `host/preflight.sh`), claims the cards (`state/six.active`) and loads the model in about 31 s. If the engine
  stops, the next request starts it again.
- **The replayed freeze record is not a new fault.** A freeze's error record is printed again in the first seconds
  of the next boot. The start check recognizes exactly that pattern: only machine-check lines, all in the first
  30 s of the boot. It writes an acknowledgment to `state/faults-acked.txt` and continues. Any other fault line, or
  any fault later in the boot, still blocks the start until a person looks at it.
- **The hardware watchdog** (`host/install-host.sh --watchdog`) uses the board's BMC (`ipmi_watchdog`), which
  systemd pings. If Linux stops answering for 3 minutes, the BMC resets the machine. A kernel panic reboots after
  10 s (`kernel.panic = 10`). Check it with `sudo ipmitool mc watchdog get`, and remove it with
  `sudo host/uninstall-host.sh`.

Together: a hang means about 3 minutes until the reset, then the boot, then about 31 s of loading, and the server
is back with no one touching it.

## Do not use

These froze the host or broke exactness on the reference host. [OPTIMIZATIONS.md](OPTIMIZATIONS.md) has the
details.

- `OWN_UP_PAR` below 6: fewer cards uploading at once. 2 of 2 starts froze.
- `OWN_PREBUILD=0`: kernels built at first use. Both test loads that used it froze, but so did every other test
  load in that period, so the switch itself may not be the cause.
- `OWN_XLL`, the `t3k_b300` form, and a GPU sampler in the checks: banned in the lab during the host-freeze hunt.
- Restoring Gen5, SMT, or overlapped exchanges without a long stability test.

## Host memory

The reference host has only 15 GiB of RAM. From the lab log (`chainq118.txt`, 2026-11-17):
- The driver's host pages jumped by 4,965 MiB within half a second when the cards' memory areas were made. While
  the model was loaded, they stood at 5,728 MiB.
- The engine process itself held about 5 GB during the load while its kernels were built.
- Free host memory (MemAvailable) fell to about 2.4 GB during the upload.

The engine refuses to load below its host-memory floor (`OWN_HOST_FLOOR_MIB`) and waits up to 15 s through a dip
during the upload. We run with `vm.swappiness = 1` and 36 GB of swap. With more RAM, none of this is tight.
