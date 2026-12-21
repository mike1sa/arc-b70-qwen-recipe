# Freeze / hard-reset investigation — omarchy (MSI X370 XPOWER / Ryzen 7 1700X / Arc Pro B70)

Date: 2026-12-20 (read-only investigation; no services or state were changed)

## Verdict

**Most likely cause: host memory / CPU data-fabric instability (hardware), not the Arc GPU driver and not OOM.**
The strongest direct evidence is a logged uncorrected hardware error that put the machine into a
*data fabric sync flood* — an AMD SoC/IMC/memory-subsystem fatal condition that hard-hangs the box
before anything can flush or panic. The recurring MCE signature is identical on two separate days
(Dec 14 and Dec 20), on different CPU cores, which points at a shared resource (DIMMs / memory
controller / board), not a core-local fault or a software/GPU bug.

Contributing/aggravating factors:
- **3 mismatched DIMMs** in a 4-slot board (`16 GiB BLS16G4D240FSE` + 2× `8 GiB BLE8G4D26AFEA`,
  all dual-rank, 2400 MT/s) on a 1700X / X370 — an unsupported/unbalanced configuration; memory
  instability is the classic trigger for AMD DF sync floods.
- **CPU/RAM-heavy LoRA merge** (`merge_exl3_lora.py`, 12 workers) was running during the 14:24 crash,
  with xe-serve also holding ~20 GiB of RAM-resident resources; no OOM kill was logged, so this is
  stress-triggered hardware failure, not the OOM killer.
- **Idle crashes** (12:17 and ~14:04) with xe-serve loaded but idle also fit known Zen1/X370
  low-load freeze causes: BIOS *Power Supply Idle Control* not at "Typical Current Idle", and/or
  PCIe ASPM L1 (`pcie_aspm=...powersave`, L1 enabled on root port + Intel switch + GPU).
- A hand-rolled fan daemon (`/opt/b70-fan-control/b70fan_daemon.py`) pokes GPU PCODE/MMIO registers
  every 5 min through `/dev/mem` (`iomem=relaxed` in cmdline). Low-probability suspect, but it is an
  out-of-tree root MMIO writer and should be reviewed as a hardening item.

**No evidence for a GPU driver hang or OOM:** zero xe/i915/nvidia resets, zero AER/PCIe errors,
zero hung-task/soft-lockup/thermal messages, zero OOM/oom-kill records in any boot today. The many
xe-serve restarts 10:55–11:27 did **not** coincide with a crash; the first crash was at 12:17,
~50 minutes after the last restart and with the model idle.

## Timeline (PST, 2026-12-20)

| Boot | Start | Last log (death) | Reset reason reported by next boot | Notes |
|---|---|---|---|---|
| -4 | Dec 19 17:53 | 04:34:58 (unclean) | (none printed at -3) | 4th unclean death early today, before bench work |
| -3 | 08:47:08 | **12:17:03** (unclean) | **`0x08000800`: uncorrected error → data fabric sync flood** (logged at start of boot -2) | MCE: CPU10 (17:1:1) MC5_STATUS `0xbea0000000000108` UE, Error Addr `0x0001ffffb3f66a80`, cache level RESV; boot -2 starts 13:36:39 after ~79 min gap (box left frozen/off) |
| -2 | 13:36:39 | **14:04:21** (unclean) | `0x00200800`: ACPI power state transition | Hard power-cycle/reset by user; no MCE/AER/OOM logged before death |
| -1 | 14:06:48 | **14:24:44** (unclean) | `0x00200800`: ACPI power state transition | `merge_exl3_lora.py` started ~14:10:39, completed 2/40 projections by 14:20:10, was running at death (12 workers); xe-serve also resident |
| 0 | 14:25:59 | running at investigation | — | Current boot; xe-serve restarted 14:26, healthy |

`last -x` marks boots -3, -2, -1 (and tty/pts sessions) as `crash` — no shutdown sequence exists in
any of them (no `Stopping`, `Reached target reboot/poweroff`, `systemd-shutdown`). These were hard
hangs / resets, not clean reboots. `/sys/fs/pstore` is empty (no panic captured).

## Key evidence

1. **Fatal hardware error (boot -2, referencing the reset that ended boot -3):**
   - `x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event`
   - `[Hardware Error]: System Fatal error.`
   - `CPU:10 (17:1:1) MC5_STATUS[-|UE|MiscV|AddrV|PCC|TCC|SyndV|-|-|-]: 0xbea0000000000108`
   - `Error Addr: 0x0001ffffb3f66a80`, `IPID: 0x000500b000000000, Syndrome: 0x000000004d000000`,
     `Execution Unit Ext. Error Code: 0`, `cache level: RESV, tx: GEN, mem-tx: GEN`.
   - Same MC5 status/error family appears at boot -8 (Dec 14 20:21:31, CPU3, after sync flood):
     identical `MC5_STATUS 0xbea0000000000108`, `Syndrome 0x000000004d000000` — recurring shared-subsystem
     (Data Fabric / memory controller) fault, 2 events in 6 days, different cores.
   - The error address has high poison/DF bits set (`0x0001ffff...`, far outside the 0x0–0x83f37ffff
     RAM map), so it is not a normal directly-mappable DRAM offset; it is a fabric/IMC error record.

2. **No GPU-driver or PCIe failure evidence:** grep of kernel+system journal for all boots today
   found no `xe` reset/timeout/error, no `AER:` corrected/uncorrected/fatal, no `hung_task`,
   soft lockup, thermal trip, amdgpu/i915 fault, or OOM/oom-kill lines. AER counters on 27:00.0 are all 0.
   (`python3[PID] ... 0000:29:00.0 R/W 0x1381xx` lines every 5 min are just the b70 fan daemon
   telemetry/PCODE-mailbox writes, not errors.)

3. **Workload correlation is weak for GPU, stronger for host memory/CPU:**
   - xe-serve restart storm was 10:55–11:27 (including one `start-limit-hit`); after that it stayed
     up until the 12:17 crash. No crash during the restart storm or during the 09:04/09:05 benchmark runs.
   - 12:17 and 14:04 crashes occurred while the box was effectively idle (background tailscale/neon
     build health checks only).
   - 14:24 crash occurred while `merge_exl3_lora.py` (12 workers, 40-layer 35B model I/O) ran; log
     shows only 2/40 layers completed before the box died. Free RAM at merge start was reported
     `11.17 GiB`; zram was ~0 used; no OOM killer output.

4. **Hardware inventory / state:**
   - CPU: AMD Ryzen 7 1700X (family 23/0x17 model 1, Zen1), microcode `0x8001139`.
   - Board: MSI X370 XPOWER GAMING TITANIUM (MS-7A31), BIOS `1.OA` (2025-09-11).
   - RAM: 31.2 GiB total, **3 of 4 slots populated, mismatched**:
     Channel A: 16 GiB `BLS16G4D240FSE.16FBD` (DDR4-2400, dual rank) + 8 GiB `BLE8G4D26AFEA.16FBD`;
     Channel B: 8 GiB `BLE8G4D26AFEA.16FBD`. All at 2400 MT/s, 1.2 V, ECC none.
   - Memory safety margin currently thin during serving: `xe-serve-qwen4.service` MemoryCurrent
     ~20.9 GiB, MemoryPeak ~24.7 GiB of ~31 GiB RAM, `MemoryMax=infinity`, swap = 7.8 GiB zram only
     (16 KiB used now; no disk swapfile present). Host was upgraded from 15 GiB; merged workloads
     can still push RAM near the ceiling (no OOM logs, but pressure is real).
   - GPU: Arc Pro B70 (0000:29:00.0) behind Intel PCIe switch (27:00.0 upstream 8 GT/s x16;
     **28:01.0 / 29:00.0 report current link 2.5 GT/s x1** — verify; could be a riser/adapter quirk
     or link-degradation issue worth checking, though it is not causing AER errors).
   - PCIe ASPM policy is `[powersave]`; L1 enabled on 00:03.1, 27:00.0, 28:01.0, 29:00.0.
   - Temps normal: CPU Tctl 53.8 °C, GPU pkg/vram 26 °C, NVMe 41 °C; no thermal throttling events.
     b70 fan daemon config sets aggressive 20–100 % curve; sees fan 0–925 RPM telemetry noise.
   - NVMe: 135 unsafe shutdowns / 324 power cycles, media errors 0, 10 % used — confirms a long
     history of unclean power loss (consistent with freezes/hard resets well before today).
   - rasdaemon is active (since 14:31 current boot) but `mce_record`/`mc_event` tables are empty
     (daemon started after today's events; no mcelog DB). pstore empty.

## Recommended mitigations (ordered by expected impact)

1. **Treat RAM as the prime suspect before more LLM work.**
   - Reseat DIMMs; ideally remove the odd 8 GiB module and test with a matched pair (or 2×16 GiB
     A2/B2) at JEDEC 2133–2400, no DOCP/XMP.
   - Run a real **memtest86+** (several full passes, all 4 slots/population) from USB, not just
     4 GiB `memtester`; also run `stress-ng --cpu 16 --vm 8 --vm-bytes 70%` overnight and watch for
     MCE/EDAC/rasdaemon records.
   - Check BIOS SoC/DRAM voltage and update BIOS if newer than 1.OA exists; load defaults, disable
     any memory OC.
2. **Address the Zen1 idle-freeze and PCIe power-state suspects** (cheap, reversible):
   - BIOS: set **Power Supply Idle Control = Typical Current Idle** (classic Zen1 idle freeze fix
     on X370; also relevant to idle deaths at 12:17/14:04). Disable Global C-state Control as a test.
   - Try `pcie_aspm=off` (or at least set policy `performance` / disable ASPM L1 on the Intel
     switch/Arc link) and see if freezes stop; AER counters are clean so this is a hang-suspect, not
     an error-source. Check why GPU/switch link is trained at 2.5 GT/s x1 — inspect riser/adapter
     and slot seating; a degraded/marginal link can also produce platform hangs.
3. **Stop hammering MMIO from the fan daemon during stability testing:** run
   `b70-fan-control.service` in `DRY_RUN=1` (or stop it) while isolating freezes, since it writes
   GPU PCODE registers via `/dev/mem` every 5 min; rule it in/out by A/B test.
4. **Reduce concurrent host load until hardware is proven:** do not run 12-worker LoRA merge while
   xe-serve holds ~20 GiB RAM; use 4–6 workers and set `MemoryHigh`/`MemoryMax` on xe-serve or stop it
   during merges; consider restoring an on-disk swapfile as overflow (only 7.8 GiB zram now).
5. **Capture the next failure:** ensure `rasdaemon` stays enabled, enable pstore/ramoops if the kernel
   config allows, and after any freeze check
   `journalctl -k -b -1 | grep -iE 'Hardware Error|sync flood|AER|MCE'` and `ras-mc-ctl`/`mce_record`.
   If a data-fabric/UMC error recurs on matched DIMMs, suspect CPU IMC or board (RMA path).

## Artifacts / commands used
- `scripts/hostrun.sh journalctl ...` (host journal via docker+nsenter), `last -x`,
  `smartctl`, `sensors`, `dmidecode`, `lspci`, `/sys/bus/pci`, `/sys/fs/pstore`,
  `/var/lib/rasdaemon/ras-mc_event.db`.
- Logs: `/home/game/intel/logs/lora-merge-20261220.log`, `logs/serve-v0150.log`,
  `logs/bench-v0171-*.log`, `/home/game/.pi/agent/sessions/--home-game-intel--/` sessions
  (`ed9e10e5...` covers 13:45–14:24 incl. the merge).
