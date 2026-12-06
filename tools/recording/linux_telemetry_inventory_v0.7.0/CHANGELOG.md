# 0.7.0 - AMD GPU (amdgpu sysfs/hwmon) and explicit --gpu-backend

- New: AMD GPU support in record mode (`AmdGpu` in `linux_record.py`), reading Linux `amdgpu`/`radeon`
  sysfs and hwmon without root and without external commands in the loop:
  - `gpu_temp_c` (`hwmon/temp*_input`, preferring `edge`, fallback `junction` / `temp1_input`) and `gpu_crit_c` (`temp*_crit`);
  - `gpu_power_w` (`hwmon/power1_average`, fallback `power1_input`) and `gpu_power_limit_w` (`power1_cap` / `power1_cap_default`);
  - `gpu_util_pct` (`device/gpu_busy_percent`);
  - `gpu_clock_mhz` (`hwmon/freq*_input` for `sclk`, fallback `device/pp_dpm_sclk` active `*` level);
  - `gpu_throttle_reasons` stays empty and omitted from `fields_available` (no NVML-compatible bitmask in sysfs).
- Multi-GPU AMD ranking: discrete AMD GPU (higher VRAM and sensor coverage) is preferred over AMD iGPU.
- New CLI flag for `--record`: `--gpu-backend {auto,nvidia,amd,none}` (default `auto`: tries NVIDIA NVML first,
  then AMD `amdgpu` sysfs, otherwise records CPU/RAM only). `meta.recording.gpu_backend` records the active backend (`nvml`, `amdgpu`, `none`).
- 79 unit tests pass (including AMD sysfs, discrete vs iGPU ranking, backend switching, and `unified_format.py check`).

# 0.6.0 — record mode

- New: linux_report.py --record --out-dir DIR --device-id pcN [--stage-file PATH] [--duration SEC]
  [--conditions FILE.json] [--device-model MODEL] (implementation: linux_record.py).
- One row per second in the unified data format 1.0: 16 fixed columns, empty cell for a gap;
  poll aligned to the start of the UTC second, timestamp = poll second, no duplicate rows,
  a missed second has no row (counted in meta.recording.missed_seconds); flush after every row.
- Sources as agreed in the format: coretemp "Core N" mean/max (AMD k10temp Tctl), 100 - cpu_times_percent idle,
  memory 100*(1 - free/total), mean scaling_cur_freq, NVML GPU 0 temperature / power (PowerUsage/1000) /
  utilization / SM clock / clocks event reasons (ThrottleReasons fallback), RAPL package-N only (root only).
- GPU power above 1.5 x enforced power limit (garbage reads during ~1 s after wake-up) is written as an empty cell.
- Before the first row: bounded wait for the GPU wake-up transient (bit 0x20 below gpu_warn_c, max 20 s,
  then 3 s hold; pc2 from D3cold: 14 s), result in meta.recording.gpu_settle; then reference reads
  (cpu_times_percent, throttle counters, RAPL, one discarded GPU read) one whole second before the first row,
  so the first row covers one second like every other row.
- Thermal throttle counters: per-step increase, core counter once per (package, core_id), package counter
  once per package, first row relative to the reference read one second before it; failed read carries
  the increase to the next row.
- Stage label read from --stage-file every second; unknown labels written empty and listed in meta.
- meta.json written at start and atomically rewritten on --duration, SIGINT, SIGTERM or error:
  fields_available as discovered, thresholds (cpu_crit_c = TjMax - TCC offset when readable, team decision of
  7 Nov: critical = temperature where the CPU starts to throttle; NVML slowdown; warn = crit - 10; enforced power limit) and thresholds_note,
  device, admin_rights, conditions (+ detected power_mode and ac_power), stages derived from the written
  row labels, recorder {name, version 0.6.0, mode record}; extra block recording with timings.
- In-process reads, no worker processes or nvidia-smi in the loop; pc2 poll 3-8 ms mean, p95 up to 9.5 ms,
  rare outliers up to 70.7 ms while other programs load the CPU at 100 %; no missed seconds in any check.
- Start failures: --conditions with NaN/Infinity/1e999 rejected as an argument error; if meta.json cannot be
  written, the header-only CSV is removed. SIGINT/SIGTERM from argument parsing on (and SIGINT while modules
  load) give exit 130 with one message and no files; record-mode messages are Russian.
- linux_report.py now also works under python -I (own directory appended to sys.path).
- --output default is applied only outside record mode; record-only options without --record are rejected.
- Collector sensors and mini/full report formats unchanged; only version strings moved to 0.6.0.
- REPORT_FORMAT.md / FULL_REPORT_FORMAT.md: version 0.6.0, formats themselves unchanged.
- 122 tests pass: 80 previous (version literals updated) plus 42 record mode checks, including
  a check of the written files with unified_format.check_rows.
- Real pc2 runs: 40 s with stage changes from D3cold, early and late SIGINT/SIGTERM, joint check with the
  experiment controller run_experiment.py (also interrupted); 15 min without stages (6 Nov, before the
  start-up fixes, other programs loaded the laptop) - replaced by the 7 Nov pc2 recordings made by the
  controller: 30 min calibration (1802 rows) and 42 min experiment (2518 rows), 0 missed seconds,
  poll mean 4.6 / 5.1 ms, max 10.6 / 11.3 ms, stages equal to the controller log;
  all files pass unified_format.py check.

# 0.5.0 — task-oriented mini report

- New user entry: linux_report.py --output mini.json [--full-output full.json].
- One scan only; full in-memory acquisition, no temporary full JSON.
- collect_data() returns (full dict, exit code), decoupled from disk output.
- Default: one mini JSON with device properties, flat table, grouped findings/checks.
- Explicit full-output always saves full report_mode=full.
- One row per observed channel, or one unavailable row for an expected feature with no channel.
- mean_read_ms uses successful source acquisitions, excludes failed attempts/warming_up;
  shared acquisitions are explicitly documented as non-additive.
- Units, observed types/fractions/resolution, changed values, intervals/frequency and
  privilege observations remain distinct and do not imply unproved root requirements.
- No sensors/registry/retry/security changes; baseline_only and Ctrl+C retained.
- Legacy collector CLI retained for diagnostic compatibility, not recommended main entry.
- Preflight output validation, no overwrite, optional full failure does not delete mini.
- 80 tests pass: 48 existing collector regressions plus 32 API/formatter/orchestration checks.
- Old user full-report replay and short real subprocess SIGINT tests completed.
- No new full hardware-minute validation on the user's machines performed.
