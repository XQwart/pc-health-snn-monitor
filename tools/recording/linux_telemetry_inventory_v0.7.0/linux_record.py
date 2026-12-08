#!/usr/bin/env python3
"""Record mode 0.7.0: one row per second in the unified telemetry format 1.0.

Sources are discovered once, then read in-process every second (sysfs/procfs, psutil,
NVML for NVIDIA, amdgpu sysfs/hwmon for AMD): no worker processes, shell commands or
nvidia-smi inside the loop. The only external command is `powerprofilesctl get`, run once
at start and once at stop.
Before the first row: a bounded wait for the GPU wake-up transient (Probe.settle_gpu) and fresh
reference reads one second before it (Probe.prime). Writes exactly two files into --out-dir: <device_id>_<YYYYMMDD>_<hhmmss>.csv and
the same stem with .meta.json. Entry point: linux_report.py --record.
"""
from __future__ import annotations
import csv
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode=True
from linux_sensors import (
    VERSION,
    FORMAT_VERSION,
    GPU_BACKENDS,
    RECORDER,
    FIELDS,
    VALUE_FIELDS,
    LIMITS,
    STAGES,
    GPU_POWER_LIMIT_FACTOR,
    SW_THERMAL_SLOWDOWN,
    GPU_SETTLE_MAX_S,
    GPU_SETTLE_HOLD_S,
    GPU_SETTLE_STEP_S,
    DEVICE_ID,
    LAPTOP_CHASSIS,
    DESKTOP_CHASSIS,
    DMI_PLACEHOLDERS,
    iso,
    file_stem,
    neat,
    clean,
    format_row,
    CounterIncrements,
    EnergyPower,
    online_cpus,
    cpu_temperature_sources,
    tcc_offset,
    cpu_threshold,
    cpufreq_paths,
    throttle_paths,
    rapl_zones,
    load_nvml,
    Gpu,
    _uevent_map,
    _parse_amd_sclk_mhz,
    _amd_hwmon_dir,
    find_amd_gpu_devices,
    AmdGpu,
    open_gpu,
    wake_transient,
    wait_until,
    Probe,
    optional,
)

def read_stage(path):
    """First line of the stage file. Missing, empty or unreadable file -> no stage."""
    if path is None:return ""
    try:
        with open(path,encoding="utf-8",errors="replace") as handle:return handle.readline(256).strip()
    except OSError:return ""


class StageRuns:
    """Stages from row labels: a continuous run of one non-empty label.

    start is the first second of the run, end is the second after its last row.
    A missed second (no row) does not split a run; an empty or other label does.
    """
    def __init__(self):self.runs=[];self.previous=None
    def add(self,second,stage):
        if stage and stage==self.previous:self.runs[-1][2]=second+1
        elif stage:self.runs.append([stage,second,second+1])
        self.previous=stage
    def public(self):return [{"stage":s,"start":iso(a),"end":iso(b)} for s,a,b in self.runs]


def power_mode(root="/",which=shutil.which,run=subprocess.run):
    """powerprofilesctl get, else /sys/firmware/acpi/platform_profile. Never called inside the loop."""
    tool=which("powerprofilesctl")
    if tool:
        try:
            result=run([tool,"get"],capture_output=True,text=True,timeout=5,check=False)
            value=result.stdout.strip()
            if result.returncode==0 and re.fullmatch(r"[A-Za-z0-9_-]+",value):return value
        except (OSError,subprocess.SubprocessError):pass
    return optional(Path(root)/"sys/firmware/acpi/platform_profile") or None


def ac_power(root="/"):
    """True if any Mains/USB supply is online, None if the system reports none."""
    states=[]
    for supply in sorted((Path(root)/"sys/class/power_supply").glob("*")):
        if optional(supply/"type") in ("Mains","USB") and optional(supply/"online") in ("0","1"):
            states.append(optional(supply/"online")=="1")
    return any(states) if states else None


def finite_float(text):
    value=float(text)
    if not math.isfinite(value):raise ValueError("out of range number in conditions: "+text)
    return value


def reject_constant(name):raise ValueError("NaN/Infinity are not JSON values: "+name)


def load_conditions(path):
    """JSON object only; NaN, Infinity and 1e999 are rejected here, since meta.json is strict JSON."""
    if path is None:return {}
    data=json.loads(Path(path).read_text(encoding="utf-8"),parse_constant=reject_constant,parse_float=finite_float)
    if not isinstance(data,dict):raise ValueError("conditions file must contain a JSON object")
    return data


def build_meta(device_id,probe,device,conditions,stages,recording):
    return {"format_version":FORMAT_VERSION,"source":"pc","device_id":device_id,"step_s":1,"device":device,
            "admin_rights":probe.admin_rights,"fields_available":list(probe.available),"thresholds":dict(probe.thresholds),
            "thresholds_note":probe.thresholds_note,"conditions":conditions,"stages":stages,"recorder":dict(RECORDER),"recording":recording}


def write_json(path,data):
    """Atomic replace: readers see either the old or the new complete meta.json."""
    payload=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    fd,tmp=tempfile.mkstemp(prefix="."+path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:handle.write(payload);handle.flush();os.fsync(handle.fileno())
        os.chmod(tmp,0o644);os.replace(tmp,path)
    except BaseException:
        try:os.unlink(tmp)
        except OSError:pass
        raise


def timing(values):
    if not values:return None
    ordered=sorted(values)
    return {"mean":round(statistics.mean(ordered),2),"p95":round(ordered[min(len(ordered)-1,math.ceil(.95*len(ordered))-1)],2),
            "max":round(ordered[-1],2)}


class StopFlag:
    """Signal handler only sets a flag, so a row is never cut in the middle."""
    def __init__(self):self.reason=None
    def __call__(self,signum,frame):self.reason=self.reason or signal.Signals(signum).name


def comma(value):return f"{value:.1f}".replace(".",",")


def say(stream,message):
    try:print(message,file=stream,flush=True)
    except OSError:pass  # a closed parent pipe must not prevent finishing meta.json


def not_started(err,reason,phase):
    say(err,"Запись не начата: остановка ("+reason+") "+phase+", файлы не создавались.");return 130


def run_record(args,probe=None,clock=time,out=None,err=None,root="/",stop=None):
    """Record until --duration, SIGINT or SIGTERM. Returns 0 after an orderly stop, 2 on errors,
    130 if stopped before the files were created. `stop` is the flag linux_report installed at start."""
    out=out or sys.stdout;err=err or sys.stderr
    stop=stop if stop is not None else StopFlag();previous={s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
    own_probe=probe is None;handle=meta=meta_path=csv_path=None;code=0
    runs=StageRuns();polls=[];cycles=[];lateness=[]
    recording={"state":"recording","started_at":None,"finished_at":None,"stop_reason":None,"rows":0,
               "missed_seconds":0,"stage_file":args.stage_file is not None,"invalid_stage_labels":[],
               "gpu_backend":None,"gpu_settle":None,"poll_ms":None,"cycle_ms":None,"lateness_ms":None}
    try:
        if stop.reason:return not_started(err,stop.reason,"при запуске")
        conditions={"room_temp_c":None,"surface":None,"notes":None,**load_conditions(args.conditions)}
        out_dir=Path(args.out_dir);out_dir.mkdir(parents=True,exist_ok=True)
        gpu_backend=getattr(args,"gpu_backend",None) or "auto"
        if own_probe:probe=Probe(root=root,gpu_backend=gpu_backend)
        recording["gpu_backend"]=getattr(probe,"gpu_backend","none")
        if stop.reason:return not_started(err,stop.reason,"во время обнаружения датчиков")
        missing=[f for f in VALUE_FIELDS if f not in probe.available]
        if missing:
            hints=[]
            if "cpu_power_w" in missing and not probe.admin_rights:hints.append("мощность процессора — только с правами администратора")
            if gpu_backend=="none":hints.append("режим без GPU")
            hint=" ("+"; ".join(hints)+")" if hints else ""
            say(err,"Нет датчиков, столбцы будут пустыми: "+", ".join(missing)+hint)
        def waking(mask,temp):
            at=f" при {temp:.0f} °C" if isinstance(temp,(int,float)) else ""
            say(err,f"Видеокарта просыпается (маска {mask:#04x}{at}): жду конца перехода, не дольше "
                    f"{GPU_SETTLE_MAX_S:.0f} с, чтобы он не попал в запись.")
        settle=recording["gpu_settle"]=probe.settle_gpu(clock,lambda:stop.reason,waking)
        if stop.reason:return not_started(err,stop.reason,"во время ожидания видеокарты")
        if settle["result"]=="settled":say(err,f"Видеокарта в простое через {comma(settle['waited_s'])} с — начинаю запись.")
        elif settle["result"]=="timeout":
            say(err,f"Переход видеокарты не закончился за {GPU_SETTLE_MAX_S:.0f} с — начинаю запись (бит 0x20 может быть в первых строках).")
        mode=power_mode(root);ac=ac_power(root)
        conditions["power_mode"]=mode if mode is not None else conditions.get("power_mode")
        conditions["ac_power"]=ac if ac is not None else conditions.get("ac_power")
        # One whole second before the first row is kept for the reference reads (Probe.prime).
        first=int(clock.time())+2;stem=file_stem(args.device_id,first)
        csv_path=out_dir/(stem+".csv");path=out_dir/(stem+".meta.json")
        if path.exists() or path.is_symlink():raise FileExistsError(str(path))
        recording["started_at"]=iso(first)
        meta=build_meta(args.device_id,probe,probe.device(args.device_model),conditions,[],recording)
        # Exclusive creation: an existing recording is never overwritten. If meta.json then fails, the CSV is removed.
        handle=os.fdopen(os.open(csv_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644),"w",encoding="utf-8",newline="")
        writer=csv.writer(handle,lineterminator="\n");writer.writerow(FIELDS);handle.flush()
        write_json(path,meta);meta_path=path
        say(out,"RECORDING "+str(csv_path.resolve()))
        while not stop.reason and (wake:=clock.time())<first-1:clock.sleep(min(first-1-wake,.1))
        if not stop.reason:probe.prime()
        end=first+args.duration if args.duration else None
        target=first;last=None;power_limit=probe.thresholds.get("gpu_power_limit_w")
        while True:
            if end is not None and target>=end:recording["stop_reason"]="duration";break
            # Sleep to the start of the target UTC second (short steps keep SIGINT/SIGTERM responsive).
            while not stop.reason and (wake:=clock.time())<target:clock.sleep(min(target-wake,.1))
            if stop.reason:break
            # Timestamp = poll time rounded down to the second. wake >= target = last+1, so a late
            # cycle or a clock stepped back can skip a second but never repeat one.
            second=int(wake)
            if end is not None and second>=end:recording["stop_reason"]="duration";break
            started=clock.monotonic()
            label=read_stage(args.stage_file);stage=label if label in STAGES else ""
            if label and not stage and label not in recording["invalid_stage_labels"]:
                recording["invalid_stage_labels"].append(label)
                say(err,"Неизвестная метка этапа «"+label+"» — stage пустой. Допустимо: "+", ".join(STAGES))
            row=format_row(second,args.device_id,stage,probe.poll(),probe.available,power_limit)
            polled=clock.monotonic()
            writer.writerow(row);handle.flush()
            polls.append((polled-started)*1000);cycles.append((clock.monotonic()-started)*1000);lateness.append((wake-target)*1000)
            if last is not None and second>last+1:recording["missed_seconds"]+=second-last-1  # late cycle: missed second has no row
            runs.add(second,stage);recording["rows"]+=1;last=second;target=second+1
        if stop.reason:recording["stop_reason"]=stop.reason
    except Exception as exc:
        code=2;recording["stop_reason"]="error: "+type(exc).__name__
        say(err,"Ошибка режима записи: "+type(exc).__name__+": "+str(exc))
    finally:
        if handle is not None:
            try:handle.flush();os.fsync(handle.fileno())
            except OSError as exc:code=2;say(err,"Ошибка записи CSV: "+type(exc).__name__)
            finally:
                try:handle.close()
                except OSError:code=2
            if meta_path is None:  # meta.json was not written: no orphan CSV (it holds only the header)
                try:csv_path.unlink()
                except OSError:pass
        if meta_path is not None:
            try:
                recording.update(state="finished",finished_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 poll_ms=timing(polls),cycle_ms=timing(cycles),lateness_ms=timing(lateness))
                mode=power_mode(root);ac=ac_power(root)
                if mode is not None and mode!=meta["conditions"].get("power_mode"):recording["power_mode_at_stop"]=mode
                if ac is not None and ac!=meta["conditions"].get("ac_power"):recording["ac_power_at_stop"]=ac
                meta["stages"]=runs.public();write_json(meta_path,meta)
                p=recording["poll_ms"] or {"mean":0,"p95":0,"max":0}
                say(out,f"Запись остановлена ({recording['stop_reason']}): строк {recording['rows']}, пропущено секунд "
                        f"{recording['missed_seconds']}, опрос {comma(p['mean'])} мс в среднем, 95 % — {comma(p['p95'])} мс, "
                        f"максимум {comma(p['max'])} мс. meta: {meta_path.resolve()}")
            except Exception as exc:code=2;say(err,"Не удалось дописать meta.json: "+type(exc).__name__+": "+str(exc))
        if own_probe and probe is not None:probe.close()
        for s,h in previous.items():signal.signal(s,h)
    return code
