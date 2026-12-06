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
from linux_telemetry_inventory import delta_energy, number, optional

VERSION="0.7.0"
FORMAT_VERSION="1.0"
GPU_BACKENDS=("auto","nvidia","amd","none")
RECORDER={"name":"linux_telemetry_inventory","version":VERSION,"mode":"record"}
# Unified format 1.0: all 16 columns, always, in this order.
FIELDS=("timestamp","device_id","source","stage","cpu_temp_c","cpu_temp_max_c","cpu_util_pct","mem_used_pct",
        "gpu_temp_c","gpu_power_w","gpu_util_pct","gpu_clock_mhz","cpu_power_w","cpu_freq_mhz",
        "cpu_throttle_cnt","gpu_throttle_reasons")
VALUE_FIELDS=FIELDS[4:]
# field: (kind, minimum, maximum). A value outside the range is impossible and is written as an empty cell.
LIMITS={"cpu_temp_c":("float",-20,130),"cpu_temp_max_c":("float",-20,130),"cpu_util_pct":("float",0,100),
        "mem_used_pct":("float",0,100),"gpu_temp_c":("float",-20,130),"gpu_power_w":("float",0,1000),
        "gpu_util_pct":("float",0,100),"gpu_clock_mhz":("int",0,10000),"cpu_power_w":("float",0,1000),
        "cpu_freq_mhz":("int",0,10000),"cpu_throttle_cnt":("int",0,None),"gpu_throttle_reasons":("int",0,2**32-1)}
STAGES=("idle","normal","cpu_stress","gpu_stress","poor_cooling","cooldown")
GPU_POWER_LIMIT_FACTOR=1.5  # power reads during the first ~1 s after GPU wake-up can be garbage (590 W on pc2)
# Wake-up transient on pc2 (D3cold -> D0 by nvmlInit): SwThermalSlowdown 0x20 (mask 0x24) at ~40 degC for
# ~11 s, then power and SM clock fall to idle within ~3 s. The record waits it out before the first row.
SW_THERMAL_SLOWDOWN=0x20
GPU_SETTLE_MAX_S=20.
GPU_SETTLE_HOLD_S=3.
GPU_SETTLE_STEP_S=.5
DEVICE_ID=re.compile(r"pc\d+")
LAPTOP_CHASSIS={8,9,10,11,14,30,31,32}
DESKTOP_CHASSIS={3,4,5,6,7,13,15,16,24,35,36}
DMI_PLACEHOLDERS={"","to be filled by o.e.m.","default string","system manufacturer","system product name",
                  "not applicable","not specified","none"}


def iso(second):return datetime.fromtimestamp(second,timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_stem(device_id,second):
    return device_id+"_"+datetime.fromtimestamp(second,timezone.utc).strftime("%Y%m%d_%H%M%S")


def neat(value):
    """JSON thresholds: 100.0 -> 100, other values to 0.1."""
    if value is None:return None
    value=round(float(value),1)
    return int(value) if value.is_integer() else value


def clean(field,value,power_limit=None):
    """Value to write, or None (empty cell) for a gap or an impossible value."""
    if value is None or isinstance(value,bool) or not isinstance(value,(int,float)):return None
    if isinstance(value,float) and not math.isfinite(value):return None
    kind,low,high=LIMITS[field]
    value=int(round(value)) if kind=="int" else round(float(value),1)+0.  # +0. turns -0.0 into 0.0
    if (low is not None and value<low) or (high is not None and value>high):return None
    if field=="gpu_power_w" and power_limit and value>GPU_POWER_LIMIT_FACTOR*power_limit:return None
    return value


def format_row(second,device_id,stage,values,available,power_limit=None):
    """One CSV row: 16 cells; a field absent from fields_available is always empty."""
    row=[iso(second),device_id,"pc",stage]
    for field in VALUE_FIELDS:
        value=clean(field,values.get(field),power_limit) if field in available else None
        row.append("" if value is None else str(value) if LIMITS[field][0]=="int" else f"{value:.1f}")
    return row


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


class CounterIncrements:
    """Increase of cumulative counters since the previous successful read.

    start() takes the baseline read, so the first row already holds a real
    increase. A failed read gives an empty cell and keeps the previous values, so
    the next row carries the whole increase; a decrease restarts from the new read.
    """
    def __init__(self,paths):self.paths=list(paths);self.last=None
    def read_all(self):return [number(path) for path in self.paths]
    def start(self):self.last=self.read_all()
    def step(self):
        try:now=self.read_all()
        except (OSError,ValueError):return None
        old,self.last=self.last,now
        if old is None:return None
        deltas=[b-a for a,b in zip(old,now)]
        return None if any(d<0 for d in deltas) else sum(deltas)


class EnergyPower:
    """CPU package power (W) from RAPL energy_uj; a wrap uses max_energy_range_uj."""
    def __init__(self,zones,monotonic=time.monotonic):self.zones=list(zones);self.monotonic=monotonic;self.last=None
    def read_all(self):return [number(path) for path,_ in self.zones],self.monotonic()
    def start(self):self.last=self.read_all()
    def step(self):
        try:raw,now=self.read_all()
        except (OSError,ValueError):return None  # keep the previous read: next value averages a longer interval
        old,self.last=self.last,(raw,now)
        if old is None or now<=old[1]:return None
        try:total=sum(delta_energy(a,b,maximum)[0] for a,b,(_,maximum) in zip(old[0],raw,self.zones))
        except ValueError:return None
        return total/1e6/(now-old[1])


def online_cpus(root):
    result=[]
    for path in (Path(root)/"sys/devices/system/cpu").glob("cpu[0-9]*"):
        if re.fullmatch(r"cpu\d+",path.name) and optional(path/"online")!="0":result.append(int(path.name[3:]))
    return sorted(result)


def cpu_temperature_sources(root):
    """(paths, crit_c, driver): coretemp "Core N" inputs, or k10temp Tctl on AMD."""
    hwmons=sorted((Path(root)/"sys/class/hwmon").glob("hwmon*"))
    cores=[];crit=[]
    for hwmon in hwmons:
        if optional(hwmon/"name")!="coretemp":continue
        for label in sorted(hwmon.glob("temp*_label")):
            prefix=label.name[:-len("_label")]
            if re.fullmatch(r"Core \d+",optional(label) or "") and (hwmon/(prefix+"_input")).exists():cores.append(hwmon/(prefix+"_input"))
        for path in hwmon.glob("temp*_crit"):
            try:crit.append(number(path)/1000)
            except (OSError,ValueError):pass
    if cores:return cores,min(crit) if crit else None,"coretemp"
    for hwmon in hwmons:
        if optional(hwmon/"name")!="k10temp":continue
        for label in sorted(hwmon.glob("temp*_label")):
            if optional(label)=="Tctl":return [hwmon/(label.name[:-len("_label")]+"_input")],None,"k10temp"
    return [],None,None


def tcc_offset(root):
    """(offset_c, sysfs path) of the Intel TCC offset (proc_thermal PCI device, readable without root), else (None, None).

    The CPU starts lowering its frequency at TjMax - offset, not at TjMax (pc2: 100 - 8 = 92 degC).
    """
    for path in sorted((Path(root)/"sys/bus/pci/devices").glob("*/tcc_offset_degree_celsius")):
        text=optional(path)
        if text is not None and text.isdigit() and int(text)<64:  # 6-bit field of MSR_TEMPERATURE_TARGET
            return int(text),"/"+str(path.relative_to(root))
    return None,None


def cpu_threshold(tjmax_c,offset,offset_path,driver):
    """cpu_crit_c by the team definition (temperature where the CPU starts to throttle) and its note for meta.json."""
    if tjmax_c is None:
        return None,"cpu_crit_c = null: "+("у k10temp нет temp*_crit (TjMax)" if driver=="k10temp" else "TjMax (coretemp temp*_crit) не найден")
    tjmax=neat(tjmax_c)
    if offset is None:return tjmax,f"cpu_crit_c = TjMax {tjmax} (coretemp temp*_crit); смещение TCC не найдено, берётся TjMax"
    crit=neat(tjmax_c-offset)
    return crit,f"cpu_crit_c = TjMax {tjmax} − смещение TCC {offset} ({offset_path}) = {crit} °C"


def cpufreq_paths(root):
    base=Path(root)/"sys/devices/system/cpu"
    return [p for p in (base/f"cpu{i}/cpufreq/scaling_cur_freq" for i in online_cpus(root)) if p.exists()]


def throttle_paths(root):
    """core_throttle_count once per (package, core_id), package_throttle_count once per package."""
    seen=set();paths=[]
    for index in online_cpus(root):
        base=Path(root)/f"sys/devices/system/cpu/cpu{index}"
        package=optional(base/"topology/physical_package_id");core=optional(base/"topology/core_id")
        for attr,key in (("core_throttle_count",("core",package,core if core is not None else f"cpu{index}")),
                         ("package_throttle_count",("package",package))):
            path=base/"thermal_throttle"/attr
            if key in seen or not path.exists():continue
            seen.add(key);paths.append(path)
    return paths


def rapl_zones(root):
    """Top-level intel-rapl:N zones named package-N only: no psys, subdomains or MMIO duplicates."""
    zones=[]
    for path in sorted((Path(root)/"sys/class/powercap").glob("intel-rapl:*")):
        if not re.fullmatch(r"intel-rapl:\d+",path.name) or not re.fullmatch(r"package-\d+",optional(path/"name") or ""):continue
        limit=optional(path/"max_energy_range_uj")
        zones.append((path/"energy_uj",int(limit) if limit and limit.isdigit() else None))
    return zones


def load_nvml():
    import pynvml
    return pynvml


class Gpu:
    """NVML GPU 0. Each field is a separate call: a failing call empties only its cell."""
    backend="nvml"
    def __init__(self,nv,handle):
        self.nv=nv;h=handle
        name=self.safe(lambda:nv.nvmlDeviceGetName(h))
        self.name=name.decode() if isinstance(name,bytes) else name
        self.slowdown_c=self.safe(lambda:nv.nvmlDeviceGetTemperatureThreshold(h,nv.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN))
        limit=self.safe(lambda:nv.nvmlDeviceGetEnforcedPowerLimit(h))
        self.power_limit_w=limit/1000 if limit else None
        candidates={"gpu_temp_c":lambda:nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),
                    "gpu_power_w":lambda:nv.nvmlDeviceGetPowerUsage(h)/1000,
                    "gpu_util_pct":lambda:nv.nvmlDeviceGetUtilizationRates(h).gpu,
                    "gpu_clock_mhz":lambda:nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM)}
        # Clocks event reasons (driver >= 535), older ThrottleReasons as the fallback.
        for attr in ("nvmlDeviceGetCurrentClocksEventReasons","nvmlDeviceGetCurrentClocksThrottleReasons"):
            reasons=getattr(nv,attr,None)
            if reasons is not None and self.safe(lambda f=reasons:f(h)) is not None:
                candidates["gpu_throttle_reasons"]=lambda f=reasons:int(f(h));break
        # Discovery read only. Garbage power after wake-up lasts ~1 s (several reads): the settle wait,
        # the throw-away read in Probe.prime() and the 1.5 x power limit filter keep it out of the rows.
        self.readers={field:read for field,read in candidates.items() if self.safe(read) is not None}
    @staticmethod
    def safe(read):
        try:return read()
        except Exception:return None
    @classmethod
    def open(cls,loader=load_nvml):
        try:nv=loader();nv.nvmlInit()
        except Exception:return None
        try:
            if nv.nvmlDeviceGetCount()<1:raise LookupError("No NVIDIA GPU")
            return cls(nv,nv.nvmlDeviceGetHandleByIndex(0))
        except Exception:
            cls.safe(nv.nvmlShutdown);return None
    def read(self):
        values={}
        for field,read in self.readers.items():
            try:values[field]=read()
            except Exception:values[field]=None
        return values
    def close(self):self.safe(self.nv.nvmlShutdown)


def _uevent_map(path):
    result={}
    for line in (optional(path) or "").splitlines():
        if "=" in line:
            key,value=line.split("=",1)
            result[key.strip()]=value.strip()
    return result


def _parse_amd_sclk_mhz(path):
    text=optional(path)
    if not text:raise OSError("empty pp_dpm_sclk")
    for line in text.splitlines():
        match=re.search(r"(\d+)\s*[Mm][Hh][Zz]\s*\*",line)
        if match:return int(match.group(1))
    raise ValueError("no active sclk level")


def _amd_hwmon_dir(dev):
    hwmons=sorted((dev/"hwmon").glob("hwmon*"))
    for hwmon in hwmons:
        if optional(hwmon/"name") in ("amdgpu","radeon"):return hwmon
    return hwmons[0] if hwmons else None


def find_amd_gpu_devices(root="/"):
    """Find Linux AMD GPUs (amdgpu/radeon) under /sys/class/drm/cardN, ranked discrete-first."""
    drm=Path(root)/"sys/class/drm"
    found=[]
    for card in sorted(drm.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+",card.name):continue
        dev=card/"device"
        if not dev.is_dir():continue
        uevent=_uevent_map(dev/"uevent")
        driver=uevent.get("DRIVER","")
        vendor=(optional(dev/"vendor") or "").lower()
        hwmon=_amd_hwmon_dir(dev)
        hwmon_name=optional(hwmon/"name") if hwmon else None
        is_amd=(driver in ("amdgpu","radeon") or hwmon_name in ("amdgpu","radeon") or
                (vendor=="0x1002" and ((dev/"gpu_busy_percent").exists() or hwmon is not None)))
        if not is_amd:continue
        has_busy=(dev/"gpu_busy_percent").exists()
        has_temp=hwmon is not None and any(hwmon.glob("temp*_input"))
        has_power=hwmon is not None and ((hwmon/"power1_average").exists() or (hwmon/"power1_input").exists())
        vram_raw=optional(dev/"mem_info_vram_total")
        vram=int(vram_raw) if vram_raw and vram_raw.isdigit() else 0
        card_idx=int(card.name[4:])
        rank=(int(has_temp and has_busy),int(has_temp),int(has_power),vram,-card_idx)
        found.append((rank,card,dev,hwmon,uevent))
    found.sort(key=lambda item:item[0],reverse=True)
    return [(card,dev,hwmon,uevent) for _,card,dev,hwmon,uevent in found]


class AmdGpu:
    """AMD GPU via Linux sysfs/hwmon (amdgpu/radeon, no root required).
    gpu_throttle_reasons is not populated (no NVML-compatible bitmask in sysfs).
    """
    backend="amdgpu"
    def __init__(self,card,dev,hwmon,uevent=None):
        self.card=Path(card);self.dev=Path(dev);self.hwmon=Path(hwmon) if hwmon else None
        uevent=uevent or _uevent_map(self.dev/"uevent")
        self.driver=uevent.get("DRIVER") or (optional(self.hwmon/"name") if self.hwmon else None) or "amdgpu"
        self.name=self._detect_name(uevent)
        self.temp_path,self.slowdown_c=self._detect_temp()
        self.power_path,self.power_limit_w=self._detect_power()
        self.busy_path=self.dev/"gpu_busy_percent" if (self.dev/"gpu_busy_percent").exists() else None
        self.clock_reader=self._detect_clock()
        candidates={}
        if self.temp_path is not None:candidates["gpu_temp_c"]=lambda p=self.temp_path:number(p)/1000
        if self.power_path is not None:candidates["gpu_power_w"]=lambda p=self.power_path:number(p)/1e6
        if self.busy_path is not None:candidates["gpu_util_pct"]=lambda p=self.busy_path:float(number(p))
        if self.clock_reader is not None:candidates["gpu_clock_mhz"]=self.clock_reader
        self.readers={field:read for field,read in candidates.items() if self.safe(read) is not None}
    def _detect_name(self,uevent):
        product=optional(self.dev/"product_name")
        if product and product.lower() not in DMI_PLACEHOLDERS:return product
        pci_id=uevent.get("PCI_ID")
        if pci_id:return f"AMD GPU ({pci_id})"
        dev_id=(optional(self.dev/"device") or "").lower().removeprefix("0x")
        if dev_id:return f"AMD GPU (1002:{dev_id})"
        return f"AMD GPU ({self.card.name})"
    def _detect_temp(self):
        if self.hwmon is None:return None,None
        labeled={}
        for label_path in sorted(self.hwmon.glob("temp*_label")):
            prefix=label_path.name[:-len("_label")]
            inp=self.hwmon/(prefix+"_input")
            if inp.exists():labeled[(optional(label_path) or "").strip().lower()]=(prefix,inp)
        chosen=labeled.get("edge") or labeled.get("junction")
        if chosen is None:
            inputs=sorted(self.hwmon.glob("temp*_input"))
            if inputs:chosen=(inputs[0].name[:-len("_input")],inputs[0])
        if chosen is None:return None,None
        prefix,inp=chosen
        crit=self.safe(lambda p=self.hwmon/(prefix+"_crit"):number(p)/1000)
        if crit is not None and not 0<crit<=130:crit=None
        return inp,crit
    def _detect_power(self):
        if self.hwmon is None:return None,None
        power_path=next((self.hwmon/name for name in ("power1_average","power1_input") if (self.hwmon/name).exists()),None)
        limit=None
        for cap_name in ("power1_cap","power1_cap_default"):
            cap=self.safe(lambda p=self.hwmon/cap_name:number(p)/1e6)
            if cap is not None and cap>0:limit=cap;break
        return power_path,limit
    def _detect_clock(self):
        if self.hwmon is not None:
            for label_path in sorted(self.hwmon.glob("freq*_label")):
                if (optional(label_path) or "").strip().lower()=="sclk":
                    inp=self.hwmon/(label_path.name[:-len("_label")]+"_input")
                    if inp.exists():return lambda p=inp:number(p)/1e6
            if (self.hwmon/"freq1_input").exists():
                return lambda p=self.hwmon/"freq1_input":number(p)/1e6
        if (self.dev/"pp_dpm_sclk").exists():
            return lambda p=self.dev/"pp_dpm_sclk":_parse_amd_sclk_mhz(p)
        return None
    @staticmethod
    def safe(read):
        try:return read()
        except Exception:return None
    @classmethod
    def open(cls,root="/"):
        for card,dev,hwmon,uevent in find_amd_gpu_devices(root):
            gpu=cls(card,dev,hwmon,uevent)
            if gpu.readers:return gpu
        return None
    def read(self):
        values={}
        for field,read in self.readers.items():
            try:values[field]=read()
            except Exception:values[field]=None
        return values
    def close(self):pass


def open_gpu(root="/",nvml_loader=load_nvml,backend="auto"):
    """Open the requested GPU backend: auto (NVIDIA NVML, then AMD sysfs), nvidia, amd or none."""
    backend=(backend or "auto").lower()
    if backend=="none":return None
    if backend=="nvidia":return Gpu.open(nvml_loader) if nvml_loader else None
    if backend=="amd":return AmdGpu.open(root)
    if backend=="auto":
        gpu=Gpu.open(nvml_loader) if nvml_loader else None
        return gpu if gpu is not None else AmdGpu.open(root)
    raise ValueError("unknown gpu backend: "+backend)


def wake_transient(values,warn_c):
    """SwThermalSlowdown (0x20) below the GPU warning temperature: the wake-up transient, not overheating."""
    mask=values.get("gpu_throttle_reasons")
    if not isinstance(mask,int) or isinstance(mask,bool) or not mask&SW_THERMAL_SLOWDOWN:return False
    temp=values.get("gpu_temp_c")
    return warn_c is None or not isinstance(temp,(int,float)) or temp<warn_c


def wait_until(clock,target,stopped):
    """Monotonic wait in short steps, so SIGINT/SIGTERM stay responsive."""
    while not stopped() and (now:=clock.monotonic())<target:clock.sleep(min(target-now,.1))


class Probe:
    """Discovers the sources once; poll() reads one row of raw values (None = read failed)."""
    def __init__(self,root="/",psutil_module=None,nvml_loader=load_nvml,euid=None,monotonic=time.monotonic,gpu_backend="auto"):
        if psutil_module is None:import psutil as psutil_module
        self.root=Path(root);self.ps=psutil_module;self.readers=[];self.primers=[];available=set()
        self.admin_rights=(os.geteuid() if euid is None else euid)==0
        self.gpu_backend_requested=(gpu_backend or "auto").lower()
        def add(fields,read,start=None):
            try:(start or read)()
            except Exception:return
            self.readers.append(read);available.update(fields)
            if start:self.primers.append(start)
        self.temp_paths,self.cpu_crit_c,self.temp_driver=cpu_temperature_sources(self.root)
        if self.temp_paths:add(("cpu_temp_c","cpu_temp_max_c"),self.read_temps)
        # The first cpu_times_percent() call only sets the reference point for the next one.
        add(("cpu_util_pct",),self.read_util,lambda:self.ps.cpu_times_percent(None))
        add(("mem_used_pct",),self.read_memory)
        self.freq_paths=cpufreq_paths(self.root)
        if self.freq_paths:add(("cpu_freq_mhz",),self.read_freq)
        self.throttle=CounterIncrements(throttle_paths(self.root))
        if self.throttle.paths:add(("cpu_throttle_cnt",),lambda:{"cpu_throttle_cnt":self.throttle.step()},self.throttle.start)
        self.rapl=EnergyPower(rapl_zones(self.root),monotonic)
        if self.admin_rights and self.rapl.zones:add(("cpu_power_w",),lambda:{"cpu_power_w":self.rapl.step()},self.rapl.start)
        self.gpu=open_gpu(self.root,nvml_loader=nvml_loader,backend=self.gpu_backend_requested)
        self.gpu_backend=self.gpu.backend if self.gpu else "none"
        if self.gpu and self.gpu.readers:self.readers.append(self.gpu.read);available.update(self.gpu.readers)
        self.available=[f for f in VALUE_FIELDS if f in available]
        self.tcc_offset_c,tcc_path=tcc_offset(self.root)
        crit,cpu_note=cpu_threshold(self.cpu_crit_c,self.tcc_offset_c,tcc_path,self.temp_driver)
        gcrit=neat(self.gpu.slowdown_c) if self.gpu else None
        self.thresholds={"cpu_crit_c":crit,"cpu_warn_c":neat(crit-10) if crit is not None else None,
                         "gpu_crit_c":gcrit,"gpu_warn_c":neat(gcrit-10) if gcrit is not None else None,
                         "gpu_power_limit_w":neat(self.gpu.power_limit_w) if self.gpu else None}
        if self.gpu and self.gpu.backend=="nvml" and gcrit is not None:
            gpu_note="gpu_crit_c = NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, gpu_power_limit_w = NVML enforced power limit"
        elif self.gpu and self.gpu.backend=="amdgpu":
            cap_note=", gpu_power_limit_w = amdgpu hwmon power1_cap" if self.gpu.power_limit_w else ""
            gpu_note=("gpu_crit_c = amdgpu hwmon temp_crit"+cap_note if gcrit is not None
                      else "gpu_crit_c = null: у amdgpu не найден temp_crit"+cap_note)
        elif self.gpu_backend_requested=="none":
            gpu_note="gpu_crit_c = null: запись без GPU (--gpu-backend none)"
        else:
            gpu_note="gpu_crit_c = null: нет поддерживаемой GPU (NVIDIA/AMD) или порога замедления"
        self.thresholds_note=f"{cpu_note}; cpu_warn_c = cpu_crit_c − 10; {gpu_note}; gpu_warn_c = gpu_crit_c − 10"
    def read_temps(self):
        temps=[number(path)/1000 for path in self.temp_paths]
        return {"cpu_temp_c":sum(temps)/len(temps),"cpu_temp_max_c":max(temps)}
    def read_util(self):return {"cpu_util_pct":100-self.ps.cpu_times_percent(None).idle}
    def read_memory(self):
        memory=self.ps.virtual_memory()  # free/total as in M100 mem_free/mem_total, not psutil percent
        return {"mem_used_pct":100*(1-memory.free/memory.total)}
    def read_freq(self):
        freqs=[number(path)/1000 for path in self.freq_paths]  # kHz -> MHz
        return {"cpu_freq_mhz":sum(freqs)/len(freqs)}
    def poll(self):
        values={}
        for read in self.readers:
            try:values.update(read())
            except Exception:pass  # a sensor lost on the fly: empty cell, recording continues
        return values
    def settle_gpu(self,clock,stopped,notify=None,max_s=GPU_SETTLE_MAX_S,hold_s=GPU_SETTLE_HOLD_S,step=GPU_SETTLE_STEP_S):
        """Before the first row: wait while the wake-up transient lasts (bit 0x20 below gpu_warn_c), then
        hold_s more for power and clock to fall to idle; never longer than max_s for the bit. The GPU is
        read every step, which also keeps it awake. A GPU already awake passes at the first read."""
        if not self.gpu:return {"result":"no_gpu","waited_s":0.}
        if "gpu_throttle_reasons" not in self.gpu.readers:return {"result":"no_mask","waited_s":0.}  # transient not visible
        warn=self.thresholds.get("gpu_warn_c");start=clock.monotonic();seen=False;cleared=None;result="stopped"
        while not stopped():
            now=clock.monotonic();values=self.gpu.read()
            if wake_transient(values,warn):
                if not seen and notify:notify(values.get("gpu_throttle_reasons"),values.get("gpu_temp_c"))
                seen=True;cleared=None
                if now-start>=max_s:result="timeout";break
            elif not seen:result="not_needed";break
            else:
                cleared=now if cleared is None else cleared
                if now-cleared>=hold_s:result="settled";break
            wait_until(clock,now+step,stopped)
        return {"result":result,"waited_s":round(clock.monotonic()-start,1),"max_s":max_s,"hold_s":hold_s}
    def prime(self):
        """Fresh reference reads one second before the first row (after discovery and the GPU wait), so the
        first row covers one second like every other row. The GPU read is thrown away."""
        for start in self.primers:
            try:start()
            except Exception:pass  # the discovery reference stays: the first row covers a longer interval
        if self.gpu:self.gpu.read()
    def device(self,model=None):
        dmi=self.root/"sys/class/dmi/id"
        parts=[optional(dmi/name) for name in ("sys_vendor","product_name")]
        detected=" ".join(p for p in parts if p and p.lower() not in DMI_PLACEHOLDERS) or None
        chassis=optional(dmi/"chassis_type");chassis=int(chassis) if chassis and chassis.isdigit() else None
        battery=any(optional(p/"type")=="Battery" for p in (self.root/"sys/class/power_supply").glob("*"))
        kind="ноутбук" if chassis in LAPTOP_CHASSIS else "настольный" if chassis in DESKTOP_CHASSIS else "ноутбук" if battery else None
        cpuinfo=optional(self.root/"proc/cpuinfo") or ""
        cpu=next((line.split(":",1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name") and ":" in line),None)
        release={}
        for line in (optional(self.root/"etc/os-release") or "").splitlines():
            if "=" in line:key,value=line.split("=",1);release[key]=value.strip().strip('"')
        try:ram=math.ceil(self.ps.virtual_memory().total/2**30)  # memory visible to the OS, GiB rounded up
        except Exception:ram=None
        return {"type":kind,"model":model or detected,"cpu":cpu,"gpu":self.gpu.name if self.gpu else None,
                "ram_gb":ram,"os":release.get("PRETTY_NAME") or release.get("NAME"),"kernel":platform.release()}
    def close(self):
        if self.gpu:self.gpu.close()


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
