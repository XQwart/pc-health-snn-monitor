"""Linux sensor discovery and sampling shared with the 0.7.0 recorder."""
import math
import platform
import re
import time
import os
from datetime import datetime, timezone
from pathlib import Path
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


