#!/usr/bin/env python3
"""Experiment controller for task 4 (experiment protocol of the team): stages, loads, 95 degC guard, recorder.

    python run_experiment.py [--recorder PATH/linux_report.py] --device-id pc2 --out-dir DIR --room-temp 23
                             [--surface стол] [--go-file PATH] [--short] [--skip-poor-cooling]
                             [--gpu auto|nvidia|amd|none] [--no-gpu] [--skip-gpu-stress]
                             [--device-model MODEL] [--notes TEXT] [--blender PATH] [--calibration]

Stages: idle 5 min -> normal 5 -> cooldown 4 -> cpu_stress 5 -> cooldown 4 -> gpu_stress 5 -> cooldown 4
-> poor_cooling up to 5 (only after a human confirmation) -> cooldown 4 (team decision of 7 Nov: poor_cooling 5 min).
With --no-gpu / --gpu none (or automatically when no NVIDIA/AMD GPU is found) or --skip-gpu-stress,
gpu_stress and its trailing cooldown are omitted (7 stages: idle -> normal -> cooldown -> cpu_stress
-> cooldown -> poor_cooling -> cooldown).
GPU backends: NVIDIA (NVML + Blender OptiX/CUDA), AMD (Linux amdgpu sysfs/hwmon + Blender HIP), or none (CPU/RAM only).
--calibration writes the separate calibration record instead (metrics task, variant A):
idle 10 min -> normal 20 min with the same 25 % load, no stress, no Blender, no confirmation;
run it right after the experiment, into its own folder.
The record mode runs as a subprocess with --stage-file and --conditions; the stage label is changed
by atomically replacing the stage file. The recorder polls at whole seconds. Loads are switched just
after a poll (x + 0.05 s) and the new label is written in the middle of that second (x + 0.5 s), so
row x+1, whose CPU use covers (x, x+1], is the first row of the new stage and already has its load.
Every second the hottest CPU core is checked: above 95 degC the load is removed at once and the
experiment goes to cooldown. Stage durations run on the boot-time clock: a stall (suspend, SIGSTOP)
fails the run instead of being caught up, a wall clock step is logged. Loads stop by themselves when
the controller dies or stops ticking (heartbeat file); the recorder gets SIGINT when it dies. Sleep is
blocked with systemd-inhibit while the experiment runs. At the end the recorder receives SIGINT, the
record is cross-checked and DIR/experiment_log.json is written.
Machine-readable stdout lines: WAITING_FOR_GO poor_cooling, POOR_COOLING_DONE and the last line
DONE|INTERRUPTED|FAILED <csv> <meta>. Exit codes: 0 done, 1 error during the run, 2 error before
the start, 3 all stages run but the record failed the self-check, 130 interrupted.
Standard library and psutil only.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:import psutil
except ImportError:psutil=None

VERSION="1.2.0"
LOG_VERSION=2
GPU_MODES=("auto","nvidia","amd","none")
TEMP_LIMIT_C=95.
MISSING_TEMP_LIMIT=3        # seconds without a CPU temperature under load -> the load is removed
STAGE_PLAN=(("idle",300),("normal",300),("cooldown",240),("cpu_stress",300),("cooldown",240),
            ("gpu_stress",300),("cooldown",240),("poor_cooling",300),("cooldown",240))
CALIBRATION_PLAN=(("idle",600),("normal",1200))
SHORT_SECONDS={"idle":12,"normal":12,"cooldown":10,"cpu_stress":12,"gpu_stress":15,"poor_cooling":12}
STAGE_LOAD={"idle":None,"normal":"cpu_25","cooldown":None,"cpu_stress":"cpu_100","gpu_stress":"gpu_blender","poor_cooling":"cpu_100"}
NORMAL_WORK_MS,NORMAL_PERIOD_MS=25,100
LOAD_MARGIN_S=30            # loads stop themselves this long after their stage; normally they are killed at the boundary
LOAD_PHASE_S=.05            # loads switch this long after a whole second, i.e. just after the recorder's poll
LABEL_PHASE_S=.5            # labels are written in the middle of the second, between two polls
LABEL_SAFE=(.15,.85)        # never closer to a whole second (a poll): a late label waits for the next middle
STALL_LIMIT_S=2.            # a tick this late: the controller or the computer was stopped -> the run fails
CLOCK_STEP_S=.25            # wall clock moved against the boot-time clock by more than this -> clock_step
HEARTBEAT_LIMIT_S=3.        # loads stop by themselves when the controller has not ticked for this long
GPU_WARMUP_S=10
GPU_UTIL_MIN_PCT=80.
PROGRESS_EVERY_S=60
REMIND_EVERY_S=120
FOREIGN_LIMIT_PCT={"idle":15.,"cooldown":15.,"normal":45.}  # system CPU use above this is somebody else's
FOREIGN_HOLD_S=5            # seconds in a row above (below) the limit that open (close) an episode
FOREIGN_SKIP_S=2            # first seconds of a stage are transitional
PRESTART_S=5
PRESTART_LIMIT_PCT=10.
# Record fields per GPU mode (unified data format 1.0: CPU+RAM are mandatory; GPU fields depend on gpu_mode).
CPU_REQUIRED_FIELDS=("cpu_temp_c","cpu_temp_max_c","cpu_util_pct","mem_used_pct")
NVIDIA_REQUIRED_FIELDS=("gpu_temp_c","gpu_util_pct","gpu_power_w")
AMD_REQUIRED_FIELDS=("gpu_temp_c","gpu_util_pct")
AMD_PASSIVE_REQUIRED_FIELDS=("gpu_temp_c",)
REQUIRED_FIELDS=CPU_REQUIRED_FIELDS+NVIDIA_REQUIRED_FIELDS
CPU_WANTED_FIELDS=("cpu_freq_mhz","cpu_throttle_cnt")
NVIDIA_WANTED_FIELDS=("gpu_clock_mhz","gpu_throttle_reasons")
AMD_WANTED_FIELDS=("gpu_power_w","gpu_clock_mhz")
WANTED_FIELDS=CPU_WANTED_FIELDS+NVIDIA_WANTED_FIELDS
# Expected stage level in the record (mean without the first row; gpu_stress without GPU_WARMUP_S rows).
STAGE_EXPECT={"idle":("cpu_util_pct",None,15.),"cooldown":("cpu_util_pct",None,15.),"normal":("cpu_util_pct",15.,45.),
              "cpu_stress":("cpu_util_pct",80.,None),"poor_cooling":("cpu_util_pct",80.,None),
              "gpu_stress":("gpu_util_pct",GPU_UTIL_MIN_PCT,None)}
SUMMARY_FIELDS=("cpu_util_pct","gpu_util_pct","cpu_temp_max_c","cpu_throttle_cnt")
INHIBIT_WHAT="sleep:idle:handle-lid-switch"
STAGE_FILE_NAME="stage.txt"
HEARTBEAT_NAME=".heartbeat"
LOG_NAME="experiment_log.json"
CONDITIONS_NAME="conditions.json"
EXIT_RECORD_INVALID=3
HERE=Path(__file__).resolve().parent
BLENDER_SCRIPT=HERE/"blender_gpu_load.py"
OUTPUT_LOCK=threading.Lock()
BOOT_CLOCK=getattr(time,"CLOCK_BOOTTIME",None)
TSTP=[]                     # Ctrl+Z presses, reported by the next tick (a signal handler must not print)

# Pure standard library worker: one per logical CPU, pinned, no nice (real load is required).
# It stops by itself after its deadline, when the controller disappears or when the controller's
# heartbeat (boot-time stamp in a file) is older than the limit: a stopped controller cannot keep it.
BURN_CODE=r"""
import os,struct,sys,time
cpu,work,period,deadline,parent=int(sys.argv[1]),float(sys.argv[2])/1e3,float(sys.argv[3])/1e3,float(sys.argv[4]),int(sys.argv[5])
beat,limit=(sys.argv[6],float(sys.argv[7])) if len(sys.argv)>7 else (None,None)
try:os.sched_setaffinity(0,{cpu})
except OSError:pass
fd=os.open(beat,os.O_RDONLY) if beat else None
def alive():
    if os.getppid()!=parent:return False
    if fd is None:return True
    try:stamp,=struct.unpack("<d",os.pread(fd,8,0))
    except (OSError,struct.error):return False
    return time.clock_gettime(time.CLOCK_BOOTTIME)-stamp<limit
end=time.monotonic()+deadline;tick=time.monotonic();x=1.
while tick<end and alive():
    busy=tick+work
    while time.monotonic()<busy:
        for _ in range(500):x=(x*1.000001+.5)%1e6
    tick+=period
    pause=tick-time.monotonic()
    if pause>0:time.sleep(pause)
    elif work<period:tick=time.monotonic()
"""


class RecorderLost(RuntimeError):
    pass


class SetupError(RuntimeError):
    """The run cannot give a usable record: stopped before the first stage."""


class Stalled(RuntimeError):
    def __init__(self,late):
        super().__init__(f"управляющий скрипт не работал {late:.0f} с");self.late=late


class Interrupted(Exception):
    pass


def say(*parts,stream=None):
    """Every message is flushed at once; a closed terminal must not break the cleanup."""
    with OUTPUT_LOCK:
        try:print(*parts,flush=True,file=stream or sys.stdout)
        except (OSError,ValueError):pass


def boot_time():
    """Monotonic clock that also counts suspend: a sleeping computer shows up as a stall."""
    return time.clock_gettime(BOOT_CLOCK) if BOOT_CLOCK is not None else time.monotonic()


def iso(t):return datetime.fromtimestamp(math.floor(t+1e-6),timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_ms(t):return datetime.fromtimestamp(t,timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]+"Z"


def parse_iso(text):return datetime.strptime(text,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def clock_text(t=None):return datetime.fromtimestamp(time.time() if t is None else t).strftime("%H:%M:%S")


def span(seconds):
    seconds=int(round(seconds));return f"{seconds//60}:{seconds%60:02d}"


def build_plan(short=False,skip_poor_cooling=False,calibration=False,skip_gpu_stress=False):
    """Stage list as in the experiment protocol (experiment or calibration record); --short keeps the
    order with 10-15 s stages. skip_gpu_stress drops gpu_stress and its trailing cooldown."""
    plan=[];skip_next_cooldown=False
    for stage,seconds in CALIBRATION_PLAN if calibration else STAGE_PLAN:
        if skip_gpu_stress and not calibration and stage=="gpu_stress":
            skip_next_cooldown=True;continue
        if skip_next_cooldown and stage=="cooldown":
            skip_next_cooldown=False;continue
        if skip_poor_cooling and stage=="poor_cooling":break  # its trailing cooldown is dropped as well
        plan.append({"stage":stage,"duration_s":SHORT_SECONDS[stage] if short else seconds,"load":STAGE_LOAD[stage]})
    return plan


def _read_text(path):
    try:return Path(path).read_text(encoding="utf-8",errors="replace").strip()
    except OSError:return None


def _uevent_map(path):
    result={}
    for line in (_read_text(path) or "").splitlines():
        if "=" in line:
            key,value=line.split("=",1)
            result[key.strip()]=value.strip()
    return result


def find_amd_gpu_sysfs(root="/"):
    """Find best AMD GPU (amdgpu/radeon) under /sys/class/drm/cardN, ranked discrete-first."""
    drm=Path(root)/"sys/class/drm"
    candidates=[]
    for card in sorted(drm.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+",card.name):continue
        dev=card/"device"
        if not dev.is_dir():continue
        uevent=_uevent_map(dev/"uevent")
        driver=uevent.get("DRIVER","")
        vendor=(_read_text(dev/"vendor") or "").lower()
        hwmons=sorted((dev/"hwmon").glob("hwmon*"))
        hwmon=next((h for h in hwmons if _read_text(h/"name") in ("amdgpu","radeon")),hwmons[0] if hwmons else None)
        hwmon_name=_read_text(hwmon/"name") if hwmon else None
        is_amd=(driver in ("amdgpu","radeon") or hwmon_name in ("amdgpu","radeon") or
                (vendor=="0x1002" and ((dev/"gpu_busy_percent").exists() or hwmon is not None)))
        if not is_amd:continue
        temp_path=None
        if hwmon is not None:
            labeled={}
            for lp in sorted(hwmon.glob("temp*_label")):
                inp=hwmon/(lp.name[:-len("_label")]+"_input")
                if inp.exists():labeled[(_read_text(lp) or "").lower()]=inp
            temp_path=labeled.get("edge") or labeled.get("junction")
            if temp_path is None:
                inputs=sorted(hwmon.glob("temp*_input"))
                temp_path=inputs[0] if inputs else None
        busy_path=dev/"gpu_busy_percent" if (dev/"gpu_busy_percent").exists() else None
        has_power=hwmon is not None and ((hwmon/"power1_average").exists() or (hwmon/"power1_input").exists())
        vram_raw=_read_text(dev/"mem_info_vram_total")
        vram=int(vram_raw) if vram_raw and vram_raw.isdigit() else 0
        card_idx=int(card.name[4:])
        rank=(int(temp_path is not None and busy_path is not None),int(temp_path is not None),int(has_power),vram,-card_idx)
        name=_read_text(dev/"product_name") or (f"AMD GPU ({uevent['PCI_ID']})" if uevent.get("PCI_ID") else f"AMD GPU ({card.name})")
        candidates.append((rank,{"card":card,"dev":dev,"hwmon":hwmon,"temp_path":temp_path,"busy_path":busy_path,"name":name}))
    if not candidates:return None
    candidates.sort(key=lambda item:item[0],reverse=True)
    return candidates[0][1]


def has_nvidia_gpu(root="/"):
    """True when the Linux NVIDIA driver exposes a GPU under /proc/driver/nvidia/gpus or /sys/class/drm."""
    proc_gpus=Path(root)/"proc/driver/nvidia/gpus"
    try:
        if proc_gpus.is_dir() and any(proc_gpus.iterdir()):return True
    except OSError:pass
    for card in sorted((Path(root)/"sys/class/drm").glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+",card.name):continue
        if _uevent_map(card/"device/uevent").get("DRIVER")=="nvidia":return True
    return False


def detect_gpu_mode(requested="auto",root="/"):
    """Resolve requested GPU mode (auto/nvidia/amd/none) into concrete nvidia/amd/none."""
    requested=(requested or "auto").lower()
    if requested in ("nvidia","amd","none"):return requested
    if has_nvidia_gpu(root):return "nvidia"
    if find_amd_gpu_sysfs(root) is not None:return "amd"
    return "none"


def default_recorder_path():
    """Sibling linux_report.py in the unpacked archive, if present."""
    parent=HERE.parent
    for pattern in ("linux_telemetry_inventory_v0.7.0/linux_report.py","linux_telemetry_inventory_v0.6.0/linux_report.py",
                    "linux_telemetry_inventory*/linux_report.py"):
        for candidate in sorted(parent.glob(pattern),reverse=True):
            if candidate.is_file():return candidate
    return None


def write_stage(path,stage):
    """Atomic replace: a reader sees the old or the new complete label, never a partial file.
    One line without a trailing newline; an empty file means no stage."""
    path=Path(path)
    fd,temporary=tempfile.mkstemp(prefix="."+path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:handle.write(stage or "")
        os.chmod(temporary,0o644);os.replace(temporary,path)
    except BaseException:
        try:os.unlink(temporary)
        except OSError:pass
        raise


def write_json(path,data):
    path=Path(path)
    fd,temporary=tempfile.mkstemp(prefix="."+path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:
            json.dump(data,handle,ensure_ascii=False,indent=2);handle.write("\n")
        os.chmod(temporary,0o644);os.replace(temporary,path)
    except BaseException:
        try:os.unlink(temporary)
        except OSError:pass
        raise


def cpu_temp_reading(temps=None):
    """Hottest CPU temperature with its source, as cpu_temp_max_c: coretemp "Core N"; AMD k10temp Tctl/Tdie."""
    if temps is None:
        try:temps=psutil.sensors_temperatures()
        except (OSError,AttributeError):return None,None
    cores=[s.current for s in temps.get("coretemp",[]) if s.label.startswith("Core ") and s.current is not None]
    if cores:return max(cores),"coretemp «Core N» (максимум по ядрам)"
    amd=[s.current for name in ("k10temp","zenpower") for s in temps.get(name,[]) if s.label in ("Tctl","Tdie")]
    if amd:return max(amd),"k10temp Tctl/Tdie"
    return None,None


def cpu_temp_max():return cpu_temp_reading()[0]


def own_pids():
    """The controller and everything it started: excluded when looking for other programs' load."""
    me=psutil.Process()
    try:return {me.pid}|{child.pid for child in me.children(recursive=True)}
    except psutil.Error:return {me.pid}


def process_times(exclude=()):
    """{pid: (name, user + system CPU seconds)} of all processes except `exclude`."""
    result={}
    for proc in psutil.process_iter(["name","cpu_times"]):
        times=proc.info.get("cpu_times")
        if proc.pid in exclude or times is None:continue
        result[proc.pid]=(proc.info.get("name") or "?",times.user+times.system)
    return result


def busiest(before,after,seconds,count=3):
    """Top processes between two process_times() snapshots; cpu_pct is per one logical CPU, like top."""
    rows=[]
    for pid,(name,total) in after.items():
        if pid in before and before[pid][0]==name and seconds>0:
            pct=(total-before[pid][1])/seconds*100
            if pct>=2:rows.append({"pid":pid,"name":name,"cpu_pct":round(pct,1)})
    return sorted(rows,key=lambda row:-row["cpu_pct"])[:count]


def busiest_text(rows):return ", ".join(f"{row['name']} ({row['pid']}) {row['cpu_pct']:.0f} %" for row in rows) or "не определены"


def kill_tree(proc,grace=3.):
    """SIGTERM to the process group and to every descendant, SIGKILL after grace; returns surviving PIDs."""
    try:
        root=psutil.Process(proc.pid);family=[root]+root.children(recursive=True)
    except psutil.NoSuchProcess:family=[]
    if proc.poll() is None:
        try:os.killpg(proc.pid,signal.SIGTERM)
        except (ProcessLookupError,PermissionError):pass
    for member in family:
        try:member.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(family,timeout=grace)
    for member in alive:
        try:member.kill()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(alive,timeout=2.)
    try:proc.wait(timeout=1.)
    except subprocess.TimeoutExpired:pass
    return [member.pid for member in alive]


def pump(stream,handler):
    try:
        for line in stream:handler(line.rstrip("\n"))
    except (OSError,ValueError):pass


def parent_death(signum):
    """preexec_fn for a child started from the main thread before any other thread: the kernel sends
    it signum when the controller dies, even by SIGKILL (prctl PR_SET_PDEATHSIG). None without prctl."""
    try:
        import ctypes
        prctl=ctypes.CDLL(None,use_errno=True).prctl
    except (ImportError,OSError,AttributeError):return None
    parent=os.getpid()
    def setup():
        prctl(1,int(signum),0,0,0)            # PR_SET_PDEATHSIG
        if os.getppid()!=parent:os._exit(1)   # the controller died before prctl took effect
    return setup


class Heartbeat:
    """Boot-time stamp (8 bytes) rewritten every tick. Load processes read it and stop by themselves
    when it is older than HEARTBEAT_LIMIT_S: a stopped or hung controller cannot leave a load running."""
    def __init__(self,path,clock=boot_time):
        self.path=Path(path);self.clock=clock
        self.fd=os.open(self.path,os.O_RDWR|os.O_CREAT|os.O_TRUNC,0o644);self.beat()
    def beat(self):
        if self.fd is not None:os.pwrite(self.fd,struct.pack("<d",self.clock()),0)
    def close(self):
        if self.fd is None:return
        os.close(self.fd);self.fd=None
        try:self.path.unlink()
        except OSError:pass


class CpuLoad:
    """One pinned worker per logical CPU; work_ms == period_ms means 100 %."""
    def __init__(self,cpus,work_ms,period_ms,deadline_s,heartbeat=None,heartbeat_limit=HEARTBEAT_LIMIT_S):
        self.cpus=list(cpus);self.work_ms=work_ms;self.period_ms=period_ms;self.deadline_s=deadline_s
        self.heartbeat=heartbeat;self.heartbeat_limit=heartbeat_limit;self.procs=[];self.result=None
    def start(self):
        parent=str(os.getpid());beat=[str(self.heartbeat),f"{self.heartbeat_limit:g}"] if self.heartbeat else []
        for cpu in self.cpus:
            self.procs.append(subprocess.Popen([sys.executable,"-I","-c",BURN_CODE,str(cpu),str(self.work_ms),str(self.period_ms),
                                                str(self.deadline_s),parent,*beat],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                                               stderr=subprocess.DEVNULL,start_new_session=True))
    def info(self):return {"pids":[proc.pid for proc in self.procs],"cpus":self.cpus,"work_ms":self.work_ms,"period_ms":self.period_ms}
    def poll(self):
        codes=[proc.poll() for proc in self.procs]
        return next((code for code in codes if code is not None),None)
    def stop(self):
        if self.result is not None:return self.result
        started=time.monotonic()
        for proc in self.procs:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for proc in self.procs:
            try:proc.wait(timeout=5.)
            except subprocess.TimeoutExpired:pass
        self.result={"stopped_at":iso_ms(time.time()),"stop_ms":round((time.monotonic()-started)*1e3,1),
                     "survivors":[proc.pid for proc in self.procs if proc.poll() is None]}
        return self.result


class BlenderLoad:
    """blender -b --factory-startup --python blender_gpu_load.py -- --seconds N, in its own process group.
    Blender watches the controller's PID and heartbeat and quits by itself when either is gone."""
    def __init__(self,blender,seconds,script=BLENDER_SCRIPT,heartbeat=None,heartbeat_limit=HEARTBEAT_LIMIT_S,vendor=None):
        self.command=[str(blender),"-b","--factory-startup","--python",str(script),"--","--seconds",str(int(math.ceil(seconds))),
                      "--parent-pid",str(os.getpid())]+(["--vendor",vendor] if vendor in ("nvidia","amd") else [])+(
                      ["--heartbeat",str(heartbeat),"--heartbeat-limit",f"{heartbeat_limit:g}"] if heartbeat else [])
        self.proc=None;self.lines=[];self.errors=[];self.threads=[];self.result=None;self.started=None
    def start(self):
        self.started=time.monotonic()
        self.proc=subprocess.Popen(self.command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                   text=True,errors="replace",start_new_session=True)
        keep=lambda line:self.lines.append(line) if line.startswith("GPU_LOAD") and len(self.lines)<50 else None
        def error(line):
            self.errors.append(line);del self.errors[:-30]
        for stream,handler in ((self.proc.stdout,keep),(self.proc.stderr,error)):
            thread=threading.Thread(target=pump,args=(stream,handler),daemon=True);thread.start();self.threads.append(thread)
    def info(self):return {"pid":self.proc.pid if self.proc else None,"command":self.command}
    def poll(self):return self.proc.poll() if self.proc else None
    def tail(self):return [line for line in self.errors if line.strip()][-10:]
    def stop(self):
        if self.result is not None:return self.result
        if self.proc is None:
            self.result={"survivors":[]};return self.result
        early=self.proc.poll();started=time.monotonic()
        survivors=kill_tree(self.proc,grace=1.)
        stop_ms=round((time.monotonic()-started)*1e3,1)
        for thread in self.threads:thread.join(timeout=2.)
        for stream in (self.proc.stdout,self.proc.stderr):stream.close()
        self.result={"stopped_at":iso_ms(time.time()),"stop_ms":stop_ms,"survivors":survivors,
                     "exited_before_stop":early is not None,"returncode_before_stop":early,
                     "output":self.lines,"stderr_tail":self.tail()}
        return self.result


class GpuMonitor:
    """GPU utilization during gpu_stress: nvidia-smi -l 1 for NVIDIA, Linux amdgpu sysfs polling for AMD."""
    def __init__(self,clock=time.time,backend="nvidia",root="/"):
        self.clock=clock;self.backend=(backend or "nvidia").lower();self.root=root
        self.proc=None;self.thread=None;self.samples=[];self.error=None;self.t0=None
        self.source="nvidia-smi --query-gpu=utilization.gpu,temperature.gpu -l 1"
        self._stop_event=threading.Event()
    def start(self):
        if self.backend=="amd":return self._start_amd()
        if self.backend!="nvidia":
            self.error=f"мониторинг GPU отключён ({self.backend})";return
        exe=shutil.which("nvidia-smi")
        if exe is None:
            self.error="nvidia-smi не найден";return
        self.t0=self.clock()
        try:self.proc=subprocess.Popen([exe,"--query-gpu=utilization.gpu,temperature.gpu","--format=csv,noheader,nounits","-i","0","-l","1"],
                                       stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,start_new_session=True)
        except OSError as exc:
            self.error="nvidia-smi: "+type(exc).__name__;return
        self.thread=threading.Thread(target=pump,args=(self.proc.stdout,self._line),daemon=True);self.thread.start()
    def _start_amd(self):
        info=find_amd_gpu_sysfs(self.root)
        if info is None or (info["busy_path"] is None and info["temp_path"] is None):
            self.source="amdgpu sysfs";self.error="датчики AMD GPU в sysfs не найдены";return
        self.source=f"amdgpu sysfs ({info['card'].name})"
        self.t0=self.clock()
        def poll_amd():
            while not self._stop_event.is_set():
                util=temp=None
                if info["busy_path"] is not None:
                    raw=_read_text(info["busy_path"])
                    try:util=float(raw) if raw is not None else None
                    except ValueError:util=None
                if info["temp_path"] is not None:
                    raw=_read_text(info["temp_path"])
                    try:temp=round(float(raw)/1000.,1) if raw is not None else None
                    except ValueError:temp=None
                self.samples.append([round(self.clock()-self.t0,1),util,temp])
                if self._stop_event.wait(1.):break
        self.thread=threading.Thread(target=poll_amd,daemon=True);self.thread.start()
    def _line(self,line):
        values=[part.strip() for part in line.split(",")]
        def number(text):
            try:return float(text)
            except ValueError:return None
        if len(values)>=2:self.samples.append([round(self.clock()-self.t0,1),number(values[0]),number(values[1])])
    def stop(self):
        self._stop_event.set()
        if self.proc is not None:  # a reader only: SIGKILL at once, the stage switch must not wait for it
            try:os.killpg(self.proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:self.proc.wait(timeout=2.)
            except subprocess.TimeoutExpired:pass
            if self.thread:self.thread.join(timeout=2.)
            self.proc.stdout.close();self.proc=None
        elif self.thread is not None:
            self.thread.join(timeout=2.);self.thread=None
        return self.summary()
    def summary(self):
        utils=[u for _,u,_ in self.samples if u is not None]
        busy=[u for t,u,_ in self.samples if u is not None and t>=GPU_WARMUP_S]
        temps=[c for _,_,c in self.samples if c is not None]
        mean=lambda values:round(sum(values)/len(values),1) if values else None
        return {"available":bool(utils),"source":self.source,"error":self.error,
                "samples":len(self.samples),"util_mean_pct":mean(utils),"util_mean_after_warmup_pct":mean(busy),"warmup_s":GPU_WARMUP_S,
                "util_min_after_warmup_pct":min(busy) if busy else None,"util_max_pct":max(utils) if utils else None,
                "first_util_80_s":next((t for t,u,_ in self.samples if u is not None and u>=80),None),
                "gpu_temp_max_c":max(temps) if temps else None,"series_t_util_temp":self.samples}


class GoSignal:
    """Human confirmation: the go file appears or is touched again, or Enter when stdin is the terminal and
    the controller is its foreground job. prepare() marks the start of a wait: an Enter typed or a go file
    made before it does not count. A background job never touches the terminal (no SIGTTOU/SIGTTIN stop)."""
    def __init__(self,path=None,tty=False):
        self.path=Path(path) if path else None;self.tty=tty;self.stale=None
    def foreground(self):
        if not self.tty:return False
        try:return os.tcgetpgrp(sys.stdin.fileno())==os.getpgrp()
        except (OSError,ValueError,AttributeError):return False
    def _mtime(self):
        try:return self.path.stat().st_mtime_ns
        except OSError:return None
    def prepare(self):
        self.stale=self._mtime() if self.path is not None else None
        if self.foreground():
            try:
                import termios
                termios.tcflush(sys.stdin,termios.TCIFLUSH)  # an Enter pressed earlier must not count
            except (ImportError,OSError,ValueError):pass
    def early(self):return self.stale is not None
    def check(self):
        if self.path is not None:
            mtime=self._mtime()
            if mtime is not None and mtime!=self.stale:return "file"
        if self.foreground():
            try:
                ready,_,_=select.select([sys.stdin],[],[],0)
                if ready:
                    if sys.stdin.readline():return "enter"
                    self.tty=False  # end of input (Ctrl+D): only the go file is left
            except (OSError,ValueError):pass
        return None
    def hint(self):
        ways=(["нажмите Enter"] if self.tty else [])+([f"выполните touch {self.path}"] if self.path else [])
        return " или ".join(ways)


class ForeignLoad:
    """CPU use of other programs. On idle and cooldown (no load of ours) and on normal (ours is ~25 %) a system
    CPU use above FOREIGN_LIMIT_PCT for FOREIGN_HOLD_S seconds in a row opens an episode in the journal,
    with the busiest processes outside the controller's tree."""
    def __init__(self,log,out=say,cpu_percent=None,snapshot=None):
        self.episodes=log.setdefault("foreign_load",[]);self.out=out
        self.cpu_percent=cpu_percent or (lambda:psutil.cpu_percent(None))
        self.snapshot=snapshot or (lambda:process_times(own_pids()))
        self.entry=None;self.run=[];self.quiet=0;self.episode=None;self.before=None
        self.cpu_percent()
    def sample(self,entry,in_stage_s,second):
        """Called once per tick; the value covers the second that ended at this tick (row `second`)."""
        value=self.cpu_percent()
        if entry is not self.entry:
            self.close();self.entry=entry;self.run=[]
        if self.before is not None:self._name_processes()
        limit=FOREIGN_LIMIT_PCT.get(entry["stage"])
        if limit is None or in_stage_s<FOREIGN_SKIP_S or value is None:
            self.run=[];return
        if value>limit:
            self.quiet=0
            if self.episode is None:
                self.run.append((second,value))
                if len(self.run)>=FOREIGN_HOLD_S:self._open(entry["stage"],limit)
            else:self.episode["values"].append(value);self.episode["last"]=second
        else:
            self.run=[]
            if self.episode is not None:
                self.quiet+=1
                if self.quiet>=FOREIGN_HOLD_S:self.close()
    def _open(self,stage,limit):
        self.episode={"stage":stage,"limit_pct":limit,"first":self.run[0][0],"last":self.run[-1][0],
                      "values":[value for _,value in self.run],"processes":None}
        self.run=[];self.quiet=0;self.before=self.snapshot()
        self.out(f"ВНИМАНИЕ: посторонняя нагрузка на процессор {max(self.episode['values']):.0f} % на этапе {stage} "
                 f"(для этого этапа не больше {limit:.0f} %) — закройте другие программы; время записано в журнал.")
    def _name_processes(self):
        top=busiest(self.before,self.snapshot(),1.);self.before=None
        if self.episode is not None:self.episode["processes"]=top
        self.out("  больше всего загружают процессор: "+busiest_text(top))
    def close(self):
        episode,self.episode=self.episode,None;self.before=None
        if episode is None:return
        values=episode.pop("values")
        self.episodes.append({"stage":episode["stage"],"start":iso(episode.pop("first")),"end":iso(episode.pop("last")+1),
                              "seconds_above":len(values),"cpu_mean_pct":round(sum(values)/len(values),1),
                              "cpu_max_pct":round(max(values),1),**episode})


class SleepInhibitor:
    """systemd-inhibit --what=sleep:idle:handle-lid-switch around `cat` reading a pipe from the controller:
    the lock is held while the experiment runs and released at the end or when the controller dies (EOF)."""
    def __init__(self,why):self.why=why;self.proc=None;self.info=None
    def start(self):
        exe=shutil.which("systemd-inhibit");cat=shutil.which("cat")
        self.info={"active":False,"what":INHIBIT_WHAT,"tool":exe,"error":None}
        if exe is None or cat is None:
            self.info["error"]="systemd-inhibit не найден";return self.info
        try:self.proc=subprocess.Popen([exe,"--what="+INHIBIT_WHAT,"--who=run_experiment","--why="+self.why,"--mode=block",cat],
                                       stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,start_new_session=True)
        except OSError as exc:
            self.info["error"]=type(exc).__name__+": "+str(exc);return self.info
        try:
            self.proc.wait(timeout=1.)  # refused by polkit or logind: exits at once
            self.info["error"]=(self.proc.stderr.read().decode(errors="replace").strip() or f"код {self.proc.returncode}")[:300]
            self.proc.stderr.close();self.proc.stdin.close();self.proc=None
            return self.info
        except subprocess.TimeoutExpired:pass
        try:
            listed=subprocess.run([exe,"--list","--no-pager"],capture_output=True,text=True,errors="replace",timeout=10)
            self.info["listed"]=any(f" {self.proc.pid} " in f" {line} " and "run_experiment" in line for line in listed.stdout.splitlines())
        except (OSError,subprocess.TimeoutExpired):self.info["listed"]=None
        self.info["active"]=True;self.info["pid"]=self.proc.pid
        return self.info
    def stop(self):
        if self.proc is None:return
        try:self.proc.stdin.close()
        except OSError:pass
        try:self.proc.wait(timeout=3.)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:self.proc.wait(timeout=3.)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.proc.stderr.close();self.proc=None


class Experiment:
    """Stage state machine on a one-second grid of the boot-time clock, aligned to the wall clock the
    recorder polls on. Load phase at x+LOAD_PHASE_S (just after the poll at x): temperature check,
    confirmation, stage end, loads off and on. Label phase at x+LABEL_PHASE_S (between polls): the new
    label is written. The poll at x+1 is the first to read it: that second is the logged start of the
    new stage and the end of the previous one (as in meta.stages), and the CPU use of its row, the
    interval (x, x+1], already has the new load. A tick more than STALL_LIMIT_S late (suspend, SIGSTOP)
    removes the load and raises Stalled; missed seconds are never caught up. A wall clock step is
    logged and the phase is re-aligned; stage durations stay real seconds."""
    def __init__(self,plan,loads,stage_file,log,*,read_temp=cpu_temp_max,clock=time.time,mono=boot_time,sleep=time.sleep,
                 go=None,wait_go=True,temp_limit=TEMP_LIMIT_C,recorder_alive=None,gpu_monitor=None,save=None,out=say,
                 cooldown_s=240,load_text=None,heartbeat=None,foreign=None,tstp=None):
        self.plan=[dict(item) for item in plan];self.loads=loads;self.stage_file=stage_file;self.log=log
        self.read_temp=read_temp;self.clock=clock;self.mono=mono;self.sleep=sleep;self.go=go;self.wait_go=wait_go
        self.temp_limit=temp_limit;self.recorder_alive=recorder_alive;self.gpu_monitor=gpu_monitor
        self.save=save or (lambda:None);self.out=out;self.cooldown_s=cooldown_s;self.load_text=load_text or {}
        self.heartbeat=heartbeat;self.foreign=foreign;self.tstp=tstp if tstp is not None else []
        self.idx=-1;self.current=None;self.load=None;self.monitor=None;self.done=False;self.pending=None
        self.waiting=False;self.go_how=None;self.missing=0;self.back_wait=False;self.poor_done=False
        self.k=0;self.anchor=None;self.offset=None;self.stage_k=0;self.wait_k=None;self.back_k=None
        for key in ("stages","temp_stops","events"):log.setdefault(key,[])
        if wait_go and go is None and any(item["stage"]=="poor_cooling" for item in plan):raise ValueError("poor_cooling needs a confirmation source")

    def _sleep_until(self,target):
        while True:
            left=target-self.mono()
            if left<=0:return
            self.sleep(left)

    def _second(self):return math.floor(self.clock())

    def _event(self,kind,**details):
        self.log["events"].append({"time":iso_ms(self.clock()),"kind":kind,**details})

    def _beat(self):
        if self.heartbeat:self.heartbeat()

    def run(self):
        wall,mono=self.clock(),self.mono()
        self.offset=wall-mono;self.anchor=mono+(math.floor(wall)+1+LOAD_PHASE_S-wall);self.k=0
        self._sleep_until(self.anchor);self._beat()
        self._start(0);self._label_phase()
        while not self.done:
            self._next_tick();self._beat();self._tick();self._label_phase()
        if self.foreign:self.foreign.close()

    def _next_tick(self):
        self.k+=1;target=self.anchor+self.k
        self._sleep_until(target)
        late=self.mono()-target
        if late>STALL_LIMIT_S:self._stalled(late)
        if late>=1.:  # no catch-up: the missed seconds are skipped, durations stay real seconds
            skipped=int(late);self.k+=skipped
            self._event("late_tick",stage=self.current["stage"],late_s=round(late,2),skipped_s=skipped)
        wall=self.clock();offset=wall-self.mono();step=offset-self.offset;self.offset=offset
        if abs(step)>CLOCK_STEP_S:
            self.anchor-=(step+.5)%1.-.5  # keep the phases on the wall clock the recorder polls on
            self._event("clock_step",stage=self.current["stage"],step_s=round(step,3))
            self.out(f"ВНИМАНИЕ: системные часы сдвинулись на {step:+.1f} с. Длительности этапов идут по монотонным часам, "
                     "в записи возможен разрыв времени.")

    def _stalled(self,late):
        entry=self.current
        if self.load is not None:self._stop_load(entry)  # first of all: this load ran without the temperature check
        self.log["stall"]={"stage":entry["stage"],"late_s":round(late,1),"time":iso_ms(self.clock())}
        self._event("stall",stage=entry["stage"],late_s=round(late,1))
        self.save()
        raise Stalled(late)

    def _tick(self):
        if self.recorder_alive is not None and not self.recorder_alive():
            raise RecorderLost("режим записи завершился раньше времени")
        if self.tstp:
            self.tstp.clear()
            self.out("Ctrl+Z не приостанавливает эксперимент: нагрузка без контроля температуры опасна. Остановить — Ctrl+C.")
        entry=self.current;elapsed=self.k-self.stage_k
        if self.foreign:self.foreign.sample(entry,elapsed,self._second())
        temp=self.read_temp()
        if temp is not None:entry["cpu_temp_max_c"]=max(temp,entry["cpu_temp_max_c"]) if entry["cpu_temp_max_c"] is not None else temp
        if self.load is not None:
            self.missing=0 if temp is not None else self.missing+1
            if temp is not None and temp>self.temp_limit:return self._trip("temp_limit",temp)
            if self.missing>=MISSING_TEMP_LIMIT:return self._trip("temp_unavailable",None)
            self._check_load(elapsed)
        elif temp is not None and temp>self.temp_limit and not entry.get("hot_without_load"):
            entry["hot_without_load"]=True;self._event("hot_without_load",stage=entry["stage"],cpu_temp_max_c=temp)
            self.out(f"ВНИМАНИЕ: {temp:.0f} °C на этапе {entry['stage']} без нагрузки — проверьте охлаждение")
        if self.back_wait:self._check_back()
        if self.waiting:
            how=self.go.check()
            if how:return self._confirmed(how)
            if (self.k-self.wait_k)%REMIND_EVERY_S==0:
                self.out(f"  жду подтверждения для poor_cooling: положите ноутбук на мягкую поверхность и {self.go.hint()}")
            return
        duration=self.plan[self.idx]["duration_s"]
        if elapsed>=duration:return self._next()
        if elapsed%PROGRESS_EVERY_S==0:
            self.out(f"  {entry['stage']}: {span(elapsed)} из {span(duration)}"+(f", CPU {temp:.0f} °C" if temp is not None else ""))

    def _check_load(self,elapsed):
        code=self.load.poll()
        if code is not None and "load_exited" not in self.current:
            tail=self.load.tail() if hasattr(self.load,"tail") else []
            self.current["load_exited"]={"time":iso_ms(self.clock()),"after_s":elapsed,"returncode":code,"stderr_tail":tail}
            self._event("load_exited",stage=self.current["stage"],returncode=code)
            self.out(f"ВНИМАНИЕ: нагрузка этапа {self.current['stage']} завершилась сама (код {code})"+("; "+tail[-1] if tail else ""))
            self.save()

    def _label(self,stage):
        """Write the label away from whole seconds, where the recorder reads it; return (the first whole second
        whose poll reads it, write time). A label that would fall near a poll (the load phase overran, an
        interrupt) waits for the middle of the next second, so the boundary is never a race with the poll."""
        fraction=self.clock()%1.
        if not LABEL_SAFE[0]<=fraction<=LABEL_SAFE[1]:
            self._event("label_delayed",label=stage,fraction=round(fraction,3))
            self.sleep((LABEL_PHASE_S-fraction)%1.)
        write_stage(self.stage_file,stage);written=self.clock()
        return math.floor(written)+1,written

    def _start(self,idx,closing=None):
        """Load phase of a stage: its load starts now, its label is written in the label phase."""
        self.idx=idx;item=self.plan[idx]
        entry={"stage":item["stage"],"planned_s":item["duration_s"],"load":item["load"],"start":None,"switched_at":None,
               "end":None,"actual_s":None,"ended_by":None,"cpu_temp_max_c":None}
        if item.get("inserted"):entry["inserted_after_temp_stop"]=True
        self.log["stages"].append(entry);self.current=entry;self.missing=0;self.stage_k=self.k
        if item["load"]:
            self.load=self.loads[item["load"]](item["duration_s"])  # referenced before start: abort() can stop a partial start
            began=self.mono()
            try:self.load.start()
            except OSError as exc:
                entry["load_error"]=type(exc).__name__+": "+str(exc)
                self._event("load_error",stage=item["stage"],error=entry["load_error"])
                self.out(f"ОШИБКА: нагрузка этапа {item['stage']} не запущена: {entry['load_error']}")
                self._stop_load(entry)
            else:
                entry["load_info"]=self.load.info();entry["load_started_at"]=iso_ms(self.clock())
                entry["load_start_ms"]=round((self.mono()-began)*1e3,1)
            if item["load"]=="gpu_blender" and self.gpu_monitor is not None:
                self.monitor=self.gpu_monitor();self.monitor.start()
        self.pending={"label":item["stage"],"closing":closing,"opening":entry}

    def _label_phase(self):
        if self.pending is None:return
        self._sleep_until(self.anchor+self.k+LABEL_PHASE_S-LOAD_PHASE_S)
        pending=self.pending
        boundary,written=self._label(pending["label"])
        self.pending=None;closing,opening=pending["closing"],pending["opening"]
        if closing is not None:closing["end"]=iso(boundary)
        if opening is None:
            self.done=True;self.back_wait=False;self.log["experiment_end"]=iso(boundary)
        else:
            opening["start"]=iso(boundary);opening["switched_at"]=iso_ms(written)
            self.log.setdefault("experiment_start",opening["start"])
            item=self.plan[self.idx]
            text=self.load_text.get(item["load"],"без нагрузки") if item["load"] else "без нагрузки"
            limit=" (не дольше; стоп при > 95 °C)" if item["stage"]=="poor_cooling" else ""
            self.out(f"[{clock_text(boundary)}] этап {self.idx+1}/{len(self.plan)}: {item['stage']} — {span(item['duration_s'])}{limit}, {text}")
        self.save()

    def _stop_load(self,entry):
        if self.load is None:return
        entry["load_stop"]=self.load.stop();self.load=None
        if entry["load_stop"].get("survivors"):self.out("ВНИМАНИЕ: не завершились процессы нагрузки: "+str(entry["load_stop"]["survivors"]))

    def _stop_monitor(self,entry,reason=None):
        summary=self.monitor.stop();self.monitor=None
        self.log["gpu_stress_gpu"]=summary  # the per-second series is kept only here
        entry["gpu"]={key:value for key,value in summary.items() if key!="series_t_util_temp"}
        util=summary.get("util_mean_after_warmup_pct")
        if reason=="time" and util is not None and util<GPU_UTIL_MIN_PCT:
            self._event("gpu_load_low",stage=entry["stage"],util_mean_after_warmup_pct=util)
            self.out(f"ВНИМАНИЕ: загрузка видеокарты на gpu_stress в среднем {util:.0f} % (ожидается не меньше {GPU_UTIL_MIN_PCT:.0f} %)")

    def _switch(self,reason):
        """Load phase of a boundary: the finished stage's load goes off now, the next one starts."""
        finished=self.current;last=self.idx+1>=len(self.plan)
        self._stop_load(finished)
        if self.monitor is not None:self._stop_monitor(finished,reason)
        finished["ended_by"]=reason;finished["actual_s"]=self.k-self.stage_k
        if finished["stage"]=="poor_cooling":self._poor_cooling_done(prompt=not last)
        if last:self.pending={"label":"","closing":finished,"opening":None}
        else:self._start(self.idx+1,closing=finished)

    def _poor_cooling_done(self,prompt=True):
        if self.poor_done:return
        self.poor_done=True
        self.out("POOR_COOLING_DONE")
        self.out("Этап с ухудшенным охлаждением окончен: сразу верните ноутбук на стол (твёрдую поверхность).")
        if prompt and self.wait_go and self.go is not None:
            self.go.prepare();self.back_wait=True;self.back_k=self.k
            self.out(f"Когда вернёте, {self.go.hint()} — время запишется в журнал (необязательно).")

    def _check_back(self):
        how=self.go.check()
        if not how:return
        after=self.k-self.back_k;self.back_wait=False
        self.log["back_on_table"]={"how":how,"after_s":after,"time":iso_ms(self.clock())}
        self._event("back_on_table",how=how,after_s=after)
        self.out(f"Записано: ноутбук снова на столе через {after} с после POOR_COOLING_DONE.");self.save()

    def _next(self):
        following=self.plan[self.idx+1] if self.idx+1<len(self.plan) else None
        if following and following["stage"]=="poor_cooling" and self.go_how is None:
            self.out("WAITING_FOR_GO poor_cooling")
            if not self.wait_go:
                self.go_how="short";self.log["go"]={"waited_s":0,"how":"short","confirmed":iso_ms(self.clock())}
                self.out("(проверочный прогон --short: poor_cooling начинается без подтверждения)")
                return self._switch("time")
            self.go.prepare();self.waiting=True;self.wait_k=self.k
            self.current["go_wait_from"]=iso(self._second()+1)
            self.out(f"Следующий этап — poor_cooling (ухудшенное охлаждение, до {span(following['duration_s'])}). Пока скрипт ждёт, "
                     f"ноутбук стоит на столе: идёт остывание (cooldown). Когда будете готовы, положите ноутбук на мягкую "
                     f"поверхность (одеяло, диван) и сразу {self.go.hint()}.")
            if self.go.early():
                self._event("go_file_early",path=str(self.go.path))
                self.out(f"Файл {self.go.path} появился раньше подсказки и не засчитан: когда положите ноутбук, выполните touch ещё раз.")
            self._event("waiting_for_go");self.save();return
        self._switch("time")

    def _confirmed(self,how):
        self.waiting=False;self.go_how=how;wait_s=self.k-self.wait_k
        self.log["go"]={"how":how,"waited_s":wait_s,"confirmed":iso_ms(self.clock())}
        self.current["go_wait_s"]=wait_s;self._event("go",how=how,waited_s=wait_s)
        self.out(f"Подтверждение получено ({'файл' if how=='file' else 'Enter'}), начинаю poor_cooling.")
        self._switch("go")

    def _trip(self,reason,temp):
        entry=self.current
        self._stop_load(entry)  # first of all
        why=f"{temp:.1f} °C > {self.temp_limit:.0f} °C" if temp is not None else f"нет показаний температуры {MISSING_TEMP_LIMIT} с"
        self.out(f"ОСТАНОВКА ПО ТЕМПЕРАТУРЕ на этапе {entry['stage']}: {why} — нагрузка снята, переход в cooldown")
        self.log["temp_stops"].append({"stage":entry["stage"],"time":iso_ms(self.clock()),"reason":reason,"cpu_temp_max_c":temp,
                                       "limit_c":self.temp_limit,"after_s":self.k-self.stage_k,
                                       "action":"нагрузка снята, переход в cooldown","load_stop":entry.get("load_stop")})
        self._event(reason,stage=entry["stage"],cpu_temp_max_c=temp)
        following=self.plan[self.idx+1] if self.idx+1<len(self.plan) else None
        if following is None or following["stage"]!="cooldown":
            self.plan.insert(self.idx+1,{"stage":"cooldown","duration_s":self.cooldown_s,"load":None,"inserted":True})
        self._switch(reason)

    def abort(self,reason):
        """Interrupt or error: load off, label cleared at once, open stage closed. Safe to call twice."""
        was_waiting=self.waiting;self.waiting=self.back_wait=False
        if self.done and self.load is None and self.monitor is None and self.pending is None:return
        entry=self.current
        if self.load is not None:self._stop_load(entry)
        if self.monitor is not None:self._stop_monitor(entry)
        if self.foreign:self.foreign.close()
        pending,self.pending=self.pending,None
        opening=pending["opening"] if pending else None
        if opening is not None and opening["start"] is None:  # its load ran, its label was never written
            self.log["stages"].remove(opening);self._event("stage_cancelled",stage=opening["stage"],reason=reason)
        boundary,_=self._label("")
        for stage in self.log["stages"]:
            if stage["end"] is None and stage["start"] is not None:
                stage["end"]=iso(boundary)
                if stage["ended_by"] is None:stage["ended_by"]=reason
                if stage["actual_s"] is None:stage["actual_s"]=int(boundary-parse_iso(stage["start"]))
        if any(s is not None and s["stage"]=="poor_cooling" for s in (opening,entry)):self._poor_cooling_done(prompt=False)
        elif was_waiting:self.out("Если ноутбук уже на мягкой поверхности, верните его на стол.")
        if self.log["stages"]:self.log["experiment_end"]=iso(boundary)
        self.done=True


class Recorder:
    """Record mode subprocess (record mode interface of task 3), in its own session: a terminal Ctrl+C
    reaches only the controller, which then sends exactly one SIGINT. The kernel sends the same SIGINT
    if the controller dies, so the recorder never goes on labelling rows on its own."""
    def __init__(self,script,out_dir,device_id,stage_file,conditions,device_model=None,python=sys.executable,death_signal=signal.SIGINT,gpu_backend=None):
        self.script=Path(script).resolve();self.death_signal=death_signal
        # -E: the user's PYTHONPATH and other PYTHON* variables cannot change the record mode; -B: no bytecode in
        # its folder; -u: lines arrive at once. Not -I: it would also hide packages installed with pip --user.
        self.command=[python,"-E","-B","-u",str(self.script),"--record","--out-dir",str(out_dir),"--device-id",device_id,
                      "--stage-file",str(stage_file),"--conditions",str(conditions)]+(["--device-model",device_model] if device_model else [])+(
                      ["--gpu-backend",gpu_backend] if gpu_backend in ("amd","none") else [])
        self.proc=None;self.csv=None;self.ready=threading.Event();self.threads=[];self.errors=[];self.first_lines=[]
    def _out(self,line):
        if self.csv is None and line.startswith("RECORDING "):
            path=Path(line[len("RECORDING "):])
            self.csv=path if path.is_absolute() else self.script.parent/path;self.ready.set()
        if len(self.first_lines)<20:self.first_lines.append(line)
        say("[запись] "+line)
    def _err(self,line):
        self.errors.append(line);del self.errors[:-30]
        say("[запись] "+line,stream=sys.stderr)
    def start(self,timeout=90.,first_row_timeout=30.):
        # cwd = recorder folder (it imports its sibling modules)
        self.proc=subprocess.Popen(self.command,cwd=self.script.parent,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE,text=True,errors="replace",bufsize=1,start_new_session=True,
                                   preexec_fn=parent_death(self.death_signal) if self.death_signal else None)
        for stream,handler in ((self.proc.stdout,self._out),(self.proc.stderr,self._err)):
            thread=threading.Thread(target=pump,args=(stream,handler),daemon=True);thread.start();self.threads.append(thread)
        deadline=time.monotonic()+timeout
        while not self.ready.wait(.2):
            if self.proc.poll() is not None:raise RecorderLost(f"режим записи завершился с кодом {self.proc.returncode} до строки RECORDING")
            if time.monotonic()>deadline:raise RecorderLost(f"нет строки RECORDING за {timeout:.0f} с")
        deadline=time.monotonic()+first_row_timeout
        while self.data_rows()<1:
            if self.proc.poll() is not None:raise RecorderLost(f"режим записи завершился с кодом {self.proc.returncode} до первой строки данных")
            if time.monotonic()>deadline:raise RecorderLost(f"нет строк данных в {self.csv} за {first_row_timeout:.0f} с")
            time.sleep(.2)
    @property
    def meta(self):return self.csv.with_suffix(".meta.json") if self.csv else None
    def data_rows(self):
        try:
            with open(self.csv,encoding="utf-8",errors="replace") as handle:return max(0,sum(1 for _ in handle)-1)
        except OSError:return 0
    def alive(self):return self.proc is not None and self.proc.poll() is None
    def stop(self,timeout=60.):
        if self.proc is None:return {"started":False}
        how="already_exited"
        if self.proc.poll() is None:
            how="SIGINT";self.proc.send_signal(signal.SIGINT)
            try:self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                how="SIGTERM";self.proc.terminate()
                try:self.proc.wait(10.)
                except subprocess.TimeoutExpired:
                    how="SIGKILL";self.proc.kill();self.proc.wait()
        for thread in self.threads:thread.join(timeout=2.)
        for stream in (self.proc.stdout,self.proc.stderr):stream.close()
        return {"stopped_by":how,"returncode":self.proc.returncode,"stderr_tail":self.errors[-10:],"stdout_first_lines":self.first_lines}


def field_problems(meta,gpu_mode="nvidia",skip_gpu_stress=False):
    """(required fields missing from meta.fields_available, wanted fields missing) for the active GPU mode."""
    available=set(meta.get("fields_available") or [])
    mode=(gpu_mode or "nvidia").lower()
    if mode=="none":
        required=CPU_REQUIRED_FIELDS;wanted=CPU_WANTED_FIELDS
    elif mode=="amd":
        required=CPU_REQUIRED_FIELDS+(AMD_PASSIVE_REQUIRED_FIELDS if skip_gpu_stress else AMD_REQUIRED_FIELDS)
        wanted=CPU_WANTED_FIELDS+(("gpu_util_pct",) if skip_gpu_stress else ())+AMD_WANTED_FIELDS
    else:
        required=CPU_REQUIRED_FIELDS+NVIDIA_REQUIRED_FIELDS
        wanted=CPU_WANTED_FIELDS+NVIDIA_WANTED_FIELDS
    return [f for f in required if f not in available],[f for f in wanted if f not in available]


def missing_fields_text(missing,gpu_mode="nvidia"):
    gpu=[f for f in missing if f.startswith("gpu_")];rest=[f for f in missing if not f.startswith("gpu_")]
    parts=[]
    if gpu:
        if gpu_mode=="amd":
            parts.append("режим записи не видит датчики видеокарты AMD в sysfs/hwmon (нет "+", ".join(gpu)+"): "
                         "проверьте драйвер amdgpu (/sys/class/drm/card*/device) или запустите с флагом --no-gpu")
        else:
            parts.append("режим записи не видит видеокарту NVIDIA (нет "+", ".join(gpu)+"): нужен пакет nvidia-ml-py в том же "
                         "окружении Python, из которого запускаете (pip install nvidia-ml-py), и рабочий драйвер (nvidia-smi); "
                         "если дискретной NVIDIA нет — запустите с флагом --no-gpu")
    if rest:parts.append("нет обязательных показателей процессора и памяти: "+", ".join(rest))
    return "; ".join(parts)


def compare_stages(logged,recorded):
    """Our stage times vs meta.stages computed by the recorder from the rows: same order, offsets in seconds."""
    ours=[s for s in logged if s.get("end")]
    same=[s["stage"] for s in ours]==[s["stage"] for s in recorded]
    result={"stages_logged":len(ours),"stages_in_meta":len(recorded),"same_sequence":same}
    if same:
        diffs=[]
        for a,b in zip(ours,recorded):
            diffs.append({"stage":a["stage"],"start_diff_s":parse_iso(b["start"])-parse_iso(a["start"]),
                          "end_diff_s":parse_iso(b["end"])-parse_iso(a["end"]) if b.get("end") else None})
        values=[abs(v) for d in diffs for v in (d["start_diff_s"],d["end_diff_s"]) if v is not None]
        result.update(max_abs_diff_s=max(values) if values else 0,diffs=[d for d in diffs if d["start_diff_s"] or d["end_diff_s"]])
    else:
        result.update(logged_sequence=[s["stage"] for s in ours],meta_sequence=[s["stage"] for s in recorded])
    return result


def meta_mismatches(meta,args,conditions):
    """Cross-task checks of the recorder's meta.json against what the controller passed to it."""
    problems=[]
    if meta.get("format_version")!="1.0":problems.append(f"format_version = {meta.get('format_version')!r}, ожидается '1.0'")
    if meta.get("device_id")!=args.device_id:problems.append(f"device_id = {meta.get('device_id')!r}, передан {args.device_id!r}")
    if meta.get("step_s")!=1:problems.append(f"step_s = {meta.get('step_s')!r}, ожидается 1")
    got=meta.get("conditions") or {}
    for key,value in conditions.items():
        if got.get(key)!=value:problems.append(f"conditions.{key} = {got.get(key)!r}, передано {value!r}")
    for key in ("power_mode","ac_power"):
        if key not in got:problems.append(f"conditions.{key} отсутствует (режим записи определяет его сам)")
    return problems


def _mean(values):
    values=[v for v in values if v is not None]
    return round(sum(values)/len(values),1) if values else None


def csv_summary(path):
    """Light self-check of the record (full quality checks are task 5): rows, gaps, stage runs with their
    mean CPU and GPU use (without the first row, gpu_stress GPU use without GPU_WARMUP_S rows)."""
    runs=[];rows=0;gaps=0;unlabeled=0;previous=None;first=last=None
    with open(path,newline="",encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows+=1;t=parse_iso(row["timestamp"]);first=first or row["timestamp"];last=row["timestamp"]
            if previous is not None and t-previous>1:gaps+=int(t-previous-1)
            previous=t
            if not row["stage"]:unlabeled+=1
            if not runs or runs[-1]["stage"]!=row["stage"]:runs.append({"stage":row["stage"],"values":{f:[] for f in SUMMARY_FIELDS}})
            for field in SUMMARY_FIELDS:
                value=row.get(field)
                runs[-1]["values"][field].append(float(value) if value else None)
    stage_runs=[]
    for run in runs:
        values=run["values"];item={"stage":run["stage"] or "(пусто)","rows":len(values["cpu_util_pct"])}
        if run["stage"]:
            skip=GPU_WARMUP_S if run["stage"]=="gpu_stress" else 1
            item.update(cpu_util_pct_mean=_mean(values["cpu_util_pct"][1:]),gpu_util_pct_mean=_mean(values["gpu_util_pct"][skip:]),
                        cpu_temp_max_c_max=max((v for v in values["cpu_temp_max_c"] if v is not None),default=None),
                        cpu_throttle_cnt_sum=int(sum(v for v in values["cpu_throttle_cnt"] if v is not None)))
        stage_runs.append(item)
    return {"rows":rows,"first":first,"last":last,"missing_seconds":gaps,"unlabeled_rows":unlabeled,"stage_runs":stage_runs}


def stage_warnings(summary):
    """Stages whose record level does not look like the stage (STAGE_EXPECT): load missing or other programs."""
    warnings=[]
    for run in summary.get("stage_runs") or []:
        expect=STAGE_EXPECT.get(run["stage"])
        if expect is None:continue
        field,low,high=expect;mean=run.get(field+"_mean")
        if mean is None:continue
        if low is not None and mean<low:warnings.append(f"{run['stage']} ({run['rows']} строк): {field} в среднем {mean:.1f} %, ожидается не меньше {low:.0f} %")
        if high is not None and mean>high:warnings.append(f"{run['stage']} ({run['rows']} строк): {field} в среднем {mean:.1f} %, ожидается не больше {high:.0f} %")
    return warnings


def record_problems(log):
    """Reasons why a run that went through all stages must not be reported as DONE."""
    problems=[];recorder=log.get("recorder") or {}
    if recorder.get("stopped_by")!="SIGINT":problems.append(f"режим записи остановлен не по SIGINT ({recorder.get('stopped_by')})")
    if recorder.get("returncode")!=0:problems.append(f"режим записи завершился с кодом {recorder.get('returncode')}")
    consistency=log.get("consistency")
    if not consistency or "error" in consistency:problems.append("meta.json не прочитан")
    else:
        if consistency.get("same_sequence") is not True:problems.append("этапы в meta.json не совпадают с журналом")
        if consistency.get("meta_mismatches"):problems.append("meta.json: "+"; ".join(consistency["meta_mismatches"]))
    summary=log.get("record_summary")
    if not summary or "error" in summary:problems.append("CSV записи не прочитан")
    return problems


def run_warnings(log):
    """Everything worth mentioning when the record is sent: printed as ВНИМАНИЕ and kept in the journal."""
    warnings=[];recorder=log.get("recorder") or {};inhibit=log.get("sleep_inhibit") or {}
    if recorder.get("fields_absent"):warnings.append("нет датчиков, столбцы пустые: "+", ".join(recorder["fields_absent"]))
    if inhibit and not inhibit.get("active"):warnings.append(f"сон компьютера не запрещён ({inhibit.get('error')}): автоматический сон нужно отключить вручную")
    prestart=log.get("prestart") or {}
    if prestart.get("cpu_pct") is not None and prestart["cpu_pct"]>PRESTART_LIMIT_PCT:
        warnings.append(f"перед стартом процессор был занят на {prestart['cpu_pct']:.0f} % ({busiest_text(prestart.get('busiest') or [])})")
    episodes=log.get("foreign_load") or []
    if episodes:warnings.append(f"посторонняя нагрузка на процессор: {len(episodes)} эпизод(а), этапы "+", ".join(sorted({e['stage'] for e in episodes}))+" — см. foreign_load")
    kinds=[event["kind"] for event in log.get("events") or []]
    if "clock_step" in kinds:warnings.append("системные часы сдвигались во время записи — см. events (clock_step)")
    if "late_tick" in kinds:warnings.append("управляющий скрипт опаздывал больше чем на 1 с — см. events (late_tick)")
    if "gpu_load_low" in kinds:warnings.append("загрузка видеокарты на gpu_stress ниже ожидаемой — см. gpu_stress_gpu")
    if "load_exited" in kinds:warnings.append("нагрузка завершалась сама раньше конца этапа — см. events (load_exited)")
    summary=log.get("record_summary") or {}
    if summary.get("missing_seconds"):warnings.append(f"в записи пропущено секунд: {summary['missing_seconds']}")
    warnings+=stage_warnings(summary)
    consistency=log.get("consistency") or {}
    if consistency.get("max_abs_diff_s"):warnings.append(f"границы этапов в meta.json расходятся с журналом до {consistency['max_abs_diff_s']:.0f} с")
    return warnings


def blender_version(blender):
    try:
        done=subprocess.run([blender,"--version"],capture_output=True,text=True,errors="replace",timeout=60)
        return next((line.strip() for line in done.stdout.splitlines() if line.startswith("Blender")),None)
    except (OSError,subprocess.TimeoutExpired):return None


def blender_check(blender,vendor="auto"):
    """Short GPU probe before the 40-minute run: device selection and one tiny render."""
    cmd=[blender,"-b","--factory-startup","--python",str(BLENDER_SCRIPT),"--","--check"]
    if vendor in ("nvidia","amd"):cmd+=["--vendor",vendor]
    try:done=subprocess.run(cmd,capture_output=True,text=True,errors="replace",timeout=300,start_new_session=True)
    except (OSError,subprocess.TimeoutExpired) as exc:return False,type(exc).__name__,[]
    lines=[line for line in done.stdout.splitlines() if line.startswith("GPU_LOAD")]
    errors=[line for line in done.stderr.splitlines() if line.startswith("GPU_LOAD_ERROR")]
    ok=done.returncode==0 and any("check=ok" in line for line in lines)
    return ok,(errors[-1] if errors else f"код {done.returncode}") if not ok else None,lines


def idle_check(seconds=PRESTART_S):
    """System CPU use before the start, with no load of ours: other programs would spoil idle and cooldown."""
    exclude=own_pids();psutil.cpu_percent(None);before=process_times(exclude)
    time.sleep(seconds)
    value=psutil.cpu_percent(None)
    return {"seconds":seconds,"cpu_pct":round(value,1),"limit_pct":PRESTART_LIMIT_PCT,"busiest":busiest(before,process_times(exclude),seconds)}


def parse_args(argv=None,gpu_detector=detect_gpu_mode):
    parser=argparse.ArgumentParser(description="Управляющий скрипт эксперимента (задача 4): этапы, нагрузки, контроль 95 °C, режим записи.")
    parser.add_argument("--recorder",default=None,help="путь к linux_report.py (по умолчанию ищется рядом в linux_telemetry_inventory_v0.7.0)")
    parser.add_argument("--device-id",required=True,help="pc<N>, номер из отчёта «Доступность датчиков» (pc2)")
    parser.add_argument("--out-dir",required=True,help="новая папка записи")
    parser.add_argument("--room-temp",type=float,required=True,help="температура в комнате, °C")
    parser.add_argument("--surface",default="стол",help="поверхность в обычных этапах (по умолчанию: стол)")
    parser.add_argument("--go-file",help="файл подтверждения перед poor_cooling (иначе — Enter в терминале)")
    parser.add_argument("--short",action="store_true",help="проверочный прогон: этапы по 10–15 с, без ожидания подтверждения")
    parser.add_argument("--skip-poor-cooling",action="store_true",help="без этапа с ухудшенным охлаждением")
    parser.add_argument("--gpu",choices=GPU_MODES,default="auto",
                        help="режим GPU: auto (NVIDIA, затем AMD, иначе без GPU), nvidia, amd или none (по умолчанию: auto)")
    parser.add_argument("--no-gpu",action="store_true",
                        help="режим без видеокарты (для встроенной Intel или ПК без GPU): пропускает gpu_stress и не требует датчиков gpu_*")
    parser.add_argument("--skip-gpu-stress",action="store_true",
                        help="пропустить этап gpu_stress (Blender не нужен), но продолжать записывать доступные датчики GPU (NVIDIA/AMD)")
    parser.add_argument("--device-model",help="модель компьютера для meta.json (передаётся режиму записи)")
    parser.add_argument("--notes",default="",help="примечания к условиям")
    parser.add_argument("--poor-cooling-method",default="ноутбук на мягкой поверхности",help="как ухудшается охлаждение")
    parser.add_argument("--blender",help="путь к blender (по умолчанию из PATH)")
    parser.add_argument("--calibration",action="store_true",
                        help="калибровочная запись: idle 10 мин -> normal 20 мин, без стресс-тестов (в свою папку)")
    args=parser.parse_args(argv)
    if sys.platform!="linux":parser.error("поддерживается только Linux")
    if psutil is None:parser.error("нет модуля psutil: установите его (pip install psutil)")
    if args.no_gpu and args.gpu in ("nvidia","amd"):parser.error("--no-gpu нельзя сочетать с --gpu "+args.gpu)
    if not re.fullmatch(r"pc\d+",args.device_id):parser.error("--device-id должен иметь вид pc<N>, например pc2")
    if not -10<=args.room_temp<=50:parser.error("--room-temp вне разумного диапазона −10…50 °C")
    if args.recorder is None:
        found=default_recorder_path()
        if found is None:parser.error("укажите --recorder ПУТЬ к linux_report.py (рядом с task4_recording файл не найден)")
        args.recorder=str(found)
    if not Path(args.recorder).is_file():
        parser.error(f"нет файла режима записи: {args.recorder} — укажите путь к linux_report.py из папки linux_telemetry_inventory_v0.7.0")
    out=Path(args.out_dir).expanduser().resolve()
    if (out/LOG_NAME).exists():parser.error(f"в {out} уже есть {LOG_NAME} — укажите новую папку записи")
    args.out_dir=out
    args.go_file=Path(args.go_file).expanduser().resolve() if args.go_file else None
    args.tty=sys.stdin is not None and sys.stdin.isatty()
    needs_go=not args.short and not args.skip_poor_cooling and not args.calibration
    if needs_go and args.go_file is None and not args.tty:parser.error("перед poor_cooling нужно подтверждение: укажите --go-file или запустите в терминале")
    if needs_go and args.go_file is not None and args.go_file.exists():parser.error(f"файл подтверждения уже существует: {args.go_file} — удалите его")
    requested_gpu="none" if args.no_gpu else args.gpu
    args.gpu_requested=requested_gpu
    args.gpu_mode=gpu_detector(requested_gpu)
    args.skip_gpu_stress=args.skip_gpu_stress or args.gpu_mode=="none" or args.calibration
    args.blender=args.blender or shutil.which("blender")
    if args.blender is None and not args.skip_gpu_stress:
        if args.gpu_mode=="amd":
            parser.error("Blender не найден (для этапа gpu_stress на AMD нужен Blender с ROCm/HIP): "
                         "установите Blender и укажите --blender ПУТЬ, либо запустите с --skip-gpu-stress (датчики AMD GPU запишутся без Blender) или --no-gpu")
        parser.error("Blender не найден: установите Blender или укажите --blender ПУТЬ (либо запустите с --skip-gpu-stress / --no-gpu)")
    return parser,args


def interrupt_handler(signum,frame):raise Interrupted(signal.Signals(signum).name)


def main(argv=None):
    parser,args=parse_args(argv)
    temp,temp_source=cpu_temp_reading()
    if temp is None:parser.error("нет датчика температуры процессора (coretemp/k10temp) — контроль 95 °C невозможен, запуск отменён")
    plan=build_plan(args.short,args.skip_poor_cooling,args.calibration,args.skip_gpu_stress)
    cpus=sorted(os.sched_getaffinity(0));kind="calibration" if args.calibration else "experiment"
    needs_go=not args.short and not args.skip_poor_cooling and not args.calibration
    say(f"{'Калибровочная запись' if args.calibration else 'Эксперимент'} {args.device_id}: папка {args.out_dir}")
    gpu_desc={"nvidia":"NVIDIA (NVML + Blender OptiX/CUDA)","amd":"AMD (amdgpu sysfs/hwmon + Blender HIP)",
              "none":"без GPU (только CPU и память; gpu_stress пропущен)"}[args.gpu_mode]
    if args.gpu_mode!="none" and args.skip_gpu_stress and not args.calibration:
        gpu_desc+=" [этап gpu_stress пропущен, датчики GPU записываются]"
    if args.gpu_requested=="auto" and args.gpu_mode=="none":
        say("Дискретная видеокарта NVIDIA/AMD не найдена: автоматически включён режим без GPU.")
    say(f"Режим видеокарты: {gpu_desc}")
    say("План: "+" -> ".join(f"{s['stage']} {span(s['duration_s'])}" for s in plan)+
        f"; всего {span(sum(s['duration_s'] for s in plan))}"+(" + ожидание подтверждения перед poor_cooling" if needs_go else ""))
    say(f"Температура процессора: {temp:.0f} °C ({temp_source}); предел {TEMP_LIMIT_C:.0f} °C")
    version=device=None;check_lines=[]
    if not args.skip_gpu_stress:  # calibration, --no-gpu and --skip-gpu-stress have no Blender GPU load
        version=blender_version(args.blender)
        say(f"Проверяю видеокарту ({args.gpu_mode.upper()}) в Blender ({version or 'версия не определена'}, {args.blender})…")
        ok,why,check_lines=blender_check(args.blender,vendor=args.gpu_mode)
        if not ok:
            who="AMD (HIP)" if args.gpu_mode=="amd" else "NVIDIA"
            say(f"ОШИБКА: Blender не может нагрузить видеокарту {who}: {why}",stream=sys.stderr);return 2
        device=next((line.split("device=",1)[1] for line in check_lines if "device=" in line),None)
        say("Видеокарта для нагрузки: "+str(device))
    say(f"Проверяю простой {PRESTART_S} с (другие программы не должны грузить процессор)…")
    prestart=idle_check()
    if prestart["cpu_pct"]>PRESTART_LIMIT_PCT:
        say(f"ВНИМАНИЕ: процессор занят на {prestart['cpu_pct']:.0f} % без нашей нагрузки (норма до {PRESTART_LIMIT_PCT:.0f} %): "
            f"{busiest_text(prestart['busiest'])}. Закройте лишние программы — иначе испортятся этапы idle и cooldown.")
    else:say(f"Простой: процессор занят на {prestart['cpu_pct']:.0f} %")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    stage_file=args.out_dir/STAGE_FILE_NAME;conditions_file=args.out_dir/CONDITIONS_NAME;log_file=args.out_dir/LOG_NAME
    has_poor=any(s["stage"]=="poor_cooling" for s in plan)
    conditions={"room_temp_c":args.room_temp,"surface":args.surface,"poor_cooling_method":args.poor_cooling_method if has_poor else None,
                "run_mode":("calibration_short" if args.short else "calibration") if args.calibration else "short" if args.short else "full",
                "gpu_mode":args.gpu_mode,"notes":args.notes}
    write_json(conditions_file,conditions);write_stage(stage_file,"")
    load_text={"cpu_25":f"синтетическая нагрузка 25 % (все {len(cpus)} логических CPU, {NORMAL_WORK_MS} мс работы / {NORMAL_PERIOD_MS-NORMAL_WORK_MS} мс сна)",
               "cpu_100":f"все {len(cpus)} логических CPU 100 %","gpu_blender":f"Blender Cycles на GPU ({(device or '?').split()[0]})"}
    heartbeat=Heartbeat(args.out_dir/HEARTBEAT_NAME)
    log={"log_version":LOG_VERSION,"controller":{"name":"run_experiment","version":VERSION},"kind":kind,"status":"running",
         "device_id":args.device_id,"started":iso_ms(time.time()),"finished":None,
         "parameters":{"recorder":str(Path(args.recorder).resolve()),"out_dir":str(args.out_dir),"room_temp_c":args.room_temp,
                       "surface":args.surface,"go_file":str(args.go_file) if args.go_file else None,"enter_allowed":args.tty,
                       "short":args.short,"skip_poor_cooling":args.skip_poor_cooling,"skip_gpu_stress":args.skip_gpu_stress,
                       "gpu_requested":args.gpu_requested,"gpu_mode":args.gpu_mode,"calibration":args.calibration,"device_model":args.device_model,
                       "notes":args.notes,"poor_cooling_method":conditions["poor_cooling_method"],"temp_limit_c":TEMP_LIMIT_C,
                       "temp_source":temp_source,"missing_temp_limit_s":MISSING_TEMP_LIMIT,"stage_file":str(stage_file),
                       "conditions_file":str(conditions_file),"stall_limit_s":STALL_LIMIT_S,"heartbeat_limit_s":HEARTBEAT_LIMIT_S,
                       "timing":(f"нагрузка переключается через {LOAD_PHASE_S:g} с после целой секунды (после опроса режима записи), метка — "
                                 f"в середине той же секунды; start/end — первая секунда с новой меткой, как в meta.stages; "
                                 "длительности — по часам CLOCK_BOOTTIME")},
         "plan":plan,
         "loads":{"cpu_25":{"kind":"cpu_duty_cycle","cpus":cpus,"work_ms":NORMAL_WORK_MS,"period_ms":NORMAL_PERIOD_MS,"nice":0,"text":load_text["cpu_25"]},
                  "cpu_100":{"kind":"cpu_busy","cpus":cpus,"work_ms":100,"period_ms":100,"nice":0,"text":load_text["cpu_100"]},
                  "gpu_blender":{"kind":"blender_cycles_gpu","vendor":args.gpu_mode,"blender":args.blender,"blender_version":version,"device":device,
                                 "script":str(BLENDER_SCRIPT),"check_output":check_lines,"text":load_text["gpu_blender"]}},
         "blender_version":version,"host":{"logical_cpus":len(cpus),"python":sys.version.split()[0],
                                            "psutil":psutil.__version__,"cpu_temp_at_start_c":temp},
         "prestart":prestart,"sleep_inhibit":None,"recorder":None,"stages":[],"temp_stops":[],"go":None,"back_on_table":None,
         "gpu_stress_gpu":None,"foreign_load":[],"events":[],"consistency":None,"record_summary":None,"warnings":[]}
    save=lambda:write_json(log_file,log)
    save()
    inhibitor=SleepInhibitor(f"{'калибровочная запись' if args.calibration else 'запись эксперимента'} задачи 4 ({args.device_id})")
    log["sleep_inhibit"]=inhibitor.start()
    if log["sleep_inhibit"]["active"]:say("Сон, бездействие и закрытие крышки заблокированы на время записи (systemd-inhibit).")
    else:say(f"ВНИМАНИЕ: не удалось запретить сон ({log['sleep_inhibit']['error']}) — отключите автоматический сон вручную на время записи.")
    for number in (signal.SIGTERM,signal.SIGHUP):signal.signal(number,interrupt_handler)
    signal.signal(signal.SIGTSTP,lambda signum,frame:TSTP.append(signum))
    recorder_gpu_backend=args.gpu_mode if args.gpu_mode in ("amd","none") else None
    recorder=Recorder(args.recorder,args.out_dir,args.device_id,stage_file,conditions_file,args.device_model,gpu_backend=recorder_gpu_backend)
    log["recorder"]={"command":recorder.command,"parent_death_signal":"SIGINT","gpu_backend":args.gpu_mode}
    beat=str(heartbeat.path)
    loads={"cpu_25":lambda s:CpuLoad(cpus,NORMAL_WORK_MS,NORMAL_PERIOD_MS,s+LOAD_MARGIN_S,beat),
           "cpu_100":lambda s:CpuLoad(cpus,100,100,s+LOAD_MARGIN_S,beat),
           "gpu_blender":lambda s:BlenderLoad(args.blender,s+LOAD_MARGIN_S,heartbeat=beat,vendor=args.gpu_mode)}
    if args.calibration:del log["loads"]["cpu_100"]
    if args.skip_gpu_stress:log["loads"].pop("gpu_blender",None)
    monitor_factory=None if args.skip_gpu_stress else (lambda:GpuMonitor(backend=args.gpu_mode))
    experiment=Experiment(plan,loads,stage_file,log,go=GoSignal(args.go_file,args.tty),wait_go=needs_go,
                          recorder_alive=recorder.alive,gpu_monitor=monitor_factory,save=save,load_text=load_text,
                          cooldown_s=SHORT_SECONDS["cooldown"] if args.short else 240,heartbeat=heartbeat.beat,
                          foreign=ForeignLoad(log,say),tstp=TSTP)
    status,code,failure,reason="completed",0,None,"error"
    try:
        say("Остановить можно в любой момент: Ctrl+C — нагрузка будет снята, запись и журнал сохранятся.")
        say("Запускаю режим записи…")
        recorder.start()
        log["recorder"]["csv"]=str(recorder.csv);log["recorder"]["meta"]=str(recorder.meta);save()
        try:meta=json.loads(recorder.meta.read_text(encoding="utf-8"))
        except (OSError,ValueError) as exc:raise SetupError("meta.json режима записи не прочитан: "+type(exc).__name__) from exc
        missing,absent=field_problems(meta,args.gpu_mode,args.skip_gpu_stress)
        log["recorder"].update(fields_available=meta.get("fields_available"),fields_missing=missing,fields_absent=absent);save()
        if missing:raise SetupError(missing_fields_text(missing,args.gpu_mode))
        if absent:say("ВНИМАНИЕ: нет датчиков, эти столбцы будут пустыми: "+", ".join(absent))
        say(f"Запись идёт: {recorder.csv}")
        experiment.run()
    except (KeyboardInterrupt,Interrupted) as exc:
        status,code,failure,reason="interrupted",130,"прервано: "+(str(exc) or "Ctrl+C"),"interrupted"
    except Stalled as exc:
        status,code,failure,reason="failed",1,(f"{exc} (сон компьютера, Ctrl+Z, kill -STOP или перегрузка): контроль температуры и границы "
                                               "этапов нарушены — повторите запись в новую папку"),"stall"
    except SetupError as exc:
        status,code,failure="failed",2,str(exc)
    except RecorderLost as exc:
        status,code,failure="failed",1,str(exc)
    except Exception as exc:  # unexpected: still remove loads and stop the recorder below
        status,code,failure="failed",1,f"{type(exc).__name__}: {exc}"
    finally:
        for number in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGTSTP):signal.signal(number,signal.SIG_IGN)
        experiment.abort(reason)
        if failure:say(("ПРЕРВАНО: " if status=="interrupted" else "ОШИБКА: ")+failure+" — нагрузка снята, останавливаю запись…")
        log["recorder"].update(recorder.stop())
        inhibitor.stop();heartbeat.close()
        if recorder.meta and recorder.meta.exists():
            try:
                meta=json.loads(recorder.meta.read_text(encoding="utf-8"))
                log["consistency"]=compare_stages(log["stages"],meta.get("stages") or [])
                log["consistency"]["meta_mismatches"]=meta_mismatches(meta,args,conditions)
                log["recorder"]["meta_recorder"]=meta.get("recorder")
            except (OSError,ValueError) as exc:log["consistency"]={"error":"meta.json не прочитан: "+type(exc).__name__}
        if recorder.csv and recorder.csv.exists():
            try:log["record_summary"]=csv_summary(recorder.csv)
            except (OSError,ValueError,KeyError) as exc:log["record_summary"]={"error":type(exc).__name__}
        if status=="completed":
            problems=record_problems(log)
            if problems:
                status,code,failure="failed",EXIT_RECORD_INVALID,"запись не прошла самопроверку: "+"; ".join(problems)
                say("ОШИБКА: "+failure)
        log["warnings"]=run_warnings(log)
        log["status"]=status;log["exit_code"]=code;log["failure"]=failure;log["finished"]=iso_ms(time.time())
        save()
        try:stage_file.unlink()
        except OSError:pass
    for warning in log["warnings"]:say("ВНИМАНИЕ: "+warning)
    say(f"Журнал: {log_file}")
    if status=="completed":
        say(f"{'Калибровочная запись завершена' if args.calibration else 'Эксперимент завершён'}. Пришлите папку {args.out_dir} целиком.")
        say(f"DONE {recorder.csv} {recorder.meta}")
    else:
        say(f"{'INTERRUPTED' if status=='interrupted' else 'FAILED'} {recorder.csv or '-'} {recorder.meta or '-'}")
    return code


if __name__=="__main__":
    try:raise SystemExit(main())
    except KeyboardInterrupt:
        say("Прервано до начала эксперимента: нагрузка не запускалась.");raise SystemExit(130)
