#!/usr/bin/env python3
"""Read-only Linux telemetry inventory 0.6.0; English, machine-readable JSON.

Four isolated local workers query supported OS interfaces. There are no network
clients, shell commands, driver loading, hardware writes or intentional test loads.
The collection API returns a full report in memory; linux_report.py controls saving.
"""
from __future__ import annotations
import argparse
import errno as errno_module
import importlib.metadata
import json
import math
import os
import platform
import re
import selectors
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

VERSION="0.6.0"
BACKENDS=("system","hwmon","powercap","nvml","thermal")
FEATURES={
 "node":{"cpu.utilization.all":"%","node.power":"W","node.energy":"J"},
 "cpu":{"cpu.logical.utilization":"%","cpu.clock.current":"MHz","cpu.package.temperature":"degC",
        "cpu.core.temperature":"degC","cpu.temperature.other":"degC","cpu.package.energy":"J",
        "cpu.package.power":"W","cpu.domain.energy":"J","cpu.domain.power":"W",
        "cpu.throttling.thermal.count":"count","cpu.throttling.thermal.active":"boolean",
        "cpu.performance_limit.reason":"bitmask"},
 "memory":{"memory.used":"bytes","memory.available":"bytes","memory.utilization":"%"},
 "gpu":{"gpu.core.temperature":"degC","gpu.hotspot.temperature":"degC","gpu.memory.temperature":"degC",
        "gpu.temperature.other":"degC","gpu.utilization":"%","gpu.memory.utilization":"%",
        "gpu.memory.used":"bytes","gpu.core.clock":"MHz","gpu.memory.clock":"MHz","gpu.power":"W",
        "gpu.energy":"J","gpu.power.energy_derived":"W","gpu.fan.rpm":"RPM","gpu.fan.control.percent":"%",
        "gpu.performance_limit.reason":"bitmask","gpu.throttling.thermal.active":"boolean",
        "gpu.performance_limit.power.active":"boolean"},
 "hardware_monitor":{"monitor.temperature":"degC","monitor.power":"W","monitor.energy":"J",
                     "monitor.fan.rpm":"RPM","monitor.fan.control.percent":"%"},
 "environment":{"environment.inlet.temperature":"degC","environment.ambient.temperature":"degC",
                "environment.noise":None,"environment.vibration":None}}
NOT_IMPLEMENTED={"node.power","node.energy","cpu.throttling.thermal.active","cpu.performance_limit.reason",
                 "environment.inlet.temperature","environment.ambient.temperature","environment.noise","environment.vibration"}


# Additive source support introduced in 0.4.0. No feature is removed here.
FEATURES["memory_sensor"]={"memory.module.temperature":"degC"}
FEATURES["power_supply"]={"psu.temperature":"degC","psu.voltage":"V","psu.current":"A",
                          "psu.power":"W","psu.energy":"J","psu.fan.rpm":"RPM","psu.fan.control.percent":"%"}
FEATURES["hardware_monitor"].update({"monitor.voltage":"V","monitor.current":"A","monitor.clock":"MHz"})
NOT_IMPLEMENTED.difference_update({"environment.inlet.temperature","environment.ambient.temperature","node.power"})


def driver_family(name):
    normalized=re.sub(r"[^a-z0-9]","",name.lower())
    if normalized.startswith(("jc42","spd5118","pecidimmtemp")):return "dimm"
    if normalized.startswith(("corsairpsu","dps920ab","inspuripsps1")):return "psu"
    if normalized.startswith(("ibmpowernv","occhwmon")) or normalized=="occ":return "platform"
    return "other"


def air_feature(label):
    """Only explicit labels declare air location; never infer it from temperature."""
    normalized=" ".join(re.sub(r"[_/-]+"," ",label.lower()).split())
    inlet={"inlet","inlet temp","inlet temperature","system inlet","system inlet temp",
           "system inlet temperature","air inlet","air inlet temp","air inlet temperature","inlet air temperature"}
    ambient={"ambient","ambient temp","ambient temperature","system ambient","system ambient temperature","ambient air temperature"}
    if normalized in inlet:return "environment.inlet.temperature"
    if normalized in ambient:return "environment.ambient.temperature"
    return None


def corsair_scope(attribute):
    roles={"in0_input":"AC input voltage","in1_input":"12 V rail voltage","in2_input":"5 V rail voltage",
           "in3_input":"3.3 V rail voltage","curr1_input":"PSU-reported total current",
           "curr2_input":"12 V rail current","curr3_input":"5 V rail current","curr4_input":"3.3 V rail current",
           "power1_input":"PSU-reported total power; AC/DC measurement boundary not inferred",
           "power2_input":"12 V rail power","power3_input":"5 V rail power","power4_input":"3.3 V rail power",
           "temp1_input":"PSU VRM temperature","temp2_input":"PSU case temperature"}
    return roles.get(attribute)


def error_details(exc,stage):
    """No exception messages/tracebacks: preserve only portable structured evidence."""
    code=getattr(exc,"errno",None)
    if isinstance(code,bool) or not isinstance(code,int):code=None
    return {"error_type":type(exc).__name__,"errno":code,
            "errno_name":errno_module.errorcode.get(code) if code is not None else None,
            "error_stage":stage}


def utc():return datetime.now(timezone.utc).isoformat()


def text(path):return Path(path).read_text(encoding="utf-8",errors="replace").strip()


def optional(path):
    try:return text(path)
    except OSError:return None


def number(path):return int(text(path))


def status_of(exc):
    name=type(exc).__name__
    if isinstance(exc,PermissionError) or "NoPermission" in name:return "permission_denied"
    if isinstance(exc,FileNotFoundError):return "source_missing"
    if isinstance(exc,ImportError):return "dependency_missing"
    if "NotSupported" in name or "FunctionNotFound" in name:return "unsupported"
    if "DriverNotLoaded" in name or "LibraryNotFound" in name:return "driver_unavailable"
    return "read_error"


def cpulist(value):
    result=set()
    for part in (value or "").replace(","," ").split():
        if "-" in part:
            a,b=map(int,part.split("-",1));result.update(range(a,b+1))
        else:result.add(int(part))
    return sorted(result)


def normalize_pci(value):
    if isinstance(value,bytes):value=value.decode("ascii")
    parts=value.lower().split(":")
    if len(parts)!=3:raise ValueError("Invalid PCI address")
    return f"{int(parts[0],16):04x}:{parts[1]}:{parts[2]}"


def delta_energy(old,new,maximum):
    if new>=old:return new-old,False
    if maximum and 0<=new<maximum and 0<=old<maximum:return new-old+maximum,True
    raise ValueError("Counter decrease without a valid wrap range")


def dev(identifier,kind,parent="node:0",**properties):
    entity="logical_group" if kind in ("node","memory","environment") else "sensor_interface" if kind in ("hardware_monitor","memory_sensor") else "virtual_interface" if kind=="graphics_interface" else "reported_hardware_device"
    return {"id":identifier,"type":kind,"entity_kind":entity,"parent_id":parent,"properties":properties}


class Catalog:
    """Worker-local acquisition batches. Retry policy is unchanged from 0.4.0."""
    def __init__(self,name):
        self.name=name;self.status="available";self.details={};self.devices=[];self.channels=[];self.groups={}

    def group(self,key,read):self.groups[key]={"read":read,"disabled":None}

    def channel(self,owner,feature,key,unit,extract=lambda v:v,divisor=1,raw_unit=None,**metadata):
        self.channels.append({"id":f"{self.name}:{len(self.channels)+1}","device_id":owner,"feature_id":feature,
            "backend":self.name,"locator":key,"unit":unit,"raw_unit":raw_unit or unit,"divisor":divisor,
            "kind":"gauge","semantic_status":"identified",**metadata,"_extract":extract})

    def file(self,owner,feature,path,unit,divisor=1,raw_unit=None,**metadata):
        key=str(path)
        if key not in self.groups:self.group(key,lambda p=path:number(p))
        self.channel(owner,feature,key,unit,divisor=divisor,raw_unit=raw_unit,**metadata)

    def public(self):
        return {"status":self.status,"details":self.details,"devices":self.devices,
                "channels":[{k:v for k,v in c.items() if k!="_extract"} for c in self.channels]}

    def poll(self):
        packets={}
        for key,group in self.groups.items():
            if group["disabled"]:
                packets[key]={**group["disabled"],"attempted":False};continue
            start=time.monotonic()
            try:packet={"status":"ok","raw":group["read"](),"attempted":True,"acquisition_status":"ok"}
            except Exception as exc:
                state=status_of(exc)
                packet={"status":state,"attempted":True,"acquisition_status":state,**error_details(exc,"acquisition")}
                # Generic read_error is retried next second, even if repeated.
                if state in ("unsupported","permission_denied","driver_unavailable"):
                    group["disabled"]={k:v for k,v in packet.items() if k!="attempted"}
            packet.update(monotonic=time.monotonic(),duration_ms=(time.monotonic()-start)*1000)
            packets[key]=packet
        result=[]
        for c in self.channels:
            packet=packets[c["locator"]];sample={k:v for k,v in packet.items() if k!="raw"}
            sample.update(channel_id=c["id"],acquisition_id=c["locator"])
            if packet["status"]=="ok":
                try:
                    raw=c["_extract"](packet["raw"])
                    value=raw if c["divisor"]==1 else raw/c["divisor"]
                    if isinstance(value,float) and not math.isfinite(value):raise ValueError("Non-finite value")
                    sample.update(raw_value=raw,value=value)
                except Exception as exc:
                    sample.update(status=status_of(exc),**error_details(exc,"extraction"))
            result.append(sample)
        return {"samples":result}



def detect_environment():
    if any(w in platform.release().lower() for w in ("microsoft","wsl")):
        return {"kind":"wsl","observation_scope":"guest_system"}
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return {"kind":"container","observation_scope":"visible_os_view_not_cgroup_validated"}
    signature=((optional("/sys/class/dmi/id/sys_vendor") or "")+" "+(optional("/sys/class/dmi/id/product_name") or "")).lower()
    if any(w in signature for w in ("qemu","kvm","vmware","virtualbox","virtual machine","xen","amazon ec2","google compute")) or Path("/sys/hypervisor/type").exists() or re.search(r"\bhypervisor\b",optional("/proc/cpuinfo") or ""):
        return {"kind":"virtual_machine","observation_scope":"guest_system"}
    return {"kind":"unknown","observation_scope":"current_os_view"}


def system_backend(context):
    import psutil
    c=Catalog("system");env=detect_environment()
    c.details={"psutil_version":psutil.__version__,"environment":env}
    c.devices=[dev("node:0","node",None,os="Linux",kernel=platform.release(),architecture=platform.machine()),
               dev("environment:0","environment",role="candidate_group_not_detected_hardware")]
    info=optional("/proc/cpuinfo") or ""
    model=next((line.split(":",1)[1].strip() for line in info.splitlines() if line.startswith("model name") and ":" in line),"unknown")
    topology={};packages={}
    for root in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        if not re.fullmatch(r"cpu\d+",root.name) or optional(root/"online")=="0":continue
        index=int(root.name[3:]);package=optional(root/"topology/physical_package_id")
        package=package if package not in (None,"-1") else "unknown"
        packages.setdefault(package,[]).append(index)
        topology[str(index)]={"package":package,"core":optional(root/"topology/core_id"),"die":optional(root/"topology/die_id")}
    if not packages:packages={"unknown":list(range(psutil.cpu_count() or 1))}
    cpu_map={p:"cpu:"+p for p in packages}
    for package,ids in packages.items():
        c.devices.append(dev(cpu_map[package],"cpu",model=model,physical_package_id=package,logical_cpu_ids=sorted(ids)))
    psutil.cpu_percent(None);psutil.cpu_percent(None,percpu=True)
    def loads():
        all_load=psutil.cpu_percent(None);values=psutil.cpu_percent(None,percpu=True)
        ids=[int(line.split()[0][3:]) for line in text("/proc/stat").splitlines() if re.match(r"^cpu\d+\s",line)]
        if len(ids)!=len(values):raise ValueError("CPU topology changed during acquisition")
        return {"all":all_load,"logical":dict(zip(ids,values))}
    c.group("psutil.cpu_percent",loads)
    c.channel("node:0","cpu.utilization.all","psutil.cpu_percent","%",lambda v:v["all"],scope="all_visible_logical_cpus")
    for package,ids in packages.items():
        for index in ids:c.channel(cpu_map[package],"cpu.logical.utilization","psutil.cpu_percent","%",lambda v,i=index:v["logical"][i],scope=f"logical_cpu:{index}")
    mem=psutil.virtual_memory();c.devices.append(dev("memory:0","memory",total_bytes=mem.total))
    c.group("psutil.virtual_memory",lambda:psutil.virtual_memory()._asdict())
    for field,feature,unit in (("used","memory.used","bytes"),("available","memory.available","bytes"),("percent","memory.utilization","%")):
        c.channel("memory:0",feature,"psutil.virtual_memory",unit,lambda v,f=field:v[f],note="Percent is based on available memory; used is platform-specific.")
    for policy in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        ids=cpulist(optional(policy/"related_cpus"));related={topology.get(str(i),{}).get("package") for i in ids}
        owner=cpu_map.get(next(iter(related))) if len(related)==1 else None
        for attr in ("cpuinfo_cur_freq","scaling_cur_freq"):
            if (policy/attr).exists():c.file(owner or "node:0","cpu.clock.current",policy/attr,"MHz",1000,"kHz",scope=policy.name,
                frequency_kind="hardware_reported" if attr=="cpuinfo_cur_freq" else "driver_reported",logical_cpu_ids=ids,
                note="scaling_cur_freq may represent requested rather than actual frequency.")
    seen=set()
    for index,top in sorted(topology.items(),key=lambda x:int(x[0])):
        owner=cpu_map[top["package"]]
        for attr,level in (("core_throttle_count","core"),("package_throttle_count","package")):
            path=Path(f"/sys/devices/system/cpu/cpu{index}/thermal_throttle/{attr}")
            key=(owner,level,top["die"],top["core"] if top["core"] is not None else index) if level=="core" else (owner,level)
            if key in seen or not path.exists():continue
            seen.add(key);c.file(owner,"cpu.throttling.thermal.count",path,"count",scope=level,kind="counter",note="Cumulative events, not a current-active flag.")
    pci=[]
    for path in sorted(Path("/sys/bus/pci/devices").glob("*")):
        if not (optional(path/"class") or "").startswith("0x03"):continue
        driver=(path/"driver").resolve().name if (path/"driver").exists() else "unknown"
        virtual=driver=="dxgkrnl";kind="graphics_interface" if virtual else "gpu"
        d=dev(("graphics:" if virtual else "gpu:")+path.name,kind,vendor_id=optional(path/"vendor"),pci_device_id=optional(path/"device"),
              driver=driver,model="unknown",local_pci_address=path.name)
        c.devices.append(d);pci.append(d)
    c.details.update(cpu_map=cpu_map,topology=topology,pci_graphics=pci)
    return c


def hwmon_backend(context):
    c=Catalog("hwmon");cpu_map=context.get("cpu_map",{})
    gpus={d["properties"]["local_pci_address"]:d for d in context.get("pci_graphics",[]) if d["type"]=="gpu"}
    monitors=[];skipped=[];memory_index=0;psu_index=0
    prefixes=("nct","it87","w836","w837","f718","asus","asusec","gigabyte","dell_smm","thinkpad","hp_wmi","acpitz")
    for root in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name=optional(root/"name") or "unknown";resolved=str(root.resolve());family=driver_family(name)
        normalized=re.sub(r"[^a-z0-9]","",name.lower())
        gpu=next((d for addr,d in gpus.items() if f"/{addr}/" in resolved),None)
        owner=gpu["id"] if gpu else None;kind="gpu" if gpu else None
        if family=="dimm":
            owner=f"memory_sensor:{memory_index}";memory_index+=1;kind="memory_sensor"
            c.devices.append(dev(owner,kind,parent="memory:0",driver=name,role="DIMM temperature interface",physical_slot_association="unconfirmed"))
        elif family=="psu":
            owner=f"psu:{psu_index}";psu_index+=1;kind="power_supply"
            c.devices.append(dev(owner,kind,driver=name,role="power supply telemetry"))
        if owner is None and name=="coretemp":
            match=re.search(r"coretemp\.(\d+)",resolved)
            if match:owner=cpu_map.get(match.group(1));kind="cpu" if owner else None
        if owner is None and name=="k10temp" and len(cpu_map)==1:owner=next(iter(cpu_map.values()));kind="cpu"
        if owner is None:
            if family!="platform" and name not in ("coretemp","k10temp") and not name.startswith(prefixes):
                skipped.append({"driver":name,"reason":"outside_conservative_driver_allowlist"});continue
            kind="hardware_monitor";owner="monitor:"+str(len(monitors))
            c.devices.append(dev(owner,kind,driver=name,role="thermal_zone" if name=="acpitz" else "hardware_monitor"))
        monitors.append({"driver":name,"family":family,"device_id":owner,"locator":str(root),"update_interval_ms":optional(root/"update_interval")})
        for path in sorted(root.glob("temp*_input")):
            match=re.fullmatch(r"temp(\d+)_input",path.name)
            if not match:continue
            label=optional(root/("temp"+match.group(1)+"_label")) or "temp"+match.group(1)
            target=owner;semantic="unclassified";rule=None;scope=label
            feature={"hardware_monitor":"monitor.temperature","memory_sensor":"memory.module.temperature","power_supply":"psu.temperature"}.get(kind,kind+".temperature.other")
            if family=="dimm":semantic="identified";rule="documented DIMM temperature driver; motherboard slot not inferred"
            elif normalized.startswith("corsairpsu"):
                scope=corsair_scope(path.name) or label;semantic="identified";rule="corsair-psu documented attribute role"
            elif kind=="cpu" and name=="coretemp":
                if label.startswith("Package id "):feature="cpu.package.temperature";semantic="identified";rule="coretemp package label"
                elif re.fullmatch(r"Core \d+",label):feature="cpu.core.temperature";semantic="identified";rule="coretemp core label; not a logical CPU index"
            elif kind=="gpu" and name=="amdgpu" and label in ("edge","junction","mem"):
                feature={"edge":"gpu.core.temperature","junction":"gpu.hotspot.temperature","mem":"gpu.memory.temperature"}[label]
                semantic="identified";rule="amdgpu labelled temperature"
            air=air_feature(label) if kind=="hardware_monitor" else None;extra={}
            if air:
                target="environment:0";feature=air;semantic="identified";rule="exact explicit driver/firmware air-temperature label"
                extra["scope_verification"]="source_label_only_not_independent_physical_verification"
            c.file(target,feature,path,"degC",1000,"millidegree_C",label=label,scope=scope,driver=name,
                   semantic_status=semantic,mapping_rule=rule,
                   resolution={"value":1,"unit":"degC","basis":"coretemp driver documentation"} if name=="coretemp" else None,**extra)
        # Values and labels only: no SPD EEPROM, alarms/faults or enable controls.
        for prefix,unit,divisor,raw_unit in (("power","W",1e6,"microwatt"),("energy","J",1e6,"microjoule"),
                                            ("freq","MHz",1e6,"Hz"),("in","V",1000,"millivolt"),("curr","A",1000,"milliampere")):
            for path in sorted(root.glob(prefix+"*")):
                match=re.fullmatch(prefix+r"(\d+)_(input|average)",path.name)
                if not match:continue
                if prefix in ("in","curr","energy","freq") and match.group(2)!="input":continue
                if kind=="memory_sensor":continue
                if prefix=="freq" and kind not in ("gpu","hardware_monitor"):continue
                label=optional(root/(prefix+match.group(1)+"_label")) or prefix+match.group(1)
                target=owner;scope=label;semantic="unclassified";rule=None;extra={}
                base="psu" if kind=="power_supply" else "monitor" if kind=="hardware_monitor" else kind
                feature=base+"."+{"in":"voltage","curr":"current","freq":"clock"}.get(prefix,prefix)
                local_divisor=divisor;local_raw_unit=raw_unit
                if prefix=="freq" and kind=="gpu":
                    feature="gpu.core.clock" if name=="amdgpu" and match.group(1)=="1" else "gpu.memory.clock" if name=="amdgpu" and match.group(1)=="2" else "gpu.clock.other"
                if family=="platform" and (normalized.startswith("occhwmon") or normalized=="occ"):
                    if prefix=="freq":local_divisor=1;local_raw_unit="MHz"
                    if prefix=="power" and label=="system":
                        target="node:0";feature="node.power";scope="OCC-reported whole-system output power, not wall-input power"
                        semantic="identified";rule="occ-hwmon documented exact system power label"
                if normalized.startswith("corsairpsu"):
                    known=corsair_scope(path.name)
                    if known:scope=known;semantic="identified";rule="corsair-psu documented attribute role"
                elif name=="amdgpu":semantic="identified"
                if prefix=="in" and family!="psu":extra["voltage_scaling"]="driver_reported_no_board_specific_libsensors_conversion"
                if prefix=="power" and match.group(2)=="average" and family=="platform":
                    interval=optional(root/(prefix+match.group(1)+"_average_interval"))
                    if interval and interval.isdigit():extra["source_average_interval_seconds"]=int(interval)/1e6
                c.file(target,feature,path,unit,local_divisor,local_raw_unit,label=label,scope=scope,driver=name,
                       kind="counter" if prefix=="energy" else "average_gauge" if match.group(2)=="average" else "gauge",
                       semantic_status=semantic,mapping_rule=rule,
                       note="AMDGPU power may include CPU on an APU; coverage is not inferred." if prefix=="power" and name=="amdgpu" else
                            "A source label or sensor ID does not establish equivalence to a dataset IO-power domain." if family=="platform" else None,**extra)
        for path in sorted(root.iterdir()):
            rpm=bool(re.fullmatch(r"fan\d+_input",path.name));pwm=bool(re.fullmatch(r"pwm\d+",path.name))
            if not (rpm or pwm) or kind=="memory_sensor":continue
            base="psu" if kind=="power_supply" else "monitor" if kind=="hardware_monitor" else kind
            c.file(owner,base+(".fan.rpm" if rpm else ".fan.control.percent"),path,"RPM" if rpm else "%",1 if rpm else 2.55,
                   "RPM" if rpm else "0_to_255",label=path.name,scope="fan_channel",driver=name,
                   physical_fan_association="unconfirmed",note="A channel, not a separately confirmed physical fan.")
    for gpu in gpus.values():
        if gpu["properties"].get("driver")!="amdgpu":continue
        path=Path("/sys/bus/pci/devices")/gpu["properties"]["local_pci_address"]
        total=optional(path/"mem_info_vram_total")
        if total and total.isdigit():c.devices.append(dev(gpu["id"],"gpu",total_vram_bytes=int(total)))
        for attr,feature,unit in (("gpu_busy_percent","gpu.utilization","%"),("mem_busy_percent","gpu.memory.utilization","%"),("mem_info_vram_used","gpu.memory.used","bytes")):
            if (path/attr).exists():c.file(gpu["id"],feature,path/attr,unit,driver="amdgpu")
    c.details={"monitors":monitors,"skipped_monitors":skipped}
    if not c.channels:c.status="no_channels_detected"
    return c


def thermal_backend(context):
    """Read published thermal zones, not cooling controls or trip thresholds."""
    c=Catalog("thermal");zones=[]
    hwmon_locations=[(p,str(p.resolve())) for p in Path("/sys/class/hwmon").glob("hwmon*")]
    for root in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        if not re.fullmatch(r"thermal_zone\d+",root.name) or not (root/"temp").exists():continue
        label=optional(root/"type") or "unknown";resolved=str(root.resolve())
        related=[str(p) for p,real in hwmon_locations if real.startswith(resolved+"/")]
        air=air_feature(label)
        if air:owner="environment:0";feature=air
        else:
            owner="monitor:thermal:"+root.name.removeprefix("thermal_zone");feature="monitor.temperature"
            c.devices.append(dev(owner,"hardware_monitor",driver="thermal_sysfs",role="thermal_zone",zone_type=label))
        c.file(owner,feature,root/"temp","degC",1000,"millidegree_C",label=label,scope=label,driver="thermal_sysfs",
               semantic_status="identified" if air else "unclassified",
               mapping_rule="exact explicit firmware thermal-zone air label" if air else None,
               scope_verification="source_label_only_not_independent_physical_verification" if air else "unclassified_thermal_zone",
               related_hwmon_locations=related,
               note="Related hwmon paths describe interface relationships, not proof of duplicate collected measurements.")
        zones.append({"zone":root.name,"type":label,"device_id":owner,"related_hwmon_locations":related})
    c.details={"zones":zones}
    if not c.channels:c.status="no_channels_detected"
    return c



def powercap_backend(context):
    c=Catalog("powercap");zones={};cpu_map=context.get("cpu_map",{})
    for root in (Path("/sys/class/powercap"),Path("/sys/devices/virtual/powercap")):
        if root.exists():
            for path in list(root.glob("*"))+list(root.glob("*/*"))+list(root.glob("*/*/*")):
                if (path/"energy_uj").exists():zones[str(path.resolve())]=path
    for real,path in sorted(zones.items()):
        name=optional(path/"name") or "unknown";parent=Path(real);package=name
        for _ in range(5):
            candidate=optional(parent/"name") or ""
            if re.fullmatch(r"package-\d+",candidate):package=candidate;break
            parent=parent.parent
        match=re.fullmatch(r"package-(\d+)",package);owner=cpu_map.get(match.group(1)) if match else None
        if owner is None:
            owner="monitor:powercap-unmapped"
            if not c.devices:c.devices.append(dev(owner,"hardware_monitor",role="unmapped_energy_domains"))
        is_package=bool(re.fullmatch(r"package-\d+",name))
        base="cpu.package" if is_package else "cpu.domain"
        if owner.startswith("monitor:"):base="monitor"
        limit=optional(path/"max_energy_range_uj");maximum=int(limit) if limit and limit.isdigit() else None
        key=str(path/"energy_uj");c.group(key,lambda p=path:number(p/"energy_uj"))
        meta={"scope":name,"parent_domain":package,"alternative_group":owner+":"+name,"maximum_raw":maximum,
              "interface":path.name,"note":"Named-domain alternatives and parent/child domains must not be added."}
        c.channel(owner,base+".energy",key,"J",divisor=1e6,raw_unit="microjoule",kind="counter",**meta)
        c.channel(owner,base+".power",key,"W",raw_unit="microjoule",kind="derived_energy_power",energy_divisor=1e6,**meta)
    c.details={"zones":len(zones)}
    if not zones:c.status="source_not_detected"
    return c


def nvml_backend(context):
    c=Catalog("nvml");pci=context.get("pci_graphics",[])
    if not any(d["properties"].get("vendor_id")=="0x10de" for d in pci) and context.get("environment",{}).get("kind")!="wsl":
        c.status="not_applicable";return c
    try:
        import pynvml as nv
        version=importlib.metadata.version("nvidia-ml-py");nv.nvmlInit()
    except Exception as exc:
        c.status=status_of(exc);c.details={**error_details(exc,"initialization"),"required_dependency":"nvidia-ml-py"};return c
    c.nvml=nv;driver=nv.nvmlSystemGetDriverVersion()
    c.details={"binding_version":version,"driver_version":driver.decode() if isinstance(driver,bytes) else driver}
    for index in range(nv.nvmlDeviceGetCount()):
        h=nv.nvmlDeviceGetHandleByIndex(index);address=normalize_pci(nv.nvmlDeviceGetPciInfo(h).busId);owner="gpu:"+address
        model=nv.nvmlDeviceGetName(h);gpu=dev(owner,"gpu",vendor_id="0x10de",model=model.decode() if isinstance(model,bytes) else model,local_pci_address=address)
        try:gpu["properties"]["total_vram_bytes"]=int(nv.nvmlDeviceGetMemoryInfo(h).total)
        except Exception:pass
        c.devices.append(gpu)
        def add(key,reader,fields,**meta):
            group="nvml:"+address+":"+key;c.group(group,reader)
            for feature,extract,unit,raw,divisor in fields:
                c.channel(owner,feature,group,unit,extract,divisor,raw,scope="NVML reported GPU",**meta)
            return group
        add("temperature",lambda h=h:nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),[("gpu.core.temperature",lambda v:v,"degC","degC",1)])
        def utilization(h=h):
            v=nv.nvmlDeviceGetUtilizationRates(h);return {"gpu":v.gpu,"memory":v.memory}
        add("utilization",utilization,[("gpu.utilization",lambda v:v["gpu"],"%","%",1),("gpu.memory.utilization",lambda v:v["memory"],"%","%",1)])
        add("memory",lambda h=h:int(nv.nvmlDeviceGetMemoryInfo(h).used),[("gpu.memory.used",lambda v:v,"bytes","bytes",1)])
        for key,feature,domain in (("graphics_clock","gpu.core.clock",nv.NVML_CLOCK_GRAPHICS),("memory_clock","gpu.memory.clock",nv.NVML_CLOCK_MEM)):
            add(key,lambda h=h,d=domain:nv.nvmlDeviceGetClockInfo(h,d),[(feature,lambda v:v,"MHz","MHz",1)])
        add("power",lambda h=h:nv.nvmlDeviceGetPowerUsage(h),[("gpu.power",lambda v:v,"W","mW",1000)],note="Averaging and physical coverage depend on GPU and driver.")
        if hasattr(nv,"nvmlDeviceGetTotalEnergyConsumption"):
            group=add("energy",lambda h=h:nv.nvmlDeviceGetTotalEnergyConsumption(h),[("gpu.energy",lambda v:v,"J","mJ",1000)],kind="counter")
            c.channel(owner,"gpu.power.energy_derived",group,"W",raw_unit="mJ",kind="derived_energy_power",energy_divisor=1000,
                      scope="NVML energy counter",note="Interval mean from the same energy acquisition; inspect consistency checks.")
        add("fan_control",lambda h=h:nv.nvmlDeviceGetFanSpeed(h),[("gpu.fan.control.percent",lambda v:v,"%","%",1)],note="Intended relative control level, not measured RPM or a confirmed physical fan.")
        reasons=getattr(nv,"nvmlDeviceGetCurrentClocksEventReasons",None) or getattr(nv,"nvmlDeviceGetCurrentClocksThrottleReasons",None)
        if reasons:
            fields=[("gpu.performance_limit.reason",lambda v:int(v),"bitmask","bitmask",1)]
            for feature,suffixes in (("gpu.throttling.thermal.active",("SwThermalSlowdown","HwThermalSlowdown")),("gpu.performance_limit.power.active",("SwPowerCap","HwPowerBrakeSlowdown"))):
                mask=0
                for suffix in suffixes:mask|=int(getattr(nv,"nvmlClocksEventReason"+suffix,getattr(nv,"nvmlClocksThrottleReason"+suffix,0)))
                if mask:fields.append((feature,lambda v,m=mask:bool(int(v)&m),"boolean","boolean",1))
            add("clock_reasons",lambda h=h,f=reasons:f(h),fields,kind="flags")
    return c


def worker_main(name):
    catalog=None
    try:
        context=json.loads(sys.stdin.readline()).get("context",{})
        catalog={"system":system_backend,"hwmon":hwmon_backend,"powercap":powercap_backend,"nvml":nvml_backend,"thermal":thermal_backend}[name](context)
        print(json.dumps({"event":"discovery",**catalog.public()},allow_nan=False),flush=True)
        for line in sys.stdin:
            command=json.loads(line)
            if command.get("command")=="stop":break
            if command.get("command")=="poll":print(json.dumps({"event":"poll",**catalog.poll()},allow_nan=False),flush=True)
    except Exception as exc:print(json.dumps({"event":"failure","status":status_of(exc),**error_details(exc,"discovery")}),flush=True)
    finally:
        if catalog and hasattr(catalog,"nvml"):
            try:catalog.nvml.nvmlShutdown()
            except Exception:pass


class Worker:
    def __init__(self,name,context):
        self.name=name;self.active=True;self.buffer=b""
        self.process=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"--worker",name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
        os.set_blocking(self.process.stdout.fileno(),False);self.send({"context":context})
    def send(self,command):
        self.process.stdin.write((json.dumps(command)+"\n").encode());self.process.stdin.flush()
    def stop(self):
        self.active=False
        try:self.process.terminate()
        except OSError:pass
        try:self.process.wait(timeout=.15)
        except subprocess.TimeoutExpired:
            try:self.process.kill()
            except OSError:pass
            try:self.process.wait(timeout=.15)
            except subprocess.TimeoutExpired:pass
        for stream in (self.process.stdin,self.process.stdout):
            try:stream.close()
            except OSError:pass


def receive(workers,timeout):
    pending={w.name:w for w in workers if w.active};results={};deadline=time.monotonic()+timeout
    with selectors.DefaultSelector() as selector:
        for w in pending.values():selector.register(w.process.stdout,selectors.EVENT_READ,w)
        while pending and time.monotonic()<deadline:
            for key,_ in selector.select(max(0,deadline-time.monotonic())):
                w=key.data
                try:chunk=os.read(w.process.stdout.fileno(),65536)
                except BlockingIOError:continue
                if not chunk:message={"event":"failure","status":"worker_exited"}
                else:
                    w.buffer+=chunk
                    if b"\n" not in w.buffer:continue
                    line,w.buffer=w.buffer.split(b"\n",1)
                    try:message=json.loads(line)
                    except (ValueError,UnicodeDecodeError):message={"event":"failure","status":"protocol_error"}
                results[w.name]=message;selector.unregister(w.process.stdout);pending.pop(w.name,None)
    for name in pending:results[name]={"event":"failure","status":"timeout"}
    return results


def ingest(channel,sample,origin,tick,previous):
    result={k:v for k,v in sample.items() if k not in ("channel_id","monotonic","duration_ms")}
    result.update(tick=tick,baseline=tick==0)
    if "monotonic" in sample:result["elapsed_seconds"]=sample["monotonic"]-origin
    if "duration_ms" in sample:result["acquisition_duration_ms"]=sample["duration_ms"]
    if channel["kind"]=="derived_energy_power" and result["status"]=="ok":
        raw=result["raw_value"];now=sample["monotonic"];old=previous.get(channel["id"]);previous[channel["id"]]=(raw,now)
        if old is None:result.update(status="warming_up",value=None)
        else:
            try:
                delta,wrapped=delta_energy(old[0],raw,channel.get("maximum_raw"));elapsed=now-old[1]
                if elapsed<=0:raise ValueError("Invalid elapsed time")
                result.update(value=delta/channel.get("energy_divisor",1e6)/elapsed,derivation_interval_seconds=elapsed,wrap_assumed=wrapped)
            except ValueError:result.update(status="counter_discontinuity",value=None)
    channel["samples"].append(result)


def summary(channel):
    all_samples=channel["samples"];observations=[s for s in all_samples if not s["baseline"]]
    good=[s for s in observations if s["status"]=="ok"];values=[s["value"] for s in good]
    numeric=[v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool)]
    errors=[s for s in observations if s["status"] not in ("ok","warming_up")]
    attempts=[s for s in all_samples if s.get("attempted")]
    times=[s["elapsed_seconds"] for s in good if "elapsed_seconds" in s]
    durations=[s["acquisition_duration_ms"] for s in attempts if "acquisition_duration_ms" in s]
    unique={json.dumps(v,sort_keys=True) for v in values}
    # Availability and observation evidence are separate. A valid baseline proves
    # readability, but it must not masquerade as a successful observation cycle.
    all_good=[s for s in all_samples if s["status"]=="ok"]
    if good:
        state="partial" if errors else "ok"
    elif all_good:
        state="partial" if errors else "baseline_only"
    else:
        state=observations[-1]["status"] if observations else all_samples[-1]["status"] if all_samples else "not_sampled"
    observation_status="observed" if good else "baseline_only" if all_good else "no_successful_samples"
    result={"read_status":state,"observation_status":observation_status,
            "successful_reads_total":len(all_good),"successful_reads":len(good),"observations":len(observations),
            "attempts_total":len(attempts),"attempts_during_observation":sum(not s["baseline"] for s in attempts),
            "failed_attempts_total":sum(s["status"] not in ("ok","warming_up") for s in attempts),
            "failed_attempts_during_observation":sum(not s["baseline"] and s["status"] not in ("ok","warming_up") for s in attempts),
            "changed":len(unique)>1 if values else None,"unique_values":len(unique),
            "observed_value_types":sorted({"boolean" if isinstance(v,bool) else "integer" if isinstance(v,int) else "float" if isinstance(v,float) else type(v).__name__ for v in values}),
            "observed_fractional_values":any(not float(v).is_integer() for v in numeric) if numeric else None,
            "resolution":channel.get("resolution"),"min":min(numeric) if numeric else None,"max":max(numeric) if numeric else None,
            "last_value":values[-1] if values else None,
            "mean_observed_interval_seconds":(times[-1]-times[0])/(len(times)-1) if len(times)>1 else None,
            "mean_acquisition_duration_ms":sum(durations)/len(durations) if durations else None,
            "max_acquisition_duration_ms":max(durations) if durations else None,
            "permission_denied_observed":any(s["status"]=="permission_denied" for s in all_samples),
            "privilege_requirement":"not_determined_by_single_run"}
    if channel["kind"]=="counter":
        ok=[s for s in all_samples if s["status"]=="ok"]
        decreased=any(b["value"]<a["value"] for a,b in zip(ok,ok[1:]))
        result["counter_decrease_observed"]=decreased
        result["first_to_last_delta"]=ok[-1]["value"]-ok[0]["value"] if len(ok)>1 and not decreased else None
    return result


def compare_gpu(metrics):
    """Diagnostic only: compare energy delta and trapezoidal power over common bounds."""
    echan=metrics.get("gpu.energy",{}).get("channels",[]);pchan=metrics.get("gpu.power",{}).get("channels",[])
    if not echan or not pchan:return {"status":"not_checked","reason":"required_channels_unavailable"}
    e=[s for s in echan[0]["samples"] if s["status"]=="ok"];p=[s for s in pchan[0]["samples"] if s["status"]=="ok"]
    if len(e)<2 or len(p)<2:return {"status":"not_checked","reason":"insufficient_successful_samples"}
    lower=max(e[0]["elapsed_seconds"],p[0]["elapsed_seconds"]);upper=min(e[-1]["elapsed_seconds"],p[-1]["elapsed_seconds"])
    e=[s for s in e if lower<=s["elapsed_seconds"]<=upper]
    if len(e)<2 or any(b["value"]<a["value"] for a,b in zip(e,e[1:])):return {"status":"not_checked","reason":"insufficient_overlap_or_counter_decrease"}
    start,end=e[0]["elapsed_seconds"],e[-1]["elapsed_seconds"]
    if end<=start:return {"status":"not_checked","reason":"invalid_time_interval"}
    def interpolate(t):
        for a,b in zip(p,p[1:]):
            if a["elapsed_seconds"]<=t<=b["elapsed_seconds"]:
                length=b["elapsed_seconds"]-a["elapsed_seconds"]
                return a["value"]+(b["value"]-a["value"])*(t-a["elapsed_seconds"])/length if length else b["value"]
        raise ValueError("No bracketing power samples")
    points=[(start,interpolate(start))]+[(s["elapsed_seconds"],s["value"]) for s in p if start<s["elapsed_seconds"]<end]+[(end,interpolate(end))]
    power=sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(points,points[1:]))/(end-start)
    energy=(e[-1]["value"]-e[0]["value"])/(end-start);difference=abs(energy-power)/max(abs(energy),abs(power),1e-9)
    return {"status":"mismatch" if difference>.2 else "no_large_difference_observed","reason":None,
            "details":{"start_elapsed_seconds":start,"end_elapsed_seconds":end,"energy_derived_mean_watts":energy,
                       "time_weighted_reported_mean_watts":power,"relative_difference":difference,"heuristic_threshold":.2}}


def resolve_source_relations(devices):
    """Link only registered hwmon temperature channels. No signal correlation or merge."""
    channels=[c for d in devices.values() for m in d["metrics"].values() for c in m["channels"]]
    index={}
    for c in channels:
        if c["backend"]=="hwmon" and c.get("unit")=="degC":
            parent=str(Path(c["locator"]).parent.resolve())
            index.setdefault(parent,[]).append(c)
    for c in channels:
        if c["backend"]!="thermal":continue
        related=[]
        for location in c.get("related_hwmon_locations",[]):
            related.extend(index.get(str(Path(location).resolve()),[]))
        c["related_channel_ids"]=sorted({x["id"] for x in related})
        # Baseline counts as evidence of readable channels, not a completed minute.
        c["readable_related_channel_ids"]=sorted({x["id"] for x in related if any(s["status"]=="ok" for s in x["samples"])})


def append_error_issues(devices,issues):
    """Group real failed attempts, deduplicating fields from one acquisition/tick.

    No retry decisions are made here. Recovery means a later successful source or
    field result was observed; it does not promise the error never returned.
    """
    channels=[c for d in devices.values() for m in d["metrics"].values() for c in m["channels"]]
    owners={c["id"]:(d,m) for d in devices.values() for m in d["metrics"].values() for c in m["channels"]}
    groups={}
    for c in channels:
        for index,sample in enumerate(c["samples"]):
            if not sample.get("attempted") or sample["status"] in ("ok","warming_up"):continue
            stage=sample.get("error_stage") or ("derivation" if sample["status"]=="counter_discontinuity" else "acquisition")
            location=None if stage=="backend_request" else c["locator"]
            field=c["id"] if stage in ("extraction","derivation") else None
            code=sample.get("errno")
            if isinstance(code,bool) or not isinstance(code,int):code=None
            error_type=sample.get("error_type")
            key=(c["backend"],location,stage,field,error_type,code)
            group=groups.setdefault(key,{"channels":set(),"events":{},"statuses":set()})
            group["channels"].add(c["id"]);group["statuses"].add(sample["status"])
            tick=sample.get("tick",index)
            group["events"].setdefault(tick,sample)
    for (backend,location,stage,field,error_type,code),group in groups.items():
        events=group["events"];first_tick=min(events);last_tick=max(events)
        times=[s["elapsed_seconds"] for s in events.values() if isinstance(s.get("elapsed_seconds"),(int,float))]
        candidates=[c for c in channels if c["backend"]==backend and
                    (c["id"]==field if field is not None else c["locator"]==location if location is not None else True)]
        recovered=False
        for c in candidates:
            for index,sample in enumerate(c["samples"]):
                if sample.get("tick",index)<=first_tick:continue
                if stage=="acquisition":
                    success=sample.get("acquisition_status",sample["status"])=="ok"
                else:success=sample["status"]=="ok"
                if success:recovered=True
        channel_ids=sorted(group["channels"])
        target_devices={owners[cid][0]["id"] for cid in channel_ids}
        features=sorted({owners[cid][1]["feature_id"] for cid in channel_ids})
        statuses=sorted(group["statuses"])
        issue_code="permission_denied" if statuses==["permission_denied"] else "unsupported" if statuses==["unsupported"] else "channel_read_error"
        entry={"id":f"issue:{len(issues)+1}","code":issue_code,"severity":"info" if issue_code=="unsupported" else "warning",
               "message":"Real failed attempts are grouped by source, stage and cause; cached failures are not new attempts.",
               "device_id":next(iter(target_devices)) if len(target_devices)==1 else None,
               "backend":backend,"affected_features":features,"channel_ids":channel_ids,
               "source_locator":location,"error_stage":stage,"error_type":error_type,
               "errno":code,"errno_name":errno_module.errorcode.get(code) if code is not None else None,
               "failure_statuses":statuses,"failed_attempts_total":len(events),
               "failed_attempts_during_observation":sum(not s["baseline"] for s in events.values()),
               "first_failure_tick":first_tick,"last_failure_tick":last_tick,
               "first_failure_elapsed_seconds":min(times) if times else None,
               "last_failure_elapsed_seconds":max(times) if times else None,
               "recovery_observed":recovered,
               "counting_scope":"backend_request" if stage=="backend_request" else "acquisition" if stage=="acquisition" else "channel_result"}
        issues.append(entry)
        for cid in channel_ids:
            metric=owners[cid][1]
            if entry["id"] not in metric["issue_ids"]:metric["issue_ids"].append(entry["id"])


def make_report(devices,sources,run,environment,full):
    """Projection only: collection and validation are identical in both modes."""
    issues=[];checks=[]
    resolve_source_relations(devices)
    def issue(code,severity,message,device_id=None,backend=None,features=(),channel_ids=()):
        # One record per cause/device, shared by every affected feature/channel.
        found=next((x for x in issues if (x["code"],x["device_id"],x["backend"])==(code,device_id,backend)),None)
        if found is None:
            found={"id":f"issue:{len(issues)+1}","code":code,"severity":severity,"message":message,
                   "device_id":device_id,"backend":backend,"affected_features":[],"channel_ids":[]};issues.append(found)
        for f in features:
            if f not in found["affected_features"]:found["affected_features"].append(f)
        for cid in channel_ids:
            if cid not in found["channel_ids"]:found["channel_ids"].append(cid)
        return found["id"]
    for name,s in sources.items():
        if s["status"] not in ("available","not_applicable","no_channels_detected"):
            issue("backend_"+s["status"],"info" if s["status"]=="source_not_detected" else "warning",
                  "Backend coverage is limited; inspect its status and dependency.",backend=name)
    for d in devices.values():
        metrics=d["metrics"]
        for feature,unit in FEATURES.get(d["type"],{}).items():
            metrics.setdefault(feature,{"feature_id":feature,"unit":unit,"channels":[]})
        for feature,m in metrics.items():
            m["issue_ids"]=[]
            for c in m["channels"]:
                c["statistics"]=summary(c)
                if c.get("voltage_scaling"):
                    iid=issue("voltage_board_scaling_unverified","info","Voltage uses the driver value; board-specific libsensors conversion has not been applied.",d["id"],c["backend"],[feature],[c["id"]])
                    if iid not in m["issue_ids"]:m["issue_ids"].append(iid)
                related=c.get("readable_related_channel_ids",[])
                if related and any(s["status"]=="ok" for s in c["samples"]):
                    iid=issue("possible_shared_thermal_source","info","Registered readable temperature channels may share a physical source; no identity or merge is inferred.",d["id"],c["backend"],[feature],[c["id"],*related])
                    if iid not in m["issue_ids"]:m["issue_ids"].append(iid)
            states=[c["statistics"]["read_status"] for c in m["channels"]]
            good=any(s in ("ok","partial","baseline_only") for s in states)
            m["status"]="available" if good and all(s in ("ok","baseline_only") for s in states) else "partial" if good else "unavailable"
            m["reason"]=None
            if not good:
                if states:m["reason"]=states[0]
                elif feature in NOT_IMPLEMENTED:m["reason"]="collector_not_implemented"
                elif d["type"]=="gpu" and d["properties"].get("vendor_id")=="0x10de":
                    state=sources.get("nvml",{}).get("status","source_not_detected")
                    m["reason"]=state if state not in ("available","not_applicable") else "not_collected_by_implemented_apis"
                    for it in issues:
                        if it["backend"]=="nvml" and it["code"]=="backend_"+state:
                            if feature not in it["affected_features"]:it["affected_features"].append(feature)
                            m["issue_ids"].append(it["id"])
                elif d["properties"].get("driver") in ("i915","xe"):m["reason"]="collector_not_implemented"
                else:m["reason"]="source_not_detected"
            groups={}
            for c in m["channels"]:
                if c.get("alternative_group"):groups.setdefault(c["alternative_group"],[]).append(c)
            for group,cs in groups.items():
                if len(cs)<2:continue
                iid=issue("alternative_domain_sources","info","Candidate alternative sources of one named domain; do not add values.",d["id"],"powercap",[feature],[c["id"] for c in cs])
                if iid not in m["issue_ids"]:m["issue_ids"].append(iid)
            if feature=="cpu.throttling.thermal.count":
                cs=[c for c in m["channels"] if (c["statistics"].get("first_to_last_delta") or 0)>0]
                if cs:m["issue_ids"].append(issue("thermal_counter_increase","info","Thermal event counters increased; this is not a current-active flag. Do not add core and package events.",d["id"],"system",[feature],[c["id"] for c in cs]))
        if d["type"]=="gpu":
            result=compare_gpu(metrics);check={"id":f"check:{len(checks)+1}","type":"gpu_power_energy_consistency","device_id":d["id"],
                "status":result["status"],"reason":result.get("reason"),"affected_features":["gpu.power","gpu.energy","gpu.power.energy_derived"],
                "note":"Diagnostic comparison, not a calibration or proof of sensor accuracy."}
            if full and "details" in result:check["details"]=result["details"]
            checks.append(check)
            for feature in check["affected_features"]:
                if feature in metrics:metrics[feature].setdefault("check_ids",[]).append(check["id"])
            if result["status"]=="mismatch":
                iid=issue("gpu_power_energy_mismatch","warning","GPU power and energy estimates disagree beyond a heuristic threshold; cause is not established.",d["id"],"nvml",check["affected_features"])
                for feature in check["affected_features"]:
                    if feature in metrics:metrics[feature]["issue_ids"].append(iid)
    append_error_issues(devices,issues)
    public_devices=[]
    for d in devices.values():
        public={k:v for k,v in d.items() if k!="metrics"};public["metrics"]=[]
        public["telemetry_status"]="available" if any(m["status"] in ("available","partial") for m in d["metrics"].values()) else "unavailable"
        for m in d["metrics"].values():
            metric={k:v for k,v in m.items() if k!="channels"};metric["channels"]=[]
            for c in m["channels"]:
                # Metadata is written once per channel, not repeated for each observation.
                channel={k:v for k,v in c.items() if k not in ("device_id","feature_id","divisor","samples","maximum_raw","energy_divisor","unit","resolution","readable_related_channel_ids")}
                channel["source"]={"backend":channel.pop("backend"),"locator":channel.pop("locator")}
                if full:
                    channel["samples"]=c["samples"]
                    channel["derivation"]={"maximum_raw":c.get("maximum_raw"),"energy_divisor":c.get("energy_divisor")}
                metric["channels"].append(channel)
            public["metrics"].append(metric)
        public_devices.append(public)
    public_sources=[]
    for name,s in sources.items():
        entry={"id":name,"status":s["status"],"channel_count":sum(c["backend"]==name for d in devices.values() for m in d["metrics"].values() for c in m["channels"])}
        details=s.get("details",{})
        for k in ("required_dependency","error_type","errno","errno_name","error_stage","psutil_version","binding_version","driver_version"):
            if k in details:entry[k]=details[k]
        public_sources.append(entry)
    run_public={k:v for k,v in run.items() if k!="cycle_timings"}
    report={"report_version":3,"script_version":VERSION,"report_mode":"full" if full else "standard",
            "run":run_public,"environment":environment,"sources":public_sources,"devices":public_devices,
            "checks":checks,"issues":issues}
    if full:report["diagnostics"]={"cycle_timings":run.get("cycle_timings",[]),"source_details":{k:v.get("details",{}) for k,v in sources.items()}}
    return report


def write_report(path,report):
    # Serialize first: a serialization failure must not create an empty report.
    payload=json.dumps(report,ensure_ascii=True,indent=2,allow_nan=False)+"\n"
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as handle:handle.write(payload)


def collect_data(*, poll_timeout=.8, discovery_timeout=10.):
    """Collect a full report in memory. Never write any report file here."""
    if not 0<poll_timeout<=.9 or not 0<discovery_timeout<=60:
        raise ValueError("Invalid collection timeouts")
    workers={};sources={};devices={};channels={};previous={};timings=[];interrupted=False;origin=None;context={}
    def merge(name,message):
        sources[name]={"status":message.get("status","read_error"),"details":message.get("details",{})}
        for key in ("error_type","errno","errno_name","error_stage"):
            if key in message:sources[name]["details"][key]=message[key]
        for d in message.get("devices",[]):
            if d["id"] not in devices:devices[d["id"]]={**d,"metrics":{}}
            else:devices[d["id"]]["properties"].update(d["properties"])
        for c in message.get("channels",[]):
            if c["device_id"] not in devices:continue
            c={**c,"samples":[]};channels[c["id"]]=c;metrics=devices[c["device_id"]]["metrics"]
            metrics.setdefault(c["feature_id"],{"feature_id":c["feature_id"],"unit":c["unit"],"channels":[]})["channels"].append(c)
    def fail(name,status):
        sources.setdefault(name,{"details":{}})["status"]=status;workers[name].stop()
    discovery_started=utc();discovery_start=time.monotonic()
    try:
        workers["system"]=Worker("system",{});message=receive([workers["system"]],discovery_timeout)["system"];merge("system",message)
        if message.get("event")!="discovery" or message.get("status")!="available":fail("system",message.get("status","read_error"))
        else:
            context=message.get("details",{})
            for name in BACKENDS[1:]:workers[name]=Worker(name,context)
            for name,message in receive([workers[n] for n in BACKENDS[1:]],discovery_timeout).items():
                merge(name,message)
                if message.get("event")!="discovery" or message.get("status")!="available":fail(name,message.get("status","read_error"))
        discovery_duration=time.monotonic()-discovery_start;observation_started=utc();origin=time.monotonic()
        for tick in range(61):
            if not any(w.active for w in workers.values()):break
            scheduled=origin+tick;now=time.monotonic()
            if tick and now>=scheduled+1:timings.append({"tick":tick,"status":"missed"});continue
            time.sleep(max(0,scheduled-now));start=time.monotonic();sent=[]
            for w in workers.values():
                if w.active:
                    try:w.send({"command":"poll"});sent.append(w)
                    except (OSError,ValueError):fail(w.name,"worker_exited")
            for name,message in receive(sent,poll_timeout).items():
                if message.get("event")!="poll":
                    state=message.get("status","read_error");fail(name,state)
                    for c in channels.values():
                        if c["backend"]==name:c["samples"].append({"tick":tick,"baseline":tick==0,"status":state,"attempted":True,"error_stage":"backend_request","error_type":None,"errno":None,"errno_name":None,"acquisition_status":"unknown"})
                else:
                    for sample in message["samples"]:
                        if sample["channel_id"] in channels:ingest(channels[sample["channel_id"]],sample,origin,tick,previous)
            timings.append({"tick":tick,"baseline":tick==0,"status":"completed","lateness_ms":(start-scheduled)*1000,"duration_ms":(time.monotonic()-start)*1000})
    except KeyboardInterrupt:interrupted=True
    finally:
        elapsed=time.monotonic()-origin if origin is not None else 0
        for w in workers.values():
            if w.active:w.stop()
    if "node:0" not in devices:devices["node:0"]={**dev("node:0","node",None),"metrics":{}}
    completed=sum(t["tick"]>0 and t["status"]=="completed" for t in timings)
    run={"discovery_started_at":discovery_started,"observation_started_at":locals().get("observation_started"),"finished_at":utc(),
         "discovery_duration_seconds":locals().get("discovery_duration"),"target_duration_seconds":60,
         "actual_observation_duration_seconds":elapsed,"requested_interval_seconds":1,"baseline_separate":True,
         "completed_scheduled_cycles":completed,"missed_scheduled_cycles":sum(t["status"]=="missed" for t in timings),
         "observation_status":"interrupted" if interrupted else "completed" if completed==60 else "incomplete",
         "effective_uid_is_root":os.geteuid()==0,"poll_timeout_seconds":poll_timeout,"discovery_timeout_seconds":discovery_timeout,
         "cycle_timings":timings}
    report=make_report(devices,sources,run,context.get("environment",{"kind":"unknown","observation_scope":"unknown"}),True)
    if interrupted:report["issues"].append({"id":f"issue:{len(report['issues'])+1}","code":"interrupted","severity":"warning","message":"Observation was interrupted; results are partial.","device_id":None,"backend":None,"affected_features":[],"channel_ids":[]})
    code=130 if interrupted else 0 if sources.get("system",{}).get("status")=="available" else 2
    return report,code


def standard_projection(full_report):
    """Compatibility projection for direct diagnostic use of this module."""
    import copy
    result=copy.deepcopy(full_report)
    result["report_mode"]="standard"
    result.pop("diagnostics",None)
    for check in result.get("checks",[]):check.pop("details",None)
    for device in result.get("devices",[]):
        for metric in device.get("metrics",[]):
            for channel in metric.get("channels",[]):
                channel.pop("samples",None);channel.pop("derivation",None)
    return result


def collect(args):
    """Legacy diagnostic CLI: the recommended user entry is linux_report.py."""
    report,code=collect_data(poll_timeout=args.poll_timeout,discovery_timeout=args.discovery_timeout)
    write_report(args.output,report if args.full_report else standard_projection(report))
    print("Diagnostic report created. For a task-oriented mini report use linux_report.py.")
    return code



def main():
    if len(sys.argv)==3 and sys.argv[1]=="--worker" and sys.argv[2] in BACKENDS:worker_main(sys.argv[2]);return 0
    parser=argparse.ArgumentParser(description="Read-only Linux telemetry inventory: 60 seconds, 1-second schedule.")
    parser.add_argument("--output",default="telemetry_report.json")
    parser.add_argument("--full-report",action="store_true",help="Include observations and discovery diagnostics in the same JSON file")
    parser.add_argument("--poll-timeout",type=float,default=.8)
    parser.add_argument("--discovery-timeout",type=float,default=10.)
    args=parser.parse_args()
    if sys.platform!="linux":parser.error("Linux is required")
    if not 0<args.poll_timeout<=.9:parser.error("poll-timeout must be >0 and <=0.9")
    if not 0<args.discovery_timeout<=60:parser.error("discovery-timeout must be >0 and <=60")
    path=Path(args.output)
    if path.exists() or path.is_symlink():parser.error("Output already exists; choose a new path")
    if not path.parent.is_dir():parser.error("Output parent directory does not exist")
    print("Discovering sources, then observing for 60 seconds. No intentional test load.",flush=True)
    try:return collect(args)
    except (OSError,ValueError) as exc:
        print(f"Unable to complete report: {type(exc).__name__}. Check output access and runtime resources.",file=sys.stderr);return 2


if __name__=="__main__":raise SystemExit(main())
