#!/usr/bin/env python3
"""Task-oriented Linux telemetry report: a compact table, optional full JSON,
and since 0.6.0 the record mode (--record): one unified-format row per second.

Only this front-end decides which files are saved. The full measurement result
is always collected in memory, never written to temporary files.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import signal
import statistics
import sys
from pathlib import Path

# The imported collector should not create Python bytecode when invoked normally.
sys.dont_write_bytecode=True
# python -I does not put the script directory on sys.path; the sibling modules are part of this program.
_HERE=str(Path(__file__).resolve().parent)
if _HERE not in sys.path:sys.path.append(_HERE)
STARTUP_INTERRUPT="Остановлено (SIGINT) при запуске: файлы не создавались."
# Ctrl+C while the modules load is a clean exit 130, not a traceback (a recorder may be stopped right after start).
try:import linux_telemetry_inventory as inventory
except KeyboardInterrupt:
    if __name__!="__main__":raise
    print(STARTUP_INTERRUPT,file=sys.stderr,flush=True);raise SystemExit(130)

VERSION="0.7.0"
RECORD_OPTIONS=("out_dir","device_id","stage_file","duration","conditions","device_model","gpu_backend")
MINI_REPORT_VERSION=1
_report_started=False  # mini/full report path began: its Ctrl+C behaviour (0.5.0) is unchanged


def interface_name(backend,locator):
    """Describe the actual observed interface; never invent a missing source."""
    if backend=="nvml":return "NVIDIA NVML"
    if locator.startswith("psutil."):return "psutil"
    if backend=="hwmon":return "Linux hwmon sysfs"
    if backend=="thermal":return "Linux thermal sysfs"
    if backend=="powercap":return "Linux powercap sysfs"
    if "/thermal_throttle/" in locator:return "Linux CPU thermal_throttle sysfs"
    if "/cpufreq/" in locator:return "Linux CPUFreq sysfs"
    return backend


def numeric(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def success_values(samples):
    return [sample["value"] for sample in samples if sample.get("status")=="ok" and "value" in sample]


def value_types(values):
    return sorted({"boolean" if isinstance(value,bool) else "integer" if isinstance(value,int)
                   else "float" if isinstance(value,float) else "string" if isinstance(value,str)
                   else type(value).__name__ for value in values})


def privilege_observation(samples,root):
    if any(sample.get("status")=="permission_denied" for sample in samples):return "access_denied"
    if any(sample.get("status")=="ok" for sample in samples):
        if root is False:return "readable_without_elevation"
        if root is True:return "observed_with_elevation_only"
    return "not_determined"


def successful_read_time(samples):
    # This is source acquisition time associated with successful channel results,
    # not independent per-field hardware latency or controller computation time.
    durations=[sample["acquisition_duration_ms"] for sample in samples
               if sample.get("status")=="ok" and sample.get("attempted") is True
               and numeric(sample.get("acquisition_duration_ms")) and sample["acquisition_duration_ms"]>=0]
    return statistics.mean(durations) if durations else None


def build_mini_report(full_report):
    """Pure transformation. Accept a full v3 report, do not read hardware or files."""
    if full_report.get("report_version")!=3 or full_report.get("report_mode")!="full":
        raise ValueError("A full report_version=3 result is required")
    run=full_report.get("run",{})
    root=run.get("effective_uid_is_root")
    fields=("discovery_started_at","observation_started_at","finished_at","target_duration_seconds",
            "actual_observation_duration_seconds","requested_interval_seconds","completed_scheduled_cycles",
            "missed_scheduled_cycles","observation_status","effective_uid_is_root")
    mini_run={key:copy.deepcopy(run.get(key)) for key in fields}
    mini_run["environment"]=copy.deepcopy(full_report.get("environment",{}))
    mini_run["timing_definition"]="Mean source acquisition duration for successful channel results; baseline included when successful; shared acquisitions are not additive."
    devices=[];table=[];channel_ids=set();device_ids=set()
    for device in full_report.get("devices",[]):
        if device["id"] in device_ids:raise ValueError("Duplicate device ID")
        device_ids.add(device["id"])
        devices.append({key:copy.deepcopy(device.get(key)) for key in ("id","type","entity_kind","parent_id","properties")})
        for metric in device.get("metrics",[]):
            channels=metric.get("channels",[])
            for channel in channels or [None]:
                row={"device_id":device["id"],"feature_id":metric["feature_id"],"channel_id":None,"scope":None,
                     "status":metric.get("status","unavailable"),"reason":metric.get("reason"),"read_status":None,
                     "backend":None,"interface":None,"source":None,"unit":metric.get("unit"),"raw_unit":None,
                     "measurement_kind":None,"semantic_status":None,"value_types":[],"fractional_values_observed":None,
                     "resolution":None,"changed":None,"observation_status":"no_successful_samples",
                     "mean_read_ms":None,"observed_interval_seconds":None,"observed_frequency_hz":None,"successful_reads":0,"successful_reads_total":0,
                     "privilege_status":"not_determined","issue_ids":list(metric.get("issue_ids",[])),
                     "check_ids":list(metric.get("check_ids",[]))}
                if channel is not None:
                    if channel["id"] in channel_ids:raise ValueError("Duplicate channel ID")
                    channel_ids.add(channel["id"])
                    if not isinstance(channel.get("samples"),list):raise ValueError("Full channel samples are required")
                    samples=channel["samples"];stats=channel.get("statistics",{})
                    read_status=stats.get("read_status","not_sampled")
                    status="available" if read_status in ("ok","baseline_only") else "partial" if read_status=="partial" else "unavailable"
                    values=success_values(samples);numbers=[value for value in values if numeric(value)]
                    row.update(channel_id=channel["id"],scope=channel.get("scope") or channel.get("label"),
                               status=status,reason=None if status!="unavailable" else read_status,read_status=read_status,
                               backend=channel["source"]["backend"],interface=interface_name(channel["source"]["backend"],channel["source"]["locator"]),
                               source=channel["source"]["locator"],raw_unit=channel.get("raw_unit"),
                               measurement_kind=channel.get("kind"),semantic_status=channel.get("semantic_status"),
                               value_types=value_types(values),fractional_values_observed=any(not float(value).is_integer() for value in numbers) if numbers else None,
                               resolution=copy.deepcopy(stats.get("resolution")),changed=stats.get("changed"),
                               observation_status=stats.get("observation_status","observed" if stats.get("successful_reads",0)>0 else "baseline_only" if values else "no_successful_samples"),
                               mean_read_ms=successful_read_time(samples),observed_interval_seconds=stats.get("mean_observed_interval_seconds"),
                               successful_reads=stats.get("successful_reads",0),successful_reads_total=sum(sample.get("status")=="ok" for sample in samples),
                               privilege_status=privilege_observation(samples,root))
                    interval=row["observed_interval_seconds"]
                    if numeric(interval) and interval>0:row["observed_frequency_hz"]=1/interval
                elif metric.get("required_source"):
                    row["interface"]=metric["required_source"]
                table.append(row)
    for device in devices:
        if device["parent_id"] is not None and device["parent_id"] not in device_ids:raise ValueError("Unknown parent device")
    # Findings already are compact grouped records; retain causes and counts.
    issues=copy.deepcopy(full_report.get("issues",[]))
    checks=[{key:copy.deepcopy(value) for key,value in check.items() if key!="details"}
            for check in full_report.get("checks",[])]
    issue_ids={issue["id"] for issue in issues};check_ids={check["id"] for check in checks}
    for row in table:
        if not set(row["issue_ids"])<=issue_ids or not set(row["check_ids"])<=check_ids:raise ValueError("Unknown issue/check reference")
    for issue in issues:
        if not set(issue.get("channel_ids",[]))<=channel_ids:raise ValueError("Unknown issue channel")
    source_fields=("id","status","required_dependency","error_type","errno","errno_name","psutil_version","binding_version","driver_version")
    sources=[{key:copy.deepcopy(value) for key,value in source.items() if key in source_fields}
             for source in full_report.get("sources",[])]
    return {"mini_report_version":MINI_REPORT_VERSION,"script_version":VERSION,
            "collector_version":full_report.get("script_version"),"full_report_version":full_report["report_version"],
            "run":mini_run,"sources":sources,"devices":devices,"table":table,"checks":checks,"issues":issues}


def validate_targets(output,full_output=None):
    targets=[("mini",Path(output))]+([("full",Path(full_output))] if full_output is not None else [])
    if len({path.resolve() for _,path in targets})!=len(targets):raise ValueError("Mini and full output paths must differ")
    for label,path in targets:
        if path.exists() or path.is_symlink():raise ValueError(label+" output already exists")
        if not path.parent.is_dir():raise ValueError(label+" output parent directory does not exist")
        # Advisory only: exclusive creation at the end remains authoritative.
        if not os.access(path.parent,os.W_OK|os.X_OK):raise PermissionError(label+" output parent is not writable")
    return targets


def run(args):
    """One collection only. Never serialize a full result unless requested."""
    targets=validate_targets(args.output,args.full_output)
    full_report,collection_code=inventory.collect_data(poll_timeout=args.poll_timeout,discovery_timeout=args.discovery_timeout)
    mini=build_mini_report(full_report)
    failed=False
    # Mini first. A failure writing the optional full report never removes it.
    # If mini writing fails, still try the explicitly requested full result.
    for label,path in targets:
        try:
            inventory.write_report(path,mini if label=="mini" else full_report)
            print(label.capitalize()+" report created: "+str(path),flush=True)
        except (OSError,ValueError) as exc:
            failed=True
            print("Unable to write "+label+" report: "+type(exc).__name__+" ("+str(path)+")",file=sys.stderr,flush=True)
    return 2 if failed else collection_code


class StopFlag:
    """Record mode: SIGINT/SIGTERM from the start on only set this flag; run_record keeps using it."""
    def __init__(self):self.reason=None
    def __call__(self,signum,frame):self.reason=self.reason or signal.Signals(signum).name


def record(parser,args,stop=None):
    """Validate record-mode arguments before any sensor or file is touched."""
    import linux_record as recorder
    if args.output is not None or args.full_output is not None:parser.error("--record не сочетается с --output/--full-output")
    if not args.out_dir:parser.error("--record требует --out-dir КАТАЛОГ")
    if not args.device_id or not recorder.DEVICE_ID.fullmatch(args.device_id):
        parser.error("--record требует --device-id вида pc<N> (номер компьютера из отчёта о датчиках), например pc2")
    if args.duration is not None and not (math.isfinite(args.duration) and args.duration>0):parser.error("--duration должен быть > 0 секунд")
    if Path(args.out_dir).exists() and not Path(args.out_dir).is_dir():parser.error("--out-dir существует и не является каталогом")
    if args.stage_file is not None and Path(args.stage_file).is_dir():parser.error("--stage-file указывает на каталог")
    try:recorder.load_conditions(args.conditions)
    except (OSError,ValueError) as exc:
        parser.error("--conditions: нужен JSON-файл со словарём условий, без NaN и Infinity ("+type(exc).__name__+")")
    try:import psutil
    except ImportError:parser.error("Нет пакета psutil: установите psutil>=5.9,<8 (README, раздел «Установка»)")
    return recorder.run_record(args,stop=stop)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=None,help="New mini JSON report path (default mini-report.json)")
    parser.add_argument("--full-output",default=None,help="Optional new full JSON path; omitted means never save a full report")
    parser.add_argument("--poll-timeout",type=float,default=.8)
    parser.add_argument("--discovery-timeout",type=float,default=10.)
    group=parser.add_argument_group("record mode (0.7.0)")
    group.add_argument("--record",action="store_true",help="Записывать раз в секунду CSV единого формата 1.0 и meta.json")
    group.add_argument("--out-dir",help="Каталог для <device_id>_<ГГГГММДД>_<ччммсс>.csv и .meta.json")
    group.add_argument("--device-id",help="Идентификатор компьютера pc<N>, например pc2")
    group.add_argument("--stage-file",help="Файл с именем текущего этапа, читается каждую секунду")
    group.add_argument("--duration",type=float,help="Длительность записи, с; без него — до SIGINT/SIGTERM")
    group.add_argument("--conditions",help="JSON-файл с условиями эксперимента для meta.conditions")
    group.add_argument("--device-model",help="Модель компьютера для meta.device.model (иначе из DMI)")
    group.add_argument("--gpu-backend",choices=("auto","nvidia","amd","none"),default=None,
                       help="Источник датчиков видеокарты: auto (NVIDIA NVML, затем AMD amdgpu), nvidia, amd или none (без GPU)")
    args=parser.parse_args()
    if sys.platform!="linux":parser.error("This release supports Linux only")
    if args.record:
        # Before linux_record and psutil load: a stop sent right after start is not lost and gives exit 130.
        stop=StopFlag()
        for number in (signal.SIGINT,signal.SIGTERM):signal.signal(number,stop)
        return record(parser,args,stop)
    global _report_started;_report_started=True
    given=[name for name in RECORD_OPTIONS if getattr(args,name) is not None]
    if given:parser.error("только с --record: "+", ".join("--"+name.replace("_","-") for name in given))
    if args.output is None:args.output="mini-report.json"
    if not 0<args.poll_timeout<=.9:parser.error("poll-timeout must be >0 and <=0.9")
    if not 0<args.discovery_timeout<=60:parser.error("discovery-timeout must be >0 and <=60")
    try:validate_targets(args.output,args.full_output)
    except (OSError,ValueError) as exc:parser.error(str(exc))
    try:import psutil
    except ImportError:parser.error("Missing dependency: install psutil")
    print("Discovering sources, then observing for 60 seconds. Only requested reports will be saved.",flush=True)
    try:return run(args)
    except (OSError,ValueError) as exc:
        print("Unable to complete reports: "+type(exc).__name__,file=sys.stderr);return 2


if __name__=="__main__":
    try:raise SystemExit(main())
    except KeyboardInterrupt:
        if _report_started:raise
        print(STARTUP_INTERRUPT,file=sys.stderr,flush=True);raise SystemExit(130)
