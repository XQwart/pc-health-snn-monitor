"""Record mode tests. No hardware, psutil or NVML required: fake sysfs tree, fake clock.

The unified format module (unified_format.py) is taken from UNIFIED_FORMAT_DIR or
../../unified_format next to this kit; without it the format checks are skipped.
"""
import csv
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode=True
import linux_record as rec
import linux_report as app

UF_DIR=Path(os.environ.get("UNIFIED_FORMAT_DIR") or Path(__file__).resolve().parents[2]/"unified_format")
if (UF_DIR/"unified_format.py").exists() and str(UF_DIR) not in sys.path:sys.path.insert(0,str(UF_DIR))
try:import unified_format as uf
except ImportError:uf=None
need_uf=unittest.skipIf(uf is None,"unified_format.py not found; set UNIFIED_FORMAT_DIR")

START=1794009600.4  # 2026-11-07T00:00:00.4Z
# Record loop clock: started at 23:59:59.4, reference reads (Probe.prime) at 00:00:00, first row at 00:00:01.
LOOP_START=START-1


def write(root,relative,value):
    path=Path(root)/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(f"{value}\n");return path


def fake_root(root):
    """pc2-like tree: coretemp Package + 2 cores, 3 logical CPUs (cpu0/cpu1 SMT siblings), RAPL zones."""
    h="sys/class/hwmon/hwmon5";write(root,h+"/name","coretemp")
    for i,(label,value) in enumerate((("Package id 0",50000),("Core 0",40000),("Core 4",44000)),start=1):
        write(root,f"{h}/temp{i}_label",label);write(root,f"{h}/temp{i}_input",value);write(root,f"{h}/temp{i}_crit",100000)
    write(root,"sys/class/hwmon/hwmon1/name","acpitz");write(root,"sys/class/hwmon/hwmon1/temp1_input",30000)
    for cpu,core,freq in ((0,0,1000000),(1,0,2000000),(2,4,3000000)):
        base=f"sys/devices/system/cpu/cpu{cpu}"
        write(root,base+"/topology/physical_package_id",0);write(root,base+"/topology/core_id",core)
        write(root,base+"/cpufreq/scaling_cur_freq",freq)
        write(root,base+"/thermal_throttle/core_throttle_count",10*(core+1))
        write(root,base+"/thermal_throttle/package_throttle_count",100+cpu)
    for zone,name in (("intel-rapl:0","package-0"),("intel-rapl:0:0","core"),("intel-rapl:1","psys"),("intel-rapl-mmio:0","package-0")):
        write(root,f"sys/class/powercap/{zone}/name",name);write(root,f"sys/class/powercap/{zone}/energy_uj",1000000)
        write(root,f"sys/class/powercap/{zone}/max_energy_range_uj",262143328850)
    for name,value in (("sys_vendor","GIGABYTE"),("product_name","G6 MF"),("chassis_type",10)):write(root,"sys/class/dmi/id/"+name,value)
    write(root,"sys/class/power_supply/AC/type","Mains");write(root,"sys/class/power_supply/AC/online",1)
    write(root,"sys/class/power_supply/BAT0/type","Battery")
    write(root,"proc/cpuinfo","processor\t: 0\nmodel name\t: Test CPU i5\n")
    write(root,"etc/os-release",'NAME="Test Linux"\nPRETTY_NAME="Test Linux 1"')
    return Path(root)


class FakePsutil:
    def __init__(self,idle=(0.,97.5)):self.idle=list(idle)
    def cpu_times_percent(self,interval=None):return SimpleNamespace(idle=self.idle.pop(0) if len(self.idle)>1 else self.idle[0])
    def virtual_memory(self):return SimpleNamespace(total=15.3*2**30,free=15.3*2**30/4,percent=50.)


class NVMLError_FunctionNotFound(Exception):pass


class FakeNvml:
    """powers: sequence (one item per read, the last one repeats) or a function; mask, temp: value or function."""
    NVML_TEMPERATURE_GPU=0;NVML_CLOCK_SM=1;NVML_TEMPERATURE_THRESHOLD_SLOWDOWN=1
    def __init__(self,powers=(12500,),event_reasons=True,mask=0x24,temp=39):
        self.powers=powers if callable(powers) else list(powers);self.event_reasons=event_reasons;self.closed=False
        self.mask=mask;self.temp=temp
    @staticmethod
    def value(item):return item() if callable(item) else item
    def nvmlInit(self):pass
    def nvmlShutdown(self):self.closed=True
    def nvmlDeviceGetCount(self):return 1
    def nvmlDeviceGetHandleByIndex(self,index):return "gpu0"
    def nvmlDeviceGetName(self,h):return b"Test GPU"
    def nvmlDeviceGetTemperature(self,h,kind):return self.value(self.temp)
    def nvmlDeviceGetTemperatureThreshold(self,h,kind):return 91
    def nvmlDeviceGetEnforcedPowerLimit(self,h):return 60000
    def nvmlDeviceGetPowerUsage(self,h):
        if callable(self.powers):return self.powers()
        return self.powers.pop(0) if len(self.powers)>1 else self.powers[0]
    def nvmlDeviceGetUtilizationRates(self,h):return SimpleNamespace(gpu=13,memory=2)
    def nvmlDeviceGetClockInfo(self,h,domain):return 2130 if domain==1 else 1
    def nvmlDeviceGetCurrentClocksEventReasons(self,h):
        if not self.event_reasons:raise NVMLError_FunctionNotFound()
        return self.value(self.mask)
    def nvmlDeviceGetCurrentClocksThrottleReasons(self,h):return 0x40


class Clock:
    def __init__(self,start=LOOP_START):self.now=start
    def time(self):return self.now
    def monotonic(self):return self.now
    def sleep(self,seconds):self.now+=seconds


class FakeProbe:
    available=["cpu_temp_c","cpu_temp_max_c","cpu_util_pct","mem_used_pct"];admin_rights=False
    thresholds={"cpu_crit_c":92,"cpu_warn_c":82,"gpu_crit_c":None,"gpu_warn_c":None,"gpu_power_limit_w":None}
    thresholds_note="cpu_crit_c = TjMax 100 − смещение TCC 8"
    def __init__(self,clock,costs=None,on_poll=None):self.clock=clock;self.costs=costs or {};self.on_poll=on_poll;self.calls=0
    def poll(self):
        self.calls+=1;self.clock.now+=self.costs.get(self.calls,.004)
        if self.on_poll:self.on_poll(self.calls)
        return {"cpu_temp_c":40.04,"cpu_temp_max_c":44.,"cpu_util_pct":3.,"mem_used_pct":75.}
    def device(self,model=None):return {"type":"ноутбук","model":model,"cpu":"Test CPU","gpu":None,"ram_gb":16,"os":"Test","kernel":"1"}
    def settle_gpu(self,clock,stopped,notify=None):return {"result":"no_gpu","waited_s":0.}
    def prime(self):self.primed_at=self.clock.now
    def close(self):pass


def record_args(out_dir,**extra):
    values={"out_dir":str(out_dir),"device_id":"pc2","stage_file":None,"duration":5,"conditions":None,"device_model":"GIGABYTE G6 MF"}
    values.update(extra);return SimpleNamespace(**values)


def run(args,probe,clock,**extra):
    out=io.StringIO();err=io.StringIO()
    with patch.object(rec,"power_mode",return_value="balanced"),patch.object(rec,"ac_power",return_value=True):
        code=rec.run_record(args,probe=probe,clock=clock,out=out,err=err,**extra)
    lines=out.getvalue().splitlines()
    path=Path(lines[0].split(" ",1)[1]) if lines and lines[0].startswith("RECORDING ") else None
    if path is None:return SimpleNamespace(code=code,lines=lines,err=err.getvalue(),path=None,header=None,rows=[],meta=None)
    with open(path,newline="",encoding="utf-8") as handle:reader=csv.DictReader(handle);rows=list(reader)
    meta=json.loads(path.with_name(path.name[:-4]+".meta.json").read_text(encoding="utf-8"))
    return SimpleNamespace(code=code,lines=lines,err=err.getvalue(),path=path,header=reader.fieldnames,rows=rows,meta=meta)


def stamps(rows):return [r["timestamp"] for r in rows]


class FormatTests(unittest.TestCase):
    @need_uf
    def test_columns_kinds_ranges_and_stages_match_unified_format(self):
        self.assertEqual(list(rec.FIELDS),uf.FIELDS)
        for field,(kind,low,high) in rec.LIMITS.items():self.assertEqual((kind,low,high),uf.SPEC[field][:1]+uf.SPEC[field][2:4],field)
        self.assertEqual(set(rec.STAGES),uf.STAGES);self.assertEqual(rec.GPU_POWER_LIMIT_FACTOR,uf.POWER_LIMIT_FACTOR)
        self.assertEqual(rec.FORMAT_VERSION,uf.FORMAT_VERSION)
    def test_row_order_rounding_and_empty_cells(self):
        values={"cpu_temp_c":40.25,"cpu_temp_max_c":44,"cpu_util_pct":0,"mem_used_pct":77.26,"gpu_clock_mhz":2130.4,
                "cpu_freq_mhz":519.6,"cpu_throttle_cnt":0,"gpu_throttle_reasons":0x24,"gpu_temp_c":None,"cpu_power_w":15.}
        available=[f for f in rec.VALUE_FIELDS if f!="cpu_power_w"]
        row=rec.format_row(START,"pc2","idle",values,available)
        self.assertEqual(len(row),16)
        self.assertEqual(dict(zip(rec.FIELDS,row)),{"timestamp":"2026-11-07T00:00:00Z","device_id":"pc2","source":"pc","stage":"idle",
            "cpu_temp_c":"40.2","cpu_temp_max_c":"44.0","cpu_util_pct":"0.0","mem_used_pct":"77.3","gpu_temp_c":"","gpu_power_w":"",
            "gpu_util_pct":"","gpu_clock_mhz":"2130","cpu_power_w":"","cpu_freq_mhz":"520","cpu_throttle_cnt":"0","gpu_throttle_reasons":"36"})
    def test_impossible_values_are_empty(self):
        self.assertIsNone(rec.clean("cpu_util_pct",120.));self.assertIsNone(rec.clean("cpu_temp_c",float("nan")))
        self.assertIsNone(rec.clean("cpu_temp_c",True));self.assertIsNone(rec.clean("cpu_throttle_cnt",-1))
        self.assertEqual(str(rec.clean("cpu_util_pct",-0.)),"0.0");self.assertEqual(rec.clean("gpu_util_pct",0),0.)
    def test_gpu_power_above_one_and_a_half_limit_is_dropped(self):
        self.assertIsNone(rec.clean("gpu_power_w",590.006,60))
        self.assertEqual(rec.clean("gpu_power_w",90.04,60),90.);self.assertIsNone(rec.clean("gpu_power_w",90.06,60))
        self.assertEqual(rec.clean("gpu_power_w",12.561,60),12.6)
        self.assertEqual(rec.clean("gpu_power_w",590.006,None),590.)  # unknown limit: only the format range applies
        row=rec.format_row(START,"pc2","",{"gpu_power_w":590.006},["gpu_power_w"],60)
        self.assertEqual(row[rec.FIELDS.index("gpu_power_w")],"")
    def test_time_and_file_names_are_utc(self):
        self.assertEqual(rec.iso(START),"2026-11-07T00:00:00Z");self.assertEqual(rec.file_stem("pc2",START+3661),"pc2_20261107_010101")


class StageTests(unittest.TestCase):
    def test_read_stage_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"stage";self.assertEqual(rec.read_stage(path),"");self.assertEqual(rec.read_stage(None),"")
            path.write_text("");self.assertEqual(rec.read_stage(path),"")
            path.write_text("cpu_stress\n");self.assertEqual(rec.read_stage(path),"cpu_stress")
            path.write_text("  idle \nnormal\n");self.assertEqual(rec.read_stage(path),"idle")
            self.assertEqual(rec.read_stage(tmp),"")
    def test_stages_from_row_labels(self):
        runs=rec.StageRuns()
        for second,stage in ((0,""),(1,"idle"),(2,"idle"),(4,"idle"),(5,"cpu_stress"),(6,""),(7,"cpu_stress"),(8,"cpu_stress")):runs.add(START+second,stage)
        self.assertEqual(runs.public(),[{"stage":"idle","start":"2026-11-07T00:00:01Z","end":"2026-11-07T00:00:05Z"},
                                        {"stage":"cpu_stress","start":"2026-11-07T00:00:05Z","end":"2026-11-07T00:00:06Z"},
                                        {"stage":"cpu_stress","start":"2026-11-07T00:00:07Z","end":"2026-11-07T00:00:09Z"}])
        self.assertEqual(rec.StageRuns().public(),[])


class CounterTests(unittest.TestCase):
    def test_throttle_counters_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);names=[str(p.relative_to(root)) for p in rec.throttle_paths(root)]
            self.assertEqual(names,["sys/devices/system/cpu/cpu0/thermal_throttle/core_throttle_count",
                                    "sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count",
                                    "sys/devices/system/cpu/cpu2/thermal_throttle/core_throttle_count"])
    def test_increments_relative_to_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);counters=rec.CounterIncrements(rec.throttle_paths(root));counters.start()
            cpu="sys/devices/system/cpu/cpu"
            write(root,cpu+"0/thermal_throttle/core_throttle_count",13);write(root,cpu+"0/thermal_throttle/package_throttle_count",102)
            self.assertEqual(counters.step(),5)   # (13-10) + (102-100): first row already relative to the start read
            self.assertEqual(counters.step(),0)
            write(root,cpu+"1/thermal_throttle/core_throttle_count",99)  # SMT sibling is not read twice
            self.assertEqual(counters.step(),0)
            path=root/(cpu+"2/thermal_throttle/core_throttle_count");path.unlink()
            write(root,cpu+"0/thermal_throttle/core_throttle_count",14)
            self.assertIsNone(counters.step())    # read error: empty cell ...
            write(root,cpu+"2/thermal_throttle/core_throttle_count",51)
            self.assertEqual(counters.step(),2)   # ... the next row carries the whole increase
            write(root,cpu+"0/thermal_throttle/core_throttle_count",0)
            self.assertIsNone(counters.step());self.assertEqual(counters.step(),0)  # reset: restart from the new read


class RaplTests(unittest.TestCase):
    def test_only_top_level_package_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);write(root,"sys/class/powercap/intel-rapl:2/name","package-1")
            self.assertEqual([p.parent.name for p,_ in rec.rapl_zones(root)],["intel-rapl:0","intel-rapl:2"])
            self.assertEqual(rec.rapl_zones(root)[0][1],262143328850)
    def test_power_from_energy_and_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            energy=write(tmp,"energy_uj",9000000);clock=Clock()
            power=rec.EnergyPower([(energy,10000000)],clock.monotonic);power.start()
            clock.now+=1;write(tmp,"energy_uj",9500000);self.assertAlmostEqual(power.step(),.5)
            clock.now+=2;write(tmp,"energy_uj",500000);self.assertAlmostEqual(power.step(),.5)  # wrap at max_energy_range_uj
            energy.unlink();clock.now+=1;self.assertIsNone(power.step())
            clock.now+=1;write(tmp,"energy_uj",4500000);self.assertAlmostEqual(power.step(),2.)  # 4 J over the 2 s since the last good read
    def test_cpu_power_only_with_admin_rights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp)
            user=rec.Probe(root,FakePsutil(),None,euid=1000)
            self.assertFalse(user.admin_rights);self.assertNotIn("cpu_power_w",user.available)
            clock=Clock();admin=rec.Probe(root,FakePsutil(),None,euid=0,monotonic=clock.monotonic)
            self.assertTrue(admin.admin_rights);self.assertIn("cpu_power_w",admin.available)
            clock.now+=1;write(root,"sys/class/powercap/intel-rapl:0/energy_uj",13500000)
            self.assertAlmostEqual(admin.poll()["cpu_power_w"],12.5)  # psys and MMIO duplicates are not added


class ProbeTests(unittest.TestCase):
    def probe(self,root,nvml=None):return rec.Probe(root,FakePsutil(),(lambda:nvml) if nvml else None,euid=1000)
    def test_discovery_thresholds_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);nv=FakeNvml();p=self.probe(root,nv)
            self.assertEqual(p.available,[f for f in rec.VALUE_FIELDS if f!="cpu_power_w"])
            self.assertEqual(p.thresholds,{"cpu_crit_c":100,"cpu_warn_c":90,"gpu_crit_c":91,"gpu_warn_c":81,"gpu_power_limit_w":60})
            self.assertTrue(p.thresholds_note.startswith("cpu_crit_c = TjMax 100 (coretemp temp*_crit); смещение TCC не найдено"))
            self.assertEqual(p.poll(),{"cpu_temp_c":42.,"cpu_temp_max_c":44.,"cpu_util_pct":2.5,"mem_used_pct":75.,
                                       "cpu_freq_mhz":2000.,"cpu_throttle_cnt":0,"gpu_temp_c":39,"gpu_power_w":12.5,
                                       "gpu_util_pct":13,"gpu_clock_mhz":2130,"gpu_throttle_reasons":0x24})
            self.assertEqual(p.device(),{"type":"ноутбук","model":"GIGABYTE G6 MF","cpu":"Test CPU i5","gpu":"Test GPU","ram_gb":16,
                                         "os":"Test Linux 1","kernel":rec.platform.release()})
            self.assertEqual(p.device("Other")["model"],"Other")
            p.close();self.assertTrue(nv.closed)
    def test_cpu_threshold_is_tjmax_minus_tcc_offset(self):
        """§6 (decision of 7 Nov): critical = where the CPU starts to throttle = TjMax - TCC offset; pc2: 100 - 8 = 92."""
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);write(root,"sys/bus/pci/devices/0000:00:04.0/tcc_offset_degree_celsius",8)
            p=self.probe(root,FakeNvml())
            self.assertEqual(p.thresholds,{"cpu_crit_c":92,"cpu_warn_c":82,"gpu_crit_c":91,"gpu_warn_c":81,"gpu_power_limit_w":60})
            self.assertIn("cpu_crit_c = TjMax 100 − смещение TCC 8 (/sys/bus/pci/devices/0000:00:04.0/tcc_offset_degree_celsius) = 92 °C",
                          p.thresholds_note)
            self.assertIn("gpu_crit_c = NVML_TEMPERATURE_THRESHOLD_SLOWDOWN",p.thresholds_note)
            for bad in ("x","70",""):  # unreadable or impossible offset: TjMax stays the threshold
                write(root,"sys/bus/pci/devices/0000:00:04.0/tcc_offset_degree_celsius",bad)
                self.assertEqual(self.probe(root).thresholds["cpu_crit_c"],100,bad)
            write(root,"sys/bus/pci/devices/0000:00:04.0/tcc_offset_degree_celsius",0)
            self.assertEqual(self.probe(root).thresholds["cpu_warn_c"],90)
    def test_garbage_power_after_wake_up_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.probe(fake_root(tmp),FakeNvml(powers=(12500,590006,2300)))
            cells=[rec.format_row(START,"pc2","",p.poll(),p.available,60)[9] for _ in range(2)]
            self.assertEqual(cells,["","2.3"])
    def test_throttle_reasons_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.probe(fake_root(tmp),FakeNvml(event_reasons=False))
            self.assertIn("gpu_throttle_reasons",p.available);self.assertEqual(p.poll()["gpu_throttle_reasons"],0x40)
    def test_no_nvidia_keeps_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            def missing():raise ImportError("pynvml")
            p=rec.Probe(fake_root(tmp),FakePsutil(),missing,euid=1000)
            self.assertFalse([f for f in p.available if f.startswith("gpu_")])
            self.assertIsNone(p.thresholds["gpu_crit_c"]);self.assertIsNone(p.device()["gpu"]);self.assertIn("cpu_temp_c",p.poll())
            self.assertEqual(p.settle_gpu(Clock(),lambda:None)["result"],"no_gpu")
    def test_gpu_without_clocks_reasons_does_not_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            nv=FakeNvml();nv.nvmlDeviceGetCurrentClocksEventReasons=nv.nvmlDeviceGetCurrentClocksThrottleReasons=None
            p=self.probe(fake_root(tmp),nv);self.assertNotIn("gpu_throttle_reasons",p.available)
            self.assertEqual(p.settle_gpu(Clock(),lambda:None),{"result":"no_mask","waited_s":0.})
    def test_sensor_lost_on_the_fly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);p=self.probe(root);core=root/"sys/class/hwmon/hwmon5/temp3_input";core.unlink()
            values=p.poll();self.assertNotIn("cpu_temp_c",values);self.assertEqual(values["mem_used_pct"],75.)
            row=rec.format_row(START,"pc2","",values,p.available);self.assertEqual(row[4:6],["",""])
            write(root,"sys/class/hwmon/hwmon5/temp3_input",46000);self.assertEqual(p.poll()["cpu_temp_max_c"],46.)
    def test_amd_k10temp_tctl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);h="sys/class/hwmon/hwmon2";write(root,h+"/name","k10temp")
            for i,(label,value) in enumerate((("Tctl",61500),("Tccd1",55000)),start=1):
                write(root,f"{h}/temp{i}_label",label);write(root,f"{h}/temp{i}_input",value)
            p=rec.Probe(root,FakePsutil(),None,euid=1000)
            self.assertEqual(p.temp_driver,"k10temp");self.assertEqual(p.poll()["cpu_temp_c"],61.5)
            self.assertEqual(p.poll()["cpu_temp_max_c"],61.5);self.assertIsNone(p.thresholds["cpu_crit_c"])
            self.assertTrue(p.thresholds_note.startswith("cpu_crit_c = null: у k10temp нет temp*_crit"))
            self.assertEqual(p.available,["cpu_temp_c","cpu_temp_max_c","cpu_util_pct","mem_used_pct"])
    def test_power_mode_and_ac_power(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp);ok=lambda *a,**k:SimpleNamespace(returncode=0,stdout="balanced\n")
            self.assertEqual(rec.power_mode(root,lambda name:"/usr/bin/"+name,ok),"balanced")
            write(root,"sys/firmware/acpi/platform_profile","quiet")
            self.assertEqual(rec.power_mode(root,lambda name:None,ok),"quiet")
            self.assertTrue(rec.ac_power(root));write(root,"sys/class/power_supply/AC/online",0);self.assertFalse(rec.ac_power(root))
            self.assertIsNone(rec.ac_power(Path(tmp)/"absent"))


class RecordLoopTests(unittest.TestCase):
    def test_aligned_rows_flush_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();sizes=[]
            def on_poll(call):
                if call>1:sizes.append(len(r_path().read_text().splitlines()))
            r_path=lambda:next(Path(tmp).glob("*.csv"))
            probe=FakeProbe(clock,on_poll=on_poll);r=run(record_args(tmp),probe,clock)
            self.assertEqual(r.code,0);self.assertTrue(r.lines[0].startswith("RECORDING /"))
            self.assertEqual(probe.primed_at,START-.4)  # reference reads exactly one second before the first row
            self.assertEqual(r.path.name,"pc2_20261107_000001.csv");self.assertEqual(r.header,list(rec.FIELDS))
            self.assertEqual(stamps(r.rows),[f"2026-11-07T00:00:0{s}Z" for s in range(1,6)])
            self.assertEqual(sizes,[2,3,4,5])  # every row is on disk before the next poll
            self.assertEqual(r.meta["recording"]["gpu_settle"],{"result":"no_gpu","waited_s":0.})
            self.assertEqual(r.meta["recording"]["stop_reason"],"duration");self.assertEqual(r.meta["recording"]["missed_seconds"],0)
            self.assertLess(r.meta["recording"]["lateness_ms"]["max"],1)
    def test_late_cycle_skips_second_without_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();r=run(record_args(tmp,duration=6),FakeProbe(clock,costs={2:2.3}),clock)
            self.assertEqual(stamps(r.rows),["2026-11-07T00:00:01Z","2026-11-07T00:00:02Z","2026-11-07T00:00:04Z",
                                             "2026-11-07T00:00:05Z","2026-11-07T00:00:06Z"])
            self.assertEqual(r.meta["recording"]["missed_seconds"],1)
    def test_clock_step_back_never_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock()
            def back(call):
                if call==2:clock.now-=3
            r=run(record_args(tmp,duration=None),FakeProbe(clock,on_poll=lambda c:back(c) or (c==6 and os.kill(os.getpid(),signal.SIGINT))),clock)
            ts=stamps(r.rows);self.assertEqual(ts,sorted(set(ts)));self.assertEqual(len(ts),6)
    def test_stage_file_labels_and_meta_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();stage=Path(tmp)/"stage.txt"
            plan={3:"cpu_stress",4:"cpu-stress",5:""}
            def change(call):
                if call+1 in plan:stage.write_text(plan[call+1]+"\n")  # takes effect from the next second
            stage.write_text("idle\n")
            r=run(record_args(Path(tmp)/"out",stage_file=str(stage),duration=6),FakeProbe(clock,on_poll=change),clock)
            self.assertEqual([x["stage"] for x in r.rows],["idle","idle","cpu_stress","","","" ])
            self.assertEqual(r.meta["stages"],[{"stage":"idle","start":"2026-11-07T00:00:01Z","end":"2026-11-07T00:00:03Z"},
                                               {"stage":"cpu_stress","start":"2026-11-07T00:00:03Z","end":"2026-11-07T00:00:04Z"}])
            self.assertEqual(r.meta["recording"]["invalid_stage_labels"],["cpu-stress"]);self.assertIn("cpu-stress",r.err)
    def test_sigterm_finishes_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();before=signal.getsignal(signal.SIGTERM)
            r=run(record_args(tmp,duration=None),FakeProbe(clock,on_poll=lambda c:c==3 and os.kill(os.getpid(),signal.SIGTERM)),clock)
            self.assertEqual(r.code,0);self.assertEqual(len(r.rows),3)
            self.assertEqual(r.meta["recording"]["stop_reason"],"SIGTERM");self.assertEqual(r.meta["recording"]["state"],"finished")
            self.assertIs(signal.getsignal(signal.SIGTERM),before);self.assertIn("Запись остановлена (SIGTERM)",r.lines[-1])
    def test_meta_at_start_and_at_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();early={};conditions=Path(tmp)/"conditions.json"
            conditions.write_text(json.dumps({"room_temp_c":23,"surface":"стол","power_mode":"manual"},ensure_ascii=False),encoding="utf-8")
            def peek(call):
                if call==1:early.update(json.loads(next(Path(tmp,"out").glob("*.meta.json")).read_text(encoding="utf-8")))
            stage=Path(tmp)/"stage";stage.write_text("idle")
            r=run(record_args(Path(tmp)/"out",conditions=str(conditions),stage_file=str(stage),duration=3),FakeProbe(clock,on_poll=peek),clock)
            self.assertEqual(early["stages"],[]);self.assertEqual(early["recording"]["state"],"recording")
            m=r.meta
            self.assertEqual({k:m[k] for k in ("format_version","source","device_id","step_s","admin_rights","recorder")},
                             {"format_version":"1.0","source":"pc","device_id":"pc2","step_s":1,"admin_rights":False,
                              "recorder":{"name":"linux_telemetry_inventory","version":"0.7.0","mode":"record"}})
            self.assertEqual(m["fields_available"],FakeProbe.available);self.assertEqual(m["thresholds"],FakeProbe.thresholds)
            self.assertEqual(m["thresholds_note"],FakeProbe.thresholds_note)
            self.assertEqual(list(m)[:9],["format_version","source","device_id","step_s","device","admin_rights","fields_available",
                                          "thresholds","thresholds_note"])  # key order of the §6 example
            self.assertEqual(m["device"]["model"],"GIGABYTE G6 MF")
            self.assertEqual(m["conditions"],{"room_temp_c":23,"surface":"стол","notes":None,"power_mode":"balanced","ac_power":True})
            self.assertEqual(m["stages"],[{"stage":"idle","start":"2026-11-07T00:00:01Z","end":"2026-11-07T00:00:04Z"}])
            self.assertEqual(m["recording"]["rows"],3);self.assertEqual(set(m["recording"]["poll_ms"]),{"mean","p95","max"})
            self.assertEqual(sorted(p.name for p in Path(tmp,"out").iterdir()),["pc2_20261107_000001.csv","pc2_20261107_000001.meta.json"])
    def test_existing_recording_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"pc2_20261107_000001.csv").write_text("keep")
            clock=Clock();r=run(record_args(tmp),FakeProbe(clock),clock)
            self.assertEqual(r.code,2);self.assertIsNone(r.path);self.assertEqual((Path(tmp)/"pc2_20261107_000001.csv").read_text(),"keep")
            self.assertEqual(len(list(Path(tmp).iterdir())),1)
    @need_uf
    def test_output_passes_unified_format_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(Path(tmp)/"root");clock=Clock();nv=wake_up_gpu(clock)
            probe=rec.Probe(root,FakePsutil(),lambda:nv,euid=1000);stage=Path(tmp)/"stage";stage.write_text("gpu_stress\n")
            r=run(record_args(Path(tmp)/"out",stage_file=str(stage),duration=4),probe,clock);probe.close()
            header,rows=uf.read_csv(r.path)
            self.assertEqual(header,uf.FIELDS);self.assertEqual(uf.check_rows(rows,r.meta["step_s"],r.meta),[])
            self.assertTrue(all(x["cpu_power_w"]=="" for x in rows));self.assertEqual(rows[0]["stage"],"gpu_stress")
            self.assertEqual(len(uf.to_minute(rows)),1)


def wake_up_gpu(clock,opened=None):
    """pc2 after D3cold, as measured: 590 W for ~1 s, mask 0x24 at 39 degC for 11 s, 11.7 W / 2130 MHz
    until ~12.5 s, then idle 2.3 W and mask 0x01 (GpuIdle)."""
    t0=clock.now if opened is None else opened
    return FakeNvml(powers=lambda:590006 if clock.now<t0+1 else 11700 if clock.now<t0+12.5 else 2300,
                    mask=lambda:0x24 if clock.now<t0+11 else 0x01)


class GpuSettleTests(unittest.TestCase):
    def record(self,tmp,nv,clock,**extra):
        probe=rec.Probe(fake_root(Path(tmp)/"root"),FakePsutil(),lambda:nv,euid=1000)
        r=run(record_args(Path(tmp)/"out",duration=3),probe,clock,**extra);probe.close();return r
    def test_wake_up_transient_is_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();r=self.record(tmp,wake_up_gpu(clock),clock)
            settle=r.meta["recording"]["gpu_settle"]
            self.assertEqual(settle["result"],"settled");self.assertTrue(13.9<=settle["waited_s"]<=14.6,settle)  # 11 s + 3 s hold
            self.assertEqual([x["gpu_throttle_reasons"] for x in r.rows],["1","1","1"])
            self.assertEqual([x["gpu_power_w"] for x in r.rows],["2.3","2.3","2.3"])
            self.assertIn("Видеокарта просыпается (маска 0x24 при 39 °C)",r.err);self.assertIn("Видеокарта в простое через",r.err)
    def test_wait_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();r=self.record(tmp,FakeNvml(mask=0x24),clock)
            settle=r.meta["recording"]["gpu_settle"]
            self.assertEqual(settle["result"],"timeout");self.assertTrue(20<=settle["waited_s"]<=20.6,settle)
            self.assertEqual(r.code,0);self.assertEqual([x["gpu_throttle_reasons"] for x in r.rows],["36"]*3)
            self.assertIn("не закончился за 20 с",r.err)
    def test_awake_or_really_hot_gpu_does_not_wait(self):
        for mask,temp in ((0x01,39),(0x20,85)):  # 85 degC >= gpu_warn_c 81: the bit may be real overheating
            with tempfile.TemporaryDirectory() as tmp:
                clock=Clock();r=self.record(tmp,FakeNvml(powers=(2300,),mask=mask,temp=temp),clock)
                self.assertEqual(r.meta["recording"]["gpu_settle"]["result"],"not_needed",(mask,temp))
                self.assertEqual(r.meta["recording"]["gpu_settle"]["waited_s"],0.);self.assertEqual(r.path.name,"pc2_20261107_000001.csv")
                self.assertNotIn("Видеокарта",r.err)
    def test_stop_during_wait_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();nv=wake_up_gpu(clock);t0=clock.now;sent=[]
            def temp():
                if clock.now>t0+5 and not sent:sent.append(1);os.kill(os.getpid(),signal.SIGINT)
                return 39
            nv.temp=temp;r=self.record(tmp,nv,clock)
            self.assertEqual(r.code,130);self.assertIsNone(r.path);self.assertFalse(Path(tmp,"out").exists() and any(Path(tmp,"out").iterdir()))
            self.assertIn("во время ожидания видеокарты",r.err)
    def test_wake_transient_rule(self):
        self.assertTrue(rec.wake_transient({"gpu_throttle_reasons":0x24,"gpu_temp_c":40},81))
        self.assertFalse(rec.wake_transient({"gpu_throttle_reasons":0x24,"gpu_temp_c":81},81))
        self.assertFalse(rec.wake_transient({"gpu_throttle_reasons":0x04,"gpu_temp_c":40},81))
        self.assertFalse(rec.wake_transient({"gpu_throttle_reasons":None},81))
        self.assertTrue(rec.wake_transient({"gpu_throttle_reasons":0x20},None))


class FirstRowTests(unittest.TestCase):
    def test_first_row_covers_one_second(self):
        """Counter, CPU time and RAPL references are taken one second before the first row, not at discovery."""
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(Path(tmp)/"root");clock=Clock()
            # cpu_times_percent: discovery (reference only), prime (reference only), then one value per row
            probe=rec.Probe(root,FakePsutil(idle=(0.,40.,97.5)),None,euid=0,monotonic=clock.monotonic)
            cpu="sys/devices/system/cpu/cpu0/thermal_throttle/"
            write(root,cpu+"core_throttle_count",17)                              # +7 between discovery and the first row
            write(root,"sys/class/powercap/intel-rapl:0/energy_uj",51000000)       # 50 J during discovery and the wait
            clock.now+=1.9                                                        # NVML wake-up took ~1.9 s on pc2
            r=run(record_args(Path(tmp)/"out",duration=2),probe,clock)
            self.assertEqual([x["cpu_util_pct"] for x in r.rows],["2.5","2.5"])
            self.assertEqual([x["cpu_throttle_cnt"] for x in r.rows],["0","0"])
            self.assertEqual([x["cpu_power_w"] for x in r.rows],["0.0","0.0"])
    def test_failed_prime_keeps_discovery_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(Path(tmp)/"root");probe=rec.Probe(root,FakePsutil(),None,euid=1000)
            core=root/"sys/devices/system/cpu/cpu2/thermal_throttle/core_throttle_count";core.unlink()
            probe.prime();write(root,"sys/devices/system/cpu/cpu2/thermal_throttle/core_throttle_count",51)
            self.assertEqual(probe.poll()["cpu_throttle_cnt"],1)  # 50 -> 51 since discovery: nothing lost


class StartFailureTests(unittest.TestCase):
    def test_nan_and_infinity_conditions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for text in ('{"room_temp_c": NaN}','{"room_temp_c": Infinity}','{"room_temp_c": -Infinity}','{"room_temp_c": 1e999}'):
                path=Path(tmp)/"c.json";path.write_text(text)
                with self.assertRaises(ValueError,msg=text):rec.load_conditions(path)
            path.write_text('{"room_temp_c": 23.5, "notes": null}');self.assertEqual(rec.load_conditions(path),{"room_temp_c":23.5,"notes":None})
            clock=Clock();path.write_text('{"room_temp_c": NaN}')
            r=run(record_args(Path(tmp)/"out",conditions=str(path)),FakeProbe(clock),clock)
            self.assertEqual(r.code,2);self.assertIsNone(r.path);self.assertFalse(Path(tmp,"out").exists())
    def test_meta_failure_leaves_no_orphan_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock()
            with patch.object(rec,"write_json",side_effect=OSError("disk full")):r=run(record_args(tmp),FakeProbe(clock),clock)
            self.assertEqual(r.code,2);self.assertIsNone(r.path);self.assertEqual(list(Path(tmp).iterdir()),[])
            self.assertIn("Ошибка режима записи: OSError",r.err)
    def test_stop_received_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();stop=rec.StopFlag();stop.reason="SIGINT";probe=FakeProbe(clock)
            r=run(record_args(Path(tmp)/"out"),probe,clock,stop=stop)
            self.assertEqual(r.code,130);self.assertEqual(probe.calls,0);self.assertFalse(Path(tmp,"out").exists())
            self.assertIn("Запись не начата: остановка (SIGINT) при запуске",r.err)


class CliTests(unittest.TestCase):
    def main(self,*argv):
        with patch.object(sys,"argv",["linux_report.py",*argv]),patch.object(rec,"run_record",return_value=0) as started,\
             patch("sys.stderr",new=io.StringIO()) as err:
            try:code=app.main()
            except SystemExit as exc:code=exc.code
        return code,started.call_count,err.getvalue()
    def test_record_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.main("--record","--out-dir",tmp,"--device-id","pc2","--duration","40")[:2],(0,1))
            for bad in (("--record","--device-id","pc2"),("--record","--out-dir",tmp,"--device-id","laptop"),
                        ("--record","--out-dir",tmp,"--device-id","pc2","--duration","0"),
                        ("--record","--out-dir",tmp,"--device-id","pc2","--output","x.json"),
                        ("--record","--out-dir",tmp,"--device-id","pc2","--conditions",str(Path(tmp)/"absent.json")),
                        ("--out-dir",tmp)):
                self.assertEqual(self.main(*bad)[:2],(2,0),bad)
            (Path(tmp)/"list.json").write_text("[1]")
            self.assertEqual(self.main("--record","--out-dir",tmp,"--device-id","pc2","--conditions",str(Path(tmp)/"list.json"))[:2],(2,0))
            (Path(tmp)/"nan.json").write_text('{"room_temp_c": NaN}')
            code,calls,err=self.main("--record","--out-dir",tmp,"--device-id","pc2","--conditions",str(Path(tmp)/"nan.json"))
            self.assertEqual((code,calls),(2,0));self.assertIn("без NaN и Infinity",err)
    def test_stop_flag_installed_before_record_mode_loads(self):
        saved={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)};seen={}
        def fake_run(args,stop=None):
            seen.update(stop=stop,sigint=signal.getsignal(signal.SIGINT),sigterm=signal.getsignal(signal.SIGTERM));return 0
        try:
            with tempfile.TemporaryDirectory() as tmp,patch.object(sys,"argv",["linux_report.py","--record","--out-dir",tmp,"--device-id","pc2"]),\
                 patch.object(rec,"run_record",side_effect=fake_run):
                self.assertEqual(app.main(),0)
            self.assertIsInstance(seen["stop"],app.StopFlag);self.assertIs(seen["sigint"],seen["stop"]);self.assertIs(seen["sigterm"],seen["stop"])
        finally:
            for number,handler in saved.items():signal.signal(number,handler)
    def test_ctrl_c_while_modules_load_exits_130_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(Path(app.__file__),tmp)
            Path(tmp,"linux_telemetry_inventory.py").write_text("raise KeyboardInterrupt\n")  # Ctrl+C during this import
            done=subprocess.run([sys.executable,"-I","-B",str(Path(tmp)/"linux_report.py"),"--record","--out-dir",str(Path(tmp)/"out"),
                                 "--device-id","pc2"],capture_output=True,text=True,timeout=60)
            self.assertEqual(done.returncode,130);self.assertIn(app.STARTUP_INTERRUPT,done.stderr)
            self.assertNotIn("Traceback",done.stderr);self.assertFalse(Path(tmp,"out").exists())


class AmdGpuTests(unittest.TestCase):
    def fake_amd(self,root,card="card0",temp_edge=54000,temp_crit=100000,power_uw=42500000,cap_uw=180000000,
                 busy=77,freq_hz=1950000000,vram=8*2**30,product="AMD Radeon RX 7600",use_power_input=False,use_dpm=False):
        dev=f"sys/class/drm/{card}/device"
        write(root,dev+"/vendor","0x1002")
        write(root,dev+"/device","0x7480")
        write(root,dev+"/uevent","DRIVER=amdgpu\nPCI_ID=1002:7480\nPCI_SLOT_NAME=0000:03:00.0")
        if product:write(root,dev+"/product_name",product)
        if vram is not None:write(root,dev+"/mem_info_vram_total",vram)
        if busy is not None:write(root,dev+"/gpu_busy_percent",busy)
        h=dev+"/hwmon/hwmon7"
        write(root,h+"/name","amdgpu")
        write(root,h+"/temp1_label","edge");write(root,h+"/temp1_input",temp_edge)
        if temp_crit is not None:write(root,h+"/temp1_crit",temp_crit)
        write(root,h+"/temp2_label","junction");write(root,h+"/temp2_input",temp_edge+12000)
        if power_uw is not None:
            write(root,h+("/power1_input" if use_power_input else "/power1_average"),power_uw)
        if cap_uw is not None:write(root,h+"/power1_cap",cap_uw)
        if use_dpm:
            write(root,dev+"/pp_dpm_sclk","0: 500Mhz \n1: 1850Mhz *\n2: 2400Mhz \n")
        elif freq_hz is not None:
            write(root,h+"/freq1_label","sclk");write(root,h+"/freq1_input",freq_hz)
        return Path(root)

    def test_amd_discovery_values_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fake_amd(fake_root(tmp))
            p=rec.Probe(root,FakePsutil(),nvml_loader=None,euid=1000)
            self.assertEqual(p.gpu_backend,"amdgpu")
            self.assertEqual(p.device()["gpu"],"AMD Radeon RX 7600")
            self.assertEqual(p.thresholds["gpu_crit_c"],100)
            self.assertEqual(p.thresholds["gpu_warn_c"],90)
            self.assertEqual(p.thresholds["gpu_power_limit_w"],180)
            self.assertIn("amdgpu hwmon temp_crit",p.thresholds_note)
            self.assertNotIn("gpu_throttle_reasons",p.available)
            for field in ("gpu_temp_c","gpu_power_w","gpu_util_pct","gpu_clock_mhz"):
                self.assertIn(field,p.available)
            vals=p.poll()
            self.assertAlmostEqual(vals["gpu_temp_c"],54.0)
            self.assertAlmostEqual(vals["gpu_power_w"],42.5)
            self.assertAlmostEqual(vals["gpu_util_pct"],77.0)
            self.assertAlmostEqual(vals["gpu_clock_mhz"],1950.0)
            self.assertEqual(p.settle_gpu(Clock(),lambda:None),{"result":"no_mask","waited_s":0.})

    def test_amd_power_input_and_pp_dpm_sclk_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fake_amd(fake_root(tmp),product=None,power_uw=31200000,cap_uw=0,use_power_input=True,use_dpm=True)
            p=rec.Probe(root,FakePsutil(),nvml_loader=None,euid=1000)
            self.assertEqual(p.device()["gpu"],"AMD GPU (1002:7480)")
            self.assertIsNone(p.thresholds["gpu_power_limit_w"])
            vals=p.poll()
            self.assertAlmostEqual(vals["gpu_power_w"],31.2)
            self.assertEqual(vals["gpu_clock_mhz"],1850)

    def test_amd_discrete_ranked_above_igpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fake_root(tmp)
            self.fake_amd(root,card="card0",temp_edge=45000,vram=512*2**20,product="AMD Radeon 780M")
            self.fake_amd(root,card="card1",temp_edge=63000,vram=8*2**30,product="AMD Radeon RX 7700S")
            p=rec.Probe(root,FakePsutil(),nvml_loader=None,euid=1000)
            self.assertEqual(p.device()["gpu"],"AMD Radeon RX 7700S")
            self.assertAlmostEqual(p.poll()["gpu_temp_c"],63.0)

    def test_gpu_backend_selection_auto_nvidia_amd_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fake_amd(fake_root(tmp))
            nv=FakeNvml()
            p_auto=rec.Probe(root,FakePsutil(),lambda:nv,euid=1000,gpu_backend="auto")
            self.assertEqual(p_auto.gpu_backend,"nvml");self.assertEqual(p_auto.device()["gpu"],"Test GPU");p_auto.close()
            p_amd=rec.Probe(root,FakePsutil(),lambda:FakeNvml(),euid=1000,gpu_backend="amd")
            self.assertEqual(p_amd.gpu_backend,"amdgpu");self.assertEqual(p_amd.device()["gpu"],"AMD Radeon RX 7600")
            p_none=rec.Probe(root,FakePsutil(),lambda:FakeNvml(),euid=1000,gpu_backend="none")
            self.assertEqual(p_none.gpu_backend,"none");self.assertIsNone(p_none.device()["gpu"])
            self.assertFalse([f for f in p_none.available if f.startswith("gpu_")])

    @need_uf
    def test_amd_output_passes_unified_format_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fake_amd(fake_root(Path(tmp)/"root"));clock=Clock()
            probe=rec.Probe(root,FakePsutil(),nvml_loader=None,euid=1000,gpu_backend="amd")
            stage=Path(tmp)/"stage";stage.write_text("gpu_stress\n")
            r=run(record_args(Path(tmp)/"out",stage_file=str(stage),duration=3,gpu_backend="amd"),probe,clock)
            probe.close()
            self.assertEqual(r.code,0)
            self.assertEqual(r.meta["recording"]["gpu_backend"],"amdgpu")
            header,rows=uf.read_csv(r.path)
            self.assertEqual(header,uf.FIELDS)
            self.assertEqual(uf.check_rows(rows,r.meta["step_s"],r.meta),[])
            self.assertTrue(all(row["gpu_temp_c"]=="54.0" and row["gpu_throttle_reasons"]=="" for row in rows))


if __name__=="__main__":unittest.main(verbosity=2)
