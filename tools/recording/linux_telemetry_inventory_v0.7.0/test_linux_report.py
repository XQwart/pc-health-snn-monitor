"""Mini-report and orchestration tests. No hardware, psutil or NVML required."""
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import linux_report as app

core=app.inventory


def fixture(root=False):
    samples=[{"tick":0,"baseline":True,"status":"ok","attempted":True,"value":42.5,"raw_value":42500,"elapsed_seconds":0.,"acquisition_duration_ms":1.},
             {"tick":1,"baseline":False,"status":"ok","attempted":True,"value":43.,"raw_value":43000,"elapsed_seconds":1.,"acquisition_duration_ms":3.}]
    c={"id":"hwmon:1","source":{"backend":"hwmon","locator":"/sys/class/hwmon/hwmon0/temp1_input"},
       "kind":"gauge","scope":"Package id 0","semantic_status":"identified","raw_unit":"millidegree_C","samples":samples,
       "statistics":{"read_status":"ok","successful_reads":1,"changed":False,"observation_status":"observed",
                     "mean_observed_interval_seconds":None,"resolution":{"value":1,"unit":"degC","basis":"test"}}}
    return {"report_version":3,"script_version":"0.5.0","report_mode":"full",
            "run":{"effective_uid_is_root":root,"requested_interval_seconds":1,"target_duration_seconds":60,
                   "actual_observation_duration_seconds":1.,"completed_scheduled_cycles":1,"missed_scheduled_cycles":0,"observation_status":"incomplete"},
            "environment":{"kind":"unknown","observation_scope":"current_os_view"},
            "sources":[{"id":"hwmon","status":"available","channel_count":1}],
            "devices":[{"id":"node:0","type":"node","entity_kind":"logical_group","parent_id":None,"properties":{"os":"Linux"},"metrics":[]},
                       {"id":"cpu:0","type":"cpu","entity_kind":"reported_hardware_device","parent_id":"node:0","properties":{"model":"Test CPU"},
                        "metrics":[{"feature_id":"cpu.package.temperature","unit":"degC","status":"available","reason":None,"issue_ids":[],"channels":[c]},
                                   {"feature_id":"cpu.package.power","unit":"W","status":"unavailable","reason":"source_not_detected","issue_ids":[],"channels":[]}]}],
            "checks":[],"issues":[],"diagnostics":{"cycle_timings":[],"source_details":{}}}


def first_channel(report):return report["devices"][1]["metrics"][0]["channels"][0]


def args(root,full=False):
    return SimpleNamespace(output=str(root/"mini.json"),full_output=str(root/"full.json") if full else None,
                           poll_timeout=.8,discovery_timeout=1.)


class FormatTests(unittest.TestCase):
    def test_versions_and_structure(self):
        r=app.build_mini_report(fixture())
        self.assertEqual(r["mini_report_version"],1);self.assertEqual(r["script_version"],"0.7.0")
        self.assertIn("table",r);self.assertNotIn("diagnostics",r)
        self.assertTrue(all("metrics" not in d for d in r["devices"]))
    def test_one_row_per_channel_plus_missing_feature(self):
        f=fixture();m=f["devices"][1]["metrics"][0];c=copy.deepcopy(m["channels"][0]);c["id"]="hwmon:2";c["scope"]="Core 0";m["channels"].append(c)
        r=app.build_mini_report(f);self.assertEqual(len(r["table"]),3)
        self.assertEqual(r["table"][-1]["status"],"unavailable");self.assertIsNone(r["table"][-1]["mean_read_ms"])
    def test_mean_successful_reads_includes_baseline(self):
        f=fixture();c=first_channel(f)
        c["samples"].insert(1,{"tick":1,"baseline":False,"status":"read_error","attempted":True,"acquisition_duration_ms":1000.})
        self.assertEqual(app.build_mini_report(f)["table"][0]["mean_read_ms"],2.)
    def test_no_successful_timing_is_null(self):
        f=fixture();c=first_channel(f)
        c["samples"]=[{"tick":0,"baseline":True,"status":"unsupported","attempted":True,"acquisition_duration_ms":100.}]
        c["statistics"].update(read_status="unsupported",successful_reads=0,changed=None)
        r=app.build_mini_report(f)["table"][0]
        self.assertIsNone(r["mean_read_ms"]);self.assertEqual(r["privilege_status"],"not_determined")
    def test_privilege_unprivileged(self):self.assertEqual(app.build_mini_report(fixture(False))["table"][0]["privilege_status"],"readable_without_elevation")
    def test_privilege_root_not_proof_of_requirement(self):self.assertEqual(app.build_mini_report(fixture(True))["table"][0]["privilege_status"],"observed_with_elevation_only")
    def test_denial_is_not_mandatory_root(self):
        f=fixture();c=first_channel(f);c["samples"]=[{"status":"permission_denied","attempted":True,"baseline":True,"tick":0}]
        c["statistics"].update(read_status="permission_denied",successful_reads=0,changed=None)
        r=app.build_mini_report(f)["table"][0]
        self.assertEqual(r["privilege_status"],"access_denied");self.assertEqual(r["status"],"unavailable")
    def test_baseline_only_keeps_evidence(self):
        f=fixture();c=first_channel(f);c["samples"]=c["samples"][:1]
        c["statistics"].update(read_status="baseline_only",successful_reads=0,observation_status="baseline_only",changed=None)
        f["run"]["observation_status"]="interrupted"
        row=app.build_mini_report(f)["table"][0]
        self.assertEqual(row["status"],"available");self.assertEqual(row["successful_reads"],0)
        self.assertEqual(row["successful_reads_total"],1);self.assertEqual(row["mean_read_ms"],1.)
        self.assertEqual(row["value_types"],["float"])
    def test_boolean_is_not_integer(self):
        f=fixture();c=first_channel(f)
        for s in c["samples"]:s["value"]=False
        row=app.build_mini_report(f)["table"][0]
        self.assertEqual(row["value_types"],["boolean"]);self.assertIsNone(row["fractional_values_observed"])
    def test_resolution_and_fraction_are_not_conflated(self):
        row=app.build_mini_report(fixture())["table"][0]
        self.assertTrue(row["fractional_values_observed"]);self.assertEqual(row["resolution"]["value"],1)
        self.assertEqual(row["raw_unit"],"millidegree_C")
    def test_partial_feature_individual_channel_state(self):
        f=fixture();f["devices"][1]["metrics"][0]["status"]="partial"
        self.assertEqual(app.build_mini_report(f)["table"][0]["status"],"available")
    def test_findings_retained_check_details_not_duplicated(self):
        f=fixture();m=f["devices"][1]["metrics"][0]
        m["issue_ids"]=["issue:1"];m["check_ids"]=["check:1"]
        f["issues"]=[{"id":"issue:1","code":"test_warning","channel_ids":["hwmon:1"],"errno":61}]
        f["checks"]=[{"id":"check:1","status":"mismatch","details":{"large":"diagnostics"}}]
        r=app.build_mini_report(f)
        self.assertEqual(r["issues"],f["issues"]);self.assertNotIn("details",r["checks"][0])
        self.assertEqual(r["table"][0]["check_ids"],["check:1"])
    def test_observed_frequency(self):
        f=fixture();first_channel(f)["statistics"]["mean_observed_interval_seconds"]=2.
        self.assertEqual(app.build_mini_report(f)["table"][0]["observed_frequency_hz"],.5)
        first_channel(f)["statistics"]["mean_observed_interval_seconds"]=0.
        self.assertIsNone(app.build_mini_report(f)["table"][0]["observed_frequency_hz"])
    def test_no_mutation(self):
        f=fixture();before=copy.deepcopy(f);app.build_mini_report(f);self.assertEqual(f,before)
    def test_standard_input_rejected(self):
        f=fixture();f["report_mode"]="standard"
        with self.assertRaises(ValueError):app.build_mini_report(f)
    def test_missing_samples_rejected(self):
        f=fixture();first_channel(f).pop("samples")
        with self.assertRaises(ValueError):app.build_mini_report(f)
    def test_duplicate_channel_rejected(self):
        f=fixture();m=f["devices"][1]["metrics"][0];m["channels"].append(copy.deepcopy(m["channels"][0]))
        with self.assertRaises(ValueError):app.build_mini_report(f)
    def test_broken_reference_rejected(self):
        f=fixture();f["devices"][1]["metrics"][0]["issue_ids"]=["missing"]
        with self.assertRaises(ValueError):app.build_mini_report(f)
    def test_source_dependency_retained(self):
        f=fixture();f["sources"].append({"id":"nvml","status":"source_missing","required_dependency":"nvidia-ml-py","channel_count":0})
        r=app.build_mini_report(f);self.assertEqual(r["sources"][-1]["required_dependency"],"nvidia-ml-py")
        self.assertNotIn("channel_count",r["sources"][-1])


class OutputTests(unittest.TestCase):
    def run_app(self,a,report=None,code=0):
        with patch.object(core,"collect_data",return_value=(report or fixture(),code)) as collect,patch("sys.stdout",new=io.StringIO()),patch("sys.stderr",new=io.StringIO()):
            result=app.run(a)
        return result,collect.call_count
    def test_only_mini_no_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);code,calls=self.run_app(args(root))
            self.assertEqual(code,0);self.assertEqual(calls,1);self.assertEqual({p.name for p in root.iterdir()},{"mini.json"})
            mini=json.loads((root/"mini.json").read_text());self.assertEqual(mini["mini_report_version"],1)
    def test_optional_full_only_one_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);code,calls=self.run_app(args(root,True))
            self.assertEqual(code,0);self.assertEqual(calls,1);self.assertEqual(len(list(root.iterdir())),2)
            self.assertEqual(json.loads((root/"full.json").read_text())["report_mode"],"full")
    def test_output_exists_rejected_before_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"mini.json").write_text("keep")
            with patch.object(core,"collect_data") as collect:
                with self.assertRaises(ValueError):app.run(args(root))
                collect.assert_not_called()
            self.assertEqual((root/"mini.json").read_text(),"keep")
    def test_equal_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"mini.json"
            with self.assertRaises(ValueError):app.validate_targets(path,path)
    def test_broken_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"mini.json";p.symlink_to(Path(tmp)/"missing.json")
            with self.assertRaises(ValueError):app.validate_targets(p)
    def test_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):app.validate_targets(Path(tmp)/"absent/mini.json")
    def test_late_full_conflict_preserves_mini(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def collect(**kwargs):(root/"full.json").write_text("other writer");return fixture(),0
            with patch.object(core,"collect_data",side_effect=collect),patch("sys.stdout",new=io.StringIO()),patch("sys.stderr",new=io.StringIO()):code=app.run(args(root,True))
            self.assertEqual(code,2);self.assertTrue((root/"mini.json").exists());self.assertEqual((root/"full.json").read_text(),"other writer")
    def test_mini_failure_still_saves_requested_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);real=core.write_report
            def write(path,report):
                if Path(path).name=="mini.json":raise PermissionError("denied")
                real(path,report)
            with patch.object(core,"collect_data",return_value=(fixture(),0)),patch.object(core,"write_report",side_effect=write),patch("sys.stdout",new=io.StringIO()),patch("sys.stderr",new=io.StringIO()):code=app.run(args(root,True))
            self.assertEqual(code,2);self.assertTrue((root/"full.json").exists());self.assertFalse((root/"mini.json").exists())
    def test_interrupted_returns_130_and_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);f=fixture();f["run"]["observation_status"]="interrupted"
            code,_=self.run_app(args(root),f,130);self.assertEqual(code,130)
            self.assertEqual(json.loads((root/"mini.json").read_text())["run"]["observation_status"],"interrupted")


class ApiIntegrationTests(unittest.TestCase):
    def run_fake(self,root,full=False,interrupt_at=None):
        class Clock:
            now=100.
            def monotonic(self):return self.now
            def sleep(self,seconds):
                if interrupt_at is not None and self.now+seconds>=100+interrupt_at:self.now=100+interrupt_at;raise KeyboardInterrupt()
                self.now+=seconds
        clock=Clock()
        class Worker:
            instances=[]
            def __init__(self,name,context):self.name=name;self.active=True;self.command=None;self.instances.append(self)
            def send(self,message):self.command=message
            def stop(self):self.active=False
        def receive(workers,timeout):
            result={}
            for w in workers:
                if w.command is None:
                    cat=core.Catalog(w.name)
                    if w.name=="system":
                        cat.devices=[core.dev("node:0","node",None)];cat.details={"environment":{"kind":"unknown","observation_scope":"current_os_view"}}
                        cat.group("psutil.cpu_percent",lambda:1);cat.channel("node:0","cpu.utilization.all","psutil.cpu_percent","%")
                    else:cat.status="no_channels_detected"
                    result[w.name]={"event":"discovery",**cat.public()}
                else:
                    result[w.name]={"event":"poll","samples":[]}
                    if w.name=="system":result[w.name]["samples"]=[{"channel_id":"system:1","status":"ok","raw_value":1,"value":1,"attempted":True,"monotonic":clock.now,"duration_ms":.1}]
            return result
        with patch.object(core,"Worker",Worker),patch.object(core,"receive",side_effect=receive),patch.object(core.time,"monotonic",clock.monotonic),patch.object(core.time,"sleep",clock.sleep),patch("sys.stdout",new=io.StringIO()):
            code=app.run(args(root,full))
        self.assertTrue(all(not w.active for w in Worker.instances))
        return code,json.loads((root/"mini.json").read_text())
    def test_real_api_pipeline_mini_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);code,r=self.run_fake(root)
            self.assertEqual(code,0);self.assertEqual(r["run"]["completed_scheduled_cycles"],60)
            self.assertEqual({p.name for p in root.iterdir()},{"mini.json"})
            row=next(row for row in r["table"] if row["channel_id"])
            self.assertEqual(row["successful_reads"],60);self.assertEqual(row["mean_read_ms"],.1)
    def test_real_api_pipeline_optional_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);code,r=self.run_fake(root,True)
            full=json.loads((root/"full.json").read_text());self.assertEqual(full["report_mode"],"full")
            self.assertEqual(full["script_version"],"0.6.0");self.assertEqual(len(full["diagnostics"]["cycle_timings"]),61)
    def test_api_early_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            code,r=self.run_fake(Path(tmp),False,.5);self.assertEqual(code,130)
            row=next(row for row in r["table"] if row["channel_id"])
            self.assertEqual(row["observation_status"],"baseline_only");self.assertEqual(row["successful_reads_total"],1)
    def test_collect_data_never_calls_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The API alone is checked by replacing both writers with a hard failure;
            # the front-end's actual writer is intentionally bypassed in this check.
            def api_only(a):
                with patch.object(core,"write_report",side_effect=AssertionError("unexpected disk write")):
                    report,code=core.collect_data(poll_timeout=a.poll_timeout,discovery_timeout=a.discovery_timeout)
                return code
            # Reuse the fake worker/clock environment from run_fake, and return its
            # synthetic mini file just for the outer helper's normal readback.
            def api_and_fixture(a):
                code=api_only(a);(Path(tmp)/"mini.json").write_text(json.dumps(app.build_mini_report(fixture())))
                return code
            with patch.object(app,"run",side_effect=api_and_fixture):code,_=self.run_fake(Path(tmp))
            self.assertEqual(code,0)


if __name__=="__main__":unittest.main(verbosity=2)
