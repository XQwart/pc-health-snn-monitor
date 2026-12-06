"""Tests for NVIDIA, AMD and no-GPU modes in run_experiment.py and blender_gpu_load.py."""
from __future__ import annotations
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_experiment as exp


def write(root: Path, rel: str, text: str) -> Path:
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{text}\n", encoding="utf-8")
    return path


def make_amd_sysfs(root: Path, card="card0", busy=88, temp=67000, vram=8 * 2**30, product="AMD Radeon RX 7600"):
    dev = f"sys/class/drm/{card}/device"
    write(root, dev + "/vendor", "0x1002")
    write(root, dev + "/uevent", "DRIVER=amdgpu\nPCI_ID=1002:7480")
    write(root, dev + "/product_name", product)
    write(root, dev + "/mem_info_vram_total", str(vram))
    write(root, dev + "/gpu_busy_percent", str(busy))
    h = dev + "/hwmon/hwmon3"
    write(root, h + "/name", "amdgpu")
    write(root, h + "/temp1_label", "edge")
    write(root, h + "/temp1_input", str(temp))
    write(root, h + "/power1_average", "75000000")
    return root


class GpuDetectionAndPlanTests(unittest.TestCase):
    def test_detect_gpu_mode_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Intel iGPU only -> none
            write(root, "sys/class/drm/card0/device/vendor", "0x8086")
            write(root, "sys/class/drm/card0/device/uevent", "DRIVER=i915\nPCI_ID=8086:A7A0")
            self.assertEqual(exp.detect_gpu_mode("auto", root), "none")
            self.assertEqual(exp.detect_gpu_mode("none", root), "none")
            self.assertEqual(exp.detect_gpu_mode("amd", root), "amd")

            # Add AMD GPU -> auto picks amd
            make_amd_sysfs(root, card="card1")
            self.assertEqual(exp.detect_gpu_mode("auto", root), "amd")

            # Add NVIDIA driver -> auto prefers nvidia
            (root / "proc/driver/nvidia/gpus/0000:01:00.0").mkdir(parents=True)
            self.assertEqual(exp.detect_gpu_mode("auto", root), "nvidia")
            self.assertEqual(exp.detect_gpu_mode("amd", root), "amd")
            self.assertEqual(exp.detect_gpu_mode("none", root), "none")

    def test_build_plan_skip_gpu_stress_no_duplicate_cooldown(self):
        full = [s["stage"] for s in exp.build_plan()]
        self.assertEqual(
            full,
            ["idle", "normal", "cooldown", "cpu_stress", "cooldown", "gpu_stress", "cooldown", "poor_cooling", "cooldown"],
        )
        no_gpu = [s["stage"] for s in exp.build_plan(skip_gpu_stress=True)]
        self.assertEqual(
            no_gpu,
            ["idle", "normal", "cooldown", "cpu_stress", "cooldown", "poor_cooling", "cooldown"],
        )
        no_gpu_no_poor = [s["stage"] for s in exp.build_plan(skip_gpu_stress=True, skip_poor_cooling=True)]
        self.assertEqual(no_gpu_no_poor, ["idle", "normal", "cooldown", "cpu_stress", "cooldown"])
        cal = [s["stage"] for s in exp.build_plan(calibration=True, skip_gpu_stress=True)]
        self.assertEqual(cal, ["idle", "normal"])

    def test_field_problems_per_mode(self):
        cpu_only = {"fields_available": ["cpu_temp_c", "cpu_temp_max_c", "cpu_util_pct", "mem_used_pct", "cpu_freq_mhz"]}
        self.assertEqual(exp.field_problems(cpu_only, "none", True), ([], ["cpu_throttle_cnt"]))
        missing_nv, _ = exp.field_problems(cpu_only, "nvidia", False)
        self.assertEqual(missing_nv, ["gpu_temp_c", "gpu_util_pct", "gpu_power_w"])
        self.assertIn("--no-gpu", exp.missing_fields_text(missing_nv, "nvidia"))

        amd_meta = {"fields_available": ["cpu_temp_c", "cpu_temp_max_c", "cpu_util_pct", "mem_used_pct",
                                         "gpu_temp_c", "gpu_util_pct", "cpu_freq_mhz", "cpu_throttle_cnt"]}
        self.assertEqual(exp.field_problems(amd_meta, "amd", False), ([], ["gpu_power_w", "gpu_clock_mhz"]))
        amd_passive = {"fields_available": ["cpu_temp_c", "cpu_temp_max_c", "cpu_util_pct", "mem_used_pct", "gpu_temp_c"]}
        self.assertEqual(exp.field_problems(amd_passive, "amd", True)[0], [])

    def test_parse_args_no_gpu_and_auto_intel_do_not_require_blender(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec_script = Path(tmp) / "linux_report.py"
            rec_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            out_dir = Path(tmp) / "run_out"
            with patch.object(exp.shutil, "which", return_value=None):
                _, args = exp.parse_args(
                    ["--recorder", str(rec_script), "--device-id", "pc4", "--out-dir", str(out_dir),
                     "--room-temp", "23", "--short", "--no-gpu"],
                    gpu_detector=lambda req: "none" if req == "none" else "nvidia",
                )
                self.assertEqual(args.gpu_mode, "none")
                self.assertTrue(args.skip_gpu_stress)
                self.assertIsNone(args.blender)

                _, args_auto = exp.parse_args(
                    ["--recorder", str(rec_script), "--device-id", "pc4", "--out-dir", str(out_dir),
                     "--room-temp", "23", "--short"],
                    gpu_detector=lambda req: "none",
                )
                self.assertEqual(args_auto.gpu_mode, "none")
                self.assertTrue(args_auto.skip_gpu_stress)

                _, args_amd_skip = exp.parse_args(
                    ["--recorder", str(rec_script), "--device-id", "pc5", "--out-dir", str(out_dir),
                     "--room-temp", "23", "--short", "--gpu", "amd", "--skip-gpu-stress"],
                    gpu_detector=lambda req: "amd",
                )
                self.assertEqual(args_amd_skip.gpu_mode, "amd")
                self.assertTrue(args_amd_skip.skip_gpu_stress)

    def test_parse_args_conflict_no_gpu_and_gpu_nvidia(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec_script = Path(tmp) / "linux_report.py"
            rec_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                exp.parse_args(
                    ["--recorder", str(rec_script), "--device-id", "pc4", "--out-dir", str(Path(tmp) / "o"),
                     "--room-temp", "23", "--short", "--no-gpu", "--gpu", "nvidia"],
                )
            self.assertEqual(cm.exception.code, 2)

    def test_amd_gpu_monitor_reads_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_amd_sysfs(Path(tmp), busy=95, temp=71500)
            mon = exp.GpuMonitor(backend="amd", root=root)
            mon.start()
            # Wait briefly for at least 1 sample
            import time
            deadline = time.monotonic() + 2.0
            while len(mon.samples) < 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            summary = mon.stop()
            self.assertTrue(summary["available"])
            self.assertIn("amdgpu sysfs", summary["source"])
            self.assertEqual(summary["util_mean_pct"], 95.0)
            self.assertEqual(summary["gpu_temp_max_c"], 71.5)

    def test_recorder_command_passes_gpu_backend(self):
        rec_none = exp.Recorder("/tmp/linux_report.py", "/tmp/out", "pc4", "/tmp/s", "/tmp/c", gpu_backend="none")
        self.assertIn("--gpu-backend", rec_none.command)
        self.assertEqual(rec_none.command[rec_none.command.index("--gpu-backend") + 1], "none")
        rec_amd = exp.Recorder("/tmp/linux_report.py", "/tmp/out", "pc5", "/tmp/s", "/tmp/c", gpu_backend="amd")
        self.assertEqual(rec_amd.command[rec_amd.command.index("--gpu-backend") + 1], "amd")
        rec_nv = exp.Recorder("/tmp/linux_report.py", "/tmp/out", "pc2", "/tmp/s", "/tmp/c", gpu_backend=None)
        self.assertNotIn("--gpu-backend", rec_nv.command)

    def test_blender_select_gpu_supports_hip_and_rejects_cpu(self):
        # Load blender_gpu_load with mocked bpy/bmesh and prevent main() from executing on import
        class FakeDevice:
            def __init__(self, kind, name):
                self.type = kind
                self.name = name
                self.use = False

        class FakePrefs:
            def __init__(self, devices_by_kind):
                self.compute_device_type = "NONE"
                self.devices = []
                self._by_kind = devices_by_kind
            def refresh_devices(self):
                self.devices = [FakeDevice("CPU", "AMD Ryzen 7")] + list(self._by_kind.get(self.compute_device_type, []))

        prefs = FakePrefs({"HIP": [FakeDevice("HIP", "AMD Radeon RX 7600")]})
        fake_bpy = types.ModuleType("bpy")
        fake_bpy.context = SimpleNamespace(preferences=SimpleNamespace(addons={"cycles": SimpleNamespace(preferences=prefs)}))
        fake_bmesh = types.ModuleType("bmesh")

        source = (HERE / "blender_gpu_load.py").read_text(encoding="utf-8").rsplit("\nmain()", 1)[0]
        ns = {}
        with patch.dict(sys.modules, {"bpy": fake_bpy, "bmesh": fake_bmesh}):
            exec(compile(source, str(HERE / "blender_gpu_load.py"), "exec"), ns)
            kind, names = ns["select_gpu"](forced=None, vendor="amd")
            self.assertEqual(kind, "HIP")
            self.assertEqual(names, ["AMD Radeon RX 7600"])
            self.assertEqual([(d.type, d.use) for d in prefs.devices], [("CPU", False), ("HIP", True)])

            kind_auto, names_auto = ns["select_gpu"](forced=None, vendor="auto")
            self.assertEqual((kind_auto, names_auto), ("HIP", ["AMD Radeon RX 7600"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
