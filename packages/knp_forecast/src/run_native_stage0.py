"""Run the reproducible native KNP stage-0 plasticity probe."""

from __future__ import annotations

import argparse
from pathlib import Path

from native_classifier import run_stage0_probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/knp_native_stage0")
    parser.add_argument("--backend-path", default=None)
    parser.add_argument("--runner-path", default=None)
    args = parser.parse_args()
    report = run_stage0_probe(
        Path(args.output),
        backend_path=args.backend_path,
        runner_path=args.runner_path,
    )
    print(
        f"stage0 ok={report.get('ok')} backend_loaded={report.get('backend_loaded')} "
        f"plasticity_supported={report.get('plasticity_supported')} "
        f"checks={report.get('checks')}"
    )
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
