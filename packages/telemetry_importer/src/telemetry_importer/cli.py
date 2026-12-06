"""Command-line interface for the telemetry log import pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import telemetry_importer.adapters  # noqa: F401
from telemetry_importer.models import PipelineConfig
from telemetry_importer.pipeline import ConversionError, TelemetryPipeline, inspect_file
from telemetry_importer.registry import default_registry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="telemetry-import",
        description="Конвейер преобразования логов сторонних программ мониторинга в единый формат v1.0.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-adapters
    sub.add_parser("list-adapters", help="Показать доступные адаптеры сторонних программ")

    # inspect
    p_ins = sub.add_parser("inspect", help="Разобрать заголовки и показать план сопоставления столбцов без записи файлов")
    p_ins.add_argument("input", type=Path, help="Путь к исходному CSV-логу")
    p_ins.add_argument("--source", default="auto", help="Источник: auto | hwinfo | aida64 | glances | nvidia_smi")
    p_ins.add_argument("--gpu-index", type=int, default=0, help="Индекс видеокарты при наличии нескольких GPU (по умолчанию 0)")
    p_ins.add_argument("--allow-package-temp-fallback", action="store_true", help="Разрешить CPU Package, если нет отдельных ядер")
    p_ins.add_argument("--json", action="store_true", dest="as_json", help="Вывести план в JSON")

    # convert
    p_conv = sub.add_parser("convert", help="Преобразовать сторонний лог в единый формат (.csv + .meta.json)")
    p_conv.add_argument("input", type=Path, help="Путь к исходному CSV-логу")
    p_conv.add_argument("--source", default="auto", help="Источник: auto | hwinfo | aida64 | glances | nvidia_smi")
    p_conv.add_argument("--device-id", required=True, help="Идентификатор устройства (например pc2)")
    p_conv.add_argument("--tz", default="UTC", help="Часовой пояс исходного файла (например Asia/Yekaterinburg, +05:00, UTC)")
    p_conv.add_argument("--out-dir", type=Path, required=True, help="Папка для сохранения .csv, .meta.json и отчёта")
    p_conv.add_argument("--stage", default="", help="Опциональная метка этапа (idle/normal/cpu_stress/gpu_stress/poor_cooling/cooldown)")
    p_conv.add_argument("--gpu-index", type=int, default=0, help="Индекс видеокарты при наличии нескольких GPU (по умолчанию 0)")
    p_conv.add_argument("--gpu-power-limit", type=float, default=None, help="Лимит мощности GPU в Вт (для отсечения всплесков > 1.5x)")
    p_conv.add_argument("--device-model", default=None, help="Модель компьютера для .meta.json")
    p_conv.add_argument("--tool-version", default=None, help="Версия сторонней программы для .meta.json")
    p_conv.add_argument("--allow-package-temp-fallback", action="store_true", help="Разрешить CPU Package, если нет отдельных ядер")
    p_conv.add_argument("--allow-partial", action="store_true", help="Разрешить экспорт без части обязательных полей (например только GPU)")
    p_conv.add_argument("--enrich-gpu", type=Path, default=None, help="Дополнительный лог GPU (например nvidia-smi CSV) для объединения по времени")
    p_conv.add_argument("--enrich-gpu-source", default="nvidia_smi", help="Адаптер для --enrich-gpu (по умолчанию nvidia_smi)")
    p_conv.add_argument("--merge-tolerance", type=int, default=1, help="Допуск слияния по времени в секундах (по умолчанию 1)")
    p_conv.add_argument("--no-report-json", action="store_true", help="Не сохранять .report.json рядом с CSV")
    p_conv.add_argument("--json", action="store_true", dest="as_json", help="Вывести отчёт преобразования в JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-adapters":
        for meta in default_registry.list_metadata():
            os_list = ", ".join(meta.supported_os)
            print(f"{meta.name:12s} | {meta.display_name:16s} | {os_list:22s} | {meta.description}")
        return 0

    if args.command == "inspect":
        cfg = PipelineConfig(
            source=args.source,
            gpu_index=args.gpu_index,
            allow_package_temp_fallback=args.allow_package_temp_fallback,
        )
        try:
            plan = inspect_file(args.input, source=args.source, config=cfg)
        except Exception as exc:
            print(f"ОШИБКА: {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"Источник: {plan.tool_name} (адаптер: {plan.adapter_name})")
            print(f"Кодировка: {plan.encoding} | Разделитель: {plan.delimiter!r} | Время: {', '.join(plan.timestamp_columns)}")
            print("Сопоставленные поля:")
            for m in plan.mappings:
                print(f"  - {m.target_field}: {', '.join(m.source_columns[:4])} -> {m.rule} {('(' + m.notes + ')') if m.notes else ''}")
            print(f"Отброшено столбцов: {len(plan.dropped_columns)}")
            if plan.issues:
                print("Замечания:")
                for iss in plan.issues:
                    print(f"  [{iss.severity.upper()}] {iss.code}: {iss.message}")
        return 0

    if args.command == "convert":
        cfg = PipelineConfig(
            source=args.source,
            device_id=args.device_id,
            timezone=args.tz,
            out_dir=args.out_dir,
            stage=args.stage,
            gpu_index=args.gpu_index,
            gpu_power_limit_w=args.gpu_power_limit,
            allow_package_temp_fallback=args.allow_package_temp_fallback,
            allow_partial=args.allow_partial,
            enrich_gpu_path=args.enrich_gpu,
            enrich_gpu_source=args.enrich_gpu_source,
            merge_tolerance_s=args.merge_tolerance,
            device_model=args.device_model,
            tool_version=args.tool_version,
            write_report_json=not args.no_report_json,
        )
        try:
            result = TelemetryPipeline().run(args.input, cfg)
        except ConversionError as exc:
            print(f"ОШИБКА ПРЕОБРАЗОВАНИЯ: {exc}", file=sys.stderr)
            if exc.report is not None and args.as_json:
                print(json.dumps(exc.report.to_dict(), ensure_ascii=False, indent=2))
            return 1
        except Exception as exc:
            print(f"ОШИБКА: {exc}", file=sys.stderr)
            return 2

        if args.as_json:
            print(json.dumps(result.report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.report.format_text())
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
