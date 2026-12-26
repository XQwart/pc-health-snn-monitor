"""Проверка пригодности одного журнала для разметки нагрева CPU."""
import argparse
import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

MIN_SAMPLES_PER_MIN = 30
MAX_SAMPLES_PER_MIN = 60
CONFIRMED_TEMP_RULES = frozenset({"core_mean", "mean"})
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:00Z"
MINUTE_STEP = timedelta(minutes=1)
REQUIRED_COLUMNS = frozenset({
    "minute_utc",
    "usable",
    "issues",
    "measured_temp_s",
    "measured_util_s",
    "mean_temp_c",
    "mean_util_pct",
})
SENSOR_CHECKS = (
    ("measured_temp_s", "mean_temp_c", "missing_temperature"),
    ("measured_util_s", "mean_util_pct", "missing_usage"),
)


def _cell(row, column):
    value = row.get(column)
    if value is None:
        raise ValueError(f"В строке minutes.csv отсутствует поле {column}.")
    return str(value).strip()


def _resolve_id(row, column, fallback):
    if column not in row:
        return fallback
    value = row[column]
    return str(value).strip() if value is not None else ""


def _parse_meta(meta):
    if not isinstance(meta, dict):
        raise ValueError("Файл quality.json должен содержать JSON-объект.")
    raw_device = meta.get("device_id")
    raw_name = meta.get("file")
    device = raw_device.strip() if isinstance(raw_device, str) else ""
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    if not device or not name:
        raise ValueError("В quality.json отсутствует идентификатор ПК или имя файла.")
    raw_rule = meta.get("temperature_rule")
    temp_rule = raw_rule.strip() if isinstance(raw_rule, str) else ""
    return device, name, temp_rule


def assess(rows, meta):
    device, name, temp_rule = _parse_meta(meta)
    issues = set()
    if temp_rule not in CONFIRMED_TEMP_RULES:
        issues.add("unconfirmed_sensor")

    usable = 0
    pairs = 0
    prev_time = None
    prev_key = None
    prev_ok = False
    seen_ok = False
    had_bad_after_ok = False

    for row in rows:
        if not isinstance(row, dict) or None in row:
            raise ValueError("Строка minutes.csv не совпадает с заголовком.")
        key = (
            _resolve_id(row, "device_id", device),
            _resolve_id(row, "session_id", name),
        )
        if not all(key):
            raise ValueError("Нет идентификатора устройства или сеанса.")

        now = datetime.strptime(_cell(row, "minute_utc"), TIMESTAMP_FORMAT)
        adjacent = (
            prev_time is not None
            and key == prev_key
            and now - prev_time == MINUTE_STEP
        )
        if prev_time is not None and not adjacent:
            issues.add("gap")
        if key != prev_key:
            seen_ok = False
            had_bad_after_ok = False

        raw_flags = _cell(row, "issues")
        flags = {flag.strip() for flag in raw_flags.split("|") if flag.strip()}
        tail = "unfinished_minute" in flags
        usable_flag = _cell(row, "usable") == "1"
        ok = usable_flag and not flags
        sensor_missing = False

        for count_col, value_col, reason in SENSOR_CHECKS:
            count_text = _cell(row, count_col)
            n = int(count_text or 0)
            if not 0 <= n <= MAX_SAMPLES_PER_MIN:
                raise ValueError(f"Недопустимое число измерений {count_col}: {n}.")
            # В бракованной минуте средние бывают пустыми у обоих датчиков, поэтому опираемся на счётчики.
            bad_value = usable_flag and not math.isfinite(float(_cell(row, value_col) or "nan"))
            if n < MIN_SAMPLES_PER_MIN or bad_value:
                sensor_missing = True
                if not tail or n == 0:
                    issues.add(reason)
                ok = False

        if ok:
            if had_bad_after_ok:
                issues.add("gap")
            seen_ok = True
            had_bad_after_ok = False
        else:
            if seen_ok:
                had_bad_after_ok = True
            if not tail and not sensor_missing:
                issues.add("gap")

        usable += int(ok)
        pairs += int(ok and prev_ok and adjacent)
        prev_time, prev_key, prev_ok = now, key, ok

    if usable < 2:
        issues.add("too_short")
    ready = pairs > 0 and "unconfirmed_sensor" not in issues
    return {
        "status": "ready" if ready else "not_ready",
        "usable_minutes": usable,
        "pairs": pairs,
        "issues": sorted(issues),
        "file": name,
    }


def check(path):
    csv_path = Path(path)
    meta = json.loads(csv_path.with_name("quality.json").read_text(encoding="utf-8-sig"))
    with csv_path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError("Нужен minutes.csv из validate_recording.py.")
        return assess(reader, meta)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Путь к minutes.csv")
    parser.add_argument("--out", type=Path, help="Новый файл JSON, по умолчанию вывод в консоль")
    args = parser.parse_args(argv)
    try:
        text = json.dumps(check(args.file), ensure_ascii=False, indent=2)
        if args.out:
            with args.out.open("x", encoding="utf-8", newline="\n") as target:
                target.write(text + "\n")
        else:
            print(text)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
