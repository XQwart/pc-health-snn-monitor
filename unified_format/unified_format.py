"""Единый формат данных телеметрии, версия 1.0.

Проверка файла и перевод записи с шагом 1 с в минутную сетку. Только стандартная библиотека Python 3.10+.

    python -I unified_format.py check  ЗАПИСЬ.csv                 # проверить файл (и ЗАПИСЬ.meta.json, если есть)
    python -I unified_format.py minute ЗАПИСЬ.csv ВЫХОД.csv [--targets]   # 1 с -> 1 мин
"""
import csv
import datetime as dt
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

FORMAT_VERSION = "1.0"

# поле: (тип, единица, минимум, максимум, группа, правило агрегации в минуту)
SPEC = {
    "timestamp":            ("str",   None,  None, None, "служебное", None),
    "device_id":            ("str",   None,  None, None, "служебное", None),
    "source":               ("str",   None,  None, None, "служебное", None),
    "stage":                ("str",   None,  None, None, "служебное", "mode"),
    "cpu_temp_c":           ("float", "°C",  -20, 130, "признак, обязательный", "mean"),
    "cpu_temp_max_c":       ("float", "°C",  -20, 130, "правила состояний", "mean"),
    "cpu_util_pct":         ("float", "%",     0, 100, "признак, обязательный", "mean"),
    "mem_used_pct":         ("float", "%",     0, 100, "признак, обязательный", "mean"),
    "gpu_temp_c":           ("float", "°C",  -20, 130, "признак, дополнительный", "mean"),
    "gpu_power_w":          ("float", "Вт",    0, 1000, "признак, дополнительный", "mean"),
    "gpu_util_pct":         ("float", "%",     0, 100, "признак, дополнительный", "mean"),
    "gpu_clock_mhz":        ("int",   "МГц",   0, 10000, "признак, дополнительный", "mean"),
    "cpu_power_w":          ("float", "Вт",    0, 1000, "признак, дополнительный", "mean"),
    "cpu_freq_mhz":         ("int",   "МГц",   0, 10000, "диагностика", "mean"),
    "cpu_throttle_cnt":     ("int",   "шт.",   0, None, "правила состояний", "sum"),
    "gpu_throttle_reasons": ("int",   "маска", 0, 2**32 - 1, "правила состояний", "or"),
}
FIELDS = list(SPEC)
FEATURES = FIELDS[4:]
TARGETS = {"target_cpu_temp_c": "cpu_temp_c", "target_gpu_temp_c": "gpu_temp_c"}
FILLED = [f for f in FEATURES if SPEC[f][5] == "mean"]  # заполняются последним значением
GPU_THERMAL_BITS = 0x20 | 0x40  # NVML: SwThermalSlowdown | HwThermalSlowdown
POWER_LIMIT_FACTOR = 1.5        # gpu_power_w выше 1,5 × лимита мощности видеокарты — сбой чтения
STAGES = {"idle", "normal", "cpu_stress", "gpu_stress", "poor_cooling", "cooldown"}
SOURCES = {"m100": "m100-", "pc": "pc"}
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
FILL_LIMIT_MIN = 3
MIN_SAMPLES_PER_MIN = 30


def num(s):
    """'' -> None (пропуск); иначе число. NaN, inf и любые слова-заглушки запрещены."""
    if s is None or s == "":
        return None
    v = float(s)
    if math.isnan(v) or math.isinf(v):
        raise ValueError("NaN/inf вместо пустой ячейки")
    return v


def parse_ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def fmt_ts(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt(field, v):
    if v is None:
        return ""
    kind = SPEC[TARGETS.get(field, field)][0]
    return str(int(round(v))) if kind == "int" else f"{v:.1f}"


def check_rows(rows, step_s, meta=None):
    """Возвращает список ошибок (пустой список — файл соответствует формату)."""
    errors, last = [], {}
    available = set(meta["fields_available"]) if meta else None
    power_limit = ((meta or {}).get("thresholds") or {}).get("gpu_power_limit_w")
    for i, r in enumerate(rows, start=2):  # 2 = первая строка данных после заголовка
        where = f"строка {i}"
        ts = r.get("timestamp", "")
        if not TS_RE.match(ts):
            errors.append(f"{where}: timestamp «{ts}» не в виде ГГГГ-ММ-ДДTчч:мм:ссZ (UTC)")
        else:
            t = parse_ts(ts)
            if step_s == 60 and t.second:
                errors.append(f"{where}: в минутной сетке timestamp должен начинаться минутой (секунды = 00)")
            prev = last.get(r.get("device_id"))
            if prev and t <= prev:
                errors.append(f"{where}: нарушен порядок времени для {r.get('device_id')}")
            last[r.get("device_id")] = t
        src = r.get("source", "")
        if src not in SOURCES:
            errors.append(f"{where}: source «{src}», допустимо m100 или pc")
        elif not r.get("device_id", "").startswith(SOURCES[src]):
            errors.append(f"{where}: device_id «{r.get('device_id')}» должен начинаться с «{SOURCES[src]}»")
        stage = r.get("stage", "")
        if src == "m100" and stage:
            errors.append(f"{where}: у M100 нет этапов, stage должен быть пустым")
        if src == "pc" and stage and stage not in STAGES:
            errors.append(f"{where}: stage «{stage}» не из списка {sorted(STAGES)}")
        for f in FEATURES + [t for t in TARGETS if t in r]:
            kind, _, lo, hi, *_ = SPEC[TARGETS.get(f, f)]
            try:
                v = num(r.get(f, ""))
            except ValueError as e:
                errors.append(f"{where}: {f} = «{r.get(f)}»: {e if 'NaN' in str(e) else 'не число'}")
                continue
            if v is None:
                continue
            if available is not None and f in SPEC and f not in available:
                errors.append(f"{where}: {f} заполнено, но датчика нет в fields_available")
            if kind == "int" and v != int(v):
                errors.append(f"{where}: {f} = {v} должно быть целым")
            if f == "gpu_power_w" and power_limit and v > POWER_LIMIT_FACTOR * power_limit:
                errors.append(f"{where}: gpu_power_w = {v} больше 1,5 × лимита {power_limit} Вт — сбой чтения, должна быть пустая ячейка")
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                errors.append(f"{where}: {f} = {v} вне диапазона [{lo}, {hi}]")
    if meta:
        if meta.get("step_s") != step_s:
            errors.append(f"meta: step_s = {meta.get('step_s')}, а по файлу {step_s}")
        for r in rows[:1]:
            if meta.get("source") != r.get("source"):
                errors.append("meta: source не совпадает с файлом")
    return errors


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)
    extra = [h for h in header[len(FIELDS):] if h not in TARGETS]
    if header[:len(FIELDS)] != FIELDS or extra:
        raise SystemExit(f"Заголовок не совпадает с форматом.\nОжидается: {','.join(FIELDS)}[,{','.join(TARGETS)}]\nВ файле:   {','.join(header)}")
    return header, rows


def write_csv(path, rows, targets=False):
    cols = FIELDS + (list(TARGETS) if targets else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def detect_step(rows):
    ts = sorted({parse_ts(r["timestamp"]) for r in rows[:200]})
    diffs = [(b - a).total_seconds() for a, b in zip(ts, ts[1:])]
    return 60 if diffs and min(diffs) >= 60 else 1


def to_minute(rows, targets=False, min_count=MIN_SAMPLES_PER_MIN, fill_limit=FILL_LIMIT_MIN):
    """Запись с шагом 1 с -> минутная сетка по правилам формата (см. отчёт, раздел 5)."""
    by_dev = {}
    for r in rows:
        t = parse_ts(r["timestamp"])
        by_dev.setdefault(r["device_id"], {}).setdefault(t.replace(second=0), []).append(r)
    out = []
    for dev, minutes in by_dev.items():
        src = next(iter(minutes.values()))[0]["source"]
        t, t_end = min(minutes), max(minutes)
        grid = []
        while t <= t_end:
            group = minutes.get(t, [])
            m = {"timestamp": t, "device_id": dev, "source": src}
            stages = [g["stage"] for g in group if g["stage"]]
            m["stage"] = Counter(stages).most_common(1)[0][0] if stages else ""
            for f in FEATURES:
                vals = [v for v in (num(g[f]) for g in group) if v is not None]
                rule = SPEC[f][5]
                if len(vals) < min_count:
                    m[f] = None
                elif rule == "mean":
                    m[f] = sum(vals) / len(vals)
                elif rule == "sum":
                    m[f] = sum(vals)
                else:  # "or": побитовое ИЛИ масок за минуту
                    acc = 0
                    for v in vals:
                        acc |= int(v)
                    m[f] = acc
            grid.append(m)
            t += dt.timedelta(minutes=1)
        if targets:  # цель — настоящее значение через 1 минуту, до заполнения пропусков
            for i, m in enumerate(grid):
                nxt = grid[i + 1] if i + 1 < len(grid) else {}
                for tgt, f in TARGETS.items():
                    m[tgt] = nxt.get(f)
        for f in FILLED:  # пропуск заполняется последним известным значением не дольше fill_limit минут
            last, gap = None, 0
            for m in grid:
                if m[f] is not None:
                    last, gap = m[f], 0
                elif last is not None and gap < fill_limit:
                    m[f], gap = last, gap + 1
                else:
                    gap += 1
        for m in grid:
            out.append({k: (fmt_ts(v) if k == "timestamp" else v if k in ("device_id", "source", "stage") else fmt(k, v))
                        for k, v in m.items()})
    return out


def summary(rows, step_s):
    devs = sorted({r["device_id"] for r in rows})
    lines = [f"строк: {len(rows)}, устройств: {len(devs)} ({', '.join(devs[:5])}{'…' if len(devs) > 5 else ''}), шаг: {step_s} с"]
    if rows:
        lines.append(f"период: {rows[0]['timestamp']} — {rows[-1]['timestamp']}")
        missing = 0
        for d in devs:
            ts = [parse_ts(r["timestamp"]) for r in rows if r["device_id"] == d]
            missing += sum(int((b - a).total_seconds() // step_s) - 1 for a, b in zip(ts, ts[1:]))
        lines.append(f"пропущенных шагов времени: {missing}")
        empty = {f: sum(1 for r in rows if r[f] == "") / len(rows) for f in FEATURES}
        lines.append("доля пустых ячеек: " + ", ".join(f"{f} {p:.0%}" for f, p in empty.items() if p))
    return "\n".join(lines)


def main(argv):
    if len(argv) < 2 or argv[0] not in ("check", "minute"):
        print(__doc__)
        return 2
    path = Path(argv[1])
    _, rows = read_csv(path)
    if argv[0] == "check":
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        step = meta["step_s"] if meta else detect_step(rows)
        errors = check_rows(rows, step, meta)
        print(summary(rows, step))
        print(f"meta: {meta_path.name if meta else 'не найден'}")
        for e in errors[:30]:
            print("ОШИБКА", e)
        if len(errors) > 30:
            print(f"… и ещё {len(errors) - 30}")
        print("Файл соответствует формату" if not errors else f"Ошибок: {len(errors)}")
        return 1 if errors else 0
    targets = "--targets" in argv
    out = to_minute(rows, targets=targets)
    write_csv(argv[2], out, targets=targets)
    print(f"записано минут: {len(out)} -> {argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
