"""
build_m100_unified.py (v3) - выборка M100 (апрель 2022) в едином формате v1.0.

Что делает:
  1. Читает 22-04.tar потоком (без сохранения 33 ГБ на диск) и берёт только нужные метрики
     (ganglia_pub: нагрузка и Gpu0_*, ipmi_pub: температуры ядер CPU и мощность сокетов)
     для уже выбранных узлов. Если часть метрик собрана прошлой версией скрипта
     (папка pc_dataset_22-04/parts), они используются повторно, дочитываются только недостающие.
  2. Строит ровную минутную сетку для каждого узла, считает цели на t+1 мин ДО заполнения
     пропусков, затем заполняет только 9 mean-признаков методом ffill(limit=3)
     (битовая маска gpu_throttle_reasons НЕ заполняется вперёд по правилам unified_format.py).
  3. Приводит к единому формату v1.0 (включая целочисленные nullable Int64 для gpu_clock_mhz,
     cpu_freq_mhz, cpu_throttle_cnt, gpu_throttle_reasons), делит на train / val /
     test_time / test_nodes, проверяет соответствие формату и сохраняет в Parquet.
  4. Пишет отчёт о составе выборки (sample_composition.md).

Запуск:  python build_m100_unified.py
Нужно:   pip install pandas pyarrow requests numpy
Результат: папка pc_dataset_22-04/unified/
"""
import hashlib
import importlib.util
import io
import json
import random
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

# ============================== НАСТРОЙКИ ===============================
SOURCE = "https://zenodo.org/records/7590308/files/22-04.tar?download=1"   # URL или путь к локальному .tar
OUT_DIR = Path("pc_dataset_22-04")      # та же папка, что у прошлой версии: кэш используется повторно
N_STREAM_NODES = 30                     # узлов при чтении архива (используется, только если кэша ещё нет)
SEED = 0
RESAMPLE = "1min"
FFILL_LIMIT = 3                         # сколько минут подряд можно заполнить вперёд в mean-признаках

N_TOTAL_NODES = 18                      # сколько узлов взять из 30 (по заданию 15-20)
N_HELDOUT = 4                           # из них отложенных (по заданию 3-5)
MIN_COVERAGE = 0.80                     # узел берём, если доля минут с температурой CPU не меньше

MONTH_START = pd.Timestamp("2022-04-01", tz="UTC")
MONTH_END = pd.Timestamp("2022-05-01", tz="UTC")
PERIODS = {                             # границы [начало, конец) в UTC
    "train": (pd.Timestamp("2022-04-01", tz="UTC"), pd.Timestamp("2022-04-19", tz="UTC")),
    "val":   (pd.Timestamp("2022-04-19", tz="UTC"), pd.Timestamp("2022-04-23", tz="UTC")),
    "test":  (pd.Timestamp("2022-04-23", tz="UTC"), pd.Timestamp("2022-05-01", tz="UTC")),
}

GPU_POWER_SCALE = None                  # None = определить автоматически (мВт -> Вт), либо число-множитель
TIMESTAMP_AS_STRING = True              # True: "2022-04-01T00:00:00Z" (строка), False: datetime64[UTC]
UNIFIED_FORMAT_PATH = None              # путь к unified_format.py для полной проверки check_rows (или None)
MAX_RETRIES = 30
# =========================================================================

PARTS = OUT_DIR / "parts"
OUT_UNI = OUT_DIR / "unified"
STATE_FILE = OUT_DIR / "state.json"

GANGLIA = ["cpu_idle", "mem_free", "mem_total",
           "Gpu0_gpu_temp", "Gpu0_power_usage", "Gpu0_gpu_utilization",
           "Gpu0_sm_clock", "Gpu0_current_clock_throttle_reasons"]
IPMI = ["p0_power", "p1_power"]
CORE_RE = re.compile(r"p\d+_core\d+_temp")             # температуры ядер CPU (ipmi_pub)
BITMASK = {"Gpu0_current_clock_throttle_reasons"}      # битовая маска: за минуту берём побитовое ИЛИ, а не среднее

COLUMNS = ["timestamp", "device_id", "source", "stage", "cpu_temp_c", "cpu_temp_max_c",
           "cpu_util_pct", "mem_used_pct", "gpu_temp_c", "gpu_power_w", "gpu_util_pct",
           "gpu_clock_mhz", "cpu_power_w", "cpu_freq_mhz", "cpu_throttle_cnt",
           "gpu_throttle_reasons", "target_cpu_temp_c", "target_gpu_temp_c"]
FEATURE_COLS = ["cpu_temp_c", "cpu_temp_max_c", "cpu_util_pct", "mem_used_pct", "gpu_temp_c",
                "gpu_power_w", "gpu_util_pct", "gpu_clock_mhz", "cpu_power_w", "gpu_throttle_reasons"]
# По правилам unified_format.py (FILLED) ffill применяется только к mean-признакам,
# а битовая маска gpu_throttle_reasons (правило "or") не заполняется вперёд.
FFILL_COLS = [c for c in FEATURE_COLS if c != "gpu_throttle_reasons"]
INT_COLS = ["gpu_clock_mhz", "cpu_freq_mhz", "cpu_throttle_cnt", "gpu_throttle_reasons"]
TARGETS = ["target_cpu_temp_c", "target_gpu_temp_c"]
ALWAYS_EMPTY = ["stage", "cpu_freq_mhz", "cpu_throttle_cnt"]   # в M100 нет таких метрик

SPEC_BOUNDS = {
    "cpu_temp_c": (-20, 130),
    "cpu_temp_max_c": (-20, 130),
    "cpu_util_pct": (0, 100),
    "mem_used_pct": (0, 100),
    "gpu_temp_c": (-20, 130),
    "gpu_power_w": (0, 1000),
    "gpu_util_pct": (0, 100),
    "gpu_clock_mhz": (0, 10000),
    "cpu_power_w": (0, 1000),
    "cpu_freq_mhz": (0, 10000),
    "cpu_throttle_cnt": (0, None),
    "gpu_throttle_reasons": (0, 2**32 - 1),
    "target_cpu_temp_c": (-20, 130),
    "target_gpu_temp_c": (-20, 130),
}
TS_MIN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:00Z$")

_WANTED_NOW = set()                     # метрики, которые читаются в текущем проходе по архиву
_NEED_CORES = False


class FatalError(Exception):
    """Ошибка, при которой повторять бессмысленно."""


# ------------------------------ Что нужно из архива ----------------------
def is_wanted_metric(plugin, metric):
    return (plugin == "ganglia_pub" and metric in GANGLIA) or \
           (plugin == "ipmi_pub" and (metric in IPMI or CORE_RE.fullmatch(metric) is not None))


def parse_member(name):
    name = name[2:] if name.startswith("./") else name
    parts = name.strip("/").split("/")
    if len(parts) < 4 or not name.endswith(".parquet"):
        return None
    if not (parts[1].startswith("plugin=") and parts[2].startswith("metric=")):
        return None
    return parts[1].split("=", 1)[1], parts[2].split("=", 1)[1]


def parts_index():
    idx = {}
    for f in PARTS.glob("*.parquet"):
        plugin, rest = f.stem.split("__", 1)
        metric = rest.rsplit("__", 1)[0]
        idx.setdefault((plugin, metric), []).append(f)
    return idx


def missing_metrics():
    have = set(parts_index())
    miss = ({("ganglia_pub", m) for m in GANGLIA} | {("ipmi_pub", m) for m in IPMI}) - have
    need_cores = not any(p == "ipmi_pub" and CORE_RE.fullmatch(m) for p, m in have)
    return miss, need_cores


def wanted_now(plugin, metric):
    return (plugin, metric) in _WANTED_NOW or \
           (_NEED_CORES and plugin == "ipmi_pub" and CORE_RE.fullmatch(metric) is not None)


# ------------------------------ Состояние --------------------------------
def load_state():
    if STATE_FILE.exists():
        s = json.loads(STATE_FILE.read_text())
        s.setdefault("pass_id", None)
        return s
    return {"next_offset": 0, "nodes": None, "done": False, "n_files": 0, "pass_id": None}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state))


# ------------------------------ Чтение tar -------------------------------
def open_stream(start):
    """Поток архива с байта start (граница заголовка tar). Возвращает (поток, закрытие, смещение начала)."""
    if str(SOURCE).startswith("http"):
        headers = {"Range": f"bytes={start}-"} if start else {}
        r = requests.get(SOURCE, headers=headers, stream=True, timeout=120)
        r.raise_for_status()
        if start and r.status_code != 206:
            r.close()
            print("Сервер не поддерживает докачку: читаю архив сначала "
                  "(уже обработанные файлы будут просто перезаписаны).")
            return open_stream(0)
        return r.raw, r.close, start
    f = open(SOURCE, "rb")
    f.seek(start)
    return f, f.close, start


def _or_reduce(x):
    v = x.dropna().to_numpy()
    return float(np.bitwise_or.reduce(v.astype("int64"))) if len(v) else np.nan


def handle_member(tar, m, key, state, base):
    data = tar.extractfile(m).read()
    df = pq.read_table(io.BytesIO(data)).to_pandas()
    missing = {"timestamp", "value", "node"} - set(df.columns)
    if missing:
        raise FatalError(f"Неожиданная схема файла {m.name}: столбцы {list(df.columns)}, "
                         f"нет {sorted(missing)}.")
    df["node"] = df["node"].astype(str)

    if state["nodes"] is None:                       # узлы выбираем по первому нужному файлу
        all_nodes = sorted(df["node"].unique())
        state["nodes"] = sorted(random.Random(SEED).sample(all_nodes, min(N_STREAM_NODES, len(all_nodes))))
        print(f"Выбрано узлов: {len(state['nodes'])} (из {len(all_nodes)})")

    df = df[df["node"].isin(state["nodes"])]
    if len(df):
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df["minute"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor(RESAMPLE)
        g = df.groupby(["node", "minute"])["value"]
        out = (g.agg(_or_reduce) if key[1] in BITMASK else g.mean()).reset_index()
        tag = hashlib.md5(m.name.encode()).hexdigest()[:10]
        out.to_parquet(PARTS / f"{key[0]}__{key[1]}__{tag}.parquet", index=False)

    state["n_files"] += 1
    state["next_offset"] = base + m.offset_data + ((m.size + 511) // 512) * 512
    save_state(state)
    if state["n_files"] % 200 == 0:
        print(f"  обработано нужных файлов: {state['n_files']}, позиция в архиве "
              f"{state['next_offset'] / 1e9:.2f} ГБ")


def stream_pass(state):
    stream, close, base = open_stream(state["next_offset"])
    state["next_offset"] = base
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                key = parse_member(m.name)
                if key is None or not wanted_now(*key):
                    continue
                handle_member(tar, m, key, state, base)
    finally:
        close()


def stream_if_needed():
    global _WANTED_NOW, _NEED_CORES
    OUT_DIR.mkdir(exist_ok=True)
    PARTS.mkdir(exist_ok=True)
    miss, need_cores = missing_metrics()
    if not miss and not need_cores:
        print("Все нужные метрики уже есть в кэше, архив читать не нужно.")
        return
    _WANTED_NOW, _NEED_CORES = miss, need_cores
    pid = hashlib.md5(json.dumps([sorted(miss), need_cores]).encode()).hexdigest()[:10]
    state = load_state()
    if state["pass_id"] != pid:                     # новый набор недостающих метрик - читаем архив с начала
        state.update(pass_id=pid, next_offset=0, done=False, n_files=0)
        save_state(state)
    elif state["done"]:
        print("Эти метрики уже искали в архиве, но данных по выбранным узлам нет:",
              sorted(m for _, m in miss))
        return
    print("Дочитываю из архива метрики:", sorted(m for _, m in miss) + (["температуры ядер CPU"] if need_cores else []))

    attempt = 0
    while not state["done"]:
        try:
            stream_pass(state)
            state["done"] = True
            save_state(state)
        except FatalError:
            raise
        except Exception as e:
            attempt += 1
            if attempt > MAX_RETRIES:
                raise
            wait = min(60, 5 * attempt)
            print(f"Ошибка {e!r}. Повтор {attempt}/{MAX_RETRIES} через {wait} с "
                  f"(докачка с {state['next_offset'] / 1e9:.2f} ГБ)")
            time.sleep(wait)
    print(f"Чтение архива завершено. Обработано нужных файлов: {state['n_files']}")


# ------------------------------ Сборка -----------------------------------
def load_wide():
    series = {}
    for (plugin, metric), files in parts_index().items():
        if not is_wanted_metric(plugin, metric):
            continue
        p = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        g = p.groupby(["node", "minute"])["value"]
        s = g.agg(_or_reduce) if metric in BITMASK else g.mean()
        series[metric] = s.astype("float64" if metric in BITMASK else "float32")
    need = set(GANGLIA) | set(IPMI)
    absent = sorted(need - set(series))
    if absent or not any(CORE_RE.fullmatch(c) for c in series):
        raise FatalError(f"В кэше нет метрик: {absent}; температуры ядер: "
                         f"{sum(1 for c in series if CORE_RE.fullmatch(c))} шт.")
    return pd.concat(series, axis=1)


def raw_node_frame(g, grid):
    """Признаки и цели по сырым данным узла (без заполнения пропусков)."""
    idx = pd.DatetimeIndex(g.index).tz_convert("UTC")
    g = g.copy()
    g.index = idx.as_unit("ns") if hasattr(idx, "as_unit") else idx
    raw = g[~g.index.duplicated()].reindex(grid)

    core_cols = [c for c in raw.columns if CORE_RE.fullmatch(c)]
    cores = raw[core_cols]
    enough = cores.notna().sum(axis=1) >= max(1, len(core_cols) // 2)

    f = pd.DataFrame(index=grid)
    f["cpu_temp_c"] = cores.mean(axis=1).where(enough)
    f["cpu_temp_max_c"] = cores.max(axis=1).where(enough)
    # Защита от микро-округления float32, при котором max мог оказаться меньше mean на ~1e-6
    f["cpu_temp_max_c"] = f[["cpu_temp_c", "cpu_temp_max_c"]].max(axis=1).where(enough)
    f["cpu_util_pct"] = (100 - raw["cpu_idle"]).clip(0, 100)
    f["mem_used_pct"] = (100 * (1 - raw["mem_free"] / raw["mem_total"].where(raw["mem_total"] > 0))).clip(0, 100)
    f["gpu_temp_c"] = raw["Gpu0_gpu_temp"]
    f["gpu_power_w"] = raw["Gpu0_power_usage"]
    f["gpu_util_pct"] = raw["Gpu0_gpu_utilization"]
    f["gpu_clock_mhz"] = raw["Gpu0_sm_clock"]
    f["cpu_power_w"] = raw[["p0_power", "p1_power"]].sum(axis=1, min_count=2)
    f["gpu_throttle_reasons"] = raw["Gpu0_current_clock_throttle_reasons"]
    # цели: значение на t+1 мин по СЫРЫМ данным (если реального замера нет - пусто)
    f["target_cpu_temp_c"] = f["cpu_temp_c"].shift(-1)
    f["target_gpu_temp_c"] = f["gpu_temp_c"].shift(-1)
    return f.astype("float64")


def build_full(wide):
    grid = pd.date_range(MONTH_START, MONTH_END, freq=RESAMPLE, inclusive="left")
    raw_frames, coverage, gpu_coverage = {}, {}, {}
    for node, g in wide.groupby(level="node"):
        f = raw_node_frame(g.droplevel("node"), grid)
        raw_frames[str(node)] = f
        coverage[str(node)] = float(f["cpu_temp_c"].notna().mean())
        gpu_coverage[str(node)] = float(f["gpu_temp_c"].notna().mean())

    # единицы мощности GPU: если медиана ненулевых значений > 1000, считаем, что это мВт
    gp = pd.concat([f["gpu_power_w"] for f in raw_frames.values()])
    med = float(gp[gp > 0].median()) if (gp > 0).any() else float("nan")
    if GPU_POWER_SCALE is not None:
        scale, how = GPU_POWER_SCALE, "задан вручную"
    else:
        scale, how = (0.001, "определено автоматически: значения похожи на мВт") if med > 1000 \
            else (1.0, "определено автоматически: значения уже в Вт")
    print(f"Мощность GPU: медиана ненулевых значений {med:.1f}, множитель {scale} ({how})")

    out = []
    for node, f in raw_frames.items():
        f = f.copy()
        f["gpu_power_w"] = f["gpu_power_w"] * scale
        # Заполнение ПОСЛЕ расчёта целей и ТОЛЬКО для mean-признаков (без gpu_throttle_reasons)
        f[FFILL_COLS] = f[FFILL_COLS].ffill(limit=FFILL_LIMIT)
        f = f.dropna(subset=FEATURE_COLS, how="all")
        f.insert(0, "node", node)
        out.append(f.rename_axis("timestamp").reset_index())
    full = pd.concat(out, ignore_index=True)
    return full, coverage, gpu_coverage, scale, how


# ------------------------------ Разбиение --------------------------------
def choose_nodes(coverage):
    eligible = sorted(n for n, c in coverage.items() if c >= MIN_COVERAGE)
    random.Random(SEED).shuffle(eligible)
    total = eligible[:N_TOTAL_NODES]
    if len(total) <= N_HELDOUT:
        raise FatalError(f"Мало узлов с покрытием >= {MIN_COVERAGE:.0%}: {len(eligible)}.")
    if len(total) < N_TOTAL_NODES:
        print(f"Внимание: подходящих узлов {len(total)} из требуемых {N_TOTAL_NODES}.")
    return total[:-N_HELDOUT], total[-N_HELDOUT:], len(eligible)


def cut(full, nodes, period):
    start, end = PERIODS[period]
    part = full[full["node"].isin(nodes) & (full["timestamp"] >= start) & (full["timestamp"] < end)].copy()
    cross = part["timestamp"] + pd.Timedelta(minutes=1) >= end        # цель ушла бы за границу периода
    part.loc[cross, TARGETS] = np.nan
    return part


def to_unified(part):
    part = part.sort_values(["node", "timestamp"]).reset_index(drop=True)
    ts = part["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ") if TIMESTAMP_AS_STRING else part["timestamp"]
    out = pd.DataFrame({
        "timestamp": ts,
        "device_id": "m100-" + part["node"],
        "source": pd.Series("m100", index=part.index),
        "stage": pd.Series(pd.array([None] * len(part), dtype="string"), index=part.index),
        "cpu_temp_c": part["cpu_temp_c"],
        "cpu_temp_max_c": part["cpu_temp_max_c"],
        "cpu_util_pct": part["cpu_util_pct"],
        "mem_used_pct": part["mem_used_pct"],
        "gpu_temp_c": part["gpu_temp_c"],
        "gpu_power_w": part["gpu_power_w"],
        "gpu_util_pct": part["gpu_util_pct"],
        "gpu_clock_mhz": part["gpu_clock_mhz"].round().astype("Int64"),
        "cpu_power_w": part["cpu_power_w"],
        "cpu_freq_mhz": pd.Series(pd.array([pd.NA] * len(part), dtype="Int64"), index=part.index),
        "cpu_throttle_cnt": pd.Series(pd.array([pd.NA] * len(part), dtype="Int64"), index=part.index),
        "gpu_throttle_reasons": part["gpu_throttle_reasons"].round().astype("Int64"),
        "target_cpu_temp_c": part["target_cpu_temp_c"],
        "target_gpu_temp_c": part["target_gpu_temp_c"],
    })
    return out[COLUMNS]


# ------------------------------ Проверки и отчёт -------------------------
def check_with_unified_format(files, uf_path):
    """Запускает unified_format.py check_rows() на всех строках каждого DataFrame."""
    spec = importlib.util.spec_from_file_location("unified_format", uf_path)
    uf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uf)

    problems = []
    for name, df in files.items():
        cols = list(df.columns)
        col_lists = {}
        for c in cols:
            s = df[c]
            if c in ("timestamp", "device_id", "source"):
                col_lists[c] = s.tolist()
            elif c == "stage":
                col_lists[c] = ["" if pd.isna(v) else str(v) for v in s.tolist()]
            elif str(s.dtype) == "Int64":
                col_lists[c] = ["" if pd.isna(v) else str(int(v)) for v in s.tolist()]
            else:
                col_lists[c] = ["" if pd.isna(v) else repr(float(v)) for v in s.tolist()]
        rows = ({c: col_lists[c][i] for c in cols} for i in range(len(df)))
        errs = uf.check_rows(rows, step_s=60, meta=None)
        if errs:
            problems.append(f"{name}: unified_format.check_rows вернул {len(errs)} ошибок (пример: {errs[0]})")
    return problems


def check_outputs(files, train_nodes, held_nodes):
    problems = []
    ends = {"train": PERIODS["train"], "val": PERIODS["val"],
            "test_time": PERIODS["test"], "test_nodes": PERIODS["test"]}
    for name, df in files.items():
        if list(df.columns) != COLUMNS:
            problems.append(f"{name}: порядок/состав столбцов не совпадает с заданием")
        if TIMESTAMP_AS_STRING and not df["timestamp"].str.match(TS_MIN_RE).all():
            problems.append(f"{name}: timestamp не соответствует формату YYYY-MM-DDTHH:MM:00Z")
        if not (df["source"] == "m100").all():
            problems.append(f"{name}: source содержит значения, отличные от m100")
        if not df["device_id"].str.startswith("m100-").all():
            problems.append(f"{name}: device_id должен начинаться с m100-")
        if not df["stage"].isna().all():
            problems.append(f"{name}: stage должен быть пустым для M100")
        ts = pd.to_datetime(df["timestamp"], utc=True)
        start, end = ends[name]
        if ts.min() < start or ts.max() >= end:
            problems.append(f"{name}: даты выходят за период {start.date()} - {end.date()}")
        if df.duplicated(["device_id", "timestamp"]).any():
            problems.append(f"{name}: есть дубли (device_id, timestamp)")
        prev_ts = ts.groupby(df["device_id"]).shift(1)
        if not ((ts > prev_ts) | prev_ts.isna()).all():
            problems.append(f"{name}: нарушена строгая монотонность timestamp внутри device_id")
        has_t = df["target_cpu_temp_c"].notna() | df["target_gpu_temp_c"].notna()
        if ((ts + pd.Timedelta(minutes=1) >= end) & has_t).any():
            problems.append(f"{name}: цель пересекает границу периода")
        for col in INT_COLS:
            if str(df[col].dtype) != "Int64":
                problems.append(f"{name}: {col} имеет тип {df[col].dtype}, ожидается Int64")
        for col, (lo, hi) in SPEC_BOUNDS.items():
            s = df[col].dropna()
            if len(s):
                arr = s.to_numpy(dtype="float64")
                if not np.isfinite(arr).all():
                    problems.append(f"{name}: {col} содержит inf/NaN")
                if lo is not None and (arr < lo).any():
                    problems.append(f"{name}: {col} ниже допустимого минимума {lo}")
                if hi is not None and (arr > hi).any():
                    problems.append(f"{name}: {col} выше допустимого максимума {hi}")
        both_cpu = df["cpu_temp_c"].notna() & df["cpu_temp_max_c"].notna()
        if (df.loc[both_cpu, "cpu_temp_max_c"] < df.loc[both_cpu, "cpu_temp_c"]).any():
            problems.append(f"{name}: есть строки с cpu_temp_max_c < cpu_temp_c")
        is_consec = (ts - prev_ts) == pd.Timedelta(minutes=1)
        prev_tgt_gpu = df.groupby("device_id")["target_gpu_temp_c"].shift(1)
        if (is_consec & prev_tgt_gpu.isna() & df["gpu_throttle_reasons"].notna()).any():
            problems.append(f"{name}: обнаружены строки с ffill в gpu_throttle_reasons")

    ids = {k: set(v["device_id"]) for k, v in files.items()}
    held_ids = {"m100-" + n for n in held_nodes}
    if (ids["train"] | ids["val"] | ids["test_time"]) & held_ids:
        problems.append("отложенные узлы встречаются в train/val/test_time")
    if ids["test_nodes"] != held_ids and not ids["test_nodes"] <= held_ids:
        problems.append("test_nodes содержит узлы, не входящие в отложенные")

    if UNIFIED_FORMAT_PATH is not None and Path(UNIFIED_FORMAT_PATH).exists():
        problems.extend(check_with_unified_format(files, UNIFIED_FORMAT_PATH))
    return problems


def write_report(files, train_nodes, held_nodes, n_eligible, coverage, gpu_coverage, scale, how, problems):
    L = []
    L.append("# Состав выборки M100 (апрель 2022)\n")
    L.append("Источник: Zenodo, запись 7590308 (22-04.tar). Время в UTC, шаг сетки 1 минута.\n")
    L.append("## Узлы\n")
    L.append(f"- Всего узлов в выборке: {len(train_nodes) + len(held_nodes)} "
             f"(из {len(coverage)} прочитанных; подходило по покрытию CPU >= {MIN_COVERAGE:.0%}: {n_eligible}).")
    L.append(f"- train / val / test_time ({len(train_nodes)}): " + ", ".join(sorted(train_nodes, key=int)))
    L.append(f"- test_nodes, отложенные ({len(held_nodes)}): " + ", ".join(sorted(held_nodes, key=int)))
    L.append("- Покрытие по температуре CPU (доля минут с реальным замером): "
             + ", ".join(f"{n}: {coverage[n]:.0%}" for n in sorted(train_nodes + held_nodes, key=int)))
    L.append("- Покрытие по температуре GPU (доля минут с реальным замером): "
             + ", ".join(f"{n}: {gpu_coverage[n]:.0%}" for n in sorted(train_nodes + held_nodes, key=int)) + "\n")
    no_gpu = [n for n in sorted(train_nodes + held_nodes, key=int) if gpu_coverage.get(n, 0.0) < MIN_COVERAGE]
    if no_gpu:
        L.append("Примечание по GPU на отложенных узлах: на узлах "
                 + ", ".join(f"m100-{n}" for n in no_gpu)
                 + " телеметрия GPU отсутствует или ниже порога покрытия, так как отбор узлов выполнялся по покрытию "
                 "температуры CPU (>= 80%). Эти узлы валидны для оценки CPU-моделей; для оценки GPU-моделей в "
                 "test_nodes используются остальные отложенные узлы.\n")
    L.append("## Границы дат (UTC)\n")
    L.append("| Файл | Период | Узлы |")
    L.append("|---|---|---|")
    L.append("| train.parquet | 1-18 апреля (до 2022-04-19 00:00) | train-узлы |")
    L.append("| val.parquet | 19-22 апреля (до 2022-04-23 00:00) | train-узлы |")
    L.append("| test_time.parquet | 23-30 апреля | train-узлы |")
    L.append("| test_nodes.parquet | 23-30 апреля | отложенные узлы |\n")
    L.append("Цель на t+1 мин в последней минуте каждого периода оставлена пустой, "
             "чтобы цели не переходили через границы дат.\n")
    L.append("## Размеры и валидные пары\n")
    L.append("| Файл | Строк | Узлов | Валидных пар CPU | Валидных пар GPU |")
    L.append("|---|---|---|---|---|")
    for n, df in files.items():
        vc = int((df["cpu_temp_c"].notna() & df["target_cpu_temp_c"].notna()).sum())
        vg = int((df["gpu_temp_c"].notna() & df["target_gpu_temp_c"].notna()).sum())
        L.append(f"| {n}.parquet | {len(df)} | {df['device_id'].nunique()} | {vc} | {vg} |")
    L.append("\nВалидная пара: есть и значение признака на t, и реальный замер цели на t+1 мин.\n")
    L.append("## Доля пропусков по столбцам, %\n")
    cols = [c for c in COLUMNS if c not in ("timestamp", "device_id", "source")]
    L.append("| Столбец | " + " | ".join(files) + " |")
    L.append("|---|" + "---|" * len(files))
    for c in cols:
        L.append(f"| {c} | " + " | ".join(f"{100 * files[n][c].isna().mean():.1f}" for n in files) + " |")
    L.append("\n## Примечания\n")
    L.append(f"- Мощность GPU: множитель {scale} ({how}).")
    L.append("- `stage`, `cpu_freq_mhz`, `cpu_throttle_cnt` пустые: в M100 соответствующих метрик нет "
             "(целочисленные пустые столбцы хранятся в типе `Int64`).")
    L.append("- `cpu_temp_c` / `cpu_temp_max_c` - среднее / максимум по ядрам обоих сокетов (ipmi_pub); "
             "`cpu_power_w` = p0_power + p1_power; GPU - только Gpu0_*.")
    L.append("- `mem_used_pct` = 100 * (1 - mem_free / mem_total); `cpu_util_pct` = 100 - cpu_idle.")
    L.append("- `gpu_clock_mhz` округлён до целого и сохранён в типе `Int64` (по требованиям unified_format.py v1.0).")
    L.append("- `gpu_throttle_reasons` - битовая маска причин троттлинга (`Int64`), за минуту взято побитовое ИЛИ; "
             "пропуски не заполняются вперёд.")
    L.append(f"- Пропуски в 9 mean-признаках заполнены ffill на {FFILL_LIMIT} мин; цели посчитаны до заполнения.")
    L.append("\n## Автоматические проверки\n")
    L.append("- Все пройдены." if not problems else "\n".join(f"- ПРОБЛЕМА: {p}" for p in problems))
    (OUT_UNI / "sample_composition.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    stream_if_needed()
    OUT_UNI.mkdir(exist_ok=True)

    wide = load_wide()
    full, coverage, gpu_coverage, scale, how = build_full(wide)
    train_nodes, held_nodes, n_eligible = choose_nodes(coverage)
    print(f"Узлов train/val/test_time: {len(train_nodes)}, отложенных: {len(held_nodes)}")

    files = {
        "train": to_unified(cut(full, train_nodes, "train")),
        "val": to_unified(cut(full, train_nodes, "val")),
        "test_time": to_unified(cut(full, train_nodes, "test")),
        "test_nodes": to_unified(cut(full, held_nodes, "test")),
    }
    problems = check_outputs(files, train_nodes, held_nodes)
    for name, df in files.items():
        df.to_parquet(OUT_UNI / f"{name}.parquet", index=False)
        print(f"{name}.parquet: {len(df)} строк, узлов {df['device_id'].nunique()}")
    write_report(files, train_nodes, held_nodes, n_eligible, coverage, gpu_coverage, scale, how, problems)
    (OUT_UNI / "nodes.json").write_text(json.dumps(
        {"train_val_test_time": sorted(train_nodes, key=int), "heldout": sorted(held_nodes, key=int)},
        ensure_ascii=False, indent=1))
    print("Проверки:", "все пройдены" if not problems else problems)
    print(f"Файлы в папке {OUT_UNI.resolve()}")


if __name__ == "__main__":
    main()
