"""Shared decoding, delimiter sniffing, numeric, unit, and timestamp parsing utilities."""
from __future__ import annotations

import csv
import datetime as dt
import math
import re
from collections import Counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MISSING_TOKENS = frozenset({
    "",
    "-",
    "--",
    "n/a",
    "[n/a]",
    "na",
    "nan",
    "null",
    "none",
    "not supported",
    "[not supported]",
    "err",
    "error",
})

# Common date+time patterns from HWiNFO, AIDA64, Glances, NVIDIA-SMI, Windows regional settings
COMBINED_DT_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%d.%m.%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%d-%m-%Y %H:%M:%S",
    "%Y.%m.%d %H:%M:%S",
    "%Y-%m-%d %I:%M:%S %p",
    "%m/%d/%Y %I:%M:%S %p",
    "%d.%m.%Y %I:%M:%S %p",
)

DATE_FORMATS: tuple[str, ...] = (
    "%d.%m.%Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%Y.%m.%d",
)

TIME_FORMATS: tuple[str, ...] = (
    "%H:%M:%S",
    "%I:%M:%S %p",
    "%H:%M",
)

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_BRACKET_UNIT_RE = re.compile(r"[\[(]\s*([^\]()]{1,16})\s*[\])]\s*$")
_FRAC_SEC_RE = re.compile(r"(\d{1,2}:\d{1,2}:\d{1,2})[.,](\d+)")
_TZ_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def resolve_timezone(tz_name: str) -> dt.tzinfo:
    """Resolve IANA timezone name ('Asia/Yekaterinburg', 'UTC') or fixed offset ('+05:00', 'UTC+5')."""
    raw = tz_name.strip()
    if raw.upper() in ("UTC", "Z", "GMT"):
        return dt.timezone.utc
    if raw.upper().startswith(("UTC+", "UTC-", "GMT+", "GMT-")):
        sign = 1 if raw[3] == "+" else -1
        rest = raw[4:]
        if ":" in rest:
            hh, mm = rest.split(":", 1)
            return dt.timezone(dt.timedelta(hours=sign * int(hh), minutes=sign * int(mm)))
        return dt.timezone(dt.timedelta(hours=sign * int(rest)))
    m = _TZ_OFFSET_RE.match(raw)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        return dt.timezone(dt.timedelta(hours=sign * int(m.group(2)), minutes=sign * int(m.group(3))))
    try:
        return ZoneInfo(raw)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Неизвестный часовой пояс '{tz_name}'. Используйте IANA (например Asia/Yekaterinburg, Europe/Moscow, UTC) или смещение (+05:00)."
        ) from exc


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decode raw bytes trying UTF-8-SIG, UTF-8, CP1251, and CP1252."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    # Distinguish CP1251 (Russian Windows logs) vs CP1252 (Western Windows HWiNFO with °C = 0xB0)
    # In CP1251, Cyrillic letters live in 0xC0..0xFF; in CP1252, degree sign '°' is 0xB0 and accented chars are rare in logs
    high_bytes = [b for b in raw[:65536] if b >= 0x80]
    cyrillic_like = sum(1 for b in high_bytes if 0xC0 <= b <= 0xFF)
    degree_like = sum(1 for b in high_bytes if b == 0xB0)
    if cyrillic_like >= 6 and cyrillic_like > degree_like * 2:
        return raw.decode("cp1251", errors="replace"), "cp1251"
    return raw.decode("cp1252", errors="replace"), "cp1252"


def detect_delimiter(lines: list[str]) -> str:
    """Detect CSV delimiter among ',', ';', '\\t' using header + early data lines."""
    non_empty = [ln for ln in lines[:40] if ln.strip()]
    if not non_empty:
        return ","
    candidates = (",", ";", "\t")
    best_delim = ","
    best_score = -1.0
    for delim in candidates:
        counts = []
        for ln in non_empty[:25]:
            try:
                parsed = next(csv.reader([ln], delimiter=delim))
                if len(parsed) > 1:
                    counts.append(len(parsed))
            except csv.Error:
                continue
        if not counts:
            continue
        # Favor delimiters producing consistent multi-column rows (ignoring single-column preamble lines)
        mode_count, mode_freq = Counter(counts).most_common(1)[0]
        score = mode_freq * 10 + min(mode_count, 50) * 0.2
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def extract_unit_from_header(header: str) -> str | None:
    m = _BRACKET_UNIT_RE.search(header.strip())
    return m.group(1).strip() if m else None


def parse_number(raw: str | None, *, strip_inline_unit: bool = True) -> tuple[float | None, str | None]:
    """Parse numeric string with optional decimal comma and optional trailing unit.

    Returns ``(value, inline_unit)``. Returns ``(None, None)`` for empty / missing tokens.
    Raises ``ValueError`` for unparseable garbage tokens.
    """
    if raw is None:
        return None, None
    s = raw.strip()
    if s.lower() in MISSING_TOKENS:
        return None, None
    # Handle boolean thermal throttling values from HWiNFO ("Yes"/"No", "Да"/"Нет")
    low = s.lower()
    if low in ("yes", "true", "да", "active"):
        return 1.0, None
    if low in ("no", "false", "нет", "not active"):
        return 0.0, None

    # Handle hex bitmasks such as 0x0000000000000001
    if low.startswith("0x"):
        return float(int(low, 16)), None

    m = _NUM_RE.match(s)
    if not m:
        raise ValueError(f"нечисловое значение: {raw!r}")
    num_part = m.group(0)
    tail = s[m.end():].strip()
    if tail and not strip_inline_unit:
        raise ValueError(f"неожиданный суффикс в числе: {raw!r}")
    # Convert decimal comma to dot (only if dot is absent)
    if "," in num_part and "." not in num_part:
        num_part = num_part.replace(",", ".")
    val = float(num_part)
    if math.isnan(val) or math.isinf(val):
        return None, None
    return val, (tail or None)


def normalize_unit(value: float, unit_hint: str | None, target_unit: str) -> tuple[float, str | None]:
    """Convert value from detected unit to Unified Format target unit.

    Returns ``(converted_value, description_of_conversion_or_None)``.
    """
    if not unit_hint:
        return value, None
    u = unit_hint.strip().lower().replace("°", "").replace("deg", "")
    if target_unit == "°C":
        if u in ("f", "fahrenheit"):
            return (value - 32.0) * 5.0 / 9.0, "°F -> °C"
        if u in ("k", "kelvin"):
            return value - 273.15, "K -> °C"
        return value, None
    if target_unit == "Вт":
        if u == "mw":
            return value / 1000.0, "mW -> W"
        if u == "kw":
            return value * 1000.0, "kW -> W"
        return value, None
    if target_unit == "МГц":
        if u == "ghz":
            return value * 1000.0, "GHz -> MHz"
        if u == "khz":
            return value / 1000.0, "kHz -> MHz"
        if u == "hz":
            return value / 1_000_000.0, "Hz -> MHz"
        return value, None
    return value, None


def _strip_fractional_seconds(s: str) -> str:
    return _FRAC_SEC_RE.sub(r"\1", s)


def parse_timestamp_to_utc(
    *,
    combined: str | None = None,
    date_part: str | None = None,
    time_part: str | None = None,
    tz: dt.tzinfo = dt.timezone.utc,
) -> dt.datetime:
    """Parse local or UTC timestamp string(s) into a UTC datetime floored to whole seconds."""
    if combined is not None:
        raw = combined.strip()
        if not raw:
            raise ValueError("пустая метка времени")
        # Try ISO-8601 directly first (supports explicit Z or +HH:MM offsets)
        iso_candidate = raw.replace("/", "-")
        if iso_candidate.endswith("Z"):
            iso_candidate = iso_candidate[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(iso_candidate)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=tz)
            return parsed.astimezone(dt.timezone.utc).replace(microsecond=0)
        except ValueError:
            pass

        cleaned = _strip_fractional_seconds(raw)
        for fmt in COMBINED_DT_FORMATS:
            try:
                parsed = dt.datetime.strptime(cleaned, fmt).replace(tzinfo=tz)
                return parsed.astimezone(dt.timezone.utc).replace(microsecond=0)
            except ValueError:
                continue
        raise ValueError(f"не удалось разобрать дату и время: {raw!r}")

    d_raw = (date_part or "").strip()
    t_raw = _strip_fractional_seconds((time_part or "").strip())
    if not d_raw or not t_raw:
        raise ValueError(f"неполные дата/время: date={date_part!r}, time={time_part!r}")

    parsed_date: dt.date | None = None
    for dfmt in DATE_FORMATS:
        try:
            parsed_date = dt.datetime.strptime(d_raw, dfmt).date()
            break
        except ValueError:
            continue
    if parsed_date is None:
        raise ValueError(f"не удалось разобрать дату: {d_raw!r}")

    parsed_time: dt.time | None = None
    for tfmt in TIME_FORMATS:
        try:
            parsed_time = dt.datetime.strptime(t_raw, tfmt).time()
            break
        except ValueError:
            continue
    if parsed_time is None:
        raise ValueError(f"не удалось разобрать время: {t_raw!r}")

    local_dt = dt.datetime.combine(parsed_date, parsed_time, tzinfo=tz)
    return local_dt.astimezone(dt.timezone.utc).replace(microsecond=0)


def infer_step_seconds(timestamps: list[dt.datetime]) -> int:
    """Infer sampling step in seconds compatible with unified_format.py detect_step."""
    if len(timestamps) < 2:
        return 1
    diffs = [
        int(round((b - a).total_seconds()))
        for a, b in zip(timestamps[:200], timestamps[1:201])
        if b > a
    ]
    if not diffs:
        return 1
    # Use the most common positive interval; unified_format.py expects integer step_s
    return Counter(diffs).most_common(1)[0][0]
