from datetime import datetime, timezone

from unified_format.unified_format import fmt_ts


def now():
    return fmt_ts(datetime.now(timezone.utc))


def envelope(kind, payload):
    return {"type": kind, "timestamp": now(), "payload": payload}
