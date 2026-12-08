from __future__ import annotations

from uuid import uuid4

from .constants import ID_HEX_LENGTH


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid4().hex[:ID_HEX_LENGTH]}"
