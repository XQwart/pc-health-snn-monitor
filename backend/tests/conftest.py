from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_config  # noqa: E402

from .support import FakeKnpService, open_test_app  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_config_cache() -> Iterator[None]:
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
async def async_client(tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    async with open_test_app(
        tmp_path,
        knp=FakeKnpService(online=False),
    ) as (_, client):
        yield client
