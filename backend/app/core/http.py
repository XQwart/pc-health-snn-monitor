from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from .config import Config


def create_knp_http_client(
    config: Config,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=config.knp_base_url,
        timeout=httpx.Timeout(config.knp_timeout_s),
        trust_env=False,
        transport=transport,
    )
