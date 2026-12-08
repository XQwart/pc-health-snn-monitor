from __future__ import annotations

from typing import Annotated

import httpx
from fastapi import Depends
from fastapi.requests import HTTPConnection


def get_knp_http_client(conn: HTTPConnection) -> httpx.AsyncClient:
    return conn.app.state.knp_http_client


KnpHttpClientDep = Annotated[httpx.AsyncClient, Depends(get_knp_http_client)]
