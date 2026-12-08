from typing import Annotated

import httpx
from fastapi import Depends, Request


def get_client(request: Request):
    return request.app.state.knp_http_client


KnpHttpClientDep = Annotated[httpx.AsyncClient, Depends(get_client)]
