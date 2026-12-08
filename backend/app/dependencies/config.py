from __future__ import annotations

from typing import Annotated

from fastapi import Depends
from fastapi.requests import HTTPConnection

from ..core.config import Config


def get_app_config(conn: HTTPConnection) -> Config:
    return conn.app.state.config


ConfigDep = Annotated[Config, Depends(get_app_config)]
