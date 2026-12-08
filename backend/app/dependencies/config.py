from typing import Annotated

from fastapi import Depends, Request

from ..core.config import Config


def get_settings(request: Request):
    return request.app.state.config


ConfigDep = Annotated[Config, Depends(get_settings)]
