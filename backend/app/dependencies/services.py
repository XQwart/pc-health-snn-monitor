from typing import Annotated

from fastapi import Depends, Request

from ..services.session_manager import SessionManager


def get_session(request: Request):
    return request.app.state.session


SessionManagerDep = Annotated[SessionManager, Depends(get_session)]
