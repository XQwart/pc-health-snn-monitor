from typing import Annotated

from fastapi import Depends

from ..repositories.event_repository import EventRepository
from .services import SessionManagerDep


def get_events(session: SessionManagerDep):
    return session.events


EventRepoDep = Annotated[EventRepository, Depends(get_events)]
