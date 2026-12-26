"""A run per request, and who it's for, in FastAPI, Starlette and any other ASGI app.

    app.add_middleware(inference_tracker.asgi.Middleware)

Every tracked call a request makes gets the request's own run id and its user: request.user (Starlette's
AuthenticationMiddleware), request.state.user, or whoever set_user() says, called where sign-in is checked:

    async def signed_in(token: str = Depends(oauth2)):
        user = await check(token)
        inference_tracker.set_user(user.id, customer_id=user.organization_id)
        return user

A route names its feature; without one, its calls have none (a name is never made up from the address):

    @app.post("/contracts/{id}/review")
    @inference_tracker.context(feature="review-contract")
    async def review(id: str): ...

user=... reads the user another way: a function given the request, called when the first call is made.
What context(...) sets inside the request wins. Streamed answers, background tasks and websockets are covered.
Without init(), or if anything here fails, requests go through as if it weren't there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from . import _client
from ._context import Request, _request

logger = logging.getLogger("inference_tracker")


class Middleware:
    def __init__(self, app: Any, *, user: Callable[[Any], Any] | None = None):
        self.app, self.user = app, user

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if not _client.active() or scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        token = _request.set(Request(lambda: self.user(_connection(scope)) if self.user else _signed_in(scope)))
        try:
            await self.app(scope, receive, send)
        finally:
            _request.reset(token)


def _connection(scope: Any) -> Any:
    """What an app calls the request: Starlette's object when it's there, else the ASGI scope."""
    try:
        from starlette.requests import HTTPConnection
    except ImportError:
        return scope
    return HTTPConnection(scope)


def _signed_in(scope: Any) -> Any:
    from ._context import user_id_of

    state = scope.get("state")
    for user in (scope.get("user"), state.get("user") if isinstance(state, dict) else getattr(state, "user", None)):
        if (found := user_id_of(user)) is not None:
            return found
    return None
