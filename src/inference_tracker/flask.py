"""A run per request, and who it's for, in Flask.

    inference_tracker.flask.track(app)

Every tracked call a request makes gets the request's own run id and its user: Flask-Login's current_user, or
g.user, or whoever set_user() says, called where sign-in is checked. user=... reads it another way: a function,
called when the first call is made (inside the request, so session and g work):

    inference_tracker.flask.track(app, user=lambda: session.get("user_id"))

A view names its feature with @inference_tracker.context(feature="review-contract") under its route; without one, its
calls have none. Streamed answers are covered. Without init(), or if anything here fails, requests go through as if it
weren't there.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from . import _client
from ._context import Request, _request
from .django import pieces


def track(app: Any, *, user: Callable[[], Any] | None = None) -> Any:
    """Returns the same app."""
    handle = app.wsgi_app

    def wsgi_app(environ: Any, start_response: Any) -> Any:
        if not _client.active():
            return handle(environ, start_response)
        asked = Request(user or _signed_in)
        token = _request.set(asked)
        try:
            body = handle(environ, start_response)
        finally:
            _request.reset(token)
        # Werkzeug's own iterator makes the answer as it's sent. Anything else (a file) is the server's to send.
        return _Body(body, asked) if type(body).__name__ == "ClosingIterator" else body

    app.wsgi_app = wsgi_app
    return app


class _Body:
    """The answer's pieces, each made in the request it belongs to; closed as the server closes it."""

    def __init__(self, body: Any, asked: Request):
        self._body, self._pieces = body, pieces(body, asked)

    def __iter__(self) -> Any:
        return self._pieces

    def close(self) -> None:
        self._body.close()


def _signed_in() -> Any:
    from flask import g, has_request_context

    if not has_request_context():
        return None
    login = sys.modules.get("flask_login")
    if login is not None:
        who = login.current_user
        if who is not None and who.is_authenticated:
            return who.get_id()
    return g.get("user")
