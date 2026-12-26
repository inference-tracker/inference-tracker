"""A run per request, and who it's for, in Django.

    MIDDLEWARE = [
        ...
        "django.contrib.auth.middleware.AuthenticationMiddleware",
        "inference_tracker.django.middleware",   # after the one that signs people in
    ]

Every tracked call a request makes gets the request's own run id and request.user's primary key, when someone is
signed in. The user is read when the first call is made, so a view that signs people in another way (Django REST
Framework's tokens) is covered. set_user() says it's someone else. A view names its feature with
@inference_tracker.context(feature="review-contract"); without one, its calls have none.

Sync and async views, and streamed answers, are covered. Without init(), or if anything here fails, requests go
through as if it weren't there.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from . import _client
from ._context import Request, _request


def middleware(get_response: Callable[..., Any]) -> Callable[..., Any]:
    from asgiref.sync import iscoroutinefunction, markcoroutinefunction  # Django brings it

    if iscoroutinefunction(get_response):

        async def handle_async(request: Any) -> Any:
            if not _client.active():
                return await get_response(request)
            asked = Request(lambda: _signed_in(request))
            token = _request.set(asked)
            try:
                return _streamed(await get_response(request), asked)
            finally:
                _request.reset(token)

        return markcoroutinefunction(handle_async)

    def handle(request: Any) -> Any:
        if not _client.active():
            return get_response(request)
        asked = Request(lambda: _signed_in(request))
        token = _request.set(asked)
        try:
            return _streamed(get_response(request), asked)
        finally:
            _request.reset(token)

    return handle


middleware.sync_capable = True  # type: ignore[attr-defined]
middleware.async_capable = True  # type: ignore[attr-defined]


def _signed_in(request: Any) -> Any:
    """request.user, already looked up or looked up now. In an async view it can only be read once something else
    has (request.auser(), or a decorator that checks sign-in): Django refuses the query there."""
    user = getattr(request, "_acached_user", None) or getattr(request, "_cached_user", None)
    user = user if user is not None else getattr(request, "user", None)
    if user is None or not user.is_authenticated:
        return None
    return str(user.pk)


def _streamed(response: Any, asked: Request) -> Any:
    """A streamed answer is made after the view returns: each piece in the request it belongs to."""
    if not getattr(response, "streaming", False) or getattr(response, "file_to_stream", None) is not None:
        return response  # a file: the server sends it itself
    try:
        content = response.streaming_content
        response.streaming_content = (
            pieces_async(content, asked) if hasattr(content, "__aiter__") else pieces(content, asked)
        )
    except Exception:
        pass
    return response


def pieces(content: Any, asked: Request) -> Iterator[Any]:
    source = iter(content)
    while True:
        token = _request.set(asked)
        try:
            piece = next(source)
        except StopIteration:
            return
        finally:
            _request.reset(token)
        yield piece


async def pieces_async(content: Any, asked: Request) -> AsyncIterator[Any]:
    source = content.__aiter__()
    try:
        while True:
            token = _request.set(asked)
            try:
                piece = await source.__anext__()
            except StopAsyncIteration:
                return
            finally:
                _request.reset(token)
            yield piece
    finally:
        close = getattr(source, "aclose", None)
        if close is not None:
            await close()
