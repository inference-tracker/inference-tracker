"""Sees the answers an HTTP client gets, without changing them: for apps that call a provider over plain HTTP.

    _http.watch(session, watcher)   # an httpx.Client, httpx.AsyncClient, requests.Session or aiohttp.ClientSession

The watcher's hooks are added to the session itself (httpx's event_hooks, requests' hooks), so the app keeps
its own session object, of its own type, and every request made with it is seen: including those made by
code the app doesn't own that uses the same session. A request to a host the watcher doesn't accept is left
alone: nothing is read, timed or kept.

The body of an answer is read only when the watcher asks for it (wants_body), the way httpx and requests let
a hook read it: what the app reads afterwards is the same bytes. An error while reading is the call's own
(the connection broke) and reaches the app as it would have; an error in the watcher is logged, never raised.

A request that gets no answer at all (a timeout, a refused connection, the app cancelling it) raises in the
session's send(), which no hook sees: send() is wrapped on the session object itself, so the watcher's
failed() hears of it, and the error is raised as it was.

aiohttp has no hooks that can be added to a session once it's made: its ClientSession's request method is
wrapped once, on the class, and does nothing for a session no watcher was given. A watched session's answer
body is read (when the watcher asks) the way aiohttp keeps it, so the app's own read() / json() gives the same
bytes.

Without an active client (init() not called, or without a key) the hooks return at once: nothing is read.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import logging
import threading
import time
import weakref
from collections.abc import Mapping
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

from . import _bypass, _client
from ._record import error_message as _error_message
from ._record import error_name

logger = logging.getLogger("inference_tracker")


class Exchange:
    """One request and the answer to it, as a hook sees them. For a request that got no answer (see failed()),
    `response` is None: status 0, no headers, and `error` the exception."""

    def __init__(
        self,
        request: Any,
        response: Any,
        url: str,
        started: tuple[float, float],
        elapsed: float,
        error: BaseException | None = None,
    ):
        parts = urlsplit(url)
        self.method = str(request.method).upper()
        self.host = (parts.hostname or "").lower()
        self.path = parts.path
        self.query = parse_qs(parts.query)
        self.request_headers: Mapping[str, str] = request.headers  # case-insensitive in httpx and requests
        self.status: int = response.status_code if response is not None else 0
        self.headers: Mapping[str, str] = response.headers if response is not None else {}
        self.started_at, self.clock = started  # unix seconds and time.monotonic() when the request was sent
        self.duration_s = round(elapsed, 3)  # until the answer's headers came (or the error)
        self.body: Any = None  # the answer's JSON, when the watcher asked for it
        self.text: str | None = None  # a failed answer's body when it isn't JSON (for its error message)
        self.error = error  # why there is no answer
        self._request = request

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def request_json(self) -> Any:
        """The request's JSON body, None when it has none (or isn't at hand, like a streamed upload)."""
        try:
            content = getattr(self._request, "content", None)  # httpx
            if content is None:
                content = getattr(self._request, "body", None)  # requests
            return json.loads(content) if isinstance(content, (bytes, str)) and content else None
        except Exception:
            return None


class Watcher(Protocol):
    name: str  # one watcher of each name per session: watching twice adds nothing

    def accepts(self, host: str) -> bool: ...

    def wants_body(self, exchange: Exchange) -> bool: ...

    def seen(self, exchange: Exchange) -> None: ...

    def failed(self, exchange: Exchange) -> None: ...  # the request raised: exchange.error, no answer


def watch(session: Any, watcher: Watcher) -> bool:
    """Adds the watcher's hooks to the session. False when it isn't a session this knows how to watch."""
    try:
        if _is_aiohttp(session):
            return _watch_aiohttp(session, watcher)
        if isinstance(getattr(session, "event_hooks", None), Mapping):
            watched = _watch_httpx(session, watcher)
        elif isinstance(getattr(session, "hooks", None), dict) and hasattr(session, "mount"):
            watched = _watch_requests(session, watcher)
        else:
            return False
        _watch_failures(session, watcher)
        return watched
    except Exception:
        logger.exception("inference_tracker: could not watch an HTTP client")
    return False


_FAILURE_WATCHERS = "_inference_tracker_failure_watchers"
# Inside a watched send(): requests sends each redirect with send() again, and only the outer one reports.
_sending: contextvars.ContextVar[bool] = contextvars.ContextVar("inference_tracker_sending", default=False)


def _watch_failures(session: Any, watcher: Watcher) -> None:
    """Wraps the session's send() (once, for every watcher of the session) to see requests that raise."""
    watchers: list[Watcher] | None = getattr(session, _FAILURE_WATCHERS, None)
    if watchers is not None:
        if all(w.name != watcher.name for w in watchers):
            watchers.append(watcher)
        return
    watchers = [watcher]
    send = session.send
    is_async = inspect.iscoroutinefunction(send)

    def failed(request: Any, started: tuple[float, float], error: BaseException) -> None:
        try:
            if not _client.active() or _bypass.on():
                return
            url = str(request.url)
            host = (urlsplit(url).hostname or "").lower()
            for w in list(watchers):
                if w.accepts(host):
                    ex = Exchange(request, None, url, started, time.monotonic() - started[1], error)
                    try:
                        w.failed(ex)
                    except Exception:
                        logger.exception("inference_tracker: tracking a failed HTTP call failed")
        except Exception:
            logger.exception("inference_tracker: could not read a failed HTTP request")

    if is_async:

        async def send_async(request: Any, *args: Any, **kwargs: Any) -> Any:
            started = (time.time(), time.monotonic())
            token = _sending.set(True)
            try:
                return await send(request, *args, **kwargs)
            except BaseException as e:
                if token.old_value is not True:
                    failed(request, started, e)
                raise
            finally:
                _sending.reset(token)

        session.send = send_async
    else:

        def send_sync(request: Any, *args: Any, **kwargs: Any) -> Any:
            started = (time.time(), time.monotonic())
            token = _sending.set(True)
            try:
                return send(request, *args, **kwargs)
            except BaseException as e:
                if token.old_value is not True:
                    failed(request, started, e)
                raise
            finally:
                _sending.reset(token)

        session.send = send_sync
    setattr(session, _FAILURE_WATCHERS, watchers)


def error_type(ex: Exchange) -> str | None:
    """A failed request's error type: the exception's class name. None for an answered one."""
    return error_name(ex.error) if ex.error is not None else None


def error_message(ex: Exchange) -> str | None:
    """Why a request failed, in words: from the exception when it got no answer, else from the answer's body
    (when the watcher read it). None for an answer that says nothing."""
    if ex.error is not None:
        return _error_message(ex.error)
    return None if ex.ok else _error_message(ex.body) or _error_message(ex.text)


# Which watched session reports a request, per watcher: the first one it goes through. A session can send through
# a transport with a session of its own inside (fal_client's retries on a backup domain that way), and the
# request then passes both; the inner one stays quiet, or a call would be recorded twice.
_owners: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()
_owners_lock = threading.Lock()


def _claim(request: Any, name: str, owner: int) -> bool:
    """Whether this session (owner) reports the request for the watcher of that name: True for the first."""
    with _owners_lock:
        owners = _owners.setdefault(request, {})
        return owners.setdefault(name, owner) == owner


def _watch_httpx(session: Any, watcher: Watcher) -> bool:
    hooks = session.event_hooks
    if any(getattr(h, "_inference_tracker", None) == watcher.name for h in hooks.get("response", [])):
        return True
    is_async = hasattr(session, "aclose")  # httpx.AsyncClient
    sent: weakref.WeakKeyDictionary[Any, tuple[float, float]] = weakref.WeakKeyDictionary()
    lock = threading.Lock()

    def on_request(request: Any) -> None:
        try:
            if _client.active() and not _bypass.on() and watcher.accepts((request.url.host or "").lower()):
                if not _claim(request, watcher.name, id(sent)):
                    return
                with lock:
                    sent[request] = (time.time(), time.monotonic())
        except Exception:
            logger.exception("inference_tracker: could not time an HTTP request")

    def exchange(response: Any) -> tuple[Exchange | None, bool]:
        """The exchange, and whether the watcher wants the answer's body."""
        try:
            request = response.request
            if not _client.active() or _bypass.on() or not watcher.accepts((request.url.host or "").lower()):
                return None, False
            with lock:
                started = sent.pop(request, None)
            if started is None and not _claim(request, watcher.name, id(sent)):
                return None, False  # reported by the session this one sent it through
            now = time.monotonic()
            started = started or (time.time(), now)
            ex = Exchange(request, response, str(request.url), started, now - started[1])
            return ex, watcher.wants_body(ex)
        except Exception:
            logger.exception("inference_tracker: could not read an HTTP answer")
            return None, False

    def on_response(response: Any) -> None:
        ex, wanted = exchange(response)
        if ex is not None:
            if wanted:
                response.read()
                _read(ex, response.content)
            _seen(watcher, ex)

    async def on_request_async(request: Any) -> None:
        on_request(request)

    async def on_response_async(response: Any) -> None:
        ex, wanted = exchange(response)
        if ex is not None:
            if wanted:
                await response.aread()
                _read(ex, response.content)
            _seen(watcher, ex)

    request_hook, response_hook = (on_request_async, on_response_async) if is_async else (on_request, on_response)
    response_hook._inference_tracker = watcher.name  # type: ignore[attr-defined]
    session.event_hooks = {
        **hooks,
        "request": [*hooks.get("request", []), request_hook],
        "response": [*hooks.get("response", []), response_hook],
    }
    return True


def _watch_requests(session: Any, watcher: Watcher) -> bool:
    hooks = session.hooks.setdefault("response", [])
    if not isinstance(hooks, list):  # requests allows a single callable here
        hooks = session.hooks["response"] = [hooks]
    if any(getattr(h, "_inference_tracker", None) == watcher.name for h in hooks):
        return True

    def on_response(response: Any, *args: Any, **kwargs: Any) -> None:
        try:
            request = response.request
            if (
                not _client.active()
                or _bypass.on()
                or not watcher.accepts((urlsplit(request.url).hostname or "").lower())
            ):
                return None
            elapsed = response.elapsed.total_seconds()  # requests times until the headers came
            ex = Exchange(request, response, request.url, (time.time() - elapsed, time.monotonic() - elapsed), elapsed)
            wanted = watcher.wants_body(ex)
        except Exception:
            logger.exception("inference_tracker: could not read an HTTP answer")
            return None
        if wanted:
            _read(ex, response.content)
        _seen(watcher, ex)
        return None  # a hook that returns something replaces the response

    on_response._inference_tracker = watcher.name  # type: ignore[attr-defined]
    hooks.append(on_response)
    return True


def _seen(watcher: Watcher, ex: Exchange) -> None:
    try:
        watcher.seen(ex)
    except Exception:
        logger.exception("inference_tracker: tracking an HTTP call failed")


def _read(ex: Exchange, content: Any) -> None:
    ex.body = _json(content)
    if ex.body is None and not ex.ok and content:
        try:
            ex.text = (content.decode("utf-8", "replace") if isinstance(content, bytes) else str(content))[:2000]
        except Exception:
            pass


def _json(content: Any) -> Any:
    try:
        return json.loads(content) if content else None
    except Exception:
        return None


def header_number(headers: Mapping[str, str], name: str) -> float | None:
    try:
        value = headers.get(name)
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# --- aiohttp ------------------------------------------------------------------------------------------------

_AIOHTTP_WATCHERS = "_inference_tracker_watchers"
# Called with a session on its first request, before it's watched (the tracking attached at init() gives it
# every watcher there). None when nothing is attached.
aiohttp_first_use: Any = None


def _is_aiohttp(session: Any) -> bool:
    return any(c.__module__.startswith("aiohttp") and c.__name__ == "ClientSession" for c in type(session).__mro__)


def _watch_aiohttp(session: Any, watcher: Watcher) -> bool:
    _patch_aiohttp(type(session))
    watchers = session.__dict__.setdefault(_AIOHTTP_WATCHERS, [])  # not setattr: aiohttp warns on new attributes
    if all(w.name != watcher.name for w in watchers):
        watchers.append(watcher)
    return True


class _AioRequest:
    """What an Exchange reads of an aiohttp request: its method, headers and JSON or bytes body."""

    def __init__(self, method: str, headers: Mapping[str, str], content: Any):
        self.method = method
        self.headers = headers
        self.content = content


class _Headers(dict):
    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(str(key).lower(), default)


def _aio_request(session: Any, method: str, url: str, kwargs: dict[str, Any]) -> _AioRequest:
    headers = _Headers()
    for source in (getattr(session, "headers", None), kwargs.get("headers")):
        try:
            for k, v in (source or {}).items():
                headers[str(k).lower()] = str(v)
        except Exception:
            pass
    content = kwargs.get("data")
    if kwargs.get("json") is not None:
        try:
            content = json.dumps(kwargs["json"])
        except Exception:
            content = None
    return _AioRequest(str(method).upper(), headers, content if isinstance(content, (bytes, str)) else None)


class _AioResponse:
    def __init__(self, response: Any):
        self.status_code = response.status
        self.headers = response.headers


def _patch_aiohttp(cls: type) -> None:
    import aiohttp

    base = aiohttp.ClientSession
    original = base.__dict__.get("_request")
    if original is None or getattr(original, "_inference_tracker", False):
        return

    async def _request(self: Any, method: str, str_or_url: Any, *args: Any, **kwargs: Any) -> Any:
        watchers = None
        try:
            if _client.active() and not _bypass.on():
                if aiohttp_first_use is not None and _AIOHTTP_WATCHERS not in self.__dict__:
                    aiohttp_first_use(self)
                listed = self.__dict__.get(_AIOHTTP_WATCHERS)
                if listed:
                    url = str(str_or_url)
                    host = (urlsplit(url).hostname or "").lower()
                    watchers = [w for w in listed if w.accepts(host)] or None
        except Exception:
            logger.exception("inference_tracker: could not look at an aiohttp request")
        if watchers is None:
            return await original(self, method, str_or_url, *args, **kwargs)
        started = (time.time(), time.monotonic())
        request = None
        try:
            request = _aio_request(self, method, url, kwargs)
        except Exception:
            logger.exception("inference_tracker: could not read an aiohttp request")
        try:
            response = await original(self, method, str_or_url, *args, **kwargs)
        except BaseException as e:
            if request is not None:
                for w in watchers:
                    try:
                        w.failed(Exchange(request, None, url, started, time.monotonic() - started[1], e))
                    except Exception:
                        logger.exception("inference_tracker: tracking a failed HTTP call failed")
            raise
        if request is None:
            return response
        for w in watchers:
            try:
                ex = Exchange(
                    request, _AioResponse(response), str(response.url), started, time.monotonic() - started[1]
                )
                wanted = w.wants_body(ex)
            except Exception:
                logger.exception("inference_tracker: could not read an HTTP answer")
                continue
            if wanted:
                _read(ex, await response.read())  # kept by aiohttp: the app's own read gets the same bytes
            _seen(w, ex)
        return response

    _request._inference_tracker = True  # type: ignore[attr-defined]
    _request.__wrapped__ = original  # type: ignore[attr-defined]
    base._request = _request  # type: ignore[method-assign]
