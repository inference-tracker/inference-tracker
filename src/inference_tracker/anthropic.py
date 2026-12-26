"""Tracks calls made with the anthropic package, sync or async, wherever Claude runs: Anthropic's own API (Anthropic),
Amazon Bedrock (AnthropicBedrock, AnthropicBedrockMantle), Vertex AI (AnthropicVertex), Microsoft Foundry
(AnthropicFoundry), and Anthropic's API through AWS or Google Cloud (AnthropicAWS, AnthropicGoogleCloud).

After init() there is nothing to do: every client is tracked, wherever it's made, LangChain's and other libraries'
included. With init(attach=False), wrap the client:

    client = inference_tracker.anthropic.track(anthropic.Anthropic())

Every request a client sends goes through one method (its request()), so that is what is watched. Recorded, one
"call" each: messages.create, streamed or not, messages.stream(), messages.parse(), each step of a tool_runner(),
the beta versions, and the with_raw_response and with_streaming_response ones (when the app parses the answer).
Counting tokens, models and files aren't calls to a model and aren't recorded.

A batch (messages.batches) is recorded when the app reads its results: one "call" per message, with
service_tier "batch" (billed at half price), and the user, feature and run the batch was made with when the same process
reads it. Reading the results again adds nothing.

The tokens are counted as the bill counts them: input_tokens is all of the input, cached or not, with the parts
read from and written to the prompt cache (cached_input_tokens, cache_write_input_tokens; the hour-long cache's
writes apart as cache_write_1h_input_tokens, since they cost more), output_tokens, and web searches. Tokens a
server-side compaction used are added in: the answer reports them apart, and the bill doesn't. A model the
advisor tool asked is a "call" of its own, made by this one, since it's billed at its own price.

Settings that change the price: service tier, speed, the region the call was kept in, the thinking budget, and
where the call went (the key's hint, AWS region, Azure resource, Google project). The Node library records the same.
The call itself is never changed, and tracking never raises.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import logging
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import unquote, urlsplit

from . import _bypass, _client, _code, _http
from ._context import Context
from ._context import current as _current_context
from ._proxy import get, number, put
from ._record import Record, cancelled, code, error_message, error_name
from .openai import AZURE, VERTEX, _from_litellm, _given, key_hint

logger = logging.getLogger("inference_tracker")

ANTHROPIC = "anthropic"
BEDROCK = "aws.bedrock"

_MESSAGES = re.compile(r"/v1/messages$")
_BATCHES = re.compile(r"/v1/messages/batches$")
_BATCH = re.compile(r"/v1/messages/batches/(?P<id>[^/]+?)(?P<results>/results)?$")
_REQUEST_IDS = ("request-id", "x-request-id", "x-amzn-requestid", "apim-request-id")
# Batches this process made or looked up, by id: who they're for and when they ran. Beyond this many, the oldest is
# forgotten.
MAX_BATCHES = 1000

_TRACKED = "_inference_tracker_tracked"  # a client given to track()
_batches: OrderedDict[str, _Batch] = OrderedDict()
_batches_lock = threading.Lock()
# The headers of the last answer in this thread or task: Bedrock's request id is only there.
_headers: contextvars.ContextVar[Any] = contextvars.ContextVar("inference_tracker_anthropic_headers", default=None)


class _Batch:
    def __init__(self, context: Context | None = None, code: list[str] | None = None):
        self.context, self.code = context, code
        self.created_at: float | None = None
        self.ended_at: float | None = None


def track(client: Any) -> Any:
    """Tracks one anthropic client, for init(attach=False). Returns the same client."""
    try:
        attach()
        client.__dict__[_TRACKED] = True
    except Exception:
        logger.exception("inference_tracker: could not track an anthropic client")
    return client


def attach() -> None:
    """Watches every anthropic client's request(), once, on the classes."""
    from anthropic import _base_client

    for cls, is_async in ((_base_client.SyncAPIClient, False), (_base_client.AsyncAPIClient, True)):
        original = cls.__dict__["request"]
        if getattr(original, "_inference_tracker", False):
            continue
        tracked = _tracked_async(original) if is_async else _tracked(original)
        tracked._inference_tracker = True
        tracked.__wrapped__ = original
        cls.request = tracked


def _tracked(original: Callable[..., Any]) -> Callable[..., Any]:
    def request(self: Any, *args: Any, **kwargs: Any) -> Any:
        call = _start(self, args, kwargs)
        if call is None:
            return original(self, *args, **kwargs)
        try:
            answer = original(self, *args, **kwargs)
        except BaseException as e:
            call.failed(e)
            raise
        return call.answered(answer)

    return request


def _tracked_async(original: Callable[..., Any]) -> Callable[..., Any]:
    async def request(self: Any, *args: Any, **kwargs: Any) -> Any:
        call = _start(self, args, kwargs)
        if call is None:
            return await original(self, *args, **kwargs)
        try:
            answer = await original(self, *args, **kwargs)
        except BaseException as e:
            call.failed(e)
            raise
        return call.answered(answer)

    return request


def _start(client: Any, args: tuple, kwargs: dict[str, Any]) -> _Message | _BatchCall | None:
    """What this request is, None when it isn't one to record."""
    try:
        from . import _attach

        if not _client.active() or _bypass.on() or not (_attach.on() or client.__dict__.get(_TRACKED)):
            return None
        options = args[1] if len(args) > 1 else kwargs.get("options")
        method = str(get(options, "method") or "").lower()
        path = urlsplit(str(get(options, "url") or "")).path
        if method == "post" and _MESSAGES.search(path):
            if "litellm" in sys.modules and _from_litellm():
                return None  # LiteLLM's callback records its own
            _watch_headers(client)
            body = {}
            for part in (get(options, "json_data"), get(options, "extra_json")):  # extra_body is sent with the rest
                body.update(part if isinstance(part, dict) else {})
            return _Message(client, body, bool(kwargs.get("stream")))
        if method == "post" and _BATCHES.search(path):
            return _BatchCall(client, None, False)
        found = _BATCH.search(path)
        if method == "get" and found is not None:
            return _BatchCall(client, unquote(found["id"]), found["results"] is not None)
    except Exception:
        logger.exception("inference_tracker: could not start tracking an anthropic call")
    return None


def _watch_headers(client: Any) -> None:
    """Keeps the headers of the client's last answer (a hook on its HTTP session, added once)."""
    http = getattr(client, "_client", None)
    if http is None or getattr(http, _TRACKED, False):
        return

    def seen(response: Any) -> None:
        _headers.set(response.headers)

    async def seen_async(response: Any) -> None:
        _headers.set(response.headers)

    try:
        hooks = http.event_hooks
        hook = seen_async if hasattr(http, "aclose") else seen
        http.event_hooks = {**hooks, "response": [*hooks.get("response", []), hook]}
        setattr(http, _TRACKED, True)
    except Exception:
        logger.debug("inference_tracker: could not watch an anthropic client's answers", exc_info=True)


# --- one message ------------------------------------------------------------------------------------


class _Message:
    """One request to /v1/messages, from when it is sent to when its answer (or its stream) ends."""

    def __init__(self, client: Any, body: dict[str, Any], stream: bool):
        provider, place = _where(client)
        model = body.get("model")
        self.record = Record.new(
            provider,
            str(model) if _given(model) else None,
            started_at=time.time(),
            settings={**_settings(body), **place},
            input=_client.keep(lambda: _input(body)),
        )
        self.clock = time.monotonic()
        self.stream = stream or body.get("stream") is True
        self.done = False
        _headers.set(None)

    def answered(self, answer: Any) -> Any:
        """The answer on its way to the app: a message is recorded now, a stream when it ends, a raw answer when the
        app parses it."""
        try:
            if _is_raw(answer):
                return _look_through(answer, self._parsed, self.failed)
            return self._parsed(answer)
        except Exception:
            logger.exception("inference_tracker: could not record an anthropic call")
            return answer

    def _parsed(self, result: Any) -> Any:
        if self.done:
            return result
        if hasattr(result, "_iterator") and not isinstance(result, (dict, str)):
            return _read_through(result, _Stream(self))
        self.finish(result)
        return result

    def failed(self, error: BaseException) -> None:
        self.finish(None, error)

    def finish(self, message: Any, error: BaseException | None = None, failure: Any = None) -> None:
        """`failure`: the provider said the call failed inside a stream (its error event)."""
        if self.done:
            return
        self.done = True
        record = self.record
        try:
            record.duration_s = round(time.monotonic() - self.clock, 3)
            answered = get(error, "response", "headers") or _headers.get() or {}
            if error is not None:
                record.status = "cancelled" if cancelled(error) else "error"
                record.error_type = _error_type(error, answered)
                record.error_message = None if cancelled(error) else error_message(error)
            elif failure is not None:
                record.status = "error"
                record.error_type = code(get(failure, "error", "type")) or code(get(failure, "type")) or "error"
                record.error_message = error_message(get(failure, "error") or failure)
            else:
                record.status = "ok"
            _complete(record, message, answered)
            _client.record(record)
            _record_advisors(record, get(message, "usage"))
        except Exception:
            logger.exception("inference_tracker: could not record an anthropic call")


def _complete(record: Record, message: Any, headers: Any) -> None:
    """What the answer says: its id, model, usage, tier and region."""
    if record.provider == BEDROCK:  # the bill's id is AWS's, not the message's
        record.request_id = headers.get("x-amzn-requestid") or get(message, "id")
    else:
        found = get(message, "id")
        record.request_id = found or next((headers.get(h) for h in _REQUEST_IDS if headers.get(h)), None)
    if message is None:
        return
    answered = get(message, "model")
    # On Bedrock and Vertex the bill knows the model by the id it was sent to.
    if isinstance(answered, str) and answered and record.provider not in (BEDROCK, VERTEX):
        if record.model and answered != record.model:
            record.settings["requested_model"] = record.model
        record.model = answered
    usage = get(message, "usage")
    record.units = _units(usage)
    for name in ("service_tier", "inference_geo", "speed"):
        value = code(get(usage, name))
        if value is not None:
            record.settings[name] = value
    record.output = _client.keep(lambda: _output(message))


def _error_type(error: BaseException, headers: Any) -> str:
    """The name the answer gives the error ("rate_limit_error", AWS's "ThrottlingException"), else the exception's
    class."""
    aws = str(headers.get("x-amzn-errortype") or "").split(":")[0]
    return code(aws or None) or code(get(getattr(error, "body", None), "error", "type")) or error_name(error)


# --- streams and raw answers -------------------------------------------------------------------------


class _Stream:
    """A streamed message put back together from its events, as far as the record needs it."""

    def __init__(self, call: _Message):
        self.call = call
        self.message: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self.failure: Any = None

    def see(self, event: Any) -> None:
        kind = get(event, "type")
        if kind == "message_start":
            message = get(event, "message")
            self.message = {name: get(message, name) for name in ("id", "model", "role")}
            self.message["usage"] = _usage_dict(get(message, "usage"))
        elif kind == "message_delta":  # the usage here is the whole message's so far, and only what changed is given
            usage = _usage_dict(get(event, "usage"))
            changed = {k: v for k, v in usage.items() if v is not None}
            self.message["usage"] = {**self.message.get("usage", {}), **changed}
            self.message["stop_reason"] = get(event, "delta", "stop_reason")
        elif kind == "error":
            self.failure = event
        elif kind == "message_stop":
            self.end()
        elif _client.keeps_content():
            self._block(kind, event)

    def _block(self, kind: Any, event: Any) -> None:
        index = get(event, "index")
        if kind == "content_block_start":
            block = get(event, "content_block")
            self.blocks[index] = {**_as_dict(block), "_parts": []}
        elif kind == "content_block_delta" and index in self.blocks:
            delta = get(event, "delta")
            for name in ("text", "partial_json", "thinking"):
                part = get(delta, name)
                if isinstance(part, str):
                    self.blocks[index]["_parts"].append((name, part))

    def _content(self) -> list[dict[str, Any]]:
        out = []
        for _, block in sorted(self.blocks.items()):
            parts = block.pop("_parts", [])
            for name, field in (("text", "text"), ("thinking", "thinking"), ("partial_json", "input")):
                joined = "".join(p for n, p in parts if n == name)
                if joined:
                    block[field] = joined
            out.append(block)
        return out

    def end(self, error: BaseException | None = None) -> None:
        if self.call.done:
            return
        if self.blocks:
            self.message["content"] = self._content()
        failure = self.failure
        if error is not None and failure is None and not cancelled(error):
            # An error event reaches the app as an exception with the event as its body.
            body = getattr(error, "body", None)
            failure = body if get(body, "type") == "error" else None
        self.call.finish(self.message or None, None if failure is not None else error, failure)


def _read_through(stream: Any, watcher: _Stream) -> Any:
    """The same stream, each event looked at on its way to the app. One that can't be read this way is recorded now,
    without usage."""
    try:
        source = stream._iterator
        stream._iterator = _events_async(source, watcher) if hasattr(source, "__anext__") else _events(source, watcher)
    except Exception:
        logger.debug("inference_tracker: could not watch an anthropic stream; recorded without usage", exc_info=True)
        watcher.end()
    return stream


def _safely(watcher: Any, event: Any) -> None:
    try:
        watcher.see(event)
    except Exception:
        logger.debug("inference_tracker: could not read an anthropic stream event", exc_info=True)


def _events(source: Any, watcher: Any) -> Any:
    try:
        for event in source:
            _safely(watcher, event)
            yield event
    except GeneratorExit:
        raise  # closed early: recorded below with what was seen
    except BaseException as e:
        watcher.end(e)
        raise
    finally:
        watcher.end()


async def _events_async(source: Any, watcher: Any) -> Any:
    try:
        async for event in source:
            _safely(watcher, event)
            yield event
    except GeneratorExit:
        raise
    except BaseException as e:
        watcher.end(e)
        raise
    finally:
        watcher.end()


def _is_raw(answer: Any) -> bool:
    return hasattr(answer, "http_response") and callable(getattr(answer, "parse", None))


def _look_through(answer: Any, done: Callable[[Any], Any], failed: Callable[[BaseException], None]) -> Any:
    """The SDK's own answer object, with its parse() looked through: that is when the app reads the message."""
    original = answer.parse

    async def finish_async(pending: Any) -> Any:
        try:
            result = await pending
        except BaseException as e:
            failed(e)
            raise
        return done(result)

    def parse(*args: Any, **kwargs: Any) -> Any:
        try:
            result = original(*args, **kwargs)
        except BaseException as e:
            failed(e)
            raise
        return finish_async(result) if inspect.isawaitable(result) else done(result)

    answer.parse = parse
    return answer


# --- batches -----------------------------------------------------------------------------------------


class _BatchCall:
    """A request about a batch: making one or looking it up says who it's for and when it ran; reading its results
    records its messages."""

    def __init__(self, client: Any, batch_id: str | None, results: bool):
        self.batch_id, self.results = batch_id, results
        self.where = _where(client)
        self.context = _current_context()
        self.code = _code.functions() or None

    def failed(self, error: BaseException) -> None:
        return  # no message of it was read; a batch that couldn't be made isn't a call

    def answered(self, answer: Any) -> Any:
        try:
            if _is_raw(answer):
                return _look_through(answer, self._parsed, self.failed)
            return self._parsed(answer)
        except Exception:
            logger.exception("inference_tracker: could not track an anthropic batch")
            return answer

    def _parsed(self, result: Any) -> Any:
        if self.results:
            return self._reading(result)
        batch_id = get(result, "id")
        if isinstance(batch_id, str):
            batch = _batch(batch_id, self.context if self.batch_id is None else None, self.code)
            batch.created_at = _seconds(get(result, "created_at")) or batch.created_at
            batch.ended_at = _seconds(get(result, "ended_at")) or batch.ended_at
        return result

    def _reading(self, decoder: Any) -> Any:
        """The results are a file of lines, read one by one as the app goes through them."""
        reader = _Results(self)
        try:
            source = decoder._iterator
            read = _events_async if hasattr(source, "__anext__") else _events
            decoder._iterator = read(source, reader)
        except Exception:
            logger.warning("inference_tracker: could not read a batch's results; its messages aren't recorded")
        return decoder


class _Results:
    def __init__(self, call: _BatchCall):
        self.batch = _batch(call.batch_id or "", None, call.code)
        self.id = call.batch_id or ""
        self.context = self.batch.context or call.context
        self.provider, self.place = call.where

    def end(self, error: BaseException | None = None) -> None:
        return

    def see(self, line: Any) -> None:
        kind = get(line, "result", "type")
        name = get(line, "custom_id")
        message = get(line, "result", "message")
        record = Record.new(
            self.provider,
            None,
            **self.context.who(),
            code=self.batch.code,
            started_at=self.batch.created_at,
            settings=dict(self.place),
            status="ok" if kind == "succeeded" else "cancelled" if kind == "canceled" else "error",
        )
        # The same id however often the results are read: the server keeps the first.
        record.id = hashlib.sha256(f"anthropic-batch|{self.id}|{name}".encode()).hexdigest()[:32]
        if self.batch.created_at and self.batch.ended_at:
            record.duration_s = round(max(0.0, self.batch.ended_at - self.batch.created_at), 3)
        if kind == "succeeded":
            _complete(record, message, {})
        else:
            error = get(line, "result", "error")
            record.error_type = code(get(error, "error", "type")) or code(kind) or "error"
            record.error_message = error_message(get(error, "error", "message")) if error is not None else None
        record.settings["service_tier"] = "batch"
        _client.record(record)


def _batch(batch_id: str, context: Context | None, code: list[str] | None) -> _Batch:
    with _batches_lock:
        batch = _batches.get(batch_id)
        if batch is None:
            batch = _batches[batch_id] = _Batch(context, code)
            while len(_batches) > MAX_BATCHES:
                _batches.popitem(last=False)
        elif context is not None:
            batch.context, batch.code = context, code
        return batch


def _seconds(value: Any) -> float | None:
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return number(value)


# --- what a request and an answer say -----------------------------------------------------------------


def _where(client: Any) -> tuple[str, dict[str, str]]:
    """Whose bill the call is on, and where on it."""
    names = {c.__name__.removeprefix("Async") for c in type(client).__mro__}
    host = (urlsplit(str(getattr(client, "base_url", "") or "")).hostname or "").lower()
    place: dict[str, str] = {}
    if names & {"AnthropicBedrock", "AnthropicBedrockMantle"} or host.startswith("bedrock"):
        found = re.match(r"bedrock[\w-]*\.([a-z0-9-]+)\.", host)
        region = getattr(client, "aws_region", None) or (found[1] if found else None)
        return BEDROCK, {"aws_region": region} if isinstance(region, str) and region else {}
    if "AnthropicVertex" in names:
        for name, value in (("gcp_project", "project_id"), ("gcp_location", "region")):
            if isinstance(getattr(client, value, None), str):
                place[name] = getattr(client, value)
        return VERTEX, place
    if "AnthropicFoundry" in names or host.endswith((".azure.com", ".azure.anthropic.com")):
        return AZURE, {"azure_resource": host.split(".")[0]} if host else {}
    if "AnthropicAWS" in names:
        region = getattr(client, "aws_region", None)
        return ANTHROPIC, {"aws_region": region} if isinstance(region, str) and region else {}
    if "AnthropicGoogleCloud" in names:
        project = getattr(client, "project", None) or getattr(client, "_project", None)
        return ANTHROPIC, {"gcp_project": project} if isinstance(project, str) and project else {}
    hint = key_hint(getattr(client, "api_key", None)) or key_hint(getattr(client, "auth_token", None))
    return ANTHROPIC, {"key_hint": hint} if hint else {}


def _settings(body: dict[str, Any]) -> dict[str, Any]:
    settings = {k: body[k] for k in ("service_tier", "speed", "inference_geo") if _given(body.get(k))}
    budget = get(body.get("thinking"), "budget_tokens") if _given(body.get("thinking")) else None
    if budget is not None:
        settings["thinking_budget"] = budget
    return settings


def _usage_dict(usage: Any) -> dict[str, Any]:
    names = (
        "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "cache_creation",
        "server_tool_use", "service_tier", "inference_geo", "speed", "iterations",
    )  # fmt: skip
    return {name: get(usage, name) for name in names}


def _units(usage: Any) -> dict[str, float]:
    units = _tokens(usage)
    for step in get(usage, "iterations") or []:
        if get(step, "type") == "compaction":  # billed, and left out of the message's own totals
            for name, n in _tokens(step).items():
                units[name] = units.get(name, 0) + n
    for name in ("web_search_requests", "web_fetch_requests"):
        n = number(get(usage, "server_tool_use", name))
        if n:
            units[name] = n
    return units


def _tokens(usage: Any) -> dict[str, float]:
    """Anthropic's input_tokens leaves out what was read from or written to the cache; here it's all of the input."""
    units: dict[str, float] = {}
    read = number(get(usage, "cache_read_input_tokens")) or 0
    written = number(get(usage, "cache_creation_input_tokens")) or 0
    given = number(get(usage, "input_tokens"))
    if given is not None:
        units["input_tokens"] = given + read + written
    if read:
        units["cached_input_tokens"] = read
    if written:
        units["cache_write_input_tokens"] = written
    hour = number(get(usage, "cache_creation", "ephemeral_1h_input_tokens"))
    if hour:
        units["cache_write_1h_input_tokens"] = hour
    put(units, "output_tokens", get(usage, "output_tokens"))
    return units


def _record_advisors(asked_by: Record, usage: Any) -> None:
    """The advisor tool's model answers inside the same request and is billed at its own price: a call of its own."""
    for step in get(usage, "iterations") or []:
        model = get(step, "model")
        if get(step, "type") != "advisor_message" or not isinstance(model, str):
            continue
        _client.record(
            Record.new(
                asked_by.provider,
                model,
                **{**asked_by.who(), "parent_provider": asked_by.provider, "parent_request_id": asked_by.request_id},
                code=asked_by.code,
                status="ok",
                started_at=asked_by.started_at,
                units=_tokens(step),
                settings={**asked_by.settings, "advisor": True},
            )
        )


def _input(body: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in body.items() if k not in ("model", "stream") and _given(v)}


def _output(message: Any) -> Any:
    return {k: v for k in ("content", "stop_reason") if (v := get(message, k)) is not None}


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    return dump(mode="python", exclude_none=True) if callable(dump) else {}


# --- over plain HTTP ---------------------------------------------------------------------------------
#
# An app may call Anthropic's API without the anthropic package. Once init() has attached, a POST to
# api.anthropic.com/v1/messages from an httpx, requests or aiohttp session is recorded the same way. Requests the
# anthropic package sends (its X-Stainless-Lang header says so) and LiteLLM's are left to their own trackers. A streamed
# request is recorded without usage: its answer isn't read here.


def track_http(client: Any) -> Any:
    """Watches an HTTP session for calls to Anthropic's API made without the anthropic package. Only needed with
    init(attach=False)."""
    try:
        if not _http.watch(client, _HttpWatcher()):
            logger.warning("inference_tracker: can't watch a %s for anthropic calls", type(client).__name__)
    except Exception:
        logger.exception("inference_tracker: could not watch a client for anthropic calls")
    return client


class _HttpWatcher:
    name = "anthropic"

    def accepts(self, host: str) -> bool:
        return host == "api.anthropic.com"

    def wants_body(self, ex: _http.Exchange) -> bool:
        return self._is_call(ex) and not (get(ex.request_json(), "stream") is True and ex.ok)

    def seen(self, ex: _http.Exchange) -> None:
        if not self._is_call(ex):
            return
        record = self._record(ex)
        answer = ex.body if ex.ok and isinstance(ex.body, dict) else None
        record.status = "ok" if ex.ok else "error"
        if not ex.ok:
            record.error_type = code(get(ex.body, "error", "type")) or f"http_{ex.status}"
            record.error_message = _http.error_message(ex)
        _complete(record, answer, ex.headers)
        _client.record(record)
        _record_advisors(record, get(answer, "usage"))

    def failed(self, ex: _http.Exchange) -> None:
        if not self._is_call(ex):
            return
        record = self._record(ex)
        record.status = "cancelled" if cancelled(ex.error) else "error"
        record.error_type = _http.error_type(ex)
        record.error_message = None if cancelled(ex.error) else _http.error_message(ex)
        _client.record(record)

    def _record(self, ex: _http.Exchange) -> Record:
        body = ex.request_json()
        body = body if isinstance(body, dict) else {}
        hint = key_hint(ex.request_headers.get("x-api-key")) or key_hint(ex.request_headers.get("authorization"))
        model = body.get("model")
        return Record.new(
            ANTHROPIC,
            model if isinstance(model, str) else None,
            started_at=ex.started_at,
            duration_s=ex.duration_s,
            settings={**_settings(body), **({"key_hint": hint} if hint else {})},
            input=_client.keep(lambda: _input(body)),
        )

    def _is_call(self, ex: _http.Exchange) -> bool:
        return (
            ex.method == "POST"
            and _MESSAGES.search(ex.path) is not None
            and ex.request_headers.get("x-stainless-lang") is None
            and not ("litellm" in sys.modules and _from_litellm())
        )
