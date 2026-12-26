"""Tracks calls made with the openai package, sync or async: OpenAI's own API, Azure (AzureOpenAI, or
OpenAI with an Azure base_url, as Azure AI Foundry suggests), and Vertex AI's OpenAI-compatible endpoint
(an OpenAI client whose base_url is https://aiplatform.googleapis.com/v1beta1/projects/<p>/locations/<l>/
endpoints/openapi, or the same on a regional <region>-aiplatform.googleapis.com host), and a RunPod serverless
endpoint's OpenAI-compatible route (base_url https://api.runpod.ai/v2/<endpoint id>/openai/v1: provider "runpod",
the model as sent, the endpoint id in the settings as runpod_endpoint).

    from openai import OpenAI
    import inference_tracker

    client = inference_tracker.openai.track(OpenAI(base_url=..., api_key=...))
    response = client.responses.parse(model="gpt-5.4-mini", input=..., text_format=...)

Tracked, one "call" record each (the whole call is seen here): responses.create / parse,
chat.completions.create / parse (and beta.chat.completions.parse), embeddings.create, moderations.create,
images.generate / edit, and a raw client.post(): to an images route ("/images/generations", "/images/edits")
on any client, and to any inference route on an Azure client, which is how Azure AI Foundry's other models are
called, each at its own route (FLUX.2-pro at "/flux-2-pro", for example). Such an answer is read by its shape:
image data is read as images, anything else as a response. The
with_raw_response and with_streaming_response versions of responses, chat.completions, embeddings and
moderations .create are tracked too, when the app parses the answer (response.parse()), which is how the
OpenAI Agents SDK streams. A copy of the client (with_options, copy) is tracked like the client.
Calls made over plain HTTP, without the openai package, are recorded too (see the end of this
file). Everything else passes through unchanged. The call itself is never changed, and tracking never raises: a
problem in it is logged and the call goes on.

When the app stops waiting (its task is cancelled, or a timeout around the call runs out), the call is recorded
with status "cancelled" (error_type the exception's class name): the provider may still have answered, and billed.

Streamed calls (stream=True) are recorded when the stream ends, with the usage its last chunk or event
reports. A Responses stream always reports it. A chat completions stream reports it only when the app
asked for stream_options={"include_usage": True}; it isn't added here, because it adds a chunk the app
would then receive, and some OpenAI-compatible servers refuse it. Without it the call is recorded without
usage.

A parse call whose answer doesn't fit the format the app asked for raises after the provider has answered
and billed. So parse calls go through the SDK's own with_raw_response, and the answer is parsed here, the
same way the SDK does it: when parsing fails, the record still gets the usage the answer reports, and the
app gets the same error as before.

On the record: the model the response names (the one billed; the requested name, an Azure deployment for
example, goes in settings when it differs), the response id (the x-request-id header when the answer has
no id, as with embeddings), the usage the response reports (tokens by kind, images), and settings that
change the price (reasoning effort, service tier, image size, quality, count). Never prompts, images or
outputs. For Azure, settings also hold the resource the call went to (the first part of its host name),
which is how its bill is split. For Vertex, they hold the project and location, the model is named as
Vertex names it (without the "google/" prefix), and the tokens are named as the google wrapper names them
(input_text_tokens, output_text_tokens, thinking_tokens...), so Vertex's bill is split the same way. For
OpenAI's own API, they hold key_hint: the first 8 and last 4 characters of the API key, which OpenAI's own
key list shows too. OpenAI bills by key, and a call names no key, so this is how a call is matched to the
key that paid for it. Never the key itself.
"""

from __future__ import annotations

import inspect
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from . import _client
from ._proxy import Path, Proxy, get, number, put
from ._record import Record, cancelled, code, error_message, error_name

logger = logging.getLogger("inference_tracker")

OPENAI = "openai"
AZURE = "azure.ai.openai"
VERTEX = "gcp.vertex_ai"  # the same name google.py uses: one bill, one provider
RUNPOD = "runpod"  # a RunPod serverless endpoint's OpenAI-compatible route (vLLM workers)
RUNPOD_HOST = "api.runpod.ai"
_RUNPOD_ROUTE = re.compile(r"^/v2/(?P<endpoint>[^/]+)/openai(?P<rest>/.*)?$")

# Calls that also have with_raw_response / with_streaming_response versions tracked here.
_CREATES = (
    ("responses", "create"),
    ("chat", "completions", "create"),
    ("embeddings", "create"),
    ("moderations", "create"),
)
RAW = ("with_raw_response", "with_streaming_response")
PATHS = frozenset(
    {
        *_CREATES,
        ("responses", "parse"),
        ("chat", "completions", "parse"),
        ("beta", "chat", "completions", "parse"),
        ("images", "generate"),
        ("images", "edit"),
        ("post",),  # only a raw call to an images route, see _images_post
        ("with_options",),  # a copy of the client, tracked too
        ("copy",),
    }
    | {c[:-1] + (raw, c[-1]) for c in _CREATES for raw in RAW}
)
# Request arguments copied onto the record because they change the price.
SETTINGS = ("service_tier", "size", "quality", "n", "background", "output_format", "input_fidelity")
# Content parts that aren't text. A Vertex call without any has only text tokens in; see _as_vertex.
_MEDIA = {"image_url", "input_image", "input_audio", "input_file", "file", "image", "audio", "video_url"}


@dataclass
class _Where:
    provider: str
    place: dict[str, str] = field(default_factory=dict)  # azure_resource; gcp_project and gcp_location; or key_hint


@dataclass
class _Call:
    record: Record
    clock: float
    text_in: bool = True  # no image, audio or file in the request (only looked at for Vertex)
    text_out: bool = True  # no output modality other than text was asked for (only looked at for Vertex)


def track(client: Any) -> Any:
    """Wraps an openai.OpenAI, AsyncOpenAI, AzureOpenAI or AsyncAzureOpenAI. See the module docstring."""
    where = _where(client)

    def wrap(path: Path, method: Callable[..., Any], is_async: bool) -> Callable[..., Any]:
        if path == ("post",):
            return _images_post(method, is_async, where)
        if path in (("with_options",), ("copy",)):
            return lambda *args, **kwargs: track(method(*args, **kwargs))
        if len(path) > 2 and path[-2] in RAW:
            return _raw_variant(path, method, is_async, where)
        raw = _raw_parse(path, method)
        if is_async:

            async def tracked_async(*args: Any, **kwargs: Any) -> Any:
                call = _start(where, kwargs)
                try:
                    if kwargs.get("stream"):
                        return _watch(call, path, await method(*args, **kwargs))
                    answer = await (raw or method)(*args, **kwargs)
                except BaseException as e:
                    _end(call, path, None, e)
                    raise
                if raw is None:
                    response = answer
                else:
                    try:
                        response = answer.parse()
                        if inspect.isawaitable(response):
                            response = await response
                    except BaseException as e:
                        _end(call, path, _body(answer), e)
                        raise
                _end(call, path, response, None)
                return response

            return tracked_async

        def tracked(*args: Any, **kwargs: Any) -> Any:
            call = _start(where, kwargs)
            try:
                if kwargs.get("stream"):
                    return _watch(call, path, method(*args, **kwargs))
                answer = (raw or method)(*args, **kwargs)
            except BaseException as e:
                _end(call, path, None, e)
                raise
            if raw is None:
                response = answer
            else:
                try:
                    response = answer.parse()
                except BaseException as e:
                    _end(call, path, _body(answer), e)
                    raise
            _end(call, path, response, None)
            return response

        return tracked

    return Proxy(client, PATHS, wrap)


def _raw_parse(path: Path, method: Callable[..., Any]) -> Callable[..., Any] | None:
    """The SDK's with_raw_response version of a parse method: it sends the same request and returns the
    answer unparsed (its parse() then does what the plain method would have). None when there isn't one."""
    if path[-1] != "parse":
        return None
    try:
        raw = getattr(getattr(method, "__self__", None), "with_raw_response", None)
        found = getattr(raw, "parse", None)
        return found if callable(found) else None
    except Exception:
        return None


def _body(answer: Any) -> Any:
    """The answer's JSON body, for its id, model and usage. None when it can't be read."""
    try:
        return answer.http_response.json()
    except Exception:
        logger.debug("inference_tracker: could not read the body of an answer that failed to parse", exc_info=True)
        return None


def _raw_variant(path: Path, method: Callable[..., Any], is_async: bool, where: _Where) -> Callable[..., Any]:
    """x.with_raw_response.create(...) returns the HTTP answer; x.with_streaming_response.create(...) returns a
    context manager that sends the request when entered and gives the HTTP answer. Either way the call is
    seen when the app parses the answer (answer.parse()): its result is recorded, or, for a stream, watched
    as the app reads it. The answer object is the SDK's own, with only its parse() looked through. An answer
    the app never parses (it reads the bytes itself) isn't recorded."""
    plain = path[:-2] + path[-1:]  # ("responses", "create")

    def look_through(call: _Call | None, answer: Any, stream: bool) -> Any:
        if call is None:
            return answer
        try:
            original = answer.parse
        except Exception:
            return answer
        seen: list[bool] = []

        def done(result: Any) -> Any:
            if seen:
                return result  # parse() again: the SDK returns its cached result, already recorded
            seen.append(True)
            if stream:
                return _watch(call, plain, result)
            _end(call, plain, result, None)
            return result

        def failed(e: BaseException) -> None:
            if not seen:
                seen.append(True)
                _end(call, plain, None if stream else _body(answer), e)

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

        try:
            answer.parse = parse
        except Exception:
            logger.debug("inference_tracker: could not look through an openai raw answer", exc_info=True)
        return answer

    if path[-2] == "with_streaming_response":

        def streaming(*args: Any, **kwargs: Any) -> Any:
            manager = method(*args, **kwargs)  # nothing is sent until the app enters it
            try:
                if hasattr(manager, "_api_request"):  # AsyncResponseContextManager: an awaitable request
                    call = _start(where, kwargs)
                    pending = manager._api_request

                    async def request() -> Any:
                        try:
                            answer = await pending
                        except BaseException as e:
                            _end(call, plain, None, e)
                            raise
                        return look_through(call, answer, bool(kwargs.get("stream")))

                    manager._api_request = request()
                elif hasattr(manager, "_request_func"):  # ResponseContextManager: a request function
                    call = _start(where, kwargs)
                    send = manager._request_func

                    def request_now() -> Any:
                        try:
                            answer = send()
                        except BaseException as e:
                            _end(call, plain, None, e)
                            raise
                        return look_through(call, answer, bool(kwargs.get("stream")))

                    manager._request_func = request_now
            except Exception:
                logger.exception("inference_tracker: could not track an openai with_streaming_response call")
            return manager

        return streaming

    if is_async:

        async def raw_async(*args: Any, **kwargs: Any) -> Any:
            call = _start(where, kwargs)
            try:
                answer = await method(*args, **kwargs)
            except BaseException as e:
                _end(call, plain, None, e)
                raise
            return look_through(call, answer, bool(kwargs.get("stream")))

        return raw_async

    def raw(*args: Any, **kwargs: Any) -> Any:
        call = _start(where, kwargs)
        try:
            answer = method(*args, **kwargs)
        except BaseException as e:
            _end(call, plain, None, e)
            raise
        return look_through(call, answer, bool(kwargs.get("stream")))

    return raw


def _watch(call: _Call | None, path: Path, stream: Any) -> Any:
    """Returns the same stream, read through a generator that looks at each chunk or event on its way to the
    app, and records the call when the usage arrives (the last chunk, or the Responses API's
    response.completed event) or the stream ends, fails or is closed early. A stream that can't be read
    this way (not the SDK's Stream) is recorded now, without usage."""
    if call is None:
        return stream
    watcher = _Stream(call, path, stream)
    try:
        source = stream._iterator
        stream._iterator = watcher.read_async(source) if hasattr(source, "__anext__") else watcher.read(source)
    except Exception:
        logger.debug("inference_tracker: could not watch an openai stream; recorded without usage", exc_info=True)
        watcher.finish(None)
    return stream


class _Stream:
    """What a stream has said so far: the answer's id, model and usage, as an answer would hold them."""

    def __init__(self, call: _Call, path: Path, stream: Any):
        self.call = call
        self.path = path
        self.stream = stream
        self.answer: dict[str, Any] = {}
        self.images = 0
        self.choices: dict[int, dict[str, Any]] = {}  # the text and tool calls so far, when the app keeps content
        self.error_type: str | None = None
        self.error_message: str | None = None
        self.done = False

    def _gather(self, item: Any) -> None:
        for choice in get(item, "choices") or []:
            so_far = self.choices.setdefault(get(choice, "index") or 0, {"content": [], "tool_calls": {}})
            delta = get(choice, "delta")
            if isinstance(get(delta, "content"), str):
                so_far["content"].append(get(delta, "content"))
            for part in get(delta, "tool_calls") or []:
                tool = so_far["tool_calls"].setdefault(get(part, "index") or 0, {"name": None, "arguments": []})
                tool["name"] = get(part, "function", "name") or tool["name"]
                tool["arguments"].append(get(part, "function", "arguments") or "")
            so_far["finish_reason"] = get(choice, "finish_reason") or so_far.get("finish_reason")

    def _gathered(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "content": "".join(c["content"]) or None,
                "tool_calls": [{**t, "arguments": "".join(t["arguments"])} for t in c["tool_calls"].values()] or None,
                "finish_reason": c.get("finish_reason"),
            }
            for i, c in sorted(self.choices.items())
        ]

    def see(self, item: Any) -> None:
        try:
            kind = get(item, "type")
            response = get(item, "response")  # a Responses event that carries the whole response
            if _client.keeps_content():
                self._gather(item)
                if isinstance(get(response, "output"), list) and get(response, "output"):
                    self.answer["output"] = get(response, "output")
            for source in (item, response):
                for name in ("id", "model", "usage"):
                    value = get(source, name)
                    if value is not None and (name != "id" or isinstance(value, str)):
                        self.answer[name] = value
            if not isinstance(kind, str):
                # A chat completions chunk. The usage-only chunk (no choices) is the last one; some
                # OpenAI-compatible servers put the running usage on every chunk, so the latest one is kept.
                if get(item, "usage") is not None and not get(item, "choices"):
                    self.finish(None)
                return
            if kind.startswith("image_") and kind.endswith(".completed"):
                self.images += 1
            elif kind == "response.failed":
                self.error_type = code(get(response, "error", "code")) or "failed"
                self.error_message = error_message(get(response, "error", "message"))
            elif kind == "error":
                self.error_type = code(get(item, "code")) or "error"
                self.error_message = error_message(get(item, "message"))
            if kind in ("response.completed", "response.incomplete", "response.failed", "error"):
                self.finish(None)
        except Exception:
            logger.debug("inference_tracker: could not read an openai stream chunk", exc_info=True)

    def finish(self, error: BaseException | None) -> None:
        if self.done:
            return
        self.done = True
        try:
            if not isinstance(self.answer.get("id"), str):
                self.answer["id"] = get(self.stream, "response", "headers").get("x-request-id")
        except Exception:
            pass
        if self.path[0] == "images":
            self.answer["data"] = [None] * self.images
        if self.choices:
            self.answer["choices"] = self._gathered()
        _end(self.call, self.path, self.answer, error, self.error_type, self.error_message)

    def read(self, source: Any) -> Any:
        try:
            for item in source:
                self.see(item)
                yield item
        except GeneratorExit:
            raise  # closed early: recorded below with what was seen
        except BaseException as e:
            self.finish(e)
            raise
        finally:
            self.finish(None)

    async def read_async(self, source: Any) -> Any:
        try:
            async for item in source:
                self.see(item)
                yield item
        except GeneratorExit:
            raise
        except BaseException as e:
            self.finish(e)
            raise
        finally:
            self.finish(None)


def _images_post(method: Callable[..., Any], is_async: bool, where: _Where) -> Callable[..., Any]:
    """client.post(path, body=..., cast_to=...): recorded when it's an inference call (_raw_route), passed through
    otherwise."""

    def route_of(args: tuple, kwargs: dict) -> Path | None | bool:
        if not isinstance(kwargs.get("body"), dict):
            return False
        return _raw_route(kwargs.get("path", args[0] if args else None), where)

    if is_async:

        async def tracked_async(*args: Any, **kwargs: Any) -> Any:
            path = route_of(args, kwargs)
            if path is False:
                return await method(*args, **kwargs)
            call = _start(where, kwargs["body"])
            try:
                response = await method(*args, **kwargs)
            except BaseException as e:
                _end(call, path or ("responses",), None, e)
                raise
            _end(call, path or _by_shape(response), response, None)
            return response

        return tracked_async

    def tracked(*args: Any, **kwargs: Any) -> Any:
        path = route_of(args, kwargs)
        if path is False:
            return method(*args, **kwargs)
        call = _start(where, kwargs["body"])
        try:
            response = method(*args, **kwargs)
        except BaseException as e:
            _end(call, path or ("responses",), None, e)
            raise
        _end(call, path or _by_shape(response), response, None)
        return response

    return tracked


def _raw_route(route: Any, where: _Where) -> Path | None | bool:
    """How to read a raw post's answer: a path; None to read it by its shape; False when it isn't an inference
    call. An images route is a call on any client. On an Azure client every route is, except those that aren't
    inference (files, batches, fine-tuning...): Foundry gives some models a route of their own."""
    if not isinstance(route, str):
        return False
    parts = [p for p in route.split("?")[0].split("/") if p]
    if "images" in parts:
        return ("images",)
    if where.provider != AZURE or not parts or parts[-1] == "cancel" or any(p in _NOT_CALLS for p in parts):
        return False
    for p in parts:
        if p in _ENDPOINTS or p == "responses":
            return _ENDPOINTS.get(p, ("responses",))
    return None


def _by_shape(response: Any) -> Path:
    """How to read an answer from a route nobody named: image data is images, anything else a response."""
    data = get(response, "data")
    if isinstance(data, list) and data and any(get(d, "b64_json") or get(d, "url") for d in data):
        return ("images",)
    return ("responses",)


def _where(client: Any) -> _Where:
    """Which bill the client's calls are on, and where on it: OpenAI; Azure, with the resource name (first
    label of the host); or Vertex AI, with the project and location its base_url names."""
    try:
        url = urlparse(str(getattr(client, "base_url", "") or ""))
        host = url.hostname or ""
        if host == "aiplatform.googleapis.com" or host.endswith("-aiplatform.googleapis.com"):
            found = re.search(r"/projects/([^/]+)/locations/([^/]+)", url.path)
            return _Where(VERTEX, {"gcp_project": found[1], "gcp_location": found[2]} if found else {})
        if host == RUNPOD_HOST:
            found = _RUNPOD_ROUTE.match(url.path)
            return _Where(RUNPOD, {"runpod_endpoint": found["endpoint"]} if found else {})
        if "azure" in type(client).__name__.lower() or host.endswith(".azure.com"):
            resource = host.split(".")[0]
            return _Where(AZURE, {"azure_resource": resource} if resource else {})
        if host == "api.anthropic.com":  # Anthropic's OpenAI-compatible endpoint: Anthropic's bill
            hint = key_hint(getattr(client, "api_key", None))
            return _Where("anthropic", {"key_hint": hint} if hint else {})
    except Exception:
        logger.debug("inference_tracker: could not read the openai client's base_url", exc_info=True)
    hint = key_hint(getattr(client, "api_key", None))
    return _Where(OPENAI, {"key_hint": hint} if hint else {})


def key_hint(key: Any) -> str | None:
    """The part of an API key a provider's own key list shows: its first 8 and last 4 characters
    ("sk-proj-…a1b2"). Not secret, and enough to tell an account's keys apart. None for anything too short
    to be a key, so the hint never gives away most of it."""
    if not isinstance(key, str):
        return None
    key = key.strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    return f"{key[:8]}…{key[-4:]}" if len(key) >= 32 else None


def _vertex_model(model: Any) -> Any:
    """Vertex's OpenAI-compatible endpoint names Google's models "google/<model>"; the bill and the google
    wrapper name them without the prefix. Other publishers' models keep theirs."""
    if isinstance(model, str) and model.startswith("google/"):
        return model[len("google/") :]
    return model


def _start(where: _Where, kwargs: dict[str, Any]) -> _Call | None:
    if not _client.active():
        return None  # nothing is recorded: nothing is looked at
    try:
        settings = {k: kwargs[k] for k in SETTINGS if _given(kwargs.get(k))}
        effort = get(kwargs.get("reasoning"), "effort") or kwargs.get("reasoning_effort")
        if _given(effort):
            settings["reasoning_effort"] = effort
        settings.update(where.place)
        model = kwargs.get("model") if _given(kwargs.get("model")) else None
        if where.provider == VERTEX:
            model = _vertex_model(model)
        record = Record.new(
            where.provider,
            str(model) if model is not None else None,
            started_at=time.time(),
            settings=settings,
            input=_client.keep(lambda: {k: v for k, v in kwargs.items() if k not in _NOT_INPUT and _given(v)}),
        )
        call = _Call(record, time.monotonic())
        if where.provider == VERTEX:
            call.text_in = not any(
                _has_media(kwargs.get(k)) for k in ("messages", "input", "instructions") if k in kwargs
            )
            modalities = kwargs.get("modalities")
            call.text_out = not isinstance(modalities, list) or all(m == "text" for m in modalities)
        return call
    except Exception:
        logger.exception("inference_tracker: could not start tracking an openai call")
        return None


# Arguments that say how to send the request, not what is asked.
_NOT_INPUT = frozenset({"model", "stream", "stream_options", "timeout", "extra_headers", "extra_query", "extra_body"})
# Parts of an answer that are on the record already, or say nothing about what came back.
_NOT_OUTPUT = frozenset(
    {"id", "model", "usage", "object", "created", "created_at", "completed_at", "system_fingerprint", "service_tier"}
)


def _output(response: Any) -> Any:
    """What came back: a chat completion's choices, a response's output, images (as notes of their size)..."""
    kept = get(response, "output")
    if isinstance(kept, list):  # the Responses API repeats the whole request around it
        return kept
    from ._content import _fields

    fields = response if isinstance(response, dict) else _fields(response)
    return {k: v for k, v in (fields or {}).items() if k not in _NOT_OUTPUT}


def _given(value: Any) -> bool:
    """Not None, and not the SDK's "not given" markers (openai.omit, NOT_GIVEN), which the OpenAI Agents SDK
    passes for every setting it leaves out."""
    return value is not None and type(value).__name__ not in ("Omit", "NotGiven")


def _has_media(value: Any, depth: int = 0) -> bool:
    """Whether a request's messages or input hold a part that isn't text (an image, audio, a file). Only the
    parts' "type" is looked at; nothing is kept."""
    if depth > 6:
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_media(v, depth + 1) for v in value)
    kind = get(value, "type") if not isinstance(value, str) else None
    if isinstance(kind, str) and kind in _MEDIA:
        return True
    content = get(value, "content") if not isinstance(value, str) else None
    return isinstance(content, (list, tuple)) and _has_media(content, depth + 1)


def _end(
    call: _Call | None,
    path: Path,
    response: Any,
    error: BaseException | None,
    error_type: str | None = None,
    message: str | None = None,
) -> None:
    """Records the call. error_type (and its message) without an error: the provider said the call failed (a
    failed stream)."""
    if call is None:
        return
    record = call.record
    try:
        record.duration_s = round(time.monotonic() - call.clock, 3)
        # An error can still come with an answer (a parse call whose answer didn't fit the format): the
        # provider billed it, so its id, model and usage go on the record too.
        if error is not None:
            record.status = "cancelled" if cancelled(error) else "error"
            record.error_type = code(getattr(error, "code", None)) or error_name(error)
            record.error_message = None if cancelled(error) else error_message(error)
            record.request_id = getattr(error, "request_id", None) or get(response, "id") or None
        else:
            record.status = "error" if error_type else "ok"
            record.error_type = error_type
            record.error_message = message if error_type else None
            record.request_id = get(response, "id") or getattr(response, "_request_id", None)
        if response is not None:
            answered = get(response, "model")
            if record.provider == VERTEX:
                answered = _vertex_model(answered)
            if isinstance(answered, str) and answered and answered != record.model:
                if record.model:
                    record.settings["requested_model"] = record.model
                record.model = answered
            record.units = _units(path, response)
            if record.provider == VERTEX:
                record.units = _as_vertex(record.units, get(response, "usage", "total_tokens"), call)
            record.output = _client.keep(lambda: _output(response))
        _client.record(record)
    except Exception:
        logger.exception("inference_tracker: could not record an openai call")


def _units(path: Path, response: Any) -> dict[str, float]:
    usage = get(response, "usage")
    units: dict[str, float] = {}
    if path[0] == "moderations":
        return units  # free today, and the answer reports no usage: the record is the call itself
    if path[0] == "embeddings":
        put(units, "input_tokens", get(usage, "prompt_tokens"))
        return units
    if path[0] == "images":
        data = get(response, "data")
        if isinstance(data, list):
            units["images"] = len(data)
        put(units, "input_tokens", get(usage, "input_tokens"))
        put(units, "output_tokens", get(usage, "output_tokens"))
        put(units, "input_text_tokens", get(usage, "input_tokens_details", "text_tokens"))
        put(units, "input_image_tokens", get(usage, "input_tokens_details", "image_tokens"))
        return units
    if path[0] == "responses":
        put(units, "input_tokens", get(usage, "input_tokens"))
        put(units, "output_tokens", get(usage, "output_tokens"))
        put(units, "cached_input_tokens", get(usage, "input_tokens_details", "cached_tokens"))
        put(units, "cache_write_input_tokens", get(usage, "input_tokens_details", "cache_write_tokens"))
        put(units, "reasoning_tokens", get(usage, "output_tokens_details", "reasoning_tokens"))
        return units
    put(units, "input_tokens", get(usage, "prompt_tokens"))
    put(units, "output_tokens", get(usage, "completion_tokens"))
    put(units, "cached_input_tokens", get(usage, "prompt_tokens_details", "cached_tokens"))
    # GPT-5.6 and later bill writing the prompt cache apart, and say how many input tokens were written.
    put(units, "cache_write_input_tokens", get(usage, "prompt_tokens_details", "cache_write_tokens"))
    put(units, "reasoning_tokens", get(usage, "completion_tokens_details", "reasoning_tokens"))
    return units


def _as_vertex(units: dict[str, float], total: Any, call: _Call) -> dict[str, float]:
    """OpenAI's names for a Vertex call's tokens, turned into the google wrapper's: output_tokens without
    thinking, thinking_tokens apart, and the text part of input and output named as such
    (input_text_tokens, output_text_tokens), which is what Vertex's bill lines are split by.

    OpenAI counts reasoning inside the output tokens. Vertex's endpoint may count it apart, or report it only
    in the total; the total says which. When the request had an image, audio or a file in it, the input
    isn't all text, and only input_tokens is recorded for it."""
    out = dict(units)
    inp = number(out.get("input_tokens"))
    output = number(out.get("output_tokens"))
    reasoning = number(out.pop("reasoning_tokens", None))
    total = number(total)
    thinking = None
    if inp is not None and output is not None:
        if reasoning is not None:
            thinking = reasoning
            counted_apart = total is not None and total == inp + output + reasoning
            if not counted_apart and output >= reasoning:
                output -= reasoning
        elif total is not None and total > inp + output:
            thinking = total - inp - output  # reported only in the total
    if thinking:
        out["thinking_tokens"] = thinking
    if output is not None:
        out["output_tokens"] = output
        if call.text_out:
            out["output_text_tokens"] = output
    if inp is not None and call.text_in:
        out["input_text_tokens"] = inp
    return out


# --- over plain HTTP ---------------------------------------------------------------------------------
#
# An app may call OpenAI's API without the openai package: httpx.post("https://api.openai.com/v1/decisions",
# json=..., headers=...), or Azure's (Azure OpenAI and Azure AI Foundry: <resource>.openai.azure.com,
# <resource>.services.ai.azure.com, <resource>.cognitiveservices.azure.com), where some models have a route of
# their own ("/flux-2-pro"); such an answer is read by its shape, as for a raw post. Once init() has attached,
# every httpx and requests session is watched (see _attach), and a POST to either API is recorded as one "call",
# the same as the wrapper records it: the model and the
# usage the answer reports, the settings that change the price, the x-request-id header as the request id when
# the answer has no id. An endpoint added after this was written is recorded too, since every inference
# endpoint is a POST and reports its usage the same way.
#
# Requests the openai package sends (its X-Stainless-Lang header says so) are left to the wrapper, and those
# LiteLLM sends are left to LiteLLM's callback: each call is recorded once. So are files, uploads, batches,
# fine-tuning, vector stores, the Agents SDK's trace uploads (/v1/traces/ingest) and other requests that aren't an
# inference call. A streamed request
# ("stream": true) is recorded without usage: its answer is never read here, so the app gets the stream as it
# comes.

HOSTS = ("api.openai.com",)  # and regional ones: eu.api.openai.com
AZURE_HOSTS = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")
# First part of the path (after /v1) of requests that aren't an inference call.
_NOT_CALLS = frozenset(
    {
        "files", "uploads", "batches", "fine_tuning", "vector_stores", "containers", "assistants", "threads",
        "organization", "projects", "evals", "conversations", "chatkit", "models", "realtime", "traces",
    }
)  # fmt: skip
# The wrapper's path for each endpoint whose usage is read its own way; any other reads like responses.
_ENDPOINTS = {"chat": ("chat",), "completions": ("chat",), "embeddings": ("embeddings",), "images": ("images",)}
_ENDPOINTS["moderations"] = ("moderations",)


def track_http(client: Any) -> Any:
    """Watches an httpx.Client, httpx.AsyncClient or requests.Session for calls to OpenAI's API made without the
    openai package, and returns the same client. Only needed with init(attach=False): otherwise every session is
    watched already."""
    from . import _http

    try:
        if not _http.watch(client, _HttpWatcher()):
            logger.warning("inference_tracker: can't watch a %s for openai calls", type(client).__name__)
    except Exception:
        logger.exception("inference_tracker: could not watch a client for openai calls")
    return client


def _http_where(ex: Any) -> _Where:
    """OpenAI, with the hint of the key the request sent; or Azure, with the resource its host names."""
    try:
        host = (ex.host or "").lower()
        if host.endswith(AZURE_HOSTS):
            return _Where(AZURE, {"azure_resource": host.split(".")[0]})
        if host == RUNPOD_HOST:
            found = _RUNPOD_ROUTE.match(ex.path)
            return _Where(RUNPOD, {"runpod_endpoint": found["endpoint"]} if found else {})
        hint = key_hint(ex.request_headers.get("authorization"))
    except Exception:
        hint = None
    return _Where(OPENAI, {"key_hint": hint} if hint else {})


class _HttpWatcher:
    name = "openai"

    def accepts(self, host: str) -> bool:
        return host in HOSTS or host.endswith(".api.openai.com") or host.endswith(AZURE_HOSTS) or host == RUNPOD_HOST

    def wants_body(self, ex: Any) -> bool:
        return self._path(ex) is not False and not _streamed(ex)

    def seen(self, ex: Any) -> None:
        path = self._path(ex)
        if path is False:
            return
        body = ex.request_json()
        call = _start(_http_where(ex), body if isinstance(body, dict) else {})
        if call is None:
            return
        call.clock = ex.clock
        call.record.started_at = ex.started_at
        answer = ex.body if isinstance(ex.body, dict) else {}
        error_type = message = None
        if not ex.ok:
            error_type = code(get(answer, "error", "code")) or code(get(answer, "error", "type")) or f"http_{ex.status}"
            from . import _http

            message = _http.error_message(ex)
            answer = {}
        if not get(answer, "id"):
            answer = {**answer, "id": ex.headers.get("x-request-id") or ex.headers.get("apim-request-id")}
        _end(call, path or _by_shape(answer), answer, None, error_type, message)

    def failed(self, ex: Any) -> None:
        path = self._path(ex)
        if path is False:
            return
        body = ex.request_json()
        call = _start(_http_where(ex), body if isinstance(body, dict) else {})
        if call is not None:
            call.clock = ex.clock
            call.record.started_at = ex.started_at
            _end(call, path or ("responses",), None, ex.error)

    def _path(self, ex: Any) -> Path | None | bool:
        """How to read this request's answer (None: by its shape), False when it isn't an inference call this
        watcher records."""
        try:
            if ex.method != "POST" or ex.request_headers.get("x-stainless-lang") is not None or _from_litellm():
                return False
            if (ex.host or "").lower().endswith(AZURE_HOSTS):
                return _raw_route(ex.path, _Where(AZURE))
            path = ex.path
            if (ex.host or "").lower() == RUNPOD_HOST:  # only the OpenAI-compatible route; jobs are runpod.py's
                found = _RUNPOD_ROUTE.match(path)
                if found is None:
                    return False
                path = found["rest"] or ""
            parts = [p for p in path.split("/") if p]
            if parts and parts[0].startswith("v") and parts[0][1:].isdigit():
                parts = parts[1:]
            if not parts or parts[0] in _NOT_CALLS or parts[-1] == "cancel":
                return False
            return _ENDPOINTS.get(parts[0], ("responses",))
        except Exception:
            return False


def _streamed(ex: Any) -> bool:
    body = ex.request_json()
    return isinstance(body, dict) and bool(body.get("stream"))


def _from_litellm() -> bool:
    """Whether LiteLLM is making this request: its callback records the call."""
    try:
        import sys

        f = sys._getframe(1)
        while f is not None:
            if str(f.f_globals.get("__name__", "")).startswith("litellm"):
                return True
            f = f.f_back
    except Exception:
        pass
    return False
