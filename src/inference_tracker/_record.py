"""One record per inference call: who it was for, what was called, and what it used.

Doesn't take the call's whole input or output (prompts, images, URLs) unless the app asks for it with
init(content=True): only what says who, what and how much. A failed call's error message is kept as the
provider wrote it, and may quote what was sent. Cost is not here either: it comes from the provider's bill,
matched by request_id or split by the usage in `units`.

A failed call carries its error twice: error_type, a code ("FalClientHTTPError", "http_400"), and
error_message, the error's text cut to 2,000 characters, so the product can show why it failed. The
message is what the provider or the exception said, so it may quote part of the input.

A call can be recorded in two parts when its result arrives somewhere else (fal's
queue with a webhook, RunPod /run, Veo's long-running operations): a "start" record
when it is sent and a "finish" record when the result comes back. The server joins
them on provider + request_id. A call seen from start to end in one place is one
"call" record.

A call made by another call (a step of a fal workflow, a model called by one of our fal
apps) names that call as its parent the same way: parent_provider + parent_request_id.

On the wire, fields that OpenTelemetry's GenAI conventions name use those names.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from . import _code
from ._context import WHO, clean_properties
from ._context import current as _current_context

Phase = Literal["call", "start", "finish"]
# "cancelled": the app stopped waiting (cancelled, or timed out waiting) before the answer came, on a call
# recorded as one "call" record. The provider may still have run it, and billed it.
Status = Literal["ok", "error", "cancelled"]

# What an error type or a provider's code looks like. Anything else (a sentence, a message that could quote
# the input) is not copied into error_type: it goes in error_message.
_CODE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
MESSAGE_LIMIT = 2000  # characters of an error message kept on a record
# A URL's query and fragment, taken out of a message: a key can be sent there (Google's ?key=...).
_URL_QUERY = re.compile(r"(https?://[^\s?#'\"<>]*)[?#][^\s'\"<>]*")


@dataclass
class Record:
    provider: str  # "fal", "gcp.vertex_ai", "openai", "azure.ai.openai", "aws.bedrock"
    model: str | None  # model or endpoint, e.g. "fal-ai/kling-video/v2.6/pro/motion-control"; None only on a
    # "finish" record made where the model isn't known (a webhook): the start record has it
    phase: Phase = "call"
    request_id: str | None = None  # the provider's id for this call: how the bill is matched
    status: Status | None = None  # None on a "start" record
    error_type: str | None = None  # the exception's class name or the provider's error code: always a code
    error_message: str | None = None  # what the error said (see error_message()), cut to 2,000 characters
    started_at: float | None = None  # unix seconds
    duration_s: float | None = None
    # Usage as the provider reports it: input_tokens, output_tokens, cached_input_tokens, cache_write_input_tokens,
    # images, video_seconds, audio_seconds... Numbers only.
    units: dict[str, float] = field(default_factory=dict)
    # Settings that change the price (resolution, requested duration, audio on/off), copied
    # by name by the wrappers. Never the call's whole input: that is how prompts stay out.
    settings: dict[str, Any] = field(default_factory=dict)
    # Retries the app marks itself: the same call_id on every attempt, attempt 1, 2, 3...; None when not marked.
    call_id: str | None = None
    attempt: int | None = None
    # Filled from the current context when the record is made.
    user_id: str | None = None
    run_id: str | None = None  # one use of a feature; task_id before 0.15
    feature: str | None = None
    # The app's own names and values, to group and filter by: text, numbers, true or false.
    properties: dict[str, Any] = field(default_factory=dict)
    # The call that made this one, as its provider knows it (e.g. "fal" and fal's request id).
    parent_provider: str | None = None
    parent_request_id: str | None = None
    # Which call in the app's code made it ("prompt-suggestions"), from the current context.
    call_name: str | None = None
    # Which of the app's functions made the call, nearest first (see _code). Not on a "finish" record: its
    # "start" has it. How the product tells calls apart; their names are given there.
    code: list[str] | None = None
    # Which project's key sends it (a name from init(projects=...), None for the main one). Never on the wire.
    project: str | None = None
    # Who pays, when that isn't the user, and the longer job or conversation the run is part of.
    customer_id: str | None = None
    group_id: str | None = None
    # What was sent and what came back, only when the app asked for it with init(content=True): see _content.
    input: Any = None
    output: Any = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)  # lets the server drop duplicates
    recorded_at: float = field(default_factory=time.time)

    @classmethod
    def new(cls, provider: str, model: str, **fields) -> Record:
        old = fields.pop("task_id", None)
        if old is not None:
            fields.setdefault("run_id", old)
        fields = {**_current_context(finish=fields.get("phase") == "finish").who(), **fields}
        if "code" not in fields and fields.get("phase", "call") != "finish":
            fields["code"] = _code.functions() or None
        return cls(provider=provider, model=model, **fields)

    def who(self) -> dict[str, Any]:
        """Who the call was for and where it was made: a call's "finish" copies its "start"'s."""
        return {name: getattr(self, name) for name in WHO} | {"properties": dict(self.properties)}

    @property
    def task_id(self) -> str | None:
        """run_id's name before 0.15."""
        return self.run_id

    @task_id.setter
    def task_id(self, value: str | None) -> None:
        self.run_id = value

    def to_wire(self) -> dict:
        wire = {
            "id": self.id,
            "phase": self.phase,
            "recorded_at": self.recorded_at,
            "gen_ai.provider.name": self.provider,
            "gen_ai.request.model": self.model,
            "gen_ai.response.id": self.request_id,
            "status": self.status,
            "error.type": _error_type(self.error_type),
            "error.message": _message(self.error_message),
            "started_at": self.started_at,
            "duration_s": self.duration_s,
            "units": _numbers(self.units),
            "settings": _settings(self.settings),
            "call_id": self.call_id,
            "attempt": self.attempt,
            "user_id": self.user_id,
            "customer_id": self.customer_id,
            "task_id": self.run_id,  # the name every server reads, older ones included
            "group_id": self.group_id,
            "feature": self.feature,
            "properties": clean_properties(self.properties),
            "parent_provider": self.parent_provider,
            "parent_request_id": self.parent_request_id,
            "call_name": self.call_name,
            "code.functions": [str(f)[:300] for f in self.code[: _code.DEPTH]] if self.code else None,
            "input": self.input,
            "output": self.output,
        }
        return {k: v for k, v in wire.items() if v is not None and v != {}}


def _numbers(units: dict) -> dict[str, float]:
    return {
        str(k): v
        for k, v in units.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }


def _settings(settings: dict) -> dict[str, Any]:
    """Kept as given. Only a value that can't be sent as JSON is left out."""
    out: dict[str, Any] = {}
    for k, v in settings.items():
        try:
            json.dumps(v, allow_nan=False)
        except (TypeError, ValueError):
            continue
        out[str(k)] = v
    return out


def _error_type(value: str | None) -> str | None:
    """A last check that error_type is a code, whatever a wrapper put there."""
    if value is None:
        return None
    return code(value) or "error"


def error_name(error: BaseException) -> str:
    """What goes in error_type for an exception: its class name. Its message goes in error_message."""
    return type(error).__name__


def code(value: object) -> str | None:
    """`value` when it looks like a code ("content_policy_violation", "INVALID_ARGUMENT", "429"), else None:
    a provider's free text (a reason, a message) is not a code; it goes in error_message."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    return value if isinstance(value, str) and _CODE.match(value) else None


def cancelled(error: BaseException | None) -> bool:
    """Whether an error only says the app stopped waiting: the task was cancelled, or a timeout around the wait
    ran out (asyncio's, or a client's that is a TimeoutError, like fal_client's). The provider may still be
    running the call, and billing it, so this isn't the call failing."""
    return isinstance(error, (asyncio.CancelledError, TimeoutError, asyncio.TimeoutError))


def error_message(source: object) -> str | None:
    """Why a call failed, in words, from what a wrapper has: an exception, or the body of an error answer.
    Cut to 2,000 characters, whitespace collapsed, a URL's query taken out; None when there is nothing useful.
    Never raises.

    - An exception: the provider's own message when the SDK kept the answer (openai's `.body`, google's
      `.message`, the `.response` of fal_client's, httpx's and requests' HTTP errors), else str(error).
    - A body: {"error": {"message": ...}}, {"error": "..."}, {"detail": "..." or [{"msg": ...}]} (fal),
      {"message": ...} or {"msg": ...}; or a short text."""
    try:
        if isinstance(source, BaseException):
            return _message(_from_exception(source))
        return _message(_from_body(source))
    except Exception:
        return None


def _from_exception(error: BaseException) -> str | None:
    response = getattr(error, "response", None)  # fal_client's, httpx's, requests', google genai's
    found = _from_body(getattr(error, "body", None)) or _from_json(response)  # openai's body is the parsed answer
    if found:
        return found
    message = getattr(error, "message", None)  # google genai's, litellm's, fal_client's
    if isinstance(message, str) and message.strip():
        return message
    return _from_text(response) or str(error)


def _from_json(response: Any) -> str | None:
    """The message in the JSON of an HTTP answer kept on an exception (httpx or requests)."""
    try:
        data = response.json() if response is not None else None
        if inspect.isawaitable(data):  # an async client's answer (aiohttp): not read here
            getattr(data, "close", lambda: None)()
            return None
        return _from_body(data)
    except Exception:
        return None


def _from_text(response: Any) -> str | None:
    try:
        text = response.text if response is not None else None
    except Exception:
        return None
    return _from_body(text) if isinstance(text, str) else None


def _from_body(body: Any, depth: int = 0) -> str | None:
    if depth > 5:
        return None
    if isinstance(body, str):
        text = body.strip()
        return None if not text or text.startswith("<") else text  # an HTML page says nothing useful
    if isinstance(body, list):
        return _from_body(body[0], depth + 1) if len(body) == 1 else None
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if isinstance(error, dict):
        found = _from_body(error, depth + 1)
        if found:
            return found
    elif isinstance(error, str) and error.strip():
        return error
    detail = body.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail
    if isinstance(detail, list):  # fal's (and FastAPI's) [{"msg": ..., "type": ..., "loc": [...]}]
        msgs = [d["msg"] for d in detail if isinstance(d, dict) and isinstance(d.get("msg"), str) and d["msg"]]
        if msgs:
            return "; ".join(msgs)
    for key in ("message", "msg", "Message"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _message(value: object) -> str | None:
    """A last check that error_message is short text, whatever a wrapper put there."""
    if not isinstance(value, str):
        return None
    text = _URL_QUERY.sub(r"\1", " ".join(value.split()))
    if not text:
        return None
    return text if len(text) <= MESSAGE_LIMIT else text[: MESSAGE_LIMIT - 1] + "…"
