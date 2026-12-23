"""Who a call is for: the user, the feature, the run, and the call that made it. And which call in the code it is.

Set once where work starts, read by every tracked call inside it:

    with inference_tracker.context(user_id=uid, feature="review-contract", run_id=job.id):
        ...  # every tracked call in here is tagged with uid, the feature and job.id

A run is one use of a feature: one contract reviewed. run_id was called task_id before 0.15; the old
name still works.

Anything else worth grouping or filtering by goes in properties, with names the app chooses:

    with inference_tracker.context(properties={"contract_type": "NDA", "pages": 12}):
        ...

An inner block adds its properties to the outer ones; the same name replaces the outer value.

A call made inside another call (a model called by one of our fal apps) names that call as its
parent, the way the provider's bill knows it: the provider and its request id.

    with inference_tracker.context(parent_provider="fal", parent_request_id=rid):
        ...

The server finds the user and run of such a call by walking up its parents, so the app inside
doesn't need to be told them.

Some calls can go to another project, with that project's key (named in init(projects=...)):

    with inference_tracker.context(project="support", run_id=ticket.id):
        ...

Two places in the code can call the same model (an agent that plans an edit, and prompt suggestions,
both on one Gemini model). A name for the call tells their records apart, and gives cost per call:

    with inference_tracker.context(call_name="prompt-suggestions"):
        ...

Built on contextvars, so each asyncio task (and each request in a server that runs several at
once) keeps its own values. asyncio.to_thread copies them into the thread; a plain
ThreadPoolExecutor does not (use contextvars.copy_context().run).
"""

from __future__ import annotations

import contextvars
import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

_MAX_LEN = 256
_MAX_PROPERTIES = 50
_MAX_NAME = 64  # characters of a property's name
_MAX_INT = 2**53 - 1  # a larger number (an id) loses digits when read as JSON, so it's sent as text


@dataclass(frozen=True)
class Context:
    user_id: str | None = None
    run_id: str | None = None  # one use of a feature
    # The call that made this one, as its provider knows it: "fal" and fal's request id, say.
    parent_provider: str | None = None
    parent_request_id: str | None = None
    # Which call in the app's code this is, e.g. "prompt-suggestions". Set where the call is made.
    call_name: str | None = None
    # Which project the call is sent to: a name given to init(projects=...). None: the main one.
    project: str | None = None
    # What the run does for the user, e.g. "review-contract".
    feature: str | None = None
    # The app's own names and values: text, numbers, true or false.
    properties: Mapping[str, str | int | float | bool] = field(default_factory=dict, hash=False)

    @property
    def task_id(self) -> str | None:
        """run_id's name before 0.15."""
        return self.run_id


_current: contextvars.ContextVar[Context] = contextvars.ContextVar("inference_tracker_context", default=Context())  # noqa: B039 (Context is frozen)
# Inside a context(flush=True) block: an inner block with flush=True leaves the flush to the outer one.
_flushing: contextvars.ContextVar[bool] = contextvars.ContextVar("inference_tracker_flushing", default=False)


def current() -> Context:
    return _current.get()


@contextmanager
def context(
    *,
    user_id: Any = None,
    run_id: Any = None,
    feature: Any = None,
    properties: Mapping[str, Any] | None = None,
    parent_provider: Any = None,
    parent_request_id: Any = None,
    call_name: Any = None,
    project: Any = None,
    flush: bool = False,
    task_id: Any = None,
) -> Generator[Context, None, None]:
    """Values left out are kept from the outer context. flush=True sends what's waiting when the
    block ends: for runtimes that freeze the process after the response (see _client.py). Only the
    outermost block with flush=True flushes: blocks inside it leave it to that one, so nesting them
    costs one flush, not one per block. task_id is run_id's old name: used when there's no run_id."""
    given = {
        "user_id": user_id,
        "run_id": run_id if run_id is not None and _clean(run_id) else task_id,
        "feature": feature,
        "parent_provider": parent_provider,
        "parent_request_id": parent_request_id,
        "call_name": call_name,
        "project": project,
    }
    changes: dict[str, Any] = {k: c for k, v in given.items() if v is not None and (c := _clean(v)) is not None}
    if added := clean_properties(properties):
        changes["properties"] = clean_properties({**_current.get().properties, **added})
    token = _current.set(replace(_current.get(), **changes))
    flushes = flush and not _flushing.get()
    flushing = _flushing.set(True) if flushes else None
    try:
        yield _current.get()
    finally:
        if flushing is not None:
            _flushing.reset(flushing)
        _current.reset(token)
        if flushes:
            from ._client import flush as _flush

            _flush()


def _clean(value: Any) -> str | None:
    text = str(value).strip()[:_MAX_LEN]
    return text or None


def clean_properties(properties: Any) -> dict[str, str | int | float | bool]:
    """Text, numbers and true or false, by name. An id or a date becomes text; None, a list or an object is left
    out, and so is anything past the first 50. Never raises: a bad property can't break the app's own work."""
    out: dict[str, str | int | float | bool] = {}
    if not isinstance(properties, Mapping):
        return out
    try:
        for name, value in properties.items():
            if len(out) == _MAX_PROPERTIES:
                break
            try:
                key, kept = str(name).strip()[:_MAX_NAME], _property(value)
            except Exception:
                continue
            if key and kept is not None:
                out[key] = kept
    except Exception:
        pass
    return out


def _property(value: Any) -> str | int | float | bool | None:
    if isinstance(value, Enum):
        value = value.value
    if value is None or isinstance(value, (Mapping, list, tuple, set, frozenset, bytes, bytearray)):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and abs(value) <= _MAX_INT:
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return _clean(value)
