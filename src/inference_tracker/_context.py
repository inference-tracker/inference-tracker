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

Who pays, when that isn't the user, is the customer (a company with many users). Runs that belong together,
the steps of a longer job or the turns of a conversation, share a group:

    with inference_tracker.context(user_id=uid, customer_id=org.id, group_id=conversation.id):
        ...

It also goes above a function, async ones and generators included:

    @inference_tracker.context(feature="review-contract")
    async def review(contract): ...

A web app can leave the user and the run to the middleware for its framework (asgi.py, django.py, flask.py):
it starts a run per request, and set_user() says who it's for where sign-in is checked. What a block sets
wins over what the request has.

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
import functools
import inspect
import logging
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

logger = logging.getLogger("inference_tracker")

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
    # Who pays, when that isn't the user: a company with many users.
    customer_id: str | None = None
    # The longer job or conversation the run is part of.
    group_id: str | None = None

    def who(self) -> dict[str, Any]:
        """Everything a record copies from here."""
        return {name: getattr(self, name) for name in WHO} | {"properties": dict(self.properties)}

    @property
    def task_id(self) -> str | None:
        """run_id's name before 0.15."""
        return self.run_id


_current: contextvars.ContextVar[Context] = contextvars.ContextVar("inference_tracker_context", default=Context())  # noqa: B039 (Context is frozen)
# Inside a context(flush=True) block: an inner block with flush=True leaves the flush to the outer one.
_flushing: contextvars.ContextVar[bool] = contextvars.ContextVar("inference_tracker_flushing", default=False)


# The fields a record copies from the context (its properties too): see Record.new and Record.who.
WHO = (
    "user_id", "customer_id", "run_id", "group_id", "feature", "project",
    "parent_provider", "parent_request_id", "call_name",
)  # fmt: skip


class Request:
    """One request the app is serving: who it's for (as soon as that's known), its run, and its feature when the app
    names one. Shared by every task and thread that works on the request, so a user found deep inside (in a
    dependency, another thread) is there for the calls made after it."""

    def __init__(self, user: Callable[[], Any] | None = None, *, feature: Any = None):
        self.run_id = str(uuid.uuid4())
        self.feature = _clean(feature) if feature is not None else None
        self.user_id: str | None = None
        self.customer_id: str | None = None
        self._find = user
        self._told = False  # set_user() was called: the framework's own user isn't looked up any more

    def tell(self, user_id: Any, customer_id: Any) -> None:
        self._told = True
        self.user_id = _clean(user_id) if user_id is not None else None
        self.customer_id = _clean(customer_id) if customer_id is not None else None

    def user(self) -> str | None:
        """Looked up when a call is made, not when the request comes: sign-in is often checked in between."""
        if self.user_id is None and not self._told and self._find is not None:
            try:
                self.user_id = user_id_of(self._find())
            except Exception:
                logger.debug("inference_tracker: could not read the request's user", exc_info=True)
        return self.user_id

    def fill(self, ctx: Context, *, finish: bool = False) -> Context:
        """The context with what the request knows and no block has set."""
        changes: dict[str, Any] = {}
        if ctx.user_id is None and (user := self.user()) is not None:
            changes["user_id"] = user
        if ctx.customer_id is None and self.customer_id is not None and ctx.user_id in (None, self.user_id):
            changes["customer_id"] = self.customer_id
        if ctx.feature is None and self.feature is not None:
            changes["feature"] = self.feature
        # Not on a call made inside another (it's found through its parent), nor on the end of one started elsewhere
        # (a provider's webhook is a request too, but not the run that made the call).
        if ctx.run_id is None and ctx.parent_request_id is None and not finish:
            changes["run_id"] = self.run_id
        return replace(ctx, **changes) if changes else ctx


_request: contextvars.ContextVar[Request | None] = contextvars.ContextVar("inference_tracker_request", default=None)


def current(*, finish: bool = False) -> Context:
    ctx, request = _current.get(), _request.get()
    return ctx if request is None else request.fill(ctx, finish=finish)


def set_user(user_id: Any, *, customer_id: Any = None) -> None:
    """Says who the request being served is for. Call it where sign-in is checked:

        def signed_in(token: str = Depends(oauth2)):
            user = check(token)
            inference_tracker.set_user(user.id)
            return user

    Every call the request makes after it is that user's, on any thread or task. Needs the middleware for the app's
    framework; anywhere else (a job, a script) it does nothing: use context(user_id=...) there."""
    request = _request.get()
    if request is None:
        logger.debug("inference_tracker: set_user() outside a request does nothing; use context(user_id=...)")
        return
    try:
        request.tell(user_id, customer_id)
    except Exception:
        logger.exception("inference_tracker: could not set the request's user")


_ID_NAMES = ("id", "user_id", "userId", "sub", "uid", "pk", "identity")


def user_id_of(user: Any) -> str | None:
    """The id in what an app's sign-in gives: the id itself, or an object or dict that has one. None for a visitor
    who isn't signed in."""
    if user is None or isinstance(user, bool):
        return None
    if isinstance(user, (str, int, uuid.UUID)):
        return _clean(user)
    if inspect.isawaitable(user):
        getattr(user, "close", lambda: None)()  # looked up where nothing can be awaited
        return None
    if not isinstance(user, Mapping) and getattr(user, "is_authenticated", True) is False:
        return None
    for name in _ID_NAMES:
        try:
            value = user.get(name) if isinstance(user, Mapping) else getattr(user, name, None)
        except Exception:  # Starlette's BaseUser raises for an identity it doesn't have
            continue
        if isinstance(value, (str, int, uuid.UUID)) and not isinstance(value, bool) and (found := _clean(value)):
            return found
    return None


class context:
    """Values left out are kept from the outer context. flush=True sends what's waiting when the
    block ends: for runtimes that freeze the process after the response (see _client.py). Only the
    outermost block with flush=True flushes: blocks inside it leave it to that one, so nesting them
    costs one flush, not one per block. task_id is run_id's old name: used when there's no run_id.

    Works as a block (with context(...):) and above a function (@context(...))."""

    def __init__(
        self,
        *,
        user_id: Any = None,
        run_id: Any = None,
        feature: Any = None,
        properties: Mapping[str, Any] | None = None,
        customer_id: Any = None,
        group_id: Any = None,
        parent_provider: Any = None,
        parent_request_id: Any = None,
        call_name: Any = None,
        project: Any = None,
        flush: bool = False,
        task_id: Any = None,
    ):
        given = {
            "user_id": user_id,
            "customer_id": customer_id,
            "run_id": run_id if run_id is not None and _clean(run_id) else task_id,
            "group_id": group_id,
            "feature": feature,
            "parent_provider": parent_provider,
            "parent_request_id": parent_request_id,
            "call_name": call_name,
            "project": project,
        }
        self._changes = {k: c for k, v in given.items() if v is not None and (c := _clean(v)) is not None}
        self._properties = clean_properties(properties)
        self._flush = flush
        self._entered: list[tuple[Any, Any]] = []

    def __enter__(self) -> Context:
        changes: dict[str, Any] = dict(self._changes)
        if self._properties:
            changes["properties"] = clean_properties({**_current.get().properties, **self._properties})
        token = _current.set(replace(_current.get(), **changes))
        self._entered.append((token, _flushing.set(True) if self._flush and not _flushing.get() else None))
        return current()

    def __exit__(self, *error: Any) -> None:
        token, flushing = self._entered.pop()
        if flushing is not None:
            _flushing.reset(flushing)
        _current.reset(token)
        if flushing is not None:
            from ._client import flush as _flush

            _flush()

    def _again(self) -> context:
        """The same block for one call of a function: two calls at once each have their own."""
        block = object.__new__(type(self))
        block._changes, block._properties, block._flush = self._changes, self._properties, self._flush
        block._entered = []
        return block

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """@context(...): the whole function runs in the block, and a generator's every step does."""
        if inspect.isasyncgenfunction(fn):

            @functools.wraps(fn)
            async def steps_async(*args: Any, **kwargs: Any) -> Any:
                source = fn(*args, **kwargs)
                try:
                    while True:
                        with self._again():
                            try:
                                item = await source.__anext__()
                            except StopAsyncIteration:
                                return
                        yield item
                finally:
                    await source.aclose()

            return steps_async
        if inspect.isgeneratorfunction(fn):

            @functools.wraps(fn)
            def steps(*args: Any, **kwargs: Any) -> Any:
                source = fn(*args, **kwargs)
                send, value = source.send, None
                while True:
                    with self._again():
                        try:
                            item = send(value)
                        except StopIteration as end:
                            return end.value
                    try:
                        send, value = source.send, (yield item)
                    except GeneratorExit:
                        source.close()
                        raise
                    except BaseException as e:
                        send, value = source.throw, e

            return steps
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                with self._again():
                    return await fn(*args, **kwargs)

            return run_async

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            with self._again():
                return fn(*args, **kwargs)

        return run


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
