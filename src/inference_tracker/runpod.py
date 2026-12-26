"""Tracks calls to RunPod serverless endpoints (https://api.runpod.ai/v2/<endpoint id>/...), made with the runpod
package or over plain HTTP.

    import inference_tracker

    inference_tracker.init(...)                      # the runpod package's calls are seen from here on
    endpoint = runpod.Endpoint("abc123xyz")
    job = endpoint.run({"input": {...}}); job.output(timeout=600)

    http = inference_tracker.runpod.track_http(requests.Session())   # or httpx.Client, httpx.AsyncClient
    http.post("https://api.runpod.ai/v2/abc123xyz/run", json={"input": {...}})

How RunPod's serverless API works (docs.runpod.io/serverless/endpoints/operation-reference, read 2026-12-13): a job
is sent with POST /v2/<endpoint>/run, which answers {"id": job id, "status": "IN_QUEUE"} at once, or with POST
/runsync, which waits (90 seconds by default, ?wait=<ms> up to 570000) and answers with the result, or with the job
still IN_QUEUE / IN_PROGRESS when the wait ran out. The app then asks GET /status/<id> (or /status-sync/<id>, which
waits) until the status is COMPLETED, FAILED, CANCELLED or TIMED_OUT. An ended job's answer carries delayTime (in
the queue) and executionTime (running on a worker), in milliseconds. The runpod package does the same with its
own requests.Session (Endpoint.run, run_sync, Job.status, output, cancel), so init() sees its calls like any
session's.

What is recorded:
- /run: a "start" record with the job id as request id; the /status (or /status-sync, /stream) answer that says the
  job ended is the "finish": ok, or "failed" / "timed_out" with RunPod's error message, or "cancelled". POST
  /cancel/<id> finishes it as "cancelled". The status may be asked with another watched session than the one that
  sent the job.
- /runsync that answers the ended job: one "call" record. One that answers while the job still runs: a "start",
  finished by the status answer as for /run.
- a /run or /runsync RunPod refused (an error answer): one "call" record with "http_<status>" and its message; one
  that got no answer (a timeout, a broken connection): one "call" record with the exception's class name
  ("cancelled" when the app cancelled it). It may have run: RunPod warns that sending it again can bill twice.
- A job sent from another process (another server, a worker, a scheduled task) and seen ended here, by its status
  or a cancel: a "finish" record of its own, once, which the server joins to the start by the job id. It carries
  this process's context (user, task) when there is one.
- Jobs answered to a webhook aren't seen ending: finish them with webhook(body).

Units on the finish: delay_seconds and execution_seconds, from RunPod's delayTime and executionTime. RunPod bills an
endpoint's workers by the second, by the hour per endpoint; the server shares an hour's bill over the jobs that
ran on that endpoint in it. Nothing of the input or output is recorded, only RunPod's policy settings that
change what runs (executionTimeout, lowPriority, ttl).

The model is the endpoint id. Health, purge-queue, retry and other paths pass through unseen. The call itself is
never changed, and tracking never raises: a problem in it is logged and the call goes on.

Code running inside a RunPod worker that makes AI calls of its own: inside(job) makes the job the worker is serving
the parent of every tracked call in the block; inside(job, end=True) also records the job's end there, for jobs whose
sender never asks how they ended.

The runpod package's asyncio client (runpod.AsyncioEndpoint) uses aiohttp, watched like the others. RunPod's
OpenAI-compatible route (/v2/<endpoint>/openai/v1, vLLM workers) is recorded by the openai module, as provider
"runpod" with the endpoint id in the settings. Pods aren't serverless endpoints: calls to a pod's own address
(<pod>-<port>.proxy.runpod.net) aren't recorded.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

from . import _attach, _client, _http
from ._context import Context, context, current
from ._record import Record, cancelled, error_message, error_name

logger = logging.getLogger("inference_tracker")

PROVIDER = "runpod"
HOSTS = frozenset({"api.runpod.ai"})
# The job's policy settings copied onto the record: they say how long it may run and how it's queued.
POLICY = ("executionTimeout", "lowPriority", "ttl")
# Jobs sent and not seen ended yet, by id, shared by every watched session. Beyond this many, the oldest is forgotten.
MAX_OPEN = 1000
# An ended job's status → the error type of its finish (None: it worked).
ENDED = {"COMPLETED": None, "FAILED": "failed", "TIMED_OUT": "timed_out", "CANCELLED": "cancelled"}

_PATH = re.compile(
    r"^/v2/(?P<endpoint>[^/]+)/(?P<op>run|runsync|status|status-sync|stream|cancel)(?:/(?P<id>[^/]+))?/?$"
)

_open: OrderedDict[str, _Call] = OrderedDict()
_open_lock = threading.Lock()
# Jobs whose end this process has recorded, so asking again after the end records nothing more.
_ended: OrderedDict[str, None] = OrderedDict()


def track_http(client: Any) -> Any:
    """Watches an httpx.Client, httpx.AsyncClient, requests.Session or aiohttp.ClientSession for calls to RunPod
    serverless endpoints, and
    returns the same client. After init(), sessions are watched without it. See the module docstring."""
    try:
        watcher = _HttpWatcher()
        _attach.learn(watcher)
        if not _http.watch(client, watcher):
            logger.warning("inference_tracker: can't watch a %s for RunPod calls", type(client).__name__)
    except Exception:
        logger.exception("inference_tracker: could not watch a client for RunPod calls")
    return client


@contextmanager
def inside(job: Any = None, *, end: bool = False) -> Generator[Context, None, None]:
    """In a RunPod worker's handler: every tracked call in the block gets the job being served as its parent.

        def handler(job):
            with inference_tracker.runpod.inside(job, end=True):
                ...

    `job` is the job RunPod hands the handler ({"id": ..., "input": ...}) or its id. Without an id, the block runs
    as if inside() weren't there.

    end=True also records the job's end when the block ends: a "finish" with the job id, the endpoint id
    (RUNPOD_ENDPOINT_ID, which RunPod sets in its workers) and the block's time as execution_seconds; failed, with
    the exception's class name and message, when the block raises. For jobs whose sender never asks how they
    ended (it sends to /run and the worker saves the result itself): without an end, a job can't be given its
    share of the endpoint's bill."""
    job_id = job.get("id") if isinstance(job, Mapping) else job
    if not isinstance(job_id, str) or not job_id:
        logger.debug("inference_tracker: no RunPod job id, so calls in this block get no parent")
        yield current()
        return
    started = (time.time(), time.monotonic())
    try:
        with context(parent_provider=PROVIDER, parent_request_id=job_id) as ctx:
            yield ctx
    except BaseException as e:
        if end:  # recorded outside the job's context: the job's end isn't a call made inside the job
            _worker_end(job_id, started, e)
        raise
    if end:
        _worker_end(job_id, started, None)


def _worker_end(job_id: str, started: tuple[float, float], error: BaseException | None) -> None:
    try:
        if not _client.active():
            return
        seconds = round(time.monotonic() - started[1], 3)
        stopped = error is not None and cancelled(error)
        error_type = None if error is None else "cancelled" if stopped else error_name(error)
        _client.record(
            Record.new(
                PROVIDER,
                os.environ.get("RUNPOD_ENDPOINT_ID") or None,
                phase="finish",
                request_id=job_id,
                status="error" if error_type else "ok",
                error_type=error_type,
                error_message=error_message(error) if error is not None and not stopped else None,
                started_at=round(started[0], 3),  # when the worker took the job; the sender's start is earlier
                duration_s=seconds,
                units={"execution_seconds": seconds},
            )
        )
    except Exception:
        logger.exception("inference_tracker: could not record a RunPod job's end")


def webhook(body: Any, *, model: str | None = None) -> Record | None:
    """Records the "finish" of a job whose result RunPod sent to a webhook. `body` is the webhook's JSON (the job's
    status answer: id, status, error, delayTime, executionTime...). The endpoint isn't in it; pass `model` (the
    endpoint id) when you know it, otherwise the server takes it from the start record. Call it inside the user's
    context when the user is known. Returns the record, or None when the body isn't an ended job."""
    try:
        if not _client.active() or not isinstance(body, Mapping):
            return None
        job_id, status = body.get("id"), body.get("status")
        if not isinstance(job_id, str) or not job_id or status not in ENDED:
            return None
        call = _peek(job_id)
        if call is not None:  # sent from this process: its start has the user, task and time
            call.finish(ENDED[status], _units(body), _message(body, status), body.get("output"))
            return call.last
        _ended_now(job_id)
        error_type = ENDED[status]
        record = Record.new(
            PROVIDER,
            model,
            phase="finish",
            request_id=job_id,
            status="error" if error_type else "ok",
            error_type=error_type,
            error_message=_message(body, status),
            units=_units(body),
            output=_client.keep(body.get("output")) if error_type is None else None,
        )
        _client.record(record)
        return record
    except Exception:
        logger.exception("inference_tracker: could not record a RunPod webhook")
        return None


# --- one call ----------------------------------------------------------------------------------


class _Call:
    """The record of one job while this process follows it."""

    def __init__(self, model: str | None, settings: dict[str, Any], started: tuple[float, float], input: Any = None):
        started_at, self._clock = started
        self.record = Record.new(
            PROVIDER, model, phase="start", started_at=started_at, settings=settings, input=_client.keep(input)
        )
        self.done = False
        self.last: Record | None = None

    def sent(self, job_id: str) -> None:
        self.record.request_id = job_id
        _client.record(self.record)
        with _open_lock:
            _open[job_id] = self
            while len(_open) > MAX_OPEN:
                _open.popitem(last=False)

    def finish(
        self, error_type: str | None, units: dict[str, float], message: str | None = None, answer: Any = None
    ) -> None:
        if self.done:
            return
        self.done = True
        start = self.record
        _ended_now(start.request_id)
        self.last = Record.new(
            PROVIDER,
            start.model,
            phase="finish",
            request_id=start.request_id,
            status="error" if error_type else "ok",
            error_type=error_type,
            error_message=message if error_type and error_type != "cancelled" else None,
            duration_s=self._elapsed(),
            units=units,
            output=_client.keep(answer) if error_type is None else None,
            **start.who(),
        )
        _client.record(self.last)

    def completed(
        self,
        job_id: str | None,
        error_type: str | None,
        units: dict[str, float] | None = None,
        stopped: bool = False,
        message: str | None = None,
        answer: Any = None,
    ) -> None:
        """The whole call seen in one answer (or none): one "call" record."""
        if self.done:
            return
        self.done = True
        r = self.record
        r.phase, r.request_id = "call", job_id
        r.status, r.error_type = (
            ("cancelled" if stopped or error_type == "cancelled" else "error" if error_type else "ok"),
            error_type,
        )
        r.error_message = message if error_type and not stopped and error_type != "cancelled" else None
        r.duration_s, r.units = self._elapsed(), dict(units or {})
        r.output = _client.keep(answer) if error_type is None else None
        _client.record(r)
        self.last = r

    def _elapsed(self) -> float:
        return round(time.monotonic() - self._clock, 3)


# --- over HTTP ---------------------------------------------------------------------------------------


class _HttpWatcher:
    name = "runpod"

    def accepts(self, host: str) -> bool:
        return host in HOSTS

    def wants_body(self, ex: _http.Exchange) -> bool:
        op, _, job_id = _route(ex)
        if op in ("run", "runsync"):
            return True  # the job id is in it; a refused one says why
        return op in ("status", "status-sync", "stream") and ex.ok and not _was_ended(job_id)

    def seen(self, ex: _http.Exchange) -> None:
        op, endpoint, job_id = _route(ex)
        if op in ("run", "runsync"):
            self._sent(ex, endpoint)
        elif op in ("status", "status-sync", "stream") and ex.ok and isinstance(ex.body, Mapping):
            status = ex.body.get("status")
            if status in ENDED:
                _ended_seen(
                    endpoint, job_id, ENDED[status], _units(ex.body), _message(ex.body, status), ex.body.get("output")
                )
        elif op == "cancel" and ex.ok:
            _ended_seen(endpoint, job_id, "cancelled", {}, None)

    def failed(self, ex: _http.Exchange) -> None:
        op, endpoint, _ = _route(ex)
        if op in ("run", "runsync") and (call := _start(ex, endpoint)) is not None:
            call.completed(None, _http.error_type(ex), stopped=cancelled(ex.error), message=_http.error_message(ex))

    def _sent(self, ex: _http.Exchange, endpoint: str | None) -> None:
        call = _start(ex, endpoint)
        if call is None:
            return
        body = ex.body if isinstance(ex.body, Mapping) else {}
        job_id = body.get("id")
        job_id = job_id if isinstance(job_id, str) and job_id else None
        if not ex.ok:
            call.completed(job_id, f"http_{ex.status}", message=_http.error_message(ex))
            return
        status = body.get("status")
        if status in ENDED:  # runsync with the result, or a job that ended at once
            call.completed(
                job_id, ENDED[status], _units(body), message=_message(body, status), answer=body.get("output")
            )
        elif job_id is None:
            call.completed(None, "no_job_id")
        else:
            call.sent(job_id)


def _start(ex: _http.Exchange, endpoint: str | None) -> _Call | None:
    if not _client.active():
        return None
    try:
        body = ex.request_json()
        policy = body.get("policy") if isinstance(body, Mapping) else None
        settings = {}
        if isinstance(policy, Mapping):
            settings = {k: policy[k] for k in POLICY if isinstance(policy.get(k), (int, float, bool, str))}
        asked = body.get("input") if isinstance(body, Mapping) else None
        return _Call(endpoint, settings, (ex.started_at, ex.clock), asked)
    except Exception:
        logger.exception("inference_tracker: could not start tracking a RunPod call")
        return None


def _route(ex: _http.Exchange) -> tuple[str | None, str | None, str | None]:
    """What a request to RunPod was: (the operation, the endpoint id, the job id in the URL)."""
    match = _PATH.match(ex.path)
    if match is None:
        return None, None, None
    op = match["op"]
    method = "GET" if op in ("status", "status-sync", "stream") else "POST"
    if ex.method != method or (op in ("run", "runsync")) == bool(match["id"]):
        return None, None, None
    return op, match["endpoint"], match["id"]


def _ended_seen(
    endpoint: str | None,
    job_id: Any,
    error_type: str | None,
    units: dict[str, float],
    message: str | None,
    answer: Any = None,
) -> None:
    """A job seen ended: the finish of the call this process follows, or, for a job sent elsewhere (another
    process, server or worker), a finish of its own that the server joins to the start by the job id. Once."""
    if not isinstance(job_id, str) or not job_id or _was_ended(job_id):
        return
    call = _peek(job_id)
    if call is not None:
        call.finish(error_type, units, message, answer)
        return
    _ended_now(job_id)
    ran = units.get("delay_seconds", 0) + units.get("execution_seconds", 0)
    _client.record(
        Record.new(
            PROVIDER,
            endpoint,
            phase="finish",
            request_id=job_id,
            status="error" if error_type else "ok",
            error_type=error_type,
            error_message=message if error_type and error_type != "cancelled" else None,
            # When it was sent, at the latest: RunPod's queue and run time before now. The start, where it was
            # recorded, is earlier and wins.
            started_at=round(time.time() - ran, 3) if ran else None,
            units=units,
            output=_client.keep(answer) if error_type is None else None,
        )
    )


def _ended_now(job_id: Any) -> None:
    with _open_lock:
        _open.pop(job_id, None)
        _ended[job_id] = None
        while len(_ended) > MAX_OPEN:
            _ended.popitem(last=False)


def _was_ended(job_id: Any) -> bool:
    with _open_lock:
        return job_id in _ended


def _peek(job_id: Any) -> _Call | None:
    with _open_lock:
        return _open.get(job_id)


def _units(body: Mapping[str, Any]) -> dict[str, float]:
    """An ended job's time in the queue and on a worker, in seconds."""
    out = {}
    for key, unit in (("delayTime", "delay_seconds"), ("executionTime", "execution_seconds")):
        v = body.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
            out[unit] = round(v / 1000, 3)
    return out


def _message(body: Mapping[str, Any], status: Any) -> str | None:
    if ENDED.get(status) in (None, "cancelled"):
        return None
    return error_message(body) or error_message(body.get("output"))
