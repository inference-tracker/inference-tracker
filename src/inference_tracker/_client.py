"""Collects records in memory and sends them to the ingest endpoint in batches.

    inference_tracker.init("https://<key>@<host>")          # at startup, or before each request: see init()
    inference_tracker.record(record)                         # the wrappers call this; never blocks, never raises
    inference_tracker.flush()                                # send what's waiting now

Two ways to run:
- background=True (default): a thread sends every few seconds, or as soon as a batch is full.
  For processes that keep running between requests (our fal apps, servers).
- background=False: no thread; records go out only on flush(). For runtimes that freeze the
  process once the response is sent (Cloud Functions, Cloud Run's default, Lambda), where a
  background thread can't be relied on. Use context(..., flush=True) to flush at the end of the work.

flush() runs in the app's request, so it is short: one try per batch, for at most flush_timeout
seconds (1 by default), and no waiting on a busy server (429, Retry-After, backoff): what isn't
through stays queued for the next flush. After a flush that didn't get everything through, flushes
are skipped for flush_pause seconds (60 by default), so a slow or down server costs one request a
second, not every request. The background thread and shutdown() keep retrying with growing waits.

Failures never reach the app. Every record ends up either delivered or in the log:
- A busy or broken server (429, 5xx, no answer) is retried with growing waits (or, in flush(), on
  the next flush). A batch that still isn't through when time runs out stays at the front of the
  queue for the next try, and is written once to the "inference_tracker" log as JSON lines
  (`inference_tracker.unsent {...}`).
- A refused batch (any other 4xx) won't be accepted on a retry: it is logged and dropped.
- When the queue is full (the server has been down a long time), the oldest record is logged and dropped.
Every batch tells the server how many records weren't delivered since the last one that got
through (`lost`). Each record has its own id, so a record sent twice is stored once.

The background thread starts with the first record, and again in a forked child (gunicorn's and Celery's workers):
a thread doesn't survive a fork, and what waited in the parent is the parent's to send.

What a run made (output(), see _output.py) goes the same way, one request each, to /api/outputs on the same host.
"""

from __future__ import annotations

import atexit
import dataclasses
import json
import logging
import os
import random
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

from . import _content
from . import _transport as transport
from ._record import Record
from ._version import __version__

logger = logging.getLogger("inference_tracker")

_SDK = {"name": "inference-tracker-python", "version": __version__}

# The repo the app's code lives in, "owner/name", as GitHub writes it. Whoever adds init() knows it, on any host.
REPO_ENV = "INFERENCE_TRACKER_REPO"
_REPO = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}$")
# Without a repo, the name the deploy host gives the running service says roughly where records come from
# (Cloud Run and Cloud Functions, Lambda, Fly, Render, Railway, Azure App Service). Only a hint.
_SERVICE_ENV = (
    "K_SERVICE",
    "AWS_LAMBDA_FUNCTION_NAME",
    "FLY_APP_NAME",
    "RENDER_SERVICE_NAME",
    "RAILWAY_SERVICE_NAME",
    "WEBSITE_SITE_NAME",
)


def clean_repo(repo: Any) -> str | None:
    """ "owner/name" from what init() was given (a GitHub address or a name ending in .git works too), else None."""
    if not isinstance(repo, str):
        return None
    name = re.sub(r"^(?:https?://|git@)?github\.com[/:]", "", repo.strip())
    name = re.sub(r"\.git$", "", name).strip("/")
    return name if _REPO.match(name) else None


# Content is held to these: what waits in memory, and one request's size. A record past the first goes without its own.
_MAX_HELD = 32 * 1024 * 1024
_MAX_BATCH = 4 * 1024 * 1024
_MAX_OUTPUTS = 1000  # outputs waiting to be sent


def host_service() -> str | None:
    for name in _SERVICE_ENV:
        value = os.environ.get(name, "").strip()
        if value:
            return value[:200]
    return None


class Client:
    def __init__(
        self,
        url: str,
        key: str,
        app: str,
        environment: str | None = None,
        *,
        repo: str | None = None,
        background: bool = True,
        batch_size: int = 100,
        flush_interval: float = 5.0,
        max_queue: int = 10_000,
        retry_for: float = 60.0,
        request_timeout: float = 10.0,
        first_retry_delay: float = 1.0,
        flush_timeout: float = 1.0,
        flush_pause: float = 60.0,
        post: Callable[..., transport.Result] = transport.post,
    ):
        self.url, self.key, self.app, self.environment = url, key, app, environment
        self.repo, self.service = repo, host_service()
        self.batch_size, self.flush_interval, self.max_queue = batch_size, flush_interval, max_queue
        self.retry_for, self.request_timeout, self.first_retry_delay = retry_for, request_timeout, first_retry_delay
        self.flush_timeout, self.flush_pause = flush_timeout, flush_pause
        self._post = post
        self._paused_until = 0.0  # time.monotonic() before which flush() doesn't try: the last one failed
        self.outputs_url = urljoin(url, "outputs")  # /api/ingest's neighbour
        self._background = background
        self.reset()

    def reset(self) -> None:
        """Empty, with its own locks: at the start, and in a forked child, where the parent's thread is gone and one of
        its locks may have been held."""
        self._queue: deque[dict[str, Any]] = deque()
        self._outputs: deque[dict[str, Any]] = deque()
        self._sizes: dict[str, int] = {}  # bytes of content of each waiting record that has some, by record id
        self._lock = threading.Lock()  # guards the queues and the counter
        self.lost = 0  # records not delivered since the last batch that got through (reported, then reset)
        self._logged: set[str] = set()  # ids already written to the log, so a retried batch isn't logged twice
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _start(self) -> None:
        """The background thread, with the first record. Called with the lock held."""
        if not self._background or self._thread is not None or self._stop.is_set():
            return
        try:
            self._thread = threading.Thread(target=self._run, name="inference_tracker", daemon=True)
            self._thread.start()
        except RuntimeError:  # the interpreter is shutting down: shutdown() sends what's left
            return
        # A multiprocessing child ends without running atexit, only its own finalizers.
        process, util = sys.modules.get("multiprocessing.process"), sys.modules.get("multiprocessing.util")
        if process is not None and util is not None and process.parent_process() is not None:
            util.Finalize(None, self.shutdown, exitpriority=10)

    # --- adding -------------------------------------------------------------------------

    def record(self, record: Record) -> None:
        try:
            wire = record.to_wire()
            size = _content.size([wire.get("input"), wire.get("output")]) if "input" in wire or "output" in wire else 0
            with self._lock:
                overflow = [self._queue.popleft()] if len(self._queue) >= self.max_queue else []  # oldest first
                for old in overflow:
                    self._sizes.pop(old["id"], None)
                if size and sum(self._sizes.values()) + size > _MAX_HELD:
                    wire = _without_content(wire)
                elif size:
                    self._sizes[wire["id"]] = size
                self._queue.append(wire)
                full = len(self._queue) >= self.batch_size
                self._start()
            self._drop(overflow)
            if full:
                self._wake.set()
        except Exception:
            logger.exception("inference_tracker: could not queue a record")

    def output(self, body: dict[str, Any]) -> None:
        """Queues something a run made (see _output.py)."""
        with self._lock:
            dropped = self._outputs.popleft() if len(self._outputs) >= _MAX_OUTPUTS else None
            self._outputs.append(body)
            self._start()
        if dropped is not None:
            logger.warning("inference_tracker: too many outputs waiting; the oldest isn't sent")

    def pending(self) -> int:
        with self._lock:
            return len(self._queue) + len(self._outputs)

    # --- sending ------------------------------------------------------------------------

    def flush(self, timeout: float | None = None) -> bool:
        """Sends what's waiting, in the app's time: one try per batch, for at most `timeout` seconds
        (flush_timeout when None), never waiting on a busy server. True when nothing is left. After a
        flush that didn't get everything through, flushes are skipped (False) for flush_pause seconds:
        the records stay queued for the next one."""
        try:
            if self.paused():
                return self.pending() == 0
            deadline = time.monotonic() + (self.flush_timeout if timeout is None else timeout)
            done = self._drain(deadline=deadline, mode="flush")
            if not done:
                with self._lock:
                    self._paused_until = time.monotonic() + self.flush_pause
            return done
        except Exception:
            logger.exception("inference_tracker: flush failed")
            return False

    def paused(self) -> bool:
        """Whether flush() skips sending for now, after one that didn't get everything through."""
        with self._lock:
            return time.monotonic() < self._paused_until

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stops the thread and sends what's left, retrying for up to `timeout` seconds."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self._drain(deadline=time.monotonic() + timeout, mode="shutdown")
        except Exception:
            logger.exception("inference_tracker: sending at shutdown failed")

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.flush_interval)
            self._wake.clear()
            if self._stop.is_set():
                return  # shutdown() sends the rest
            try:
                self._drain(deadline=time.monotonic() + self.retry_for, mode="background")
            except Exception:
                logger.exception("inference_tracker: background send failed")

    def _drain(self, deadline: float, mode: str) -> bool:
        """mode: "flush" (one try per batch, no waiting), "background" (retries, stops on shutdown) or
        "shutdown" (retries until the deadline)."""
        while True:
            if _left(deadline) <= 0:
                return self.pending() == 0  # out of time: what's left stays queued
            batch = self._take()
            if not batch:
                return self._send_outputs(deadline, mode)
            if not self._send(batch, deadline, mode):
                # Not sent in time: log it (once) and keep it at the front for the next try.
                self._log_unsent(batch)
                self._put_back(batch)
                return False

    def _send(self, batch: list[dict[str, Any]], deadline: float, mode: str) -> bool:
        """True when the batch is done with (sent, or refused for good); False when time ran out (or, in a
        flush, when the first try didn't get through)."""
        delay = self.first_retry_delay
        while True:
            with self._lock:
                lost = self.lost
            body = {"sdk": _SDK, "app": self.app, "environment": self.environment, "lost": lost, "records": batch}
            if self.repo:
                body["repo"] = self.repo
            if self.service:
                body["service"] = self.service
            result = self._post(self.url, self.key, body, min(self.request_timeout, _left(deadline)))
            if result.outcome == "sent":
                with self._lock:
                    self.lost -= lost
                    self._done_with(batch)
                    self._paused_until = 0.0  # the server is back: flushes try again
                return True
            if result.outcome == "rejected":
                logger.warning(
                    "inference_tracker: ingest refused a batch of %d records (HTTP %s)", len(batch), result.status
                )
                self._log_unsent(batch)
                with self._lock:
                    self.lost += len(batch)
                    self._done_with(batch)
                return True
            if not self._wait(result, delay, deadline, mode):
                return False
            delay = min(delay * 2, 30.0)

    def _wait(self, result: transport.Result, delay: float, deadline: float, mode: str) -> bool:
        """Waits before the next try. False when there isn't one: in a flush (in the app's request: never wait on a busy
        server, the next flush tries again), out of time, or shutting down (shutdown() sends the rest)."""
        if mode == "flush":
            return False
        wait = result.retry_after if result.retry_after is not None else delay * random.uniform(1.0, 1.5)
        if wait > _left(deadline):
            return False
        if mode == "background":
            return not self._stop.wait(wait)
        time.sleep(wait)
        return True

    def _send_outputs(self, deadline: float, mode: str) -> bool:
        """The outputs waiting, one request each. True when none is left."""
        delay = self.first_retry_delay
        while _left(deadline) > 0:
            with self._lock:
                body = self._outputs.popleft() if self._outputs else None
            if body is None:
                return True
            result = self._post(self.outputs_url, self.key, body, min(self.request_timeout, _left(deadline)))
            if result.outcome == "sent":
                delay = self.first_retry_delay
                continue
            if result.outcome == "rejected":
                logger.warning("inference_tracker: an output was refused (HTTP %s)", result.status)
                continue
            with self._lock:
                self._outputs.appendleft(body)
            if not self._wait(result, delay, deadline, mode):
                return False
            delay = min(delay * 2, 30.0)
        with self._lock:
            return not self._outputs

    # --- queue helpers ------------------------------------------------------------------

    def _done_with(self, batch: list[dict[str, Any]]) -> None:
        for wire in batch:
            self._logged.discard(wire["id"])
            self._sizes.pop(wire["id"], None)

    def _take(self) -> list[dict[str, Any]]:
        with self._lock:
            # A long queue (the results of a big batch job, a server that was down) goes in bigger requests.
            # Never past the 1,000 records the server takes at once.
            most = self.batch_size if len(self._queue) < 10 * self.batch_size else 5 * self.batch_size
            most = min(most, max(self.batch_size, 1000))
            batch: list[dict[str, Any]] = []
            size = 0
            while self._queue and len(batch) < most:
                size += self._sizes.get(self._queue[0]["id"], 0)
                if batch and size > _MAX_BATCH:
                    break
                batch.append(self._queue.popleft())
            return batch

    def _put_back(self, batch: list[dict[str, Any]]) -> None:
        with self._lock:
            self._queue.extendleft(reversed(batch))
            overflow = [self._queue.popleft() for _ in range(max(0, len(self._queue) - self.max_queue))]
            for wire in overflow:
                self._sizes.pop(wire["id"], None)
        self._drop(overflow)

    def _drop(self, wires: list[dict[str, Any]]) -> None:
        """Records leaving memory without being sent: logged so they can be recovered, and counted."""
        if wires:
            self._log_unsent(wires)
            with self._lock:
                self.lost += len(wires)
                self._logged.difference_update(w["id"] for w in wires)

    def _log_unsent(self, wires: list[dict[str, Any]]) -> None:
        with self._lock:
            new = [w for w in wires if w["id"] not in self._logged]
            self._logged.update(w["id"] for w in new)
        for wire in new:
            logger.warning("inference_tracker.unsent %s", json.dumps(_without_content(wire), separators=(",", ":")))


def _without_content(wire: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in wire.items() if k not in ("input", "output")}


def _left(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


# --- the process-wide client ---------------------------------------------------------------

_client: Client | None = None
# Other projects this process sends to, by the name init(projects=...) gave them: a client each, with its own key.
_projects: dict[str, Client] = {}
_NOT_YET = object()
_settings: Any = _NOT_YET  # what the last init() was given: a client's values, or None for "nothing to send to"
_client_lock = threading.Lock()
# Called by flush() and shutdown() with their deadline, before sending: for wrappers whose provider SDK
# records a call on its own thread a moment after the call returns (litellm), so it is in this flush.
_before_flush: list[Callable[[float], None]] = []


# The whole setup in one string, like a Sentry DSN: "https://<key>@<host>", the address records go to with the
# key in it. Set in this variable, it wins over what the code passes.
DSN_ENV = "INFERENCE_TRACKER_DSN"
DEFAULT_PATH = "/api/ingest"
# "1" keeps each call's input and output on its record, "0" never does; set, it wins over what the code passes.
CONTENT_ENV = "INFERENCE_TRACKER_CONTENT"
_keeps_content = False
_unrouted: set[str] = set()  # projects without a string, said once each


def project_env(name: str) -> str:
    """The variable that replaces a project's string: INFERENCE_TRACKER_DSN_SUPPORT for "support"."""
    return DSN_ENV + "_" + re.sub(r"[^A-Z0-9]", "_", name.upper())


def _project_dsns(projects: Any) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for name, value in dict(projects or {}).items():
        name = str(name).strip()
        if not name:
            continue
        env = os.environ.get(project_env(name))
        dsn = parse_dsn(env) if env else None
        if env and dsn is None:
            logger.warning("inference_tracker: %s isn't a https://<key>@<host> string; ignored", project_env(name))
        dsn = dsn or parse_dsn(value)
        if dsn is None:
            logger.warning(
                "inference_tracker: project %r has no https://<key>@<host> string (or %s); its calls won't be sent",
                name,
                project_env(name),
            )
            continue
        found[name] = dsn
    return found


def parse_dsn(dsn: Any) -> tuple[str, str] | None:
    """(url, key) from "https://<key>@<host>[/path]", None when it isn't one. The path is /api/ingest unless given."""
    if not isinstance(dsn, str):
        return None
    try:
        parts = urlsplit(dsn.strip())
        if parts.scheme not in ("http", "https") or not parts.username or not parts.hostname or parts.password:
            return None
        host = parts.hostname + (f":{parts.port}" if parts.port else "")
        path = parts.path if parts.path not in ("", "/") else DEFAULT_PATH
        return f"{parts.scheme}://{host}{path}", unquote(parts.username)
    except ValueError:
        return None


def init(
    url: str | None = None,
    key: str | None = None,
    app: str | None = None,
    environment: str | None = None,
    repo: str | None = None,
    content: bool = False,
    **options: Any,
) -> Client | None:
    """Starts sending.

        inference_tracker.init("https://<key>@<host>", environment="prod", repo="acme/photos-api")

    The first argument is the string the product gives when a key is made: where records go, with the key in it.
    INFERENCE_TRACKER_DSN, when set, wins over it, so it can be replaced without changing the code. Nothing else
    from the environment changes where records go: an old INFERENCE_TRACKER_URL or INFERENCE_TRACKER_KEY is ignored.
    The environment comes from INFERENCE_TRACKER_ENVIRONMENT when not passed.

    repo is the GitHub repository this code lives in, "owner/name": it goes with every batch, so the product
    shows which repo is recording (INFERENCE_TRACKER_REPO when not passed). Without one, the deploy host's name
    for the running service is sent as a hint.

    The older form, init(url=..., key=..., app=...), works as before: there INFERENCE_TRACKER_URL and
    INFERENCE_TRACKER_KEY win over what's passed, and INFERENCE_TRACKER_APP fills in the app. Without a url and key
    (and, in the older form, an app) nothing is sent and every call stays a no-op.

    Safe to call from several threads at once, and cheap to call again: with the same values it returns the
    client already running, so an app can call it at the start of every request instead of keeping a flag of
    its own. Other values replace the client (the old one sends what it has, without holding up the others).

    projects names other projects this process sends some calls to, each with its own string:

        inference_tracker.init(DSN, projects={"support": SUPPORT_DSN})
        with inference_tracker.context(project="support"):
            ...  # sent with the support project's key

    INFERENCE_TRACKER_DSN_SUPPORT (the name in capitals, other characters as _) wins over the string passed for
    it. A call in a project without a string is not sent at all, never with another project's key.

    content=True also keeps what was sent and what came back on each record, without files and keys: see _content.py.
    Off by default. INFERENCE_TRACKER_CONTENT, when set, wins ("1" on, "0" off)."""
    global _client, _settings, _projects, _keeps_content
    attach = options.pop("attach", True)
    project_dsns = _project_dsns(options.pop("projects", None))
    env_dsn = os.environ.get(DSN_ENV)
    dsn = parse_dsn(env_dsn) if env_dsn else None
    if env_dsn and dsn is None:
        logger.warning("inference_tracker: %s isn't a https://<key>@<host> string; ignored", DSN_ENV)
    dsn = dsn or (parse_dsn(url) if key is None else None)
    if dsn is not None:
        url, key = dsn
        app = app or os.environ.get("INFERENCE_TRACKER_APP") or ""  # the key decides the project
    else:
        url = os.environ.get("INFERENCE_TRACKER_URL") or url
        key = os.environ.get("INFERENCE_TRACKER_KEY") or key
        app = app or os.environ.get("INFERENCE_TRACKER_APP")
    environment = environment or os.environ.get("INFERENCE_TRACKER_ENVIRONMENT")
    given = repo or os.environ.get(REPO_ENV)
    repo = clean_repo(given)
    if given and repo is None:
        logger.warning("inference_tracker: repo %r isn't an owner/name; ignored", given)
    switch = os.environ.get(CONTENT_ENV, "").strip().lower()
    content = switch in ("1", "true", "yes", "on") if switch else bool(content)
    main = (url, key, app, environment, repo, options) if url and key and (app or dsn is not None) else None
    settings = None
    if main or project_dsns:
        settings = (main, sorted(project_dsns.items()), environment, repo, content, options)
    with _client_lock:
        if settings == _settings and (settings is None or _client is not None or _projects):
            return _client  # the same values again: nothing to do (and, without values, said once already)
        old = [c for c in (_client, *_projects.values()) if c is not None]
        try:
            _client = Client(url, key, app or "", environment, repo=repo, **options) if main is not None else None  # type: ignore[arg-type]
            _projects = {
                name: Client(u, k, "", environment, repo=repo, **options) for name, (u, k) in project_dsns.items()
            }
        except Exception:
            logger.exception("inference_tracker: could not start; records won't be sent")
            _client, _projects = None, {}
        _settings = settings if _client is not None or _projects else None
        _keeps_content = content
        new = _client
        started = _client is not None or bool(_projects)
    if settings is None:
        logger.warning("inference_tracker: no address and key set; records won't be sent")
    elif main is None:
        logger.warning("inference_tracker: no string for the main project: only calls in a named project are sent")
    for c in old:
        c.shutdown()  # outside the lock: calls that come meanwhile already see the new clients
    if started and attach:
        from . import _attach

        _attach.attach()
    return new


def active() -> bool:
    """Whether records are being kept: the wrappers do nothing (read no answer, parse no body) when not."""
    return _client is not None or bool(_projects)


def keep(value: Any) -> Any:
    """A record's `input` or `output` from what a wrapper has: None unless the app asked for content."""
    return _content.keep(value() if callable(value) else value) if _keeps_content and active() else None


def keeps_content() -> bool:
    """Whether the wrappers should gather what was sent and what came back."""
    return _keeps_content and active()


def client_of(project: str | None) -> Client | None:
    """The client a project's records go through. None, said once, for a project without a string."""
    client = _projects.get(project) if project else _client
    if client is None and project and active() and project not in _unrouted:
        _unrouted.add(project)
        logger.warning("inference_tracker: no string for project %r; its calls aren't sent", project)
    return client


def record(r: Record) -> None:
    """Queues a record with its project's client. One in a project without a string is dropped (said once)."""
    client = client_of(r.project)
    if client is not None:
        client.record(r)


def record_yours(r: Record) -> None:
    """Records a call the library doesn't know, as `inference_tracker.record(Record(provider=..., model=...))`.
    Its `input` and `output` are kept only when the app asked for content, and by the same rules."""
    if r.input is not None or r.output is not None:
        kept = _content.keep if _keeps_content else lambda _: None
        r = dataclasses.replace(r, input=kept(r.input), output=kept(r.output))
    record(r)


def _clients() -> list[Client]:
    return [c for c in (_client, *_projects.values()) if c is not None]


def flush(timeout: float | None = None) -> bool:
    """Sends what's waiting, briefly: see Client.flush. `timeout` defaults to init's flush_timeout (1 second)."""
    clients = _clients()
    if not clients:
        return True
    timeout = clients[0].flush_timeout if timeout is None else timeout
    if not all(c.paused() for c in clients):
        started = time.monotonic()
        _wait_for_late_records(started + timeout / 2)  # half of the time at most, the rest is for sending
        timeout = max(timeout / 2, timeout - (time.monotonic() - started))
    if len(clients) == 1:
        return clients[0].flush(timeout)
    done: list[bool] = []
    threads = [threading.Thread(target=lambda c=c: done.append(c.flush(timeout)), daemon=True) for c in clients]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 1)
    return len(done) == len(clients) and all(done)


def shutdown(timeout: float = 5.0) -> None:
    clients = _clients()
    if clients:
        _wait_for_late_records(time.monotonic() + timeout)
        for c in clients:
            c.shutdown(timeout)


def _wait_for_late_records(deadline: float) -> None:
    for hook in list(_before_flush):
        try:
            hook(deadline)
        except Exception:
            logger.exception("inference_tracker: waiting for records before a flush failed")


def _in_forked_child() -> None:
    global _client_lock
    _client_lock = threading.Lock()
    transport.forked = True
    for c in _clients():
        c.reset()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_in_forked_child)
atexit.register(shutdown)
