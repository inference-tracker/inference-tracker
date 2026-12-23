"""RunPod serverless endpoints over plain HTTP: track_http() on httpx and requests sessions, and sessions nobody
wrapped once init() attached (the runpod package's own requests.Session among them), with RunPod's servers stood in
by a fake that answers as its operation reference shows (docs.runpod.io/serverless/endpoints/operation-reference,
read 2026-12-13). Nothing here calls RunPod."""

import asyncio
import json

import pytest

httpx = pytest.importorskip("httpx")
requests = pytest.importorskip("requests")

import inference_tracker  # noqa: E402
from inference_tracker import Record, _attach, context  # noqa: E402
from inference_tracker import runpod as tracked  # noqa: E402
from inference_tracker.runpod import track_http  # noqa: E402

ENDPOINT = "abc123xyz"
BASE = f"https://api.runpod.ai/v2/{ENDPOINT}"
BODY = {
    "input": {"prompt": "my kid at the beach", "image": "https://cdn.example.com/in.png"},
    "policy": {"executionTimeout": 900000, "lowPriority": False},
}
DONE = {
    "status": "COMPLETED",
    "delayTime": 824,
    "executionTime": 3391,
    "output": {"image": "https://cdn.example.com/out.png"},
}


class FakeRunpod:
    """Answers like api.runpod.ai. `statuses` are the status answers, in turn (the last one repeats); `runsync` is
    what /runsync answers (it waited for the result by default); `send` is (status, body) to answer /run and
    /runsync with instead."""

    def __init__(self):
        self.n = 0
        self.statuses = [{"status": "IN_QUEUE"}, {"status": "IN_PROGRESS"}, DONE]
        self.runsync = DONE
        self.send = None
        self.bodies = []

    def answer(self, method, url, content):
        path = httpx.URL(url).path
        prefix = f"/v2/{ENDPOINT}/"
        op, _, job = path.removeprefix(prefix).partition("/")
        if method == "POST" and op in ("run", "runsync") and not job:
            self.bodies.append(json.loads(content))
            if self.send:
                return self.send
            self.n += 1
            if op == "run":
                return 200, {"id": f"job-{self.n}", "status": "IN_QUEUE"}
            return 200, {"id": f"sync-job-{self.n}", **self.runsync}
        if method == "GET" and op in ("status", "status-sync", "stream") and job:
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return 200, {"id": job, **status}
        if method == "POST" and op == "cancel" and job:
            return 200, {"id": job, "status": "CANCELLED"}
        if method == "GET" and op == "health":
            return 200, {"jobs": {"completed": 1}, "workers": {"idle": 1}}
        return 404, {"error": "not found"}

    def httpx(self, request):
        status, body = self.answer(request.method, str(request.url), request.content)
        return httpx.Response(status, json=body)


class Adapter(requests.adapters.BaseAdapter):
    def __init__(self, fake):
        super().__init__()
        self.fake = fake

    def send(self, request, **kwargs):
        status, body = self.fake.answer(request.method, request.url, request.body)
        response = requests.Response()
        response.status_code = status
        response.headers = requests.structures.CaseInsensitiveDict({"content-type": "application/json"})
        response._content = json.dumps(body).encode()
        response.request, response.url = request, request.url
        return response

    def close(self):
        pass


@pytest.fixture
def rp():
    return FakeRunpod()


@pytest.fixture(autouse=True)
def no_open_jobs():
    tracked._open.clear()
    tracked._ended.clear()


@pytest.fixture
def sent(monkeypatch):
    out: list[Record] = []
    monkeypatch.setattr(inference_tracker._client, "record", out.append)
    monkeypatch.setattr(inference_tracker._client, "active", lambda: True)
    return out


def phases(sent):
    return [(r.phase, r.model, r.request_id, r.status, r.error_type) for r in sent]


def session(fake):
    s = requests.Session()
    s.mount("https://", Adapter(fake))
    return s


async def app_flow(http):
    """What an app does: send the job, then ask its status until it ends."""
    job = (await http.post(f"{BASE}/run", json=BODY, headers={"Authorization": "Bearer k"})).json()
    while True:
        status = (await http.get(f"{BASE}/status/{job['id']}")).json()
        if status["status"] not in ("IN_QUEUE", "IN_PROGRESS"):
            return status


def test_run_and_status_is_a_start_and_a_finish_with_the_job_s_times(rp, sent):
    async def main():
        async with track_http(httpx.AsyncClient(transport=httpx.MockTransport(rp.httpx))) as http:
            with context(user_id="u1", run_id="t1", feature="f1", properties={"plan": "pro"}):
                return await app_flow(http)

    assert asyncio.run(main())["output"] == DONE["output"]  # the app reads RunPod's answer, unchanged
    assert phases(sent) == [("start", ENDPOINT, "job-1", None, None), ("finish", ENDPOINT, "job-1", "ok", None)]
    start, finish = sent
    assert start.settings == {"executionTimeout": 900000, "lowPriority": False}
    assert finish.units == {"delay_seconds": 0.824, "execution_seconds": 3.391}
    assert (finish.feature, finish.properties) == ("f1", {"plan": "pro"})
    assert (finish.user_id, finish.task_id) == ("u1", "t1")
    assert rp.bodies == [BODY]  # what RunPod received is the app's body
    wire = json.dumps([r.to_wire() for r in sent])
    assert "kid" not in wire and "https://" not in wire  # no input, no output


def test_a_runsync_answered_with_the_result_is_one_call(rp, sent):
    http = track_http(session(rp))
    with context(user_id="u1"):
        assert http.post(f"{BASE}/runsync", json=BODY).json()["output"] == DONE["output"]
    assert phases(sent) == [("call", ENDPOINT, "sync-job-1", "ok", None)]
    assert sent[0].units == {"delay_seconds": 0.824, "execution_seconds": 3.391}
    assert sent[0].user_id == "u1"


def test_a_runsync_still_running_is_finished_by_its_status(rp, sent):
    rp.runsync = {"status": "IN_PROGRESS"}
    rp.statuses = [{"status": "FAILED", "error": "CUDA out of   memory", "delayTime": 10, "executionTime": 2000}]
    http = track_http(httpx.Client(transport=httpx.MockTransport(rp.httpx)))
    job = http.post(f"{BASE}/runsync?wait=1000", json=BODY).json()
    http.get(f"{BASE}/status-sync/{job['id']}?wait=60000")
    assert phases(sent) == [
        ("start", ENDPOINT, "sync-job-1", None, None),
        ("finish", ENDPOINT, "sync-job-1", "error", "failed"),
    ]
    assert sent[1].error_message == "CUDA out of memory"
    assert sent[1].units == {"delay_seconds": 0.01, "execution_seconds": 2.0}


def test_a_failed_runsync_is_one_failed_call_with_its_message(rp, sent):
    rp.runsync = {"status": "FAILED", "error": "handler raised: bad input"}
    http = track_http(session(rp))
    http.post(f"{BASE}/runsync", json=BODY)
    assert phases(sent) == [("call", ENDPOINT, "sync-job-1", "error", "failed")]
    assert sent[0].to_wire()["error.message"] == "handler raised: bad input"


def test_timed_out_and_cancelled_jobs_finish_with_a_code(rp, sent):
    http = track_http(httpx.Client(transport=httpx.MockTransport(rp.httpx)))
    rp.statuses = [{"status": "TIMED_OUT"}]
    a = http.post(f"{BASE}/run", json=BODY).json()["id"]
    http.get(f"{BASE}/status/{a}")
    b = http.post(f"{BASE}/run", json=BODY).json()["id"]
    http.post(f"{BASE}/cancel/{b}")
    http.get(f"{BASE}/status/{b}")  # asked again after it ended: nothing more
    assert [(r.phase, r.request_id, r.status, r.error_type, r.error_message) for r in sent] == [
        ("start", "job-1", None, None, None),
        ("finish", "job-1", "error", "timed_out", None),
        ("start", "job-2", None, None, None),
        ("finish", "job-2", "error", "cancelled", None),
    ]


def test_a_refused_run_is_one_failed_call(rp, sent):
    rp.send = (401, {"error": "Unauthorized"})
    http = track_http(session(rp))
    assert http.post(f"{BASE}/run", json=BODY).status_code == 401
    assert phases(sent) == [("call", ENDPOINT, None, "error", "http_401")]
    assert sent[0].to_wire()["error.message"] == "Unauthorized"


def test_a_run_without_an_answer_is_one_call_with_the_exception(rp, sent):
    def broken(request):
        raise httpx.ConnectTimeout("timed out")

    http = track_http(httpx.Client(transport=httpx.MockTransport(broken)))
    with pytest.raises(httpx.ConnectTimeout):
        http.post(f"{BASE}/run", json=BODY)
    assert phases(sent) == [("call", ENDPOINT, None, "error", "ConnectTimeout")]


def test_a_status_from_another_session_finishes_it_and_other_calls_pass_unseen(rp, sent):
    a = track_http(httpx.Client(transport=httpx.MockTransport(rp.httpx)))
    b = track_http(session(rp))
    rp.statuses = [DONE]
    job = a.post(f"{BASE}/run", json=BODY).json()["id"]
    b.get(f"{BASE}/health")
    b.get(f"{BASE}/stream/{job}")
    b.get(f"{BASE}/status/{job}")  # asked again after it ended: nothing more
    assert phases(sent) == [("start", ENDPOINT, "job-1", None, None), ("finish", ENDPOINT, "job-1", "ok", None)]


def test_a_job_sent_elsewhere_and_seen_ended_here_gets_one_finish(rp, sent):
    http = track_http(httpx.Client(transport=httpx.MockTransport(rp.httpx)))
    rp.statuses = [{"status": "IN_PROGRESS"}, DONE]
    with context(user_id="u1"):
        for _ in range(3):  # running, ended, asked again
            http.get(f"{BASE}/status/job-from-a-worker")
        http.post(f"{BASE}/cancel/other-job")
    assert phases(sent) == [
        ("finish", ENDPOINT, "job-from-a-worker", "ok", None),
        ("finish", ENDPOINT, "other-job", "error", "cancelled"),
    ]
    assert sent[0].user_id == "u1" and sent[0].units == {"delay_seconds": 0.824, "execution_seconds": 3.391}
    assert sent[0].started_at is not None and sent[1].started_at is None


def test_webhook_finishes_a_job_sent_here_or_elsewhere(rp, sent):
    http = track_http(session(rp))
    with context(user_id="u1"):
        job = http.post(f"{BASE}/run", json={**BODY, "webhook": "https://app.example.com/hook"}).json()["id"]
    record = tracked.webhook({"id": job, **DONE})
    assert (record.phase, record.status, record.user_id, record.units["execution_seconds"]) == (
        "finish",
        "ok",
        "u1",
        3.391,
    )
    other = tracked.webhook({"id": "job-elsewhere", "status": "FAILED", "error": "boom"}, model=ENDPOINT)
    assert (other.model, other.request_id, other.error_type, other.error_message) == (
        ENDPOINT,
        "job-elsewhere",
        "failed",
        "boom",
    )
    assert tracked.webhook({"id": "x", "status": "IN_PROGRESS"}) is None
    assert tracked.webhook("not a body") is None


def test_inside_with_end_records_the_job_s_end_in_the_worker(sent, monkeypatch):
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", ENDPOINT)
    with tracked.inside({"id": "job-1", "input": {}}, end=True):
        pass
    with pytest.raises(ValueError):
        with tracked.inside({"id": "job-2", "input": {}}, end=True):
            raise ValueError("bad   input")
    with tracked.inside({"id": "job-3"}):  # without end: nothing
        pass
    assert phases(sent) == [
        ("finish", ENDPOINT, "job-1", "ok", None),
        ("finish", ENDPOINT, "job-2", "error", "ValueError"),
    ]
    assert sent[1].error_message == "bad input"
    assert [r.parent_request_id for r in sent] == [None, None]  # a job's end isn't a call inside the job
    assert sent[0].started_at is not None and "execution_seconds" in sent[0].units


def test_inside_makes_the_job_the_parent():
    with tracked.inside({"id": "job-9", "input": {}}) as ctx:
        assert (ctx.parent_provider, ctx.parent_request_id) == ("runpod", "job-9")
    with tracked.inside(None) as ctx:
        assert ctx.parent_request_id is None


class RunpodLikeClient:
    """Calls RunPod the way the runpod package's Endpoint does (runpod 2.5.0, endpoint/runner.py): one
    requests.Session with a retrying adapter, a Bearer key, POST <id>/run then GET <id>/status/<job> until the
    job ends. Stands in for the package, which brings dozens of dependencies; its own client was checked the same
    way offline on 2026-12-13."""

    def __init__(self, fake):
        self.session = requests.Session()
        self.session.mount("https://", Adapter(fake))

    def _request(self, method, path, data=None):
        r = self.session.request(
            method, f"https://api.runpod.ai/v2/{path}", headers={"Authorization": "Bearer k"}, json=data, timeout=10
        )
        r.raise_for_status()
        return r.json()

    def run_and_wait(self, data):
        job = self._request("POST", f"{ENDPOINT}/run", {"input": data})["id"]
        while (state := self._request("GET", f"{ENDPOINT}/status/{job}"))["status"] not in tracked.ENDED:
            pass
        return state["output"]


def test_the_runpod_package_s_session_is_watched_after_init_with_nothing_wrapped(rp, sent):
    _attach.attach()
    with context(user_id="u1"):
        assert RunpodLikeClient(rp).run_and_wait({"prompt": "my kid"}) == DONE["output"]
    assert phases(sent) == [("start", ENDPOINT, "job-1", None, None), ("finish", ENDPOINT, "job-1", "ok", None)]
    assert sent[1].user_id == "u1"


# --- aiohttp (the runpod package's AsyncioEndpoint) --------------------------------------------------------


class Resolver:
    """Sends api.runpod.ai to a local server: plain http on a local port, nothing leaves the machine."""

    def __init__(self, port):
        self.port = port

    async def resolve(self, host, port=0, family=0):
        import socket

        return [
            {"hostname": host, "host": "127.0.0.1", "port": self.port, "family": socket.AF_INET, "proto": 0, "flags": 0}
        ]

    async def close(self):
        pass


async def local_runpod(fake):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def handle(request):
        status, body = fake.answer(request.method, str(request.url), await request.read())
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    server = TestServer(app)
    await server.start_server()
    return server


def aiohttp_session(server, **kwargs):
    import aiohttp

    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=Resolver(server.port)), **kwargs)


def test_an_aiohttp_session_is_watched_like_the_others(rp, sent):
    pytest.importorskip("aiohttp")
    base = "http://api.runpod.ai:{}/v2/" + ENDPOINT

    async def main():
        server = await local_runpod(rp)
        url = base.format(server.port)
        try:
            async with track_http(aiohttp_session(server)) as http:
                with context(user_id="u1"):
                    async with http.post(f"{url}/run", json=BODY) as r:
                        job = (await r.json())["id"]
                    while True:
                        r = await http.get(f"{url}/status/{job}")  # read the way AsyncioEndpoint reads it
                        state = await r.json()
                        if state["status"] in tracked.ENDED:
                            return state
        finally:
            await server.close()

    assert asyncio.run(main())["output"] == DONE["output"]  # the app reads RunPod's answer, unchanged
    assert phases(sent) == [("start", ENDPOINT, "job-1", None, None), ("finish", ENDPOINT, "job-1", "ok", None)]
    assert sent[1].user_id == "u1" and sent[1].units["execution_seconds"] == 3.391


def test_an_aiohttp_session_nobody_wrapped_is_watched_after_init_and_failures_are_seen(rp, sent):
    aiohttp = pytest.importorskip("aiohttp")
    _attach.attach()
    rp.runsync = {"status": "FAILED", "error": "boom"}

    async def main():
        server = await local_runpod(rp)
        url = f"http://api.runpod.ai:{server.port}/v2/{ENDPOINT}"
        try:
            async with aiohttp_session(server) as http:
                async with http.post(f"{url}/runsync", json=BODY) as r:
                    await r.json()
                async with http.get(f"http://example.com:{server.port}/other") as r:  # other hosts: unseen
                    await r.read()
            closed = aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=Resolver(1)))  # nothing listens
            async with closed as http:
                with pytest.raises(aiohttp.ClientConnectorError):
                    await http.post(f"http://api.runpod.ai:1/v2/{ENDPOINT}/run", json=BODY)
        finally:
            await server.close()

    asyncio.run(main())
    assert phases(sent) == [
        ("call", ENDPOINT, "sync-job-1", "error", "failed"),
        ("call", ENDPOINT, None, "error", "ClientConnectorError"),
    ]
    assert sent[0].error_message == "boom"


# --- the OpenAI-compatible route (vLLM workers) -----------------------------------------------------------

CHAT = {
    "id": "chatcmpl-rp1",
    "object": "chat.completion",
    "created": 1,
    "model": "acme/llm-8b",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}


def test_the_openai_compatible_route_is_a_runpod_call_with_the_endpoint(sent):
    openai = pytest.importorskip("openai")
    _attach.attach()
    seen = []

    def server(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=CHAT)

    client = openai.OpenAI(
        base_url=f"https://api.runpod.ai/v2/{ENDPOINT}/openai/v1",
        api_key="rpa_test",
        http_client=httpx.Client(transport=httpx.MockTransport(server)),
    )
    with context(user_id="u1"):
        client.chat.completions.create(model="acme/llm-8b", messages=[{"role": "user", "content": "hi"}])
    plain = httpx.Client(transport=httpx.MockTransport(server))
    plain.post(
        f"https://api.runpod.ai/v2/{ENDPOINT}/openai/v1/chat/completions", json={"model": "acme/llm-8b", "messages": []}
    )
    assert seen == [f"/v2/{ENDPOINT}/openai/v1/chat/completions"] * 2
    assert [(r.provider, r.phase, r.model, r.request_id, r.settings.get("runpod_endpoint")) for r in sent] == [
        ("runpod", "call", "acme/llm-8b", "chatcmpl-rp1", ENDPOINT)
    ] * 2
    assert sent[0].user_id == "u1" and sent[0].units["input_tokens"] == 12
