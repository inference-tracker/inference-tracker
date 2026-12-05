import json

import pytest

import inference_tracker
from inference_tracker import Record, _client
from inference_tracker._transport import Result


class Server:
    """Stands in for transport.post, keeping each batch with the key it came with."""

    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    def __call__(self, url, key, body, timeout):
        self.sent.append((key, json.loads(json.dumps(body))))
        return Result("sent", 200)

    def models(self, key):
        return [r["gen_ai.request.model"] for k, b in self.sent if k == key for r in b["records"]]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("INFERENCE_TRACKER_DSN", raising=False)
    for name in ("SUPPORT", "BILLING", "NOWHERE"):
        monkeypatch.delenv(f"INFERENCE_TRACKER_DSN_{name}", raising=False)
    yield
    inference_tracker.shutdown(0.1)
    _client._client = None
    _client._projects = {}
    _client._settings = _client._NOT_YET
    _client._unrouted.clear()


def call(model):
    _client.record(Record.new("openai", model, status="ok"))


def test_a_projects_calls_go_with_its_own_key(monkeypatch):
    server = Server()
    monkeypatch.setenv("INFERENCE_TRACKER_DSN_BILLING", "https://billing-key@ingest.test")
    inference_tracker.init(
        "https://main-key@ingest.test",
        background=False,
        post=server,
        attach=False,
        projects={"support": "https://support-key@ingest.test", "billing": "not a dsn"},
    )
    call("gpt-main")
    with inference_tracker.context(project="support", task_id="ticket-1"):
        call("gpt-support")
    with inference_tracker.context(project="billing"):
        call("gpt-billing")
    assert inference_tracker.flush(2) is True
    assert server.models("main-key") == ["gpt-main"]
    assert server.models("support-key") == ["gpt-support"]
    assert server.models("billing-key") == ["gpt-billing"]  # the variable wins over the string passed
    support = [r for k, b in server.sent if k == "support-key" for r in b["records"]][0]
    assert support["task_id"] == "ticket-1" and "project" not in support


def test_a_project_without_a_string_is_never_sent_with_another_key(caplog):
    server = Server()
    inference_tracker.init("https://main-key@ingest.test", background=False, post=server, attach=False, projects={"nowhere": None})
    with inference_tracker.context(project="nowhere"):
        call("a")
    with inference_tracker.context(project="typo"):
        call("b")
        call("c")
    inference_tracker.flush(2)
    assert server.sent == []
    assert sum("no string for project 'typo'" in r.getMessage() for r in caplog.records) == 1


def test_only_a_named_project():
    server = Server()
    inference_tracker.init(background=False, post=server, attach=False, projects={"support": "https://support-key@ingest.test"})
    assert _client.active()
    call("main")  # no main project: dropped
    with inference_tracker.context(project="support"):
        call("support")
    inference_tracker.flush(2)
    assert server.models("support-key") == ["support"]
    assert [k for k, _ in server.sent] == ["support-key"]


def test_a_finish_goes_where_its_start_went():
    server = Server()
    inference_tracker.init("https://main-key@ingest.test", background=False, post=server, attach=False, projects={"support": "https://support-key@ingest.test"})
    with inference_tracker.context(project="support"):
        start = Record.new("fal", "fal-ai/flux/dev", phase="start", request_id="r1")
    _client.record(start)
    _client.record(Record.new("fal", None, phase="finish", request_id="r1", status="ok", project=start.project))
    inference_tracker.flush(2)
    assert [r["phase"] for k, b in server.sent if k == "support-key" for r in b["records"]] == ["start", "finish"]


def test_the_same_values_again_change_nothing():
    server = Server()
    args = dict(background=False, post=server, attach=False, projects={"support": "https://support-key@ingest.test"})
    inference_tracker.init("https://main-key@ingest.test", **args)
    support = _client._projects["support"]
    inference_tracker.init("https://main-key@ingest.test", **args)
    assert _client._projects["support"] is support


def test_project_env_name():
    assert _client.project_env("support") == "INFERENCE_TRACKER_DSN_SUPPORT"
    assert _client.project_env("customer-support") == "INFERENCE_TRACKER_DSN_CUSTOMER_SUPPORT"
