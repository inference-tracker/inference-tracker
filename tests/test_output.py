"""output(): what a run made, sent to /api/outputs with the key the records use."""

import pytest

import inference_tracker
from inference_tracker import _client, context, output
from inference_tracker._transport import Result


@pytest.fixture
def posts(monkeypatch):
    out, answers = [], []

    def post(url, key, body, timeout):
        out.append((url, key, body))
        return answers.pop(0) if answers else Result("sent", 200)

    client = _client.Client("https://ingest.acme.test/api/ingest", "k", "app", background=False, post=post)
    monkeypatch.setattr(_client, "_client", client)
    out_client = type("Posts", (list,), {})()
    out_client.sent, out_client.answers, out_client.client = out, answers, client
    return out_client


def test_an_output_of_the_current_run(posts):
    with context(run_id="r1"):
        output("photo_2", type="image", url="https://cdn.acme.test/2.png?sig=1")
        output("answer", text="Done", delivered=False, created_at=1796119200)
    assert inference_tracker.flush()
    urls = {url for url, _, _ in posts.sent}
    assert urls == {"https://ingest.acme.test/api/outputs"} and posts.sent[0][1] == "k"
    first, second = (body for _, _, body in posts.sent)
    assert first.pop("created_at") > 1e9
    assert first == {
        "run_id": "r1", "output": "photo_2", "type": "image", "url": "https://cdn.acme.test/2.png?sig=1",
    }  # fmt: skip
    assert second == {
        "run_id": "r1", "output": "answer", "type": "text", "text": "Done", "delivered": False, "created_at": 1796119200,
    }  # fmt: skip


def test_the_run_can_be_named_and_is_needed(posts, caplog):
    output("a", run_id="r2", text="x")
    output("b", text="x")
    inference_tracker.flush()
    assert [body["run_id"] for _, _, body in posts.sent] == ["r2"]
    assert "needs a run" in caplog.text


def test_a_files_bytes_are_never_sent_and_an_unknown_type_is_a_file(posts):
    with context(run_id="r1"):
        output("a", type="image", url="data:image/png;base64,AAAA")
        output("b", type="hologram", url="https://cdn.acme.test/b")
    inference_tracker.flush()
    first, second = (body for _, _, body in posts.sent)
    assert "url" not in first and second["type"] == "file"


def test_only_what_is_known_is_said(posts, caplog):
    """The server keeps what's left out, and refuses a file that is also a text."""
    with context(run_id="r1"):
        output("a", delivered=True)
        output(delivered=False)
        output("b", url="https://cdn.acme.test/b")
        output("c", type="image", url="https://cdn.acme.test/c", text="A cat")
        output("d", url="")
        output("e", text="", created_at=float("nan"))
        output("f", type="image", text="A cat")
        output("nothing")
    inference_tracker.flush()
    said = [{k: v for k, v in body.items() if k not in ("run_id", "created_at")} for _, _, body in posts.sent]
    assert said == [
        {"output": "a", "delivered": True},
        {"delivered": False},
        {"output": "b", "type": "file", "url": "https://cdn.acme.test/b"},
        {"output": "c", "type": "image", "url": "https://cdn.acme.test/c"},
        {"output": "d", "url": ""},
        {"output": "e", "type": "text", "text": ""},
        {"output": "f", "type": "image"},
    ]
    assert all(body["created_at"] > 1e9 for _, _, body in posts.sent)
    assert "not both" in caplog.text and "needs a url" in caplog.text


def test_a_busy_server_gets_it_later_and_a_refusal_is_dropped(posts):
    posts.answers.extend([Result("retry", 503), Result("rejected", 404)])
    with context(run_id="r1"):
        output("a", text="x")
    assert not inference_tracker.flush() and posts.client.pending() == 1
    posts.client._paused_until = 0
    assert inference_tracker.flush() and posts.client.pending() == 0
    assert len(posts.sent) == 2


def test_nothing_without_init(monkeypatch):
    monkeypatch.setattr(_client, "_client", None)
    output("a", run_id="r1", text="x")


def test_an_output_goes_to_its_projects_key(posts, monkeypatch):
    other = []
    support = _client.Client(
        "https://ingest.acme.test/api/ingest", "support-key", "app", background=False,
        post=lambda url, key, body, timeout: other.append(key) or Result("sent", 200),
    )  # fmt: skip
    monkeypatch.setattr(_client, "_projects", {"support": support})
    with context(run_id="r1", project="support"):
        output("a", text="x")
    inference_tracker.flush()
    assert other == ["support-key"] and posts.sent == []
