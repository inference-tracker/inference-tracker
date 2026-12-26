"""What was sent and what came back: kept only when asked for, without files, headers or keys, and never too big."""

import base64
import dataclasses
import json
import logging

import pytest

import inference_tracker
from inference_tracker import _client, _content
from inference_tracker._content import LIMIT, keep, size

PNG = base64.b64encode(b"\x89PNG" + b"x" * 1_500_000).decode()
SIZE = len(PNG) * 3 // 4
NO_SIZE = "[file left out: unknown type]"


def test_plain_values_stay_as_they_are():
    asked = {"messages": [{"role": "user", "content": "Merhaba, nasılsın?"}], "temperature": 0.5, "n": 2, "stop": None}
    assert keep(asked) == {k: v for k, v in asked.items() if v is not None}
    assert keep("hello") == "hello"
    assert keep(None) is None and keep({}) is None and keep("") is None


def test_files_become_notes_of_their_size():
    assert keep({"image_url": {"url": f"data:image/png;base64,{PNG}"}}) == {
        "image_url": {"url": f"[file left out: image/png, {SIZE} bytes]"}
    }
    assert keep({"source": {"type": "base64", "media_type": "image/jpeg", "data": PNG}})["source"]["data"] == (
        f"[file left out: image/jpeg, {SIZE} bytes]"
    )
    assert keep({"b64_json": PNG}) == {"b64_json": f"[file left out: unknown type, {SIZE} bytes]"}
    assert keep({"audio": PNG}) == {"audio": f"[file left out: unknown type, {SIZE} bytes]"}
    assert keep({"file": b"x" * 20_000}) == {"file": "[file left out: unknown type, 20000 bytes]"}
    with open(__file__, "rb") as f:
        assert keep({"image": f, "image2": [f]}) == {"image": NO_SIZE, "image2": [NO_SIZE]}
    assert keep({"image_url": "https://cdn.acme.test/a.png?w=200"}) == {
        "image_url": "https://cdn.acme.test/a.png?w=200"
    }
    assert keep({"embedding": [0.1] * 1536}) == {"embedding": "[1536 numbers left out]"}


def test_words_near_a_file_and_words_without_spaces_stay():
    short = "AAAA" * 30
    assert keep(f"Look: data:image/png;base64,{short} what is this?") == (
        "Look: [file left out: image/png, 90 bytes] what is this?"
    )
    wrapped = "\n".join([short[:76]] * 3)
    assert keep(f"data:image/png;base64,{wrapped}\nDescribe it").endswith(" bytes]\nDescribe it")
    words = "\n".join(["apple", "banana", "cherry"] * 60)
    assert keep(words) == words


def test_headers_and_keys_are_left_out():
    secret = "sk-proj-" + "a1B2" * 10
    kept = keep(
        {
            "extra_headers": {"authorization": "x"},
            "headers": {"x-api-key": "x"},
            "api_key": "abc",
            "openaiApiKey": "abc",
            "config": {"password": "hunter2", "max_tokens": 100, "keywords": ["a"]},
            "prompt": f"Use {secret} and Bearer {'t' * 30} please",
            "url": "https://bucket.acme.test/a.png?X-Amz-Signature=abc&w=1 https://api.acme.test/a?api_key=abcdef&w=1",
        }
    )
    assert kept == {
        "api_key": "[key left out]",
        "openaiApiKey": "[key left out]",
        "config": {"password": "[key left out]", "max_tokens": 100, "keywords": ["a"]},
        "prompt": "Use [key left out] and [key left out] please",
        "url": "https://bucket.acme.test/a.png?X-Amz-Signature=abc&w=1 https://api.acme.test/a?api_key=[key left out]&w=1",
    }


def test_the_longest_texts_are_cut_first():
    kept = keep({"system": "so " * 70_000, "question": "What is this?"})
    assert size(kept) <= LIMIT
    assert kept["question"] == "What is this?" and kept["system"].startswith("so " * 300)
    assert kept["system"].endswith("so " * 300) and "\n[194000 characters left out]\n" in kept["system"]
    many = keep([{"role": "user", "content": f"message {i} " + "word " * 20} for i in range(5000)])
    assert size(many) <= LIMIT and many[0]["content"].startswith("message 0")
    assert size(keep({"text": "ş" * 200_000})) <= LIMIT


def test_odd_values_never_raise():
    @dataclasses.dataclass
    class Ask:
        text: str
        _hidden: str = "no"

    loop = {}
    loop["loop"] = loop

    class Bad:
        def __getattr__(self, name):
            raise RuntimeError("no")

    assert keep(Ask("hi")) == {"text": "hi"}
    assert keep(loop) is not None
    keep({"bad": Bad()})
    json.dumps(keep({"nan": float("inf"), "id": 2**70, "cls": Ask, "set": {1}}), allow_nan=False)


@pytest.fixture
def restore():
    before = (_client._client, _client._settings, _client._projects, _client._keeps_content)
    yield
    made = _client._client
    _client._client, _client._settings, _client._projects, _client._keeps_content = before
    if made is not None and made is not before[0]:
        made._stop.set()


DSN = "https://key@ingest.acme.test"


def test_off_by_default_on_when_asked_and_the_variable_wins(restore, monkeypatch):
    inference_tracker.init(DSN, attach=False)
    assert not _client.keeps_content() and _client.keep({"a": 1}) is None
    inference_tracker.init(DSN, attach=False, content=True)
    assert _client.keeps_content() and _client.keep({"a": 1}) == {"a": 1}
    monkeypatch.setenv("INFERENCE_TRACKER_CONTENT", "0")
    inference_tracker.init(DSN, attach=False, content=True)
    assert not _client.keeps_content()
    monkeypatch.setenv("INFERENCE_TRACKER_CONTENT", "1")
    inference_tracker.init(DSN, attach=False)
    assert _client.keeps_content()


def test_a_call_recorded_by_hand_follows_the_same_rules(restore):
    record = inference_tracker.Record("x", "m", input={"prompt": "Hi", "api_key": "abc"}, output="Hello")
    for asked, input, output in ((False, None, None), (True, {"prompt": "Hi", "api_key": "[key left out]"}, "Hello")):
        inference_tracker.init(DSN, attach=False, content=asked)
        inference_tracker.record(record)
        wire = _client._client._queue.pop()
        assert (wire.get("input"), wire.get("output")) == (input, output)
        assert record.input["api_key"] == "abc"  # the app's own object isn't touched


def test_content_is_never_written_to_the_log(caplog):
    def refused(url, key, body, timeout):
        return inference_tracker._transport.Result("rejected", 400)

    client = _client.Client("https://ingest.acme.test/api/ingest", "k", "app", background=False, post=refused)
    client.record(inference_tracker.Record("openai", "gpt-6.1", input={"prompt": "private"}, output="private"))
    with caplog.at_level(logging.WARNING):
        client.flush()
    assert "inference_tracker.unsent" in caplog.text and "private" not in caplog.text


def test_big_content_goes_in_smaller_batches_and_never_fills_the_memory(monkeypatch):
    batches = []

    def post(url, key, body, timeout):
        batches.append(body["records"])
        return inference_tracker._transport.Result("sent", 200)

    client = _client.Client("https://ingest.acme.test/api/ingest", "k", "app", background=False, post=post)
    for i in range(100):
        client.record(inference_tracker.Record("openai", "gpt-6.1", id=str(i), input="x" * 60_000, output="y" * 60_000))
    assert client.flush()
    assert sum(map(len, batches)) == 100 and len(batches) == 3
    assert max(_content.size(b) for b in batches) < 5_000_000
    assert client._sizes == {}
    monkeypatch.setattr(_client, "_MAX_HELD", 200_000)
    batches.clear()
    for i in range(3):
        client.record(inference_tracker.Record("openai", "gpt-6.1", id=str(i), input="x" * 90_000))
    client.flush()
    assert ["input" in r for r in batches[0]] == [True, True, False]
