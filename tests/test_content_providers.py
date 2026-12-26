"""With content on, each provider's records carry what was sent and what came back, and nothing changes with it off."""

import json

import pytest

httpx = pytest.importorskip("httpx")

import test_eachlabs  # noqa: E402
import test_fal_http  # noqa: E402
import test_pruna  # noqa: E402
import test_runpod  # noqa: E402

import inference_tracker  # noqa: E402
from inference_tracker import _client, eachlabs, fal, google, openai, pruna, runpod  # noqa: E402


@pytest.fixture
def records(monkeypatch):
    out = []
    monkeypatch.setattr(_client, "record", out.append)
    monkeypatch.setattr(_client, "active", lambda: True)
    monkeypatch.setattr(_client, "_keeps_content", True)
    return out


def session(fake, track_http):
    return track_http(httpx.Client(transport=httpx.MockTransport(fake.httpx)))


def kept(records):
    """The content of a call, from the records its start and its end send."""
    return next((r.input for r in records if r.input), None), next((r.output for r in records if r.output), None)


def test_what_fal_was_sent_and_gave(records):
    http = session(test_fal_http.FakeFal(), fal.track_http)
    http.post("https://queue.fal.run/fal-ai/flux/dev", json=test_fal_http.ARGS, headers={"Authorization": "Key secret"})
    http.get("https://queue.fal.run/fal-ai/flux/requests/req-1")
    assert kept(records) == (test_fal_http.ARGS, test_fal_http.RESULT)
    assert "secret" not in json.dumps([r.to_wire() for r in records])
    records.clear()
    http.post("https://fal.run/fal-ai/flux/dev", json=test_fal_http.ARGS)
    assert kept(records) == (test_fal_http.ARGS, test_fal_http.RESULT)


def test_what_pruna_was_sent_and_gave(records):
    http = session(test_pruna.FakePruna(), pruna.track_http)
    body = {"input": test_pruna.INPUT}
    made = http.post("https://api.pruna.ai/v1/predictions", json=body, headers={"Model": test_pruna.MODEL}).json()
    for _ in range(3):
        http.get(f"https://api.pruna.ai/v1/predictions/status/{made['id']}")
    sent, back = kept(records)
    assert sent["prompt"] == test_pruna.INPUT["prompt"] and test_pruna.DELIVERY in json.dumps(back)


def test_what_eachlabs_was_sent_and_gave(records):
    http = session(test_eachlabs.FakeEachlabs(), eachlabs.track_http)
    body = {"model": test_eachlabs.MODEL, "version": "0.0.1", "input": test_eachlabs.INPUT}
    made = http.post(f"{test_eachlabs.BASE}/prediction", json=body).json()
    for _ in range(3):
        http.get(f"{test_eachlabs.BASE}/prediction/{made['predictionID']}")
    sent, back = kept(records)
    assert sent["prompt"] == test_eachlabs.INPUT["prompt"] and test_eachlabs.OUTPUT in json.dumps(back)


def test_what_runpod_was_sent_and_gave(records):
    http = session(test_runpod.FakeRunpod(), runpod.track_http)
    http.post(f"{test_runpod.BASE}/runsync", json=test_runpod.BODY)
    assert kept(records) == (test_runpod.BODY["input"], test_runpod.DONE["output"])


def test_openai_chat_responses_and_a_stream(records):
    sdk = pytest.importorskip("openai")
    from test_openai_sdk import Server, client

    chat = {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-6.1",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }  # fmt: skip

    def chunk(delta, **extra):
        choice = {"index": 0, "delta": delta, "finish_reason": None, **extra}
        return {
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6.1",
            "choices": [choice],
        }

    stream = [
        chunk({"role": "assistant", "content": "Hel"}),
        chunk({"content": "lo"}),
        chunk({}, finish_reason="stop"),
        "[DONE]",
    ]
    tracked = openai.track(client(Server(chat, stream), cls=sdk.OpenAI))
    messages = [{"role": "user", "content": "Hi"}]
    tracked.chat.completions.create(model="gpt-6.1", messages=messages, extra_headers={"x-secret": "no"})
    list(tracked.chat.completions.create(model="gpt-6.1", messages=messages, stream=True))
    assert records[0].input == {"messages": messages}
    assert "Hello" in json.dumps(records[0].output) and "Hello" in json.dumps(records[1].output)
    assert "x-secret" not in json.dumps([r.to_wire() for r in records])


def test_what_google_was_sent_and_gave(records):
    genai = pytest.importorskip("google.genai")
    answer = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
        "responseId": "resp-1", "modelVersion": "gemini-3-flash",
    }  # fmt: skip
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    client = google.track(genai.Client(api_key="test", http_options={"httpx_client": http}))
    client.models.generate_content(model="gemini-3-flash", contents="Hi", config={"temperature": 0.5})
    assert "Hi" in json.dumps(records[0].input) and "Hello" in json.dumps(records[0].output)


def test_with_content_off_no_record_has_any(records, monkeypatch):
    monkeypatch.setattr(_client, "_keeps_content", False)
    http = session(test_fal_http.FakeFal(), fal.track_http)
    http.post("https://fal.run/fal-ai/flux/dev", json=test_fal_http.ARGS)
    assert kept(records) == (None, None)
    assert not {"input", "output"} & records[0].to_wire().keys()
    assert inference_tracker.Record("x", "y").to_wire().get("input") is None
