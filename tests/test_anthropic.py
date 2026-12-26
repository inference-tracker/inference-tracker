"""Calls made with the real anthropic package, with the servers (Anthropic, Bedrock, Vertex, Foundry) stood in by an
httpx2 mock. Skipped when anthropic isn't installed."""

import asyncio
import base64
import json
import struct
import zlib

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")
httpx = pytest.importorskip("httpx")

import inference_tracker  # noqa: E402
from inference_tracker import _attach, _bypass, context  # noqa: E402
from inference_tracker import anthropic as tracked  # noqa: E402

KEY = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789-igAA"
USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "cache_read_input_tokens": 1000,
    "cache_creation_input_tokens": 300,
    "cache_creation": {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 100},
    "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0},
    "service_tier": "standard",
    "inference_geo": "us",
}
UNITS = {
    "input_tokens": 1400,
    "cached_input_tokens": 1000,
    "cache_write_input_tokens": 300,
    "cache_write_1h_input_tokens": 100,
    "output_tokens": 20,
    "web_search_requests": 2,
}
ASK = {"model": "claude-opus-5-6", "max_tokens": 100, "messages": [{"role": "user", "content": "Hi"}]}


def message(**changes):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn", "stop_sequence": None,
        "usage": USAGE, **changes,
    }  # fmt: skip


def events(*extra, text="Hello"):
    start = message(content=[], stop_reason=None, usage={**USAGE, "output_tokens": 1})
    return [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "ping"},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[:2]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[2:]}},
        *extra,
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    ]


class Server:
    """Answers each request with the next of `answers`: a JSON body, a list of server-sent events, or a response."""

    def __init__(self, *answers, headers=None):
        self.answers, self.headers, self.requests = list(answers), headers or {"request-id": "req_1"}, []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, httpx2.Response):
            return answer
        if isinstance(answer, list):
            lines = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in answer)
            headers = {"content-type": "text/event-stream", **self.headers}
            return httpx2.Response(200, headers=headers, content=lines.encode())
        return httpx2.Response(200, headers=self.headers, json=answer)


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(inference_tracker._client, "record", out.append)
    monkeypatch.setattr(inference_tracker._client, "active", lambda: True)
    _attach.attach()
    return out


@pytest.fixture
def content(monkeypatch):
    monkeypatch.setattr(inference_tracker._client, "_keeps_content", True)


def make(server, cls=anthropic.Anthropic, **options):
    is_async = cls.__name__.startswith("Async")
    http = (httpx2.AsyncClient if is_async else httpx2.Client)(transport=httpx2.MockTransport(server))
    options = options if options else {"api_key": KEY}
    return cls(http_client=http, max_retries=0, **options)


def test_a_message_is_recorded_as_the_bill_counts_it(sent):
    with context(user_id="u1", feature="review-contract", run_id="r1", customer_id="c1"):
        answer = make(Server(message())).messages.create(**ASK, thinking={"type": "enabled", "budget_tokens": 2048})
    assert answer.content[0].text == "Hello"
    [r] = sent
    assert (r.provider, r.model, r.request_id, r.status, r.phase) == (
        "anthropic", "claude-opus-5-6", "msg_1", "ok", "call",
    )  # fmt: skip
    assert r.units == UNITS
    assert r.settings == {
        "service_tier": "standard", "inference_geo": "us", "thinking_budget": 2048, "key_hint": "sk-ant-a…igAA",
    }  # fmt: skip
    assert (r.user_id, r.feature, r.run_id, r.customer_id) == ("u1", "review-contract", "r1", "c1")
    assert r.code[0] == "test_anthropic.test_a_message_is_recorded_as_the_bill_counts_it"
    assert r.input is None and r.output is None  # content is off


def test_async_copies_beta_and_parse_are_recorded(sent):
    async def main():
        client = make(Server(message(), message(id="msg_2"), message(id="msg_3")), anthropic.AsyncAnthropic)
        await client.messages.create(**ASK)
        await client.with_options(timeout=5).messages.create(**ASK)
        await client.beta.messages.create(**ASK, speed="fast")

    asyncio.run(main())
    assert [r.request_id for r in sent] == ["msg_1", "msg_2", "msg_3"]
    assert sent[2].settings["speed"] == "fast"


def test_an_alias_keeps_what_was_asked_for(sent):
    make(Server(message(model="claude-opus-5-6-20261101"))).messages.create(**ASK)
    assert sent[0].model == "claude-opus-5-6-20261101"
    assert sent[0].settings["requested_model"] == "claude-opus-5-6"


def test_a_stream_is_recorded_when_it_ends(sent):
    stream = make(Server(events())).messages.create(**ASK, stream=True)
    assert sent == []
    assert [e.type for e in stream][-1] == "message_stop"
    [r] = sent
    assert (r.request_id, r.model, r.status, r.units) == ("msg_1", "claude-opus-5-6", "ok", UNITS)


def test_the_stream_helper_sync_and_async(sent):
    with make(Server(events())).messages.stream(**ASK) as stream:
        assert "".join(stream.text_stream) == "Hello"
        assert stream.get_final_message().usage.output_tokens == 20
    assert len(sent) == 1

    async def main():
        client = make(Server(events()), anthropic.AsyncAnthropic)
        async with client.messages.stream(**ASK) as stream:
            async for _ in stream:
                pass
            return await stream.get_final_message()

    assert asyncio.run(main()).content[0].text == "Hello"
    assert [r.units for r in sent] == [UNITS, UNITS]


def test_a_stream_closed_early_is_recorded_with_what_was_seen(sent):
    with make(Server(events())).messages.create(**ASK, stream=True) as stream:
        for event in stream:
            if event.type == "content_block_delta":
                break
    del stream, event
    assert [(r.request_id, r.units["output_tokens"]) for r in sent] == [("msg_1", 1)]


def test_an_error_inside_a_stream(sent):
    broken = events()[:4] + [{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]
    with pytest.raises(anthropic.APIStatusError):
        list(make(Server(broken)).messages.create(**ASK, stream=True))
    [r] = sent
    assert (r.status, r.error_type, r.error_message) == ("error", "overloaded_error", "Overloaded")
    assert r.request_id == "msg_1"


def test_a_refused_call_has_anthropics_name_for_it(sent):
    refused = httpx2.Response(
        429,
        headers={"request-id": "req_9"},
        json={"type": "error", "error": {"type": "rate_limit_error", "message": "Slow down"}},
    )
    with pytest.raises(anthropic.RateLimitError):
        make(Server(refused)).messages.create(**ASK)
    [r] = sent
    assert (r.status, r.error_type, r.error_message, r.request_id) == (
        "error", "rate_limit_error", "Slow down", "req_9",
    )  # fmt: skip


def test_retries_are_one_call_and_a_dead_line_is_an_error(sent):
    busy = httpx2.Response(529, headers={"retry-after-ms": "1"}, json={"type": "error", "error": {"type": "x"}})
    make(Server(busy, message())).with_options(max_retries=1).messages.create(**ASK)
    assert [(r.status, r.request_id) for r in sent] == [("ok", "msg_1")]
    with pytest.raises(anthropic.APIConnectionError):
        make(Server(httpx2.ConnectError("no route"))).messages.create(**ASK)
    assert (sent[1].status, sent[1].error_type) == ("error", "APIConnectionError")


def test_a_cancelled_call(sent):
    async def slow(request):
        await asyncio.sleep(5)

    async def main():
        client = anthropic.AsyncAnthropic(
            api_key=KEY, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(slow))
        )
        await asyncio.wait_for(client.messages.create(**ASK), 0.05)

    with pytest.raises(TimeoutError):
        asyncio.run(main())
    assert [(r.status, r.error_message) for r in sent] == [("cancelled", None)]


def test_raw_answers_are_recorded_when_parsed_once(sent):
    client = make(Server(message(), events(), message(id="msg_3")))
    raw = client.messages.with_raw_response.create(**ASK)
    assert raw.headers["request-id"] == "req_1" and raw.parse().id == "msg_1" and raw.parse().id == "msg_1"
    list(client.messages.with_raw_response.create(**ASK, stream=True).parse())
    with client.messages.with_streaming_response.create(**ASK) as answer:
        assert answer.parse().id == "msg_3"
    assert [r.request_id for r in sent] == ["msg_1", "msg_1", "msg_3"]
    assert all(r.units == UNITS for r in sent)


def test_each_step_of_a_tool_runner_is_a_call(sent):
    @anthropic.beta_tool
    def weather(city: str) -> str:
        """The weather in a city.

        Args:
            city: The city.
        """
        return "Sunny"

    asks = message(
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Izmir"}}],
    )
    with context(run_id="r1"):
        runner = make(Server(asks, message(id="msg_2"))).beta.messages.tool_runner(**ASK, tools=[weather])
        assert runner.until_done().content[0].text == "Hello"
    assert [(r.request_id, r.run_id) for r in sent] == [("msg_1", "r1"), ("msg_2", "r1")]


def test_counting_tokens_and_models_are_not_calls(sent):
    client = make(Server({"input_tokens": 5}, {"data": [], "has_more": False}))
    client.messages.count_tokens(model=ASK["model"], messages=ASK["messages"])
    client.models.list()
    assert sent == []


def test_a_compaction_is_counted_and_an_advisor_is_a_call_of_its_own(sent):
    step = {"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "iterations": [
            {"type": "compaction", **step},
            {"type": "message", **step},
            {"type": "advisor_message", "model": "claude-fable-5-1", **step},
        ],
    }
    with context(run_id="r1"):
        make(Server(message(usage=usage))).beta.messages.create(**ASK)
    call, advisor = sent
    assert call.units == {"input_tokens": 110, "output_tokens": 24}
    assert (advisor.model, advisor.units, advisor.request_id) == (
        "claude-fable-5-1", {"input_tokens": 10, "output_tokens": 4}, None,
    )  # fmt: skip
    assert (advisor.parent_provider, advisor.parent_request_id, advisor.run_id) == ("anthropic", "msg_1", "r1")


# --- batches ----------------------------------------------------------------------------------------

BATCH = {
    "id": "msgbatch_1", "type": "message_batch", "processing_status": "in_progress",
    "created_at": "2026-12-01T10:00:00Z", "expires_at": "2026-12-02T10:00:00Z", "ended_at": None,
    "archived_at": None, "cancel_initiated_at": None, "results_url": None,
    "request_counts": {"processing": 3, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
}  # fmt: skip
ENDED = {
    **BATCH, "processing_status": "ended", "ended_at": "2026-12-01T10:30:00Z",
    "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results",
}  # fmt: skip


def results():
    lines = [
        {"custom_id": "a", "result": {"type": "succeeded", "message": message(id="msg_a")}},
        {
            "custom_id": "b",
            "result": {
                "type": "errored",
                "error": {"type": "error", "error": {"type": "invalid_request_error", "message": "Too long"}},
            },
        },
        {"custom_id": "c", "result": {"type": "expired"}},
        {"custom_id": "d", "result": {"type": "canceled"}},
    ]
    return httpx2.Response(200, content="".join(json.dumps(line) + "\n" for line in lines).encode())


def test_a_batchs_messages_are_recorded_when_its_results_are_read(sent):
    client = make(Server(BATCH, ENDED, results(), ENDED, results()))
    with context(user_id="u1", feature="tag-photos"):
        made = client.messages.batches.create(requests=[{"custom_id": "a", "params": ASK}])
    assert sent == [] and made.id == "msgbatch_1"
    assert [line.custom_id for line in client.messages.batches.results("msgbatch_1")] == ["a", "b", "c", "d"]
    assert [(r.request_id, r.status, r.error_type) for r in sent] == [
        ("msg_a", "ok", None),
        (None, "error", "invalid_request_error"),
        (None, "error", "expired"),
        (None, "cancelled", "canceled"),
    ]
    first = sent[0]
    assert (first.user_id, first.feature, first.model, first.units) == ("u1", "tag-photos", "claude-opus-5-6", UNITS)
    assert first.settings["service_tier"] == "batch" and first.settings["key_hint"] == "sk-ant-a…igAA"
    assert (first.started_at, first.duration_s) == (1796119200.0, 1800.0)
    ids = [r.id for r in sent]
    list(client.messages.batches.results("msgbatch_1"))
    assert [r.id for r in sent[4:]] == ids and len(set(ids)) == 4  # read again: the server has them already


def test_a_batch_made_elsewhere_belongs_to_whoever_reads_it(sent):
    async def main():
        elsewhere = {**ENDED, "id": "msgbatch_2", "results_url": ENDED["results_url"].replace("_1", "_2")}
        client = make(Server(elsewhere, results()), anthropic.AsyncAnthropic)
        with context(user_id="u2"):
            async for _ in await client.messages.batches.results("msgbatch_2"):
                pass

    asyncio.run(main())
    assert {r.user_id for r in sent} == {"u2"} and len(sent) == 4


# --- the clouds -------------------------------------------------------------------------------------


def frame(event):
    """One event as Bedrock streams it: AWS's binary frames."""

    def header(name, value):
        return bytes([len(name)]) + name.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()

    headers = header(":message-type", "event") + header(":event-type", "chunk")
    headers += header(":content-type", "application/json")
    payload = json.dumps({"bytes": base64.b64encode(json.dumps(event).encode()).decode()}).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    body = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + payload
    return body + struct.pack(">I", zlib.crc32(body))


BEDROCK = {"aws_region": "eu-west-1", "aws_access_key": "AKIDEXAMPLE", "aws_secret_key": "test"}
BEDROCK_ASK = {**ASK, "model": "eu.anthropic.claude-opus-5-6-v1:0"}


def test_bedrock(sent):
    pytest.importorskip("botocore")
    streamed = httpx2.Response(
        200,
        headers={"content-type": "application/vnd.amazon.eventstream", "x-amzn-requestid": "aws-2"},
        content=b"".join(frame(e) for e in events()),
    )
    server = Server(message(id="msg_bdrk_1"), streamed, headers={"x-amzn-requestid": "aws-1"})
    client = make(server, anthropic.AnthropicBedrock, **BEDROCK)
    client.messages.create(**BEDROCK_ASK)
    assert "".join(client.messages.stream(**BEDROCK_ASK).__enter__().text_stream) == "Hello"
    assert [(r.provider, r.model, r.request_id) for r in sent] == [
        ("aws.bedrock", "eu.anthropic.claude-opus-5-6-v1:0", "aws-1"),
        ("aws.bedrock", "eu.anthropic.claude-opus-5-6-v1:0", "aws-2"),
    ]
    assert sent[0].settings["aws_region"] == "eu-west-1" and "key_hint" not in sent[0].settings
    assert [r.units for r in sent] == [UNITS, UNITS]


def test_a_refused_bedrock_call(sent):
    pytest.importorskip("botocore")
    refused = httpx2.Response(
        429,
        headers={"x-amzn-requestid": "aws-3", "x-amzn-errortype": "ThrottlingException:http://internal"},
        json={"message": "Too many requests"},
    )
    with pytest.raises(anthropic.RateLimitError):
        make(Server(refused), anthropic.AnthropicBedrock, **BEDROCK).messages.create(**BEDROCK_ASK)
    [r] = sent
    assert (r.error_type, r.error_message, r.request_id) == ("ThrottlingException", "Too many requests", "aws-3")


def test_async_bedrock_and_mantle(sent):
    pytest.importorskip("botocore")

    async def main():
        client = make(
            Server(message(), headers={"x-amzn-requestid": "aws-1"}), anthropic.AsyncAnthropicBedrock, **BEDROCK
        )
        await client.messages.create(**BEDROCK_ASK)

    asyncio.run(main())
    server = Server(message(id="msg_m"), headers={"x-amzn-requestid": "aws-4"})
    mantle = make(server, anthropic.AnthropicBedrockMantle, aws_region="us-east-1", api_key="bedrock-key")
    mantle.messages.create(**{**ASK, "model": "anthropic.claude-opus-5-6"})
    assert [(r.provider, r.model, r.request_id, r.settings["aws_region"]) for r in sent] == [
        ("aws.bedrock", "eu.anthropic.claude-opus-5-6-v1:0", "aws-1", "eu-west-1"),
        ("aws.bedrock", "anthropic.claude-opus-5-6", "aws-4", "us-east-1"),
    ]


def test_vertex_sync_async_and_streamed(sent):
    options = {"project_id": "acme-prod", "region": "global", "access_token": "test"}
    client = make(Server(message(), events()), anthropic.AnthropicVertex, **options)
    client.messages.create(**{**ASK, "model": "claude-opus-5-6@20261101"})
    list(client.messages.create(**ASK, stream=True))

    async def main():
        await make(Server(message()), anthropic.AsyncAnthropicVertex, **options).messages.create(**ASK)

    asyncio.run(main())
    assert [(r.provider, r.model, r.request_id) for r in sent] == [
        ("gcp.vertex_ai", "claude-opus-5-6@20261101", "msg_1"),
        ("gcp.vertex_ai", "claude-opus-5-6", "msg_1"),
        ("gcp.vertex_ai", "claude-opus-5-6", "msg_1"),
    ]
    assert sent[0].settings["gcp_project"] == "acme-prod" and sent[0].units == UNITS


def test_foundry(sent):
    client = make(Server(message()), anthropic.AnthropicFoundry, resource="acme-resource", api_key="k" * 40)
    client.messages.create(**ASK)
    [r] = sent
    assert (r.provider, r.settings["azure_resource"], r.request_id) == ("azure.ai.openai", "acme-resource", "msg_1")
    assert "key_hint" not in r.settings


# --- content, clients on their own, plain HTTP ----------------------------------------------------------


def test_content_when_the_app_asks_for_it(sent, content):
    image = {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"x" * 3000).decode()}
    asked = {**ASK, "messages": [{"role": "user", "content": [{"type": "image", "source": image}]}]}
    client = make(Server(message(), events(text="Hello there")))
    client.messages.create(**asked, extra_headers={"x-secret": "no"})
    list(client.messages.create(**ASK, stream=True))
    kept = sent[0].input["messages"][0]["content"][0]["source"]
    assert kept == {"type": "base64", "media_type": "image/png", "data": "[file left out: image/png, 3000 bytes]"}
    assert "x-secret" not in json.dumps(sent[0].input) and KEY not in json.dumps(sent[0].input)
    assert sent[0].output == {"content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn"}
    assert sent[1].output == {"content": [{"type": "text", "text": "Hello there"}], "stop_reason": "end_turn"}


def test_a_streamed_tool_call_is_put_back_together(sent, content):
    tool = [
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ' "Izmir"}'}},
        {"type": "content_block_stop", "index": 1},
    ]  # fmt: skip
    list(make(Server(events(*tool))).messages.create(**ASK, stream=True))
    assert sent[0].output["content"][1] == {"type": "tool_use", "id": "t1", "name": "f", "input": '{"city": "Izmir"}'}


def test_without_attaching_only_a_tracked_client_is_recorded(monkeypatch):
    out = []
    monkeypatch.setattr(inference_tracker._client, "record", out.append)
    monkeypatch.setattr(inference_tracker._client, "active", lambda: True)
    make(Server(message())).messages.create(**ASK)
    assert out == []
    client = make(Server(message()))
    assert tracked.track(client) is client
    client.messages.create(**ASK)
    assert len(out) == 1


def test_nothing_happens_without_a_client_or_in_a_bypass(sent, monkeypatch):
    with _bypass.bypass():
        make(Server(message())).messages.create(**ASK)
    monkeypatch.setattr(inference_tracker._client, "active", lambda: False)
    make(Server(message())).messages.create(**ASK)
    assert sent == []


def test_tracking_that_breaks_never_reaches_the_app(sent, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("broken")

    monkeypatch.setattr(tracked, "_units", broken)
    assert make(Server(message())).messages.create(**ASK).id == "msg_1"
    monkeypatch.setattr(tracked, "_where", broken)
    assert make(Server(message())).messages.create(**ASK).id == "msg_1"
    assert len(list(make(Server(events())).messages.create(**ASK, stream=True))) == 7


def test_plain_http_is_recorded_and_the_sdk_only_once(sent):
    def answer(request):
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, text="event: message_stop\ndata: {}\n\n")
        return httpx.Response(200, headers={"request-id": "req_1"}, json=message())

    http = httpx.Client(transport=httpx.MockTransport(answer))
    url = "https://api.anthropic.com/v1/messages"
    http.post(url, json=ASK, headers={"x-api-key": KEY})
    http.post(url, json={**ASK, "stream": True}, headers={"x-api-key": KEY})
    http.post(url + "/count_tokens", json=ASK, headers={"x-api-key": KEY})
    assert [(r.request_id, r.units) for r in sent] == [("msg_1", UNITS), (None, {})]
    assert sent[0].settings["key_hint"] == "sk-ant-a…igAA"
