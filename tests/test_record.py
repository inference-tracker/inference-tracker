import json

from inference_tracker import Record, context, error_message, error_name


def test_new_record_takes_the_current_context():
    with context(user_id="u1", task_id="t1", parent_provider="fal", parent_request_id="req-0"):
        r = Record.new("fal", "fal-ai/flux/dev", request_id="req-1", status="ok")
    assert (r.user_id, r.task_id) == ("u1", "t1")
    # The parent as the provider knows it: provider + request id
    assert (r.parent_provider, r.parent_request_id) == ("fal", "req-0")
    assert r.to_wire()["parent_provider"] == "fal" and r.to_wire()["parent_request_id"] == "req-0"
    assert "parent_id" not in r.to_wire()
    assert len(r.id) == 32


def test_wire_format_uses_otel_names_and_drops_empty_fields():
    r = Record.new(
        "gcp.vertex_ai",
        "gemini-3.1-flash-image",
        request_id="resp-1",
        status="ok",
        duration_s=4.2,
        units={"input_tokens": 120, "output_tokens": 1120},
    )
    wire = r.to_wire()
    assert wire["gen_ai.provider.name"] == "gcp.vertex_ai"
    assert wire["gen_ai.request.model"] == "gemini-3.1-flash-image"
    assert wire["gen_ai.response.id"] == "resp-1"
    assert wire["units"] == {"input_tokens": 120, "output_tokens": 1120}
    assert "user_id" not in wire and "settings" not in wire and "error.type" not in wire
    assert "parent_provider" not in wire and "parent_request_id" not in wire
    json.dumps(wire)  # always valid JSON


def test_start_and_finish_records_for_a_queued_call():
    start = Record.new(
        "fal",
        "prod-myapp-wan2-2-img2video",
        phase="start",
        request_id="req-1",
        settings={"resolution": "720p", "duration": 5},
    )
    finish = Record.new(
        "fal", "prod-myapp-wan2-2-img2video", phase="finish", request_id="req-1", status="ok", duration_s=104.8
    )
    assert start.to_wire()["phase"] == "start" and "status" not in start.to_wire()
    assert finish.to_wire()["gen_ai.response.id"] == start.to_wire()["gen_ai.response.id"]


def test_settings_are_kept_as_given_unless_they_cannot_be_sent():
    r = Record.new(
        "gcp.vertex_ai",
        "veo-3.1-fast",
        settings={"resolution": "1080P ", "durationSeconds": 8, "audio": {"on": True}, "client": object()},
        units={"video_seconds": 8, "note": "text", "flag": True, "bad": float("nan")},
    )
    wire = r.to_wire()
    # Any format is kept; only what JSON can't carry is left out.
    assert wire["settings"] == {"resolution": "1080P ", "durationSeconds": 8, "audio": {"on": True}}
    assert wire["units"] == {"video_seconds": 8}
    json.dumps(wire, allow_nan=False)


def test_error_type_is_the_class_name_not_the_message():
    try:
        raise TimeoutError("timed out for prompt: a photo of my kid")
    except TimeoutError as e:
        assert error_name(e) == "TimeoutError"


def test_error_type_on_the_wire_is_always_a_code():
    r = Record.new("fal", "fal-ai/flux/dev", status="error", error_type="The model refused: a photo of my kid")
    assert r.to_wire()["error.type"] == "error"
    r.error_type = "content_policy_violation"
    assert r.to_wire()["error.type"] == "content_policy_violation"


def test_what_counts_as_a_code_and_as_stopping_waiting():
    import asyncio

    from inference_tracker._record import cancelled, code

    assert [code(v) for v in ("INVALID_ARGUMENT", "rate_limit.exceeded", 429, "two words", "", None, "x" * 65)] == [
        "INVALID_ARGUMENT",
        "rate_limit.exceeded",
        "429",
        None,
        None,
        None,
        None,
    ]
    assert cancelled(asyncio.CancelledError()) and cancelled(TimeoutError()) and cancelled(asyncio.TimeoutError())
    assert not cancelled(ValueError()) and not cancelled(None)


def test_a_record_names_the_call_it_came_from():
    with context(user_id="u1"), context(call_name="prompt-suggestions"):
        r = Record.new("gcp.vertex_ai", "gemini-3.1-flash-lite", request_id="resp-1", status="ok")
    assert r.call_name == "prompt-suggestions" and r.user_id == "u1"
    assert r.to_wire()["call_name"] == "prompt-suggestions"
    assert "call_name" not in Record.new("fal", "fal-ai/flux/dev").to_wire()  # not named: not sent


def test_error_message_is_sent_cut_to_2000_characters_with_whitespace_collapsed():
    r = Record.new("fal", "fal-ai/flux/dev", status="error", error_type="http_400", error_message="bad \n\t input")
    assert r.to_wire()["error.message"] == "bad input" and r.to_wire()["error.type"] == "http_400"
    r.error_message = "x" * 2100
    sent = r.to_wire()["error.message"]
    assert len(sent) == 2000 and sent == "x" * 1999 + "…"
    r.error_message = "  "
    assert "error.message" not in r.to_wire()
    assert error_message("y" * 2000) == "y" * 2000  # exactly 2,000: not cut


def test_error_message_from_a_body():
    assert error_message({"error": {"code": "invalid_value", "message": "Invalid size."}}) == "Invalid size."
    assert error_message({"error": "Invalid status code: 422"}) == "Invalid status code: 422"
    assert error_message({"detail": "Request timed out"}) == "Request timed out"
    assert error_message({"detail": [{"msg": "field required", "loc": ["body"]}, {"msg": "too long"}]}) == (
        "field required; too long"
    )
    assert error_message({"message": "slow down"}) == error_message({"msg": "slow down"}) == "slow down"
    assert error_message("upstream connect error") == "upstream connect error"


def test_a_body_with_no_message_gives_none():
    for body in ({"error": {"code": "x"}}, {"detail": []}, {"status": 500}, "", "<html>Bad Gateway</html>", None, 42):
        assert error_message(body) is None


def test_error_message_prefers_the_providers_message_kept_on_the_exception():
    import fal_client
    import httpx
    import openai
    import requests
    from google.genai import errors

    request = httpx.Request("POST", "https://api.example.com/v1/x")
    response = httpx.Response(400, json={"error": {"message": "Invalid size."}}, request=request)
    body = {"message": "Invalid size.", "type": "invalid_request_error"}
    assert error_message(openai.BadRequestError("Error code: 400 - {...}", response=response, body=body)) == (
        "Invalid size."
    )
    assert error_message(httpx.HTTPStatusError("Client error '400'", request=request, response=response)) == (
        "Invalid size."
    )

    fal = httpx.Response(422, json={"detail": [{"msg": "refused", "type": "x"}]}, request=request)
    assert error_message(fal_client.FalClientHTTPError([{"msg": "refused"}], 422, {}, response=fal)) == "refused"

    genai = {"error": {"code": 429, "message": "Quota exceeded.", "status": "RESOURCE_EXHAUSTED"}}
    assert error_message(errors.ClientError(429, genai)) == "Quota exceeded."

    answer = requests.Response()
    answer.status_code, answer._content = 503, b"Service Unavailable"
    assert error_message(requests.HTTPError("503 Server Error", response=answer)) == "Service Unavailable"

    assert error_message(ValueError("plain")) == "plain" and error_message(ValueError()) is None


def test_error_message_takes_a_urls_query_out_and_never_raises():
    message = "failed for url 'https://api.example.com/v1/x?key=SECRET&b=2' (400)"
    assert error_message(RuntimeError(message)) == "failed for url 'https://api.example.com/v1/x' (400)"

    class Broken(Exception):
        def __str__(self):
            raise RuntimeError("no")

    assert error_message(Broken()) is None


def test_feature_and_properties_go_with_the_record_and_the_run_keeps_its_wire_name():
    with context(user_id="u1", feature="review-contract", run_id="r1", properties={"contract_type": "NDA"}):
        r = Record.new("openai", "gpt-5")
    wire = r.to_wire()
    assert (wire["task_id"], wire["feature"], wire["properties"]) == ("r1", "review-contract", {"contract_type": "NDA"})
    assert "run_id" not in wire
    bare = Record.new("openai", "gpt-5").to_wire()
    assert "feature" not in bare and "properties" not in bare
    assert Record.new("openai", "gpt-5", task_id="t1").run_id == "t1"
