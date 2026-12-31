import asyncio
import json

import httpx
import pytest

from counsel_assist.models import ConversationState
from counsel_assist.rag.llm import VLLMGenerator


def completion(content, *, finish_reason="stop", **message_fields):
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, **message_fields},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


@pytest.fixture
def generation_requests(monkeypatch):
    requests = []
    real_client = httpx.AsyncClient

    def install(handler):
        async def dispatch(request):
            requests.append(request)
            return await handler(request)

        def make_client(**kwargs):
            return real_client(transport=httpx.MockTransport(dispatch), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", make_client)
        return requests

    return install


def generator(timeout=2):
    return VLLMGenerator(
        "https://llm.invalid/v1/", "test-model", timeout_seconds=timeout
    )


def state():
    return ConversationState(session_id="session", tenant_id="test-tenant")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("review", "expected", "status"),
    [
        ('{"goal":"D2"}', "details", "accepted"),
        ('{"goal":"B0"}', "next", "invalid"),
        ('{"goal":"D1","verified":true}', "next", "invalid"),
    ],
)
async def test_incident_review_is_scoped_and_separate_from_json_retries(
    generation_requests, review, expected, status,
):
    contents = iter(['{"goal":"D0"}', review])

    async def respond(request):
        return httpx.Response(200, json=completion(next(contents)))

    requests = generation_requests(respond)
    result = await generator().interpret_customer_turn(state(), "통화가 안 될 때 무슨 내용을 남기죠?")
    assert result["goal"] == expected and result["topic"] == "outage"
    meta = result["_generation_meta"]
    assert meta["refinement"] == status
    assert meta["model_calls"] == len(requests) == 2
    assert meta["generation_attempts"] == 1
    assert meta["prompt_tokens"] == 24 and meta["completion_tokens"] == 12
    assert result["reports"] == []


@pytest.mark.asyncio
async def test_review_failure_preserves_primary_choice(generation_requests):
    async def respond(request):
        if len(requests) == 1:
            return httpx.Response(200, json=completion('{"goal":"D0"}'))
        raise httpx.ReadTimeout("review offline")

    requests = generation_requests(respond)
    result = await generator().interpret_customer_turn(state(), "데이터가 자꾸 끊겨요.")
    assert result["goal"] == "next" and result["_generation_meta"]["refinement"] == "unavailable"
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_short_turn_classification_returns_a_canonical_reading(generation_requests):
    async def respond(request):
        return httpx.Response(200, json=completion('{"goal":"해지절차"}'))

    requests = generation_requests(respond)
    result = await generator().interpret_customer_turn(state(), "이미 조건을 설명했고 접수는 아직입니다.")
    assert result["topic"] == "cancel" and result["goal"] == "proceed"
    assert result["reports"] == []
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_turn_classifier_retries_invented_results_without_accepting_authentication(
    generation_requests,
):
    contents = iter(['{"goal":"요금","verified":true}', '{"goal":"본인확인"}'])

    async def respond(request):
        return httpx.Response(200, json=completion(next(contents)))

    requests = generation_requests(respond)
    result = await generator().interpret_customer_turn(state(), "여기서 제 결제액을 읽을 수 있어요?")
    assert result["topic"] == "billing" and result["goal"] == "access"
    assert set(result) == {"topic", "goal", "reports", "_generation_meta"}
    assert len(requests) == result["_generation_meta"]["generation_attempts"] == 2
    assert result["_generation_meta"]["json_retry_reason"] == "invalid_turn_reading"
    first, second = [json.loads(request.content)["messages"] for request in requests]
    assert [message["role"] for message in first] == ["system", "user"]
    assert first[0] == second[0]
    assert "여기서 제 결제액" not in first[0]["content"]
    assert "여기서 제 결제액" in first[1]["content"]
    assert second[1]["content"].startswith(first[1]["content"])
    assert "verified" not in second[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "recovery"),
    [
        (' {"say":"정책을 확인했습니다.","extra":true}\n', "none"),
        (
            '\n```json\r\n{"say":"정책을 확인했습니다.","extra":true}\r\n```\n',
            "fenced_json",
        ),
    ],
)
async def test_accepts_one_complete_json_object(content, recovery, generation_requests):
    async def respond(request):
        return httpx.Response(200, json=completion(content))

    requests = generation_requests(respond)

    result = await generator().generate(state(), [])

    assert result["say"] == "정책을 확인했습니다."
    assert result["extra"] is True
    assert result["_generation_meta"]["generation_attempts"] == 1
    assert result["_generation_meta"]["json_recovery"] == recovery
    assert result["_generation_meta"]["total_tokens"] == 18
    assert [request.url.path for request in requests] == ["/v1/chat/completions"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "recovery"),
    [
        ('{"say":"다시 확인했습니다."}', "retry"),
        ('```json\n{"say":"다시 확인했습니다."}\n```', "retry_fenced_json"),
    ],
)
async def test_retries_malformed_content_with_original_prompt(
    content, recovery, generation_requests
):
    async def respond(request):
        if len(requests) == 1:
            return httpx.Response(200, json=completion("first-attempt-private-text"))
        return httpx.Response(200, json=completion(content))

    requests = generation_requests(respond)

    result = await generator().generate(state(), [])

    assert result["say"] == "다시 확인했습니다."
    assert result["_generation_meta"]["generation_attempts"] == 2
    assert result["_generation_meta"]["json_recovery"] == recovery
    assert result["_generation_meta"]["json_retry_reason"] == "invalid_json"
    first, second = [json.loads(request.content) for request in requests]
    assert first["messages"][0]["content"] in second["messages"][0]["content"]
    assert first["messages"] != second["messages"]
    assert "first-attempt-private-text" not in requests[1].content.decode()
    assert first["max_tokens"] == second["max_tokens"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_response",
    [
        httpx.Response(200, content=b"\xff"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": []}]}
        ),
        httpx.Response(
            200, json=completion('{"say":"private-text"}', finish_reason="length")
        ),
        httpx.Response(
            200, json=completion('{"say":"private-text"}', finish_reason=None)
        ),
        httpx.Response(
            200, json=completion('{"say":"private-text"}', refusal="refused")
        ),
        httpx.Response(
            200, json=completion('{"say":"private-text"}', tool_calls=[{"id": "tool"}])
        ),
        httpx.Response(200, json=completion('{"say":"private-text"}', role="user")),
        httpx.Response(200, json=completion(None)),
        httpx.Response(
            200, json=completion([{"type": "text", "text": '{"say":"private-text"}'}])
        ),
        httpx.Response(200, json=completion(" \t\n")),
        httpx.Response(200, json=completion('[{"say":"private-text"}]')),
        httpx.Response(200, json=completion('{"say":4}')),
        httpx.Response(200, json=completion('{"say":"  "}')),
        httpx.Response(200, json=completion(r'{"say":"\ud800"}')),
        httpx.Response(200, json=completion('{"say":"ok","say":"private-text"}')),
        httpx.Response(200, json=completion('{"say":"ok","extra":NaN}')),
        httpx.Response(200, json=completion('{"say":"ok"}\nprivate-text')),
        httpx.Response(
            200, json=completion('private-text\n```json\n{"say":"ok"}\n```')
        ),
    ],
    ids=[
        "non-json-response",
        "array-envelope",
        "empty-choices",
        "invalid-message",
        "truncated",
        "unfinished",
        "refusal",
        "tool-call",
        "non-assistant",
        "null-content",
        "structured-content",
        "empty-content",
        "array-content",
        "non-string-say",
        "blank-say",
        "invalid-unicode-say",
        "duplicate-key",
        "non-json-number",
        "trailing-prose",
        "fence-with-prose",
    ],
)
async def test_invalid_responses_fail_closed_after_one_retry(
    invalid_response, generation_requests
):
    async def respond(request):
        return httpx.Response(200, content=invalid_response.content)

    requests = generation_requests(respond)

    with pytest.raises(ValueError, match="completion contract") as error:
        await generator().generate(state(), [])

    assert "private-text" not in str(error.value)
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_failure", [False, True], ids=["http-status", "connection"]
)
async def test_request_failures_are_not_retried(transport_failure, generation_requests):
    async def respond(request):
        if transport_failure:
            raise httpx.ConnectError("network unavailable", request=request)
        return httpx.Response(503)

    requests = generation_requests(respond)

    with pytest.raises(
        httpx.ConnectError if transport_failure else httpx.HTTPStatusError
    ):
        await generator().generate(state(), [])

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_retry_shares_the_original_wall_clock_budget(generation_requests):
    async def respond(request):
        await asyncio.sleep(0.075)
        if len(requests) == 1:
            return httpx.Response(200, json=completion("invalid JSON"))
        return httpx.Response(200, json=completion('{"say":"too late"}'))

    requests = generation_requests(respond)

    with pytest.raises(TimeoutError):
        await generator(timeout=0.125).generate(state(), [])

    assert len(requests) == 2
