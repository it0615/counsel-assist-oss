import asyncio
import json

import httpx
import pytest

from counsel_assist.models import ConversationState, ConversationTurn
from counsel_assist.rag.llm import (
    DeterministicGenerator,
    GenerationContractError,
    VLLMGenerator,
)
from counsel_assist.rag.telco_context import TelcoContext


OPTIONS = {"explain": "청구 항목 설명", "compare": "청구 기간 비교"}


@pytest.fixture
def model_replies(monkeypatch):
    real_client = httpx.AsyncClient

    def install(*contents, delay=0.0):
        requests = []
        replies = iter(contents)

        async def respond(request):
            requests.append(json.loads(request.content))
            content = next(replies)
            if delay:
                await asyncio.sleep(delay)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"total_tokens": 24},
                },
            )

        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(respond), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client)
        return requests

    return install


def selector(timeout=2.0):
    return VLLMGenerator("https://llm.invalid/v1", "test-model", timeout_seconds=timeout)


def conversation():
    return ConversationState(
        session_id="session", tenant_id="test-tenant", intent="billing"
    )


@pytest.mark.asyncio
async def test_selector_sends_available_plans_and_only_current_topic_history(model_replies):
    state = conversation()
    state.turns = [
        ConversationTurn(channel="customer", text="공유기를 바꿨어요."),
        ConversationTurn(channel="customer", text="두 항목을 알려주세요."),
    ]
    state.telco_context = TelcoContext(
        topic="billing",
        billing_period="지난달",
        topic_history={
            "billing": ["문자의 할인 항목을 보고 있어요.", "두 항목을 알려주세요."],
            "outage": ["다른 문의에만 나오는 위치"],
        },
    )
    requests = model_replies('```json\n{"plan_id":"explain"}\n```')

    result = await selector().select_reply_plan(state, OPTIONS)

    assert result is not None
    assert set(result) == {"plan_id", "_generation_meta"}
    assert result["plan_id"] == "explain"
    assert result["_generation_meta"]["generation_attempts"] == 1
    assert result["_generation_meta"]["json_recovery"] == "fenced_json"
    assert result["_generation_meta"]["total_tokens"] == 24
    assert len(requests) == 1
    prompt = requests[0]["messages"][0]["content"]
    assert all(word in prompt for word in [*OPTIONS, *OPTIONS.values(), "지난달"])
    assert prompt.count("두 항목을 알려주세요.") == 1
    assert "문자의 할인 항목을 보고 있어요." in prompt
    assert "다른 문의에만 나오는 위치" not in prompt
    assert "공유기를 바꿨어요." not in prompt


@pytest.mark.asyncio
async def test_selector_retries_without_reusing_rejected_text(model_replies):
    requests = model_replies(
        '{"plan_id":"explain","say":"untrusted-model-output"}',
        '{"plan_id":"compare"}',
    )

    result = await selector().select_reply_plan(conversation(), OPTIONS)

    assert result is not None
    assert result["plan_id"] == "compare"
    assert result["_generation_meta"]["generation_attempts"] == 2
    assert result["_generation_meta"]["json_retry_reason"] == "invalid_reply_plan"
    first, second = [request["messages"][0]["content"] for request in requests]
    assert second.startswith(first) and second != first
    assert "untrusted-model-output" not in second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        '{"plan_id":"untrusted-model-output"}',
        '{"plan_id":" compare "}',
        '{"plan_id":" "}',
        '{"plan_id":1}',
        '{}',
        '[{"plan_id":"explain"}]',
        '{"plan_id":"explain","_generation_meta":{}}',
        '{"plan_id":"compare","plan_id":"explain"}',
    ],
)
async def test_selector_fails_closed_on_invalid_selection(content, model_replies):
    requests = model_replies(content, content)

    with pytest.raises(GenerationContractError) as error:
        await selector().select_reply_plan(conversation(), OPTIONS)

    assert str(error.value) in {
        "vLLM completion contract failed: invalid_reply_plan",
        "vLLM completion contract failed: invalid_json",
    }
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_selector_retry_uses_one_wall_clock_budget(model_replies):
    requests = model_replies("invalid JSON", '{"plan_id":"explain"}', delay=0.075)

    with pytest.raises(TimeoutError):
        await selector(timeout=0.125).select_reply_plan(conversation(), OPTIONS)

    assert len(requests) == 2


@pytest.mark.asyncio
async def test_empty_options_skip_model_request(model_replies):
    requests = model_replies()

    assert await selector().select_reply_plan(conversation(), {}) is None
    assert not requests


@pytest.mark.asyncio
async def test_deterministic_generator_leaves_plan_choice_to_caller():
    assert await DeterministicGenerator().select_reply_plan(conversation(), OPTIONS) is None
