from counsel_assist.rag.llm import (
    DeterministicGenerator,
    GENERATION_PROMPT_REVISION,
    VLLMGenerator,
    build_recommendation_prompt,
    build_generator,
    generation_metadata,
)
from counsel_assist.rag.pipeline import CustomGraphRAG
from counsel_assist.rag.store import InMemoryKnowledgeStore
from counsel_assist.rag.trace import TraceRegistry
from counsel_assist.models import (
    ConversationState,
    ConversationTurn,
    KnowledgeNode,
    SearchCandidate,
)


def test_builds_4090_vllm_configuration(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:18001")
    monkeypatch.setenv("VLLM_MODEL", "counsel-assist-qwen35-9b")
    monkeypatch.setenv("VLLM_API_KEY", "secret")

    generator = build_generator()

    assert isinstance(generator, VLLMGenerator)
    assert generator.model == "counsel-assist-qwen35-9b"
    assert generator.headers == {"Authorization": "Bearer secret"}


def test_uses_safe_fallback_without_complete_vllm_config(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    assert isinstance(build_generator(), DeterministicGenerator)


def test_normalizes_openai_compatible_v1_base_url() -> None:
    generator = VLLMGenerator(
        "http://127.0.0.1:18001/v1/",
        "counsel-assist-qwen35-9b",
    )

    assert generator.base_url == "http://127.0.0.1:18001"


def test_extracts_reproducible_generation_metadata() -> None:
    assert generation_metadata(
        {
            "choices": [{"finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 321,
                "completion_tokens": 42,
                "total_tokens": 363,
            },
        }
    ) == {
        "prompt_tokens": 321,
        "completion_tokens": 42,
        "total_tokens": 363,
        "finish_reason": "stop",
    }


def test_evidence_bound_prompt_preserves_unknown_conditions() -> None:
    state = ConversationState(session_id="s1", tenant_id="tenant")
    state.turns.append(
        ConversationTurn(channel="customer", text="바로 처리해 주세요")
    )
    candidate = SearchCandidate(
        node=KnowledgeNode(
            id="policy",
            tenant_id="tenant",
            version="v1",
            kind="policy",
            title="정책",
            text="본인 확인 후 접수할 수 있다.",
            authority=1,
            policy_eligible=True,
            evidence_role="authoritative",
        )
    )
    prompt = build_recommendation_prompt(state, [candidate])
    assert GENERATION_PROMPT_REVISION in prompt
    assert "현재 상태" in prompt
    assert "제출 서류" in prompt
    assert "즉시 처리" in prompt
    assert "각 문장은 반드시 근거의 한 문장이나 절" in prompt
    assert "보장하지 않는다" in prompt
    assert "확인 후 안내한다" in prompt


def test_rag_generation_mode_fails_closed_by_default(
    monkeypatch,
) -> None:
    monkeypatch.delenv("RAG_GENERATION_MODE", raising=False)
    rag = CustomGraphRAG(
        InMemoryKnowledgeStore(),
        DeterministicGenerator(),
        TraceRegistry(),
    )
    assert rag.generation_mode == "approved_template_first"
