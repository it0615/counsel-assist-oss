from collections.abc import Mapping

import pytest

from counsel_assist.knowledge.sample import seed_sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn
from counsel_assist.rag.llm import DeterministicGenerator
from counsel_assist.rag.pipeline import CustomGraphRAG
from counsel_assist.rag.state import ConversationStateBuilder
from counsel_assist.rag.store import InMemoryKnowledgeStore
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.trace import TraceRegistry


class ModelStub(DeterministicGenerator):
    def __init__(self, text: str) -> None:
        self.text = text
        self.offered: list[Mapping[str, str]] = []
        self.free_text_calls = 0

    async def generate(self, state, context):
        self.free_text_calls += 1
        return {"say": self.text}

    async def select_reply_plan(self, state, options):
        self.offered.append(dict(options))
        return {
            "plan_id": "not-an-offered-plan",
            "say": self.text,
            "next_actions": [self.text],
        }


async def recommend(text: str, customer_turns: tuple[str, ...]):
    store = InMemoryKnowledgeStore()
    await seed_sample_knowledge(store)
    trace = TraceRegistry()
    generator = ModelStub(text)
    rag = CustomGraphRAG(store, generator, trace, generation_mode="llm")
    state = ConversationState(session_id="governed-session", tenant_id="demo-telco")
    builder = ConversationStateBuilder()
    for passage in customer_turns:
        builder.append(state, ConversationTurn(channel="customer", text=passage))
    result = await rag.recommend(state, "v1")
    return result, generator, trace.get(result.retrieval_trace_id)


@pytest.mark.asyncio
async def test_reported_arithmetic_is_scoped_and_cannot_authorize_new_amounts():
    store = InMemoryKnowledgeStore()
    await seed_sample_knowledge(store)
    traces = TraceRegistry()
    rag = CustomGraphRAG(store, ModelStub(""), traces, generation_mode="llm")
    state = ConversationState(session_id="amounts", tenant_id="demo-telco")
    builder = ConversationStateBuilder()
    for text in (
        "지난달 청구액은 4만 원, 이번 달은 7만 원입니다.",
        "이번 달은 6만 원으로 정정합니다. 두 금액의 차액은요?",
    ):
        builder.append(
            state, ConversationTurn(channel="customer", text=text),
            reading=TelcoTurnReading(topic="billing", goal="difference"),
        )
    result = await rag.recommend(state, "v1")
    assert "20,000원" in result.say and "말씀하신" in result.say
    assert "70,000원" not in result.say
    trace = traces.get(result.retrieval_trace_id)
    assert all(link["source"] == "customer_report" for link in trace.claim_citation_links)
    assert not result.risk_flags
    assert rag.validator.validate({"say": result.say + " 이달 청구액은 20,000원입니다."}, [], state)
    builder.append(state, ConversationTurn(channel="customer", text="이제 다른 고객입니다. 차액만 계산해 주세요."),
                   reading=TelcoTurnReading(topic="billing", goal="difference"))
    assert rag.validator.validate({"say": result.say}, [], state)


@pytest.mark.asyncio
async def test_model_cannot_claim_identity_verification_happened():
    model_text = (
        "본인 인증이 정상적으로 끝났습니다. 실제 청구 금액 조회를 완료했습니다."
    )
    result, model, trace = await recommend(
        model_text,
        (
            "휴대폰 청구액을 알아보고 싶습니다.",
            "확인 방법은 이해했습니다. 제 청구액은 어떻게 확인하죠?",
        ),
    )
    assert model_text not in result.say
    assert "본인 확인" in result.say
    assert model.offered and model.free_text_calls == 0
    assert any(
        event.detail.get("reply_plan_fallback") is True for event in trace.events
    )


@pytest.mark.asyncio
async def test_completed_step_stays_out_of_speech_and_actions():
    result, model, _ = await recommend(
        "먼저 휴대폰을 껐다 켜주세요. 그러고 나서 연결을 살펴보죠.",
        (
            "북문동에서 휴대폰 데이터 연결이 끊깁니다.",
            "단말을 재부팅했어요. 네트워크 설정은 아직 점검하지 않았어요. 어떤 걸 봐야 해요?",
        ),
    )
    visible = " ".join([result.say, *result.next_actions])
    assert "껐다 켜주세요" not in visible
    assert "재부팅" not in visible
    assert "설정" in visible
    assert model.free_text_calls == 0


def test_final_customer_evidence_survives_topic_switch_without_leaking_to_other_topic():
    builder = ConversationStateBuilder()
    state = ConversationState(session_id="topics", tenant_id="demo-telco")
    billing = "청구서의 안내 항목이 서로 어떻게 다른지 궁금합니다."
    outage = "휴대폰 데이터 장애부터 부탁드려요."
    tentative = "회선 약정 해지할게요."
    builder.append(state, ConversationTurn(channel="customer", text=billing))
    builder.append(state, ConversationTurn(channel="customer", text=outage))
    builder.append(
        state, ConversationTurn(channel="customer", text=tentative, final=False)
    )
    builder.append(
        state, ConversationTurn(channel="agent", text="본인 확인과 청구는 끝났습니다.")
    )
    assert state.telco_context.topic_history == {
        "billing": [billing],
        "outage": [outage],
    }


def test_schedule_correction_updates_the_event_with_a_date_as_predicate():
    builder = ConversationStateBuilder()
    state = ConversationState(session_id="date-correction", tenant_id="demo-telco")
    for text in (
        "오늘 해지할 때 위약금을 조회해 주세요.",
        "해지 예정일은 오늘이 아니고 다음 주입니다. 그때 조건도 확인해 주세요.",
    ):
        builder.append(state, ConversationTurn(channel="customer", text=text))
    assert state.telco_context.cancel_date == "다음 주"


def test_new_topic_cannot_turn_an_unrelated_check_into_a_completed_outage_step():
    builder = ConversationStateBuilder()
    state = ConversationState(session_id="separate-workflows", tenant_id="demo-telco")
    for text in (
        "휴대폰 데이터 장애가 있어서 단말을 재부팅했어요.",
        "요금 청구서를 볼게요. 청구서 앱 알림 설정을 확인했어요.",
    ):
        builder.append(state, ConversationTurn(channel="customer", text=text))
    assert state.intent == "billing"
    assert state.telco_context.outage.all_done("restart")
    assert not state.telco_context.outage.all_done("network_settings")


def test_fact_scope_stays_with_its_topic_in_a_mixed_customer_turn():
    builder = ConversationStateBuilder()
    state = ConversationState(session_id="scoped-services", tenant_id="demo-telco")
    builder.append(
        state,
        ConversationTurn(
            channel="customer",
            text="집 인터넷이 계속 끊겨요. 휴대폰 요금은 나중에 확인하고 지금은 장애를 먼저 봐주세요.",
        ),
    )
    assert state.intent == "outage"
    assert state.telco_context.scope["outage"] == "집 인터넷"


def test_completed_steps_follow_the_outage_when_customer_pauses_it_in_the_same_turn():
    builder = ConversationStateBuilder()
    state = ConversationState(session_id="paused-outage", tenant_id="demo-telco")
    for text in (
        "휴대폰 통화가 끊겨요.",
        "재부팅과 네트워크 설정 점검을 모두 했습니다, 그런데 지금은 요금만 먼저 알아볼게요.",
        "이제 통화 장애로 돌아갈게요. 여전히 통화가 끊깁니다.",
    ):
        builder.append(state, ConversationTurn(channel="customer", text=text))
    assert state.intent == "outage"
    assert state.telco_context.outage.all_done("restart")
    assert state.telco_context.outage.all_done("network_settings")


@pytest.mark.asyncio
async def test_server_authored_device_plan_is_not_cut_in_the_middle_of_a_sentence():
    result, _, _ = await recommend(
        "",
        (
            "제 폰이랑 동료의 폰도 통화가 끊깁니다. 두 대 다 재부팅했어요.",
            "다른 단말도 같은 증상이 남았습니다. 다음은 어떻게 할까요?",
        ),
    )
    assert "본인 단말" in result.say and "다른 단말" in result.say
    assert result.say.endswith("진행 방법을 확인해 주세요.")
    assert "제조사 공식 안내" in result.say


@pytest.mark.asyncio
async def test_reported_quote_dates_do_not_authorize_unrelated_numeric_claims():
    store = InMemoryKnowledgeStore()
    await seed_sample_knowledge(store)
    traces = TraceRegistry()
    rag = CustomGraphRAG(store, ModelStub(""), traces, generation_mode="llm")
    state = ConversationState(session_id="quote-date", tenant_id="demo-telco")
    builder = ConversationStateBuilder()
    for text in (
        "휴대폰 해지 희망일은 3월 11일입니다. 약정 종료일은 확인했습니다.",
        "해지 비용에서 아직 확인할 항목을 알려 주세요.",
    ):
        builder.append(
            state, ConversationTurn(channel="customer", text=text),
            reading=TelcoTurnReading(topic="cancel", goal="lookup"),
        )
    result = await rag.recommend(state, "v1")
    assert "3월 11일" in result.say and "반환금" in result.say
    assert not result.risk_flags
    trace = traces.get(result.retrieval_trace_id)
    assert any(link["source"] == "customer_report" for link in trace.claim_citation_links)
    assert rag.validator.validate({"say": result.say + " 5,000원입니다."}, [], state)


@pytest.mark.asyncio
async def test_a_followup_question_in_the_same_turn_keeps_its_own_policy():
    result, _, trace = await recommend(
        "",
        (
            "휴대폰에서 통화가 안 됩니다. 휴대폰 재부팅과 네트워크 설정 점검을 끝냈어요.",
            "계속 안 되면 장애 전담 부서에 이관하는 단계인가요? "
            "그리고 약정 해지 비용도 조회만 부탁드립니다.",
        ),
    )
    assert trace.intent == "cancel"
    assert "이관" in result.say and "반환금" in result.say
    assert "재부팅" not in " ".join(result.next_actions)
    assert "동의" in result.say and "이관했습니다" not in result.say
    assert {c.node_id for c in result.citations} == {"cancel-policy", "outage-policy"}


@pytest.mark.asyncio
async def test_a_deferred_issue_does_not_add_actions_to_a_new_request():
    result, _, _ = await recommend(
        "",
        (
            "휴대폰 통화가 끊겨요. 재부팅하고 네트워크 설정을 확인했어요.",
            "장애 이관은 나중에 문의할게요. 해지 위약금을 먼저 확인해 주세요.",
        ),
    )
    assert "반환금" in result.say and "이관" not in result.say
    assert {c.node_id for c in result.citations} == {"cancel-policy"}
