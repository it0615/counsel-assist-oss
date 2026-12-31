"""A reported instruction to proceed is never evidence of registration."""
import pytest

from counsel_assist.knowledge.sample import TENANT, sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn, SearchCandidate
from counsel_assist.rag.state import ConversationStateBuilder
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.telco_reply import build_reply_plans


@pytest.mark.parametrize(
    ("product", "goal", "question"),
    [
        ("집 인터넷", "lookup", "동의합니다. 해지 신청해 주세요."),
        ("TV", "lookup", "오늘 해지하는 데 동의합니다. 접수해 주세요."),
        ("휴대폰", "proceed", "금액은 설명드렸어요. 신청 뒤 처리 결과는 어디서 보죠?"),
        ("사무실 인터넷", "proceed", "방금 요청한 건 잘 들어갔나요?"),
    ],
)
def test_application_and_completion_require_separate_official_checks(product, goal, question):
    state = ConversationState(session_id="cancel-review", tenant_id=TENANT)
    builder = ConversationStateBuilder()
    for text, step in [(f"{product} 해지 비용을 알고 싶어요.", "lookup"), (question, goal)]:
        builder.append(
            state, ConversationTurn(channel="customer", text=text),
            reading=TelcoTurnReading(topic="cancel", goal=step),
        )
    candidates = [
        SearchCandidate(node=node) for node in sample_knowledge()[0]
        if node.intent == "cancel" and node.kind != "template"
    ]
    (plan,) = build_reply_plans(state, candidates)
    assert plan.needs_review
    assert all(word in plan.say for word in ("공식 처리 기록", "접수 여부", "해지 완료 여부", "별도 동의"))
    assert all(word not in plan.say for word in ("문의 단계", "안내해야", "접수했습니다", "해지되었습니다"))
    assert not state.telco_context.work.done("consent")
    actions = " ".join(plan.next_actions)
    assert "중복" in actions and "보류" in actions and "권한" in actions
