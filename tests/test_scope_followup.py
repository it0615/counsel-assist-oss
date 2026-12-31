"""Product review keeps the caller's goal and does not grant account access."""

import pytest

from counsel_assist.knowledge.sample import TENANT
from counsel_assist.models import ConversationState, ConversationTurn
from counsel_assist.rag.outage_progress import OutageProgress
from counsel_assist.rag.reported_facts import ReportedFacts
from counsel_assist.rag.telco_context import TelcoContext
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.telco_reply import build_reply_plans, grounded_customer_report


def reviewed(topic, goal, text, service="인터넷", **context):
    state = ConversationState(
        session_id="service-review",
        tenant_id=TENANT,
        intent=topic,
        turns=[ConversationTurn(channel="customer", text=text)],
        telco_context=TelcoContext(topic=topic, scope={topic: service}, **context),
        telco_reading=TelcoTurnReading(topic=topic, goal=goal),
    )
    assert state.telco_context.needs_service_review(topic)
    (plan,) = build_reply_plans(state, [])
    assert plan.needs_review and plan.next_actions
    return state, plan


@pytest.mark.parametrize("service", ["인터넷", "TV", "TV, 와이파이"])
@pytest.mark.parametrize(("goal", "text", "expected"), [
    ("details", "신고할 때 필요한 정보가 뭔가요?", ("기기", "증상", "조치")),
    ("status", "수리 기사가 배정됐나요?", ("배정", "담당 시스템", "확정할 수 없")),
    ("settings", "재설정의 영향이 궁금합니다.", ("와이파이", "제조사", "수 있습니다")),
    ("recap", "점검 기록을 읽어주세요.", ("재부팅 완료 보고",)),
    ("recurrence", "또 발생하면 누구에게 알리죠?", ("시각", "기록", "장애 상담")),
])
def test_reviewed_outage_preserves_the_request(service, goal, text, expected):
    _, plan = reviewed(
        "outage", goal, text, service, outage=OutageProgress(reported={"self": {"restart": True}})
    )
    assert all(word in plan.say for word in (*service.split(", "), *expected))
    assert "표시등" not in " ".join([plan.say, *plan.next_actions])
    assert "초기화 완료" not in plan.say


def test_public_notice_check_does_not_invent_a_ticket():
    _, plan = reviewed("outage", "status", "장애 공지가 게시됐나요?", outage_location="해솔동")
    assert "공지" in plan.say and "공식" in plan.say and "아직" in plan.say
    assert "알려주시면" not in plan.say and "접수" not in plan.say


@pytest.mark.parametrize("goal", ["compare_self", "explain", "compare_account"])
def test_reviewed_billing_access_depends_on_who_reads_the_bill(goal):
    _, plan = reviewed("billing", goal, "어떻게 하나요?", "TV")
    assert "TV" in plan.say and "할인" in plan.say
    assert ("본인 확인" in " ".join([plan.say, *plan.next_actions])) == (goal == "compare_account")
    if goal == "compare_self":
        assert "두 청구서" in plan.say and "이용 기간" in plan.say


def test_scoped_difference_must_match_the_callers_own_figures():
    state, plan = reviewed(
        "billing", "difference", "차액을 알려주세요.",
        reported=ReportedFacts(last_month_won=12000, this_month_won=13500),
    )
    assert "1,500원" in plan.say and grounded_customer_report(state, plan.say)
    assert "본인 확인" not in plan.say


def test_reported_notice_check_does_not_restart_when_checking_a_ticket():
    _, plan = reviewed(
        "outage", "status", "접수됐나요?",
        work={"reports": {"notice": {"channel": "agent", "completed": True}}},
    )
    assert "담당 시스템" in plan.say and "앞서" in plan.say
    assert "지역을 알려" not in plan.say and "접수됐습니다" not in plan.say
