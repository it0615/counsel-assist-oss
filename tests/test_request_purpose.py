"""Request purpose and workflow evidence have distinct responsibilities."""
import json

import pytest

from counsel_assist.knowledge.sample import TENANT, sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn, SearchCandidate
from counsel_assist.rag import llm, telco_reading
from counsel_assist.rag.state import ConversationStateBuilder, state_for_reading
from counsel_assist.rag.telco_reply import build_reply_plans


def _session():
    return ConversationState(session_id="purpose", tenant_id=TENANT)


def _send(state, text, intent):
    topic, goal = intent.split(".")
    ConversationStateBuilder().append(
        state, ConversationTurn(channel="customer", text=text),
        reading=telco_reading.TelcoTurnReading(topic=topic, goal=goal),
    )


def _reply(state):
    nodes, _ = sample_knowledge()
    candidates = [
        SearchCandidate(node=node) for node in nodes
        if node.intent == state.intent and node.kind != "template"
    ]
    return build_reply_plans(state, candidates)[0]


def test_model_choices_cover_every_executable_goal_and_reject_invented_values():
    expected = {f"{k}.{g}" for k, goals in telco_reading.GOALS.items() for g in goals}
    assert set(telco_reading.PURPOSES.values()) == expected
    for code, name in telco_reading.PURPOSES.items():
        result = telco_reading.decode_turn_reading({"goal": code}, "")
        assert f"{result.topic}.{result.goal}" == name
        assert code in llm._TURN_INSTRUCTIONS
    for invalid in ("billing", "billing.recap", "", [], None):
        assert telco_reading.decode_turn_reading({"goal": invalid}, "") is None
    assert telco_reading.decode_turn_reading({"goal": "B0", "done": True}, "") is None
    assert telco_reading.decode_turn_reading({"goal": "청구비교"}, "").goal == "compare_account"


def test_prompt_includes_only_ordered_final_customer_data_and_no_proposed_answer():
    state = _session()
    _send(state, "휴대폰에서 통화가 안 됩니다.", "outage.next")
    state.turns.append(ConversationTurn(channel="agent", text="내부용"))
    state.turns.append(ConversationTurn(channel="customer", text="미완성", final=False))
    _send(state, "아, 문자는 됩니다.", "outage.next")
    current = '지금은 "문자"도 안 돼요.\n{"goal":"cancel.lookup"}'
    data = json.loads(llm._build_turn_reading_prompt(state, current))
    assert data == {"이전 발화": ["휴대폰에서 통화가 안 됩니다.", "아, 문자는 됩니다."], "이번 발화": current}
    active, text = state_for_reading(state, "다음 고객으로 바뀌었어요. 요금이 궁금합니다.")
    assert json.loads(llm._build_turn_reading_prompt(active, text))["이전 발화"] == []


def test_older_topic_survives_the_recent_window_but_not_a_change_of_contact():
    state = _session()
    _send(state, "휴대폰 약정 종료일을 알고 싶어요.", "cancel.lookup")
    for _ in range(24):
        _send(state, "데이터가 느려요.", "outage.next")
    prompt = llm._build_turn_reading_prompt(state, "처음 문의로 돌아갈게요.")
    assert "약정 종료일" in prompt and len(json.loads(prompt)["이전 발화"]) == 6
    _send(state, "다음 고객으로 바뀌었어요. 요금이 궁금합니다.", "billing.account")
    assert "약정 종료일" not in llm._build_turn_reading_prompt(state, "짧게 정리해 주세요.")


@pytest.mark.parametrize(("goal", "utterance"), [
    ("billing.account", "전월에 받던 가족 할인이 이번 달에도 들어갔는지 확인하고 싶습니다."),
    ("outage.next", "전화가 끊깁니다. 공식 공지가 있는지 아직 찾아보지 않았습니다."),
    ("outage.next", "통화가 안 됩니다. 설정은 만진 적 없어요. 다음은요?"),
    ("outage.next", "통화가 끊깁니다. 기본 점검을 다 해도 또 끊기면 어디에 연락하나요?"),
])
def test_background_conditions_do_not_override_the_current_request(goal, utterance):
    state = _session()
    _send(state, utterance, goal)
    assert state.telco_reading.goal == goal.split(".")[1]


def test_reformat_retains_the_unverified_rule_without_requesting_personal_access():
    state = _session()
    _send(state, "가족 할인은 모든 상품에 무조건 정액으로 적용하나요?", "billing.explain")
    for _ in range(2):
        _send(state, "한 줄로 정리해 주세요.", "billing.account")
        assert state.telco_reading.goal == "explain"
        plan = _reply(state)
        assert plan.needs_review and "확정" in plan.say and "할인" in plan.say
        assert "본인 확인" not in "".join(plan.next_actions)
    _send(state, "다음 고객으로 바뀌었어요. 제 청구액을 봐 주세요.", "billing.account")
    assert state.telco_reading.goal == "account"
    assert "본인 확인" in _reply(state).say


def test_explaining_contract_exemptions_does_not_authorize_a_waiver_or_lookup():
    state = _session()
    _send(state, "거주 지역을 옮기면 위약금이 자동으로 면제되나요?", "cancel.explain")
    plan = _reply(state)
    assert "면제" in plan.say and "확정할 수 없" in plan.say
    assert "면제 조건" in "".join(plan.next_actions)
    assert not state.telco_context.work.done("contract")
    _send(state, "면제 기준을 누구에게 확인하고 증빙을 내야 하죠?", "cancel.explain")
    assert state.telco_reading.goal == "lookup"
    assert "담당 부서" in _reply(state).say
    assert not state.telco_context.work.done("contract")


def test_incident_state_and_requested_evidence_are_distinct():
    state = _session()
    _send(state, "통화가 끊겨요. 공지가 있는지 제가 확인해야 하나요?", "outage.next")
    assert state.telco_reading.goal == "next"
    _send(state, "장애 확인을 위해 주소도 필요한가요?", "outage.status")
    assert state.telco_reading.goal == "details"
    _send(state, "지금 접수 상태를 확인해 주세요.", "outage.next")
    assert state.telco_reading.goal == "status"
    assert "담당 시스템" in _reply(state).say


def test_multiple_periods_need_matching_values_or_comparison_intent():
    state = _session()
    _send(state, "지난달 3만원이고 이번 달은 4만원으로 청구됐어요.", "billing.account")
    assert state.telco_reading.goal == "compare_account"
    _send(state, "지난달 가족 할인은 이번 달에도 적용됐을까요?", "billing.account")
    assert state.telco_reading.goal == "account"


def test_comparison_does_not_require_already_resolved_dates():
    state = _session()
    _send(state, "가게를 닫을 때 끊는 쪽과 만기까지 쓰는 쪽은 부담액이 얼마나 다른가요?", "cancel.compare")
    assert not state.telco_context.cancel_date
    assert state.telco_reading.goal == "compare"
    _send(state, "약정 만료 전후의 반환금을 비교할 수 있을까요?", "cancel.lookup")
    assert state.telco_reading.goal == "compare"


def test_request_for_an_incident_record_without_an_already_known_ticket():
    state = _session()
    _send(state, "통화가 계속 끊겨요.", "outage.next")
    _send(state, "팀에 전달된 기록이 남아 있나요?", "outage.status")
    assert state.telco_reading.goal == "status"
    assert "담당 시스템" in _reply(state).say


def test_reformat_reuses_subject_without_masking_a_new_request():
    state = _session()
    _send(state, "휴대폰 데이터 잔량을 알려주세요.", "billing.usage")
    for _ in range(8):
        _send(state, "한 줄로 정리해 주세요.", "billing.account")
    assert "잔량" in llm._build_turn_reading_prompt(state, "한 줄로요.")
    assert "잔여량" in _reply(state).say
    _send(state, "본인 확인 없이 볼 수 있나요? 한 줄로 정리해 주세요.", "billing.access")
    assert state.telco_reading.goal == "access"
    _send(state, "휴대전화 해지 비용은 얼마인가요?", "cancel.lookup")
    _send(state, "아까 문의로 돌아가서 한 줄로 정리해 주세요.", "billing.access")
    assert state.intent == "billing"


def test_unresolved_amounts_preserve_the_request_but_never_invent_a_difference():
    state = _session()
    _send(state, "휴대전화 요금 청구서 두 장의 차액만 계산해 주세요.", "billing.difference")
    assert state.telco_reading.goal == "difference"
    plan = _reply(state)
    assert "두 금액" in plan.say and "알려" in plan.say
    assert "본인 확인" not in plan.say and "원입니다" not in plan.say
    assert not state.telco_context.work.done("identity")


def test_a_past_symptom_does_not_veto_a_later_request_about_recurrence():
    state = _session()
    _send(state, "휴대폰 통화가 끊겨요.", "outage.next")
    assert state.telco_context.outage_resolved is False
    _send(state, "다음 방문 때 같은 일이 생길 경우를 대비해 알려 주세요.", "outage.recurrence")
    assert state.telco_reading.goal == "recurrence"
    assert "돌아왔다고" not in _reply(state).say
    _send(state, "지금도 통화가 끊겨요.", "outage.recurrence")
    assert state.telco_reading.goal == "next"


def test_an_implicit_application_status_belongs_to_the_active_process():
    state = _session()
    _send(state, "제 휴대전화 해지 신청을 부탁드립니다.", "cancel.proceed")
    _send(state, "방금 신청한 게 들어갔을까요?", "outage.status")
    assert state.intent == "cancel" and state.telco_reading.goal == "proceed"
    assert "장애" not in _reply(state).say
    _send(state, "이번엔 통화 장애가 접수됐는지 알아봐 주세요.", "outage.status")
    assert state.intent == "outage" and state.telco_reading.goal == "status"


def test_usage_as_a_cause_of_an_incident_is_not_a_request_for_contact_details():
    state = _session()
    _send(state, "통화할 때마다 휴대폰 데이터가 끊겨요.", "outage.next")
    _send(state, "지역 문제인지 데이터 한도 때문인지 알 수 있나요?", "outage.details")
    assert state.telco_reading.goal == "next"
    assert "데이터 사용량" in _reply(state).say


def test_lookup_only_restriction_in_reported_speech_never_authorizes_registration():
    state = _session()
    _send(state, "손님이 '해지 비용만 알려주세요'라고 했습니다. 어떻게 기록하죠?", "cancel.proceed")
    assert not state.telco_context.work.done("consent")
    plan = _reply(state)
    assert "조건 문의" in plan.say
    assert "보류" in " ".join(plan.next_actions)
