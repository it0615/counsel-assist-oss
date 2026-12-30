"""Session evidence must control both the spoken reply and the counselor's actions."""
import pytest

from counsel_assist.knowledge.sample import TENANT, sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn, SearchCandidate
from counsel_assist.rag.state import ConversationStateBuilder
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.telco_reply import approved_template_fits, build_reply_plans


def session():
    return ConversationState(session_id="progress-check", tenant_id=TENANT)


def submit(state, text, *, channel="customer", final=True, goal=None):
    topic = goal.split(".")[0] if goal else None
    reading = TelcoTurnReading(topic=topic, goal=goal.split(".")[1]) if goal else None
    ConversationStateBuilder().append(
        state,
        ConversationTurn(channel=channel, text=text, final=final),
        reading=reading,
    )


def plans_for(state):
    nodes, _ = sample_knowledge()
    candidates = [
        SearchCandidate(node=node)
        for node in nodes
        if node.intent == state.intent and node.kind != "template"
    ]
    return build_reply_plans(state, candidates)


def combined(plan):
    return " ".join((plan.say, *plan.next_actions))


@pytest.mark.parametrize("goal", ["account", "compare_account", "plan_change", "usage"])
def test_reported_identity_changes_the_prerequisite_without_granting_access(goal):
    state = session()
    submit(state, "상담 중 고객 본인 확인을 마쳤습니다.", channel="agent")
    submit(state, "제 명세서 내용을 살펴볼 수 있나요?", goal=f"billing.{goal}")
    (plan,) = plans_for(state)
    assert state.telco_context.work.done("identity")
    assert state.telco_context.work.reports["identity"].channel == "agent"
    assert "본인 확인 기록" in combined(plan)
    assert "본인 확인을 진행" not in combined(plan)
    assert "확인되었습니다" not in plan.say
    assert "유효" in combined(plan)


def test_contact_progress_survives_a_topic_round_trip_but_not_a_new_contact():
    state = session()
    submit(state, "본인 인증을 끝냈어요. 이번 달 요금이 궁금해요.")
    submit(state, "휴대폰 통화가 계속 끊깁니다.")
    submit(state, "이제 다시 청구 내역을 볼게요.", goal="billing.account")
    assert state.telco_context.work.done("identity")
    assert "본인 확인을 진행" not in combined(plans_for(state)[0])
    submit(
        state,
        "다음 고객으로 바뀌었어요. 이번에는 지난달 청구액을 물으시네요.",
        goal="billing.account",
    )
    assert not state.telco_context.work.done("identity")
    assert "본인 확인을 진행" in combined(plans_for(state)[0])
    assert "통화가 계속" not in str(state.telco_context.topic_history)
    assert not any("통화가 계속" in t.text for t in state.turns)
    assert session().telco_context is None


@pytest.mark.parametrize(
    "text",
    [
        "다른 고객은 본인 확인을 마쳤대요.",
        "지난번 매장에서 본인 확인을 끝냈습니다.",
        "앱에서 본인 인증이 완료됐는데 이 전화에도 적용되나요?",
        "본인 확인을 완료했다고 가정해 볼게요.",
        "본인 확인을 완료했는지 확인해 주세요.",
        "본인 확인은 끝났다고 말하면 되나요?",
        "본인 확인은 완료되지 않았어요.",
        "고객이 '본인 확인 완료'라는 예시를 읽었어요.",
        "이 상담에서 본인 확인을 끝냈어요?",
        "본인 확인이 완료될 때 조회는 어디에서 하나요?",
        "본인 확인을 하면 된다고 들었습니다.",
        "본인 확인은 필요한데 주소 변경은 완료했어요.",
        "본인 확인을 완료했다고 고객에게 말하면 될까요?",
        "본인 확인이 완료됐는지 조회했어요.",
        "인증을 요청했어요. 이번 달 요금을 봐 주세요.",
        "본인 확인을 해 달라는 요청을 받았습니다.",
        "어머니 명의로 먼저 본인 확인을 마쳤습니다.",
    ],
)
def test_non_current_or_unconfirmed_identity_does_not_advance_the_account(text):
    state = session()
    submit(state, text, goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "본인 확인" in combined(plans_for(state)[0])


def test_confirmation_is_only_updated_by_final_reports_and_corrections():
    state = session()
    submit(state, "이번 달 청구액을 알고 싶어요.")
    submit(state, "본인 확인을 완료했어요.", channel="agent", final=False)
    assert not state.telco_context.work.done("identity")
    submit(state, "본인 확인을 끝냈어요.", channel="agent")
    submit(state, "아니요. 본인 확인은 아직 하지 못했습니다.", channel="agent")
    assert state.telco_context.work.reports["identity"].completed is False
    submit(state, "그러면 제가 낼 금액은요?", goal="billing.account")
    assert "본인 확인을 진행" in combined(plans_for(state)[0])


def test_partial_term_lookup_changes_only_the_remaining_checks():
    state = session()
    submit(state, "휴대폰 해지 조건을 조회해 주세요.", goal="cancel.lookup")
    submit(
        state,
        "약정 종료일과 위약금은 조회했습니다. 면제 여부는 아직 확인 전이에요.",
        channel="agent",
    )
    submit(state, "다음 단계가 뭐죠?", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("contract") and work.done("refund")
    assert not work.done("waiver") and not work.done("disclosure")
    (plan,) = plans_for(state)
    assert "면제" in combined(plan)
    assert "약정 시작일과 종료일을 확인" not in combined(plan)
    assert "반환금과 면제 조건을 조회" not in combined(plan)
    assert "별도 동의" in plan.say


def test_full_lookup_does_not_imply_disclosure_consent_or_registration():
    state = session()
    submit(state, "이 회선의 해지 조건을 전부 조회했습니다.", goal="cancel.lookup")
    work = state.telco_context.work
    assert (
        work.lookup_complete
        and not work.done("disclosure")
        and not work.done("consent")
    )
    (plan,) = plans_for(state)
    assert "근거" in combined(plan) and "금액" in combined(plan)
    assert "별도 동의" in plan.say
    assert "조회하겠습니다" not in plan.say
    assert not any("조회하고" in a for a in plan.next_actions)
    submit(
        state, "조건과 금액을 설명해 드렸고 고객이 해지에 동의했어요.", channel="agent"
    )
    submit(state, "접수된 건가요?", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.lookup_complete and work.done("disclosure") and work.done("consent")
    (plan,) = plans_for(state)
    assert "접수" in plan.say and "처리 결과" in combined(plan)
    assert "접수됐" not in plan.say and "면제됩니다" not in plan.say
    assert not any("조건을 조회" in a for a in plan.next_actions)


def test_date_and_service_changes_invalidate_only_the_affected_conditions():
    state = session()
    submit(state, "휴대폰을 내일 해지할 때의 조건을 봐 주세요.", goal="cancel.lookup")
    submit(
        state, "약정 기간, 반환금과 면제 여부를 확인하고 안내했습니다.", channel="agent"
    )
    assert state.telco_context.work.lookup_complete
    submit(state, "해지 예정일은 내일이 아니라 다음 주예요.", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("contract") and not work.done("refund") and not work.done("waiver")
    assert not work.done("disclosure")
    submit(state, "이번에는 집 인터넷의 해지 조건을 확인할게요.", goal="cancel.lookup")
    assert not state.telco_context.work.done("contract")


@pytest.mark.parametrize(
    "topic, report",
    [
        ("billing", "본인 확인은 끝났습니다. 청구 내역을 보고 싶습니다."),
        ("cancel", "해지 조건 조회를 끝냈습니다. 그다음 단계는요?"),
    ],
)
def test_an_approved_default_cannot_reset_progress(topic, report):
    state = session()
    submit(state, report)
    template = next(
        node for node in sample_knowledge()[0] if node.id == f"{topic}-template"
    )
    assert not approved_template_fits(state, template, plans_for(state)[0])


def test_a_new_unrelated_topic_does_not_erase_completed_work():
    state = session()
    submit(state, "해지 문의입니다. 위약금과 면제 여부를 확인했어요.")
    for _ in range(24):
        submit(state, "청구서에서 기본료는 뭔가요?", goal="billing.explain")
    submit(state, "다시 약정 이야기로 돌아갈게요.", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("refund") and work.done("waiver")
    assert not work.done("contract")
    assert "반환금과 면제 조건을 조회" not in combined(plans_for(state)[0])


def test_mixed_outcomes_do_not_leak_across_their_objects():
    state = session()
    submit(
        state,
        "해지 조건 중 약정 만료일은 조회했고 위약금은 아직 못 봤어요.",
        goal="cancel.lookup",
    )
    work = state.telco_context.work
    assert work.done("contract")
    assert not work.done("refund") and not work.done("waiver")
    submit(
        state,
        "본인 인증을 마쳤고 할인 반환금도 조회했습니다. 면제 조건은 미확인입니다.",
    )
    work = state.telco_context.work
    assert work.done("identity") and work.done("refund")
    assert not work.done("waiver") and not work.lookup_complete


def test_consent_cannot_precede_disclosure_or_survive_its_retraction():
    state = session()
    submit(
        state,
        "해지를 신청하기로 동의했어요. 아직 약정은 못 봤습니다.",
        goal="cancel.lookup",
    )
    assert not state.telco_context.work.done("consent")
    submit(
        state, "해지 조건을 모두 조회했습니다. 고객이 동의했어요.", goal="cancel.lookup"
    )
    assert not state.telco_context.work.done("consent")
    submit(
        state, "조건을 설명해 드렸습니다. 해지 진행에 동의하셨어요.", channel="agent"
    )
    assert state.telco_context.work.done("consent")
    submit(state, "착각했어요. 반환금은 아직 안내하지 못했습니다.", channel="agent")
    work = state.telco_context.work
    assert (
        work.lookup_complete
        and not work.done("disclosure")
        and not work.done("consent")
    )


def test_an_earlier_phone_call_and_a_new_call_cannot_share_access_or_terms():
    state = session()
    submit(state, "본인 확인을 마쳤어요. 휴대폰 해지 조건을 전부 조회했어요.")
    submit(state, "첫 상담은 끝났습니다.", channel="agent")
    submit(
        state,
        "이제 새 고객이 전화했습니다. 해지 금액을 볼 수 있나요?",
        goal="cancel.lookup",
    )
    assert not state.telco_context.work.lookup_complete
    assert not state.telco_context.work.done("identity")
    assert not state.telco_context.work.closed
    assert state.telco_context.work.previous_identity_reported
    submit(state, "이번 고객은 아까 앱에서 인증했다고 합니다.", goal="billing.account")
    assert not state.telco_context.work.done("identity")


def test_cancellation_lookup_alone_cannot_become_a_waiver_or_an_approval():
    state = session()
    submit(
        state,
        "상담 화면에서 약정 기간, 위약금, 면제 여부를 조회해서 고객에게 설명했습니다.",
        channel="agent",
    )
    submit(state, "이제 해지 비용이 면제된 건가요?", goal="cancel.lookup")
    (plan,) = plans_for(state)
    assert "면제 여부" in plan.say and "면제됐습니다" not in plan.say
    assert not state.telco_context.work.done("consent")
    assert "동의" in combined(plan) and "처리 결과" in combined(plan)


def test_only_the_unexplained_parts_are_left_before_consent():
    state = session()
    submit(
        state,
        "해지 조건을 전부 확인했습니다. 약정 기간만 안내했어요.",
        goal="cancel.lookup",
    )
    submit(state, "고객이 해지에 동의했어요.", channel="agent")
    work = state.telco_context.work
    assert (
        work.lookup_complete
        and not work.done("disclosure")
        and not work.done("consent")
    )
    (plan,) = plans_for(state)
    assert "반환금" in plan.say and "면제" in plan.say
    assert "약정 기간" not in plan.say
    submit(state, "반환금의 근거와 면제 조건도 설명해 드렸습니다.", channel="agent")
    assert work.done("disclosure") and not work.done("consent")


def test_received_request_is_distinct_from_performed_lookup():
    state = session()
    submit(state, "해지 조건을 확인해 달라는 요청을 받았습니다.", goal="cancel.lookup")
    assert not state.telco_context.work.lookup_complete


def test_hypothetical_switch_does_not_discard_history():
    state = session()
    submit(state, "본인 확인을 마쳤어요. 청구 조회를 부탁합니다.")
    submit(state, "다른 고객으로 바뀌면 절차가 달라지나요?", goal="billing.account")
    assert state.telco_context.work.done("identity")


def test_contact_boundary_inside_a_turn_excludes_earlier_facts_and_text():
    state = session()
    submit(state, "지난달 청구서 조회를 부탁합니다.")
    submit(
        state,
        "본인 인증을 마쳤어요. 다음 고객입니다. 이분 명세는 어떻게 봐요?",
        goal="billing.account",
    )
    assert not state.telco_context.work.done("identity")
    assert state.telco_context.billing_period is None
    assert "본인 인증" not in state.query and "본인 인증" not in str(
        state.telco_context.topic_history
    )


def test_a_new_customer_with_a_short_introduction_has_no_old_permissions():
    state = session()
    submit(state, "본인 인증이 완료예요. 개인 청구서가 궁금합니다.")
    assert state.telco_context.work.done("identity")
    submit(state, "다음 고객입니다. 명세서 금액은요?", goal="billing.account")
    assert not state.telco_context.work.done("identity")


def test_completing_report_for_another_channel_does_not_advance_current_call():
    state = session()
    submit(
        state,
        "통신사 앱에서 본인 인증을 마쳤어요. 이 상담이랑 연결돼요?",
        goal="billing.access",
    )
    assert state.telco_context.work.external_identity_reported
    assert not state.telco_context.work.done("identity")
    assert "이 상담" in plans_for(state)[0].say


@pytest.mark.parametrize(
    "text",
    [
        "청구 내역 조회가 끝났습니다. 해지 비용은 아직 몰라요.",
        "인터넷 해지 조건을 조회했어요. 휴대폰 해지 조건을 알려주세요.",
        "오늘 해지 조건을 다 확인했어요. 내일 해지할 때는 어떻게 달라져요?",
    ],
)
def test_a_finished_lookup_applies_to_its_own_topic_product_and_date_only(text):
    state = session()
    submit(state, text, goal="cancel.lookup")
    assert not state.telco_context.work.lookup_complete


def test_change_of_requested_date_invalidates_the_quote_but_not_the_contract():
    state = session()
    submit(state, "내일 해지 조건을 조회했습니다.", goal="cancel.lookup")
    submit(state, "해지일을 모레로 바꿨어요.", goal="cancel.lookup")
    assert state.telco_context.cancel_date == "모레"
    assert state.telco_context.work.done("contract")
    assert not state.telco_context.work.lookup_complete


def test_notice_completion_cannot_be_transferred_to_another_area():
    state = session()
    submit(
        state,
        "서울 강남구에서 장애 공지를 확인했습니다. 서울 송파구에서는 데이터가 안 돼요.",
        goal="outage.next",
    )
    assert not state.telco_context.work.done("notice")


def test_deferred_topic_is_recovered_even_after_an_ambiguous_model_reading():
    state = session()
    submit(
        state,
        "전화가 안 되는데 결제 내역도 궁금합니다. 두 가지 문의예요.",
        goal="billing.account",
    )
    assert state.intent == "outage"
    submit(state, "통화가 됩니다. 아까 미뤄둔 문의를 계속할까요?", goal="outage.next")
    assert state.intent == "billing"
    assert "본인 확인" in combined(plans_for(state)[0])


def test_an_access_question_does_not_turn_a_contract_into_a_bill():
    state = session()
    submit(state, "제 약정이 남았는지 궁금합니다.", goal="cancel.lookup")
    submit(
        state,
        "다른 채널에서 이미 본인 인증을 마쳤어요. 이 상담도 조회 권한이 있나요?",
        goal="billing.access",
    )
    assert state.intent == "cancel"
    assert "본인 확인" in plans_for(state)[0].say


def test_withdrawal_after_explanation_blocks_processing_even_with_a_later_status_question():
    state = session()
    submit(
        state,
        "해지 조건을 전부 확인하고 설명했어요. 해지에 동의하셨어요.",
        goal="cancel.lookup",
    )
    assert state.telco_context.work.done("consent")
    submit(state, "아까 동의는 철회할게요. 금액만 알려주세요.", goal="cancel.lookup")
    assert not state.telco_context.work.done("consent")
    submit(state, "접수될까요?", goal="cancel.proceed")
    assert "보류" in combined(plans_for(state)[0])


def test_question_about_completed_checks_only_uses_the_missing_information():
    state = session()
    submit(
        state,
        "공식 공지를 확인했습니다. 휴대폰 재부팅도 마쳤고 네트워크 설정은 아직이에요.",
        goal="outage.next",
    )
    submit(state, "뭘 했는지 기억하시나요?", goal="outage.recap")
    response = plans_for(state)[0]
    assert "재부팅" in response.say and "설정" in response.say
    assert "공지" in response.say and "재부팅하고" not in combined(response)


def test_outstanding_consent_is_never_a_registration_result():
    state = session()
    submit(
        state,
        "해지 요청 접수 상태를 지금 완료로 바꿀 수 있나요?",
        goal="cancel.proceed",
    )
    response = plans_for(state)[0]
    assert "등록" in response.say and "권한" in combined(response)
    assert (
        "면제" in response.say and "반환금" in response.say and "약정" in response.say
    )
    assert response.needs_review


def test_reported_amounts_are_only_read_back_for_the_requested_operation():
    state = session()
    submit(state, "지난달 2만 원이고 이번 달 4만 원입니다.", goal="billing.account")
    submit(
        state,
        "그런데 실제 고객에게 계정 금액을 읽어줘도 되나요?",
        goal="billing.difference",
    )
    assert "본인 확인" in plans_for(state)[0].say
    assert "20,000원" not in plans_for(state)[0].say


def test_brief_request_retains_the_subject_of_the_previous_turn():
    state = session()
    submit(
        state, "이번 달에도 가족 할인이 적용됐는지 궁금합니다.", goal="billing.account"
    )
    submit(state, "안내할 말만 한 문장으로 써 주세요.", goal="unknown.clarify")
    reply = plans_for(state)[0].say
    assert "할인" in reply and "본인 확인" in reply
    assert reply.count(".") == 1


def test_status_update_for_a_customer_does_not_leak_prior_account_information():
    state = session()
    submit(state, "본인 확인 끝났어요. 이번 달 청구서를 확인할게요.")
    submit(state, "새 고객입니다. 사용료는 어떻게 봐요?", goal="billing.account")
    submit(state, "어느 상담에서 본인 확인을 마쳤다고 했었죠?", goal="billing.access")
    assert not state.telco_context.work.done("identity")
    assert "이전" in plans_for(state)[0].say
    assert "이번 상담" in plans_for(state)[0].say


def test_outage_check_skips_the_completed_notice_and_remembers_the_site():
    state = session()
    submit(
        state, "시청 건물의 지하 주차장 1층에서만 연결이 안 돼요.", goal="outage.next"
    )
    reply = plans_for(state)[0]
    assert "주차장 1층" in reply.say and "지역을 알려주시면" not in reply.say
    submit(
        state,
        "그 지역의 공식 공지를 확인했어요. 아직 연결이 안 되네요.",
        goal="outage.next",
    )
    reply = plans_for(state)[0]
    assert "공지" in reply.say and "공지" in combined(reply)
    assert "공지를 조회" not in combined(reply)


def test_recalling_a_difference_does_not_displace_the_new_account_question():
    state = session()
    submit(state, "지난달엔 3만원, 이번 달엔 4만원입니다.", goal="billing.account")
    submit(
        state,
        "차이는 말씀드렸고 어느 항목이 바뀌었는지 볼게요.",
        goal="billing.difference",
    )
    plan = plans_for(state)[0]
    assert "기본료" in plan.say and "할인" in plan.say
    assert "10,000원" not in plan.say


def test_known_due_date_is_a_customer_estimate_and_not_a_processing_date():
    state = session()
    submit(
        state,
        "다시 연락할 날은 8일입니다. 해지는 한다면 9월 20일쯤 생각하고 있어요.",
        goal="cancel.lookup",
    )
    submit(state, "두 날짜를 정리해 주시겠어요?", goal="cancel.schedule")
    plan = plans_for(state)[0]
    assert "8일" in plan.say and "9월 20일" in plan.say
    assert "희망" in plan.say and "접수 완료" not in plan.say


def test_partial_coverage_cannot_advance_the_disclosure_stage():
    state = session()
    submit(
        state,
        "약정 종료일은 확인했으나 위약금은 아직 조회 전입니다.",
        goal="cancel.lookup",
    )
    assert state.telco_context.work.done("contract")
    assert not state.telco_context.work.done("refund")
    assert not state.telco_context.work.lookup_complete


def test_advice_about_policy_limits_stays_conditional():
    state = session()
    submit(state, "혹시 이 할인은 무조건 정액으로 제한되나요?", goal="billing.account")
    plan = plans_for(state)[0]
    assert "근거" in plan.say and "할인" in plan.say
    assert not any(
        "정액입니다" in sentence for sentence in (plan.say, *plan.next_actions)
    )


@pytest.mark.parametrize(
    "text",
    [
        "본인 확인이 됐다고 들었는데 어느 분이 받으셨는지 잘 모르겠어요.",
        "고객님 본인 인증은 끝났다고 들었습니다만 이전 통화였는지는 불확실합니다.",
        "저희 어머니 명의인지 제 명의인지 모르겠는데 본인 확인은 마쳤다고 해요.",
    ],
)
def test_ambiguous_source_cannot_start_an_identity_based_workflow(text):
    state = session()
    submit(state, text, goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "본인 확인" in plans_for(state)[0].say


def test_a_different_account_invalidates_even_a_recent_identity_report():
    state = session()
    submit(
        state,
        "지금 제 번호로 본인 확인을 마쳤습니다. 휴대폰 요금을 확인해 주세요.",
        goal="billing.account",
    )
    assert state.telco_context.work.done("identity")
    submit(state, "동생 번호의 사용료도 제가 볼 수 있을까요?", goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "본인 확인" in combined(plans_for(state)[0])


def test_contextual_contract_question_cannot_turn_into_an_outage():
    state = session()
    submit(state, "휴대폰 약정 기간 중 해지 비용이 궁금합니다.", goal="cancel.lookup")
    submit(
        state, "그 사유가 면제에 해당하는지는 어느 부서에 물어보죠?", goal="outage.next"
    )
    assert state.intent == "cancel"
    response = plans_for(state)[0]
    assert "면제" in response.say and "재부팅" not in combined(response)


def test_comparison_site_does_not_replace_the_reported_outage_location():
    state = session()
    submit(
        state,
        "건물 안쪽에서 통화가 계속 끊겨요. 건물 입구에선 잘 돼요.",
        goal="outage.next",
    )
    assert state.telco_context.outage_site == "건물 안쪽"
    assert "건물 입구" not in combined(plans_for(state)[0])


def test_explicit_comparison_request_survives_the_broader_billing_label():
    state = session()
    submit(
        state, "지난달과 이번 달의 사용료는 얼마나 차이나요?", goal="billing.account"
    )
    assert "비교" in plans_for(state)[0].say


def test_itemized_lookup_has_no_automatic_disclosure_or_consent():
    state = session()
    submit(state, "해지 조건 확인 중이에요.", goal="cancel.lookup")
    submit(
        state,
        "약정 기간을 확인했고 해지할 때 낼 금액도 확인했습니다. 면제는 아직 몰라요.",
        channel="agent",
    )
    work = state.telco_context.work
    assert work.done("contract") and work.done("refund") and not work.done("waiver")
    assert not work.done("disclosure") and not work.done("consent")
    submit(
        state, "면제 여부까지 조회해서 조건을 고객에게 설명했습니다.", channel="agent"
    )
    assert work.lookup_complete and work.done("disclosure") and not work.done("consent")


def test_partial_utterance_does_not_grant_access_after_a_report_of_uncertainty():
    state = session()
    submit(state, "지금 본인 확인을 끝냈어요. 요금 내역은요?", goal="billing.account")
    submit(
        state,
        "사실 누구 명의인지 모르겠어요. 본인 확인이 됐는지도 불확실합니다.",
        goal="billing.access",
    )
    assert not state.telco_context.work.done("identity")


def test_new_agent_observation_can_retract_a_prior_report_without_restarting():
    state = session()
    submit(state, "본인 확인을 마치고 청구액을 물어봤어요.", goal="billing.account")
    submit(
        state,
        "지금 통화에서 확인한 게 아니라 어제 전화로 확인한 거였어요.",
        channel="agent",
    )
    submit(state, "금액은 어디서 볼까요?", goal="billing.account")
    assert not state.telco_context.work.done("identity")


def test_shared_predicate_preserves_lookup_even_if_disclosure_is_retracted():
    state = session()
    submit(state, "회선의 해지 비용을 알아보고 있어요.", goal="cancel.lookup")
    submit(
        state,
        "본인 확인은 끝났고, 약정 종료일과 할인 반환금은 조회해서 설명해 주셨어요. "
        "면제 여부는 조회했지만 아직 말씀을 못 들었습니다.",
        goal="cancel.lookup",
    )
    work = state.telco_context.work
    assert work.done("identity") and work.lookup_complete
    assert work.disclosed == {"contract", "refund"}
    assert not work.done("disclosure")
    assert "면제" in plans_for(state)[0].say
    assert "조회하겠습니다" not in plans_for(state)[0].say
    submit(state, "반환금도 아직 안내받지 못했어요.", goal="cancel.lookup")
    assert state.telco_context.work.lookup_complete
    assert state.telco_context.work.disclosed == {"contract"}


def test_same_day_report_preserves_lookup_and_changed_date_invalidates_only_its_terms():
    state = session()
    submit(state, "해지 희망일은 4월 15일입니다.", goal="cancel.lookup")
    submit(
        state,
        "4월 15일 기준으로 약정 만료일, 위약금과 면제 여부는 모두 조회했습니다.",
        goal="cancel.lookup",
    )
    assert state.telco_context.work.lookup_complete
    submit(state, "4월 15일에 해지할 때의 반환금은 아직 못 들었어요.", goal="cancel.lookup")
    assert state.telco_context.work.lookup_complete
    submit(state, "5월 8일에 해지할 때는 얼마를 내야 할까요?", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("contract") and not work.done("refund") and not work.done("waiver")
    assert "5월 8일" in plans_for(state)[0].say
    assert "약정 종료일" not in " ".join(
        action for action in plans_for(state)[0].next_actions if "남은 항목만 조회" in action
    )
    submit(state, "5월 8일 기준으로 위약금 조회를 마쳤어요.", goal="cancel.lookup")
    assert state.telco_context.work.done("refund")
    assert "5월 8일" in plans_for(state)[0].say


def test_stop_takes_priority_over_lookup_and_status_does_not_restart_it():
    state = session()
    submit(state, "인터넷 약정 해지 조건을 다 확인했어요.", goal="cancel.lookup")
    submit(state, "지금 신청은 거둘게요. 진행은 멈춰 주세요.", goal="cancel.lookup")
    hold = plans_for(state)[0]
    assert "중단" in combined(hold)
    assert "조회" not in combined(hold)
    submit(state, "이미 신청이 접수됐는지 알 수 있나요?", goal="cancel.lookup")
    status = plans_for(state)[0]
    assert status.needs_review and "접수" in status.say
    assert "조회" not in combined(status) and "완료됐" not in status.say


def test_same_service_with_different_installation_does_not_inherit_contract():
    state = session()
    submit(state, "사무실 인터넷 해지 조건 조회를 마쳤어요.", goal="cancel.lookup")
    assert state.telco_context.work.lookup_complete
    submit(state, "이제 집 인터넷 약정은 얼마나 남았나요?", goal="cancel.lookup")
    assert not state.telco_context.work.has_conditions
    assert plans_for(state)[0].needs_review
    assert "집 인터넷" in plans_for(state)[0].say


def test_explicit_place_and_public_notice_are_scoped_to_the_incident():
    state = session()
    submit(state, "도심 북구로 이동하니 통화가 끊깁니다.", goal="outage.next")
    assert "지역을 알려주시면" not in plans_for(state)[0].say
    submit(state, "통신사 홈페이지에서 장애 공지를 찾아봤어요.", goal="outage.next")
    assert state.telco_context.work.done("notice")
    assert "공지를 조회" not in combined(plans_for(state)[0])
    submit(state, "이제 서구에서 문제가 생겼어요.", goal="outage.next")
    assert not state.telco_context.work.done("notice")


def test_a_device_name_does_not_create_a_place():
    state = session()
    submit(state, "스마트폰 수신이 안 됩니다.", goal="outage.next")
    assert state.telco_context.outage_site is None


def test_a_predicted_outage_without_a_subject_requires_clarification():
    state = session()
    submit(state, "어제도 같은 일이 있었는데 어디에 적을까요?", goal="outage.next")
    assert state.intent == "unknown"
    assert "재부팅" not in combined(plans_for(state)[0])


def test_contextual_value_reports_are_not_account_lookups():
    state = session()
    submit(
        state, "지난달 2만 원에서 이번 달 3만 원으로 올랐어요. 차이가 얼마예요?",
        goal="billing.compare_account",
    )
    assert "10,000원" in plans_for(state)[0].say
    submit(
        state, "계정은 조회하지 말아 주세요. 제가 청구서에서 할인액을 찾으려면요?",
        goal="billing.account",
    )
    assert "본인 확인" not in combined(plans_for(state)[0])


def test_expiry_comparison_uses_reported_dates_and_does_not_quote_a_price():
    state = session()
    submit(state, "약정 종료일은 8월 12일로 확인했어요.", goal="cancel.lookup")
    submit(state, "그럼 10일에 해지할 때와 14일에 할 때 위약금 차이가 있나요?", goal="cancel.lookup")
    reply = plans_for(state)[0]
    assert "8월 10일은 만료 전" in reply.say and "8월 14일은 만료 후" in reply.say
    assert "근거" in reply.say and "별도 동의" in reply.say
    submit(state, "그 날짜는 잘못 말씀드렸어요. 약정 기간은 아직 확인하지 못했습니다.", goal="cancel.lookup")
    assert state.telco_context.reported.contract_end is None
    assert "8월 12일" not in plans_for(state)[0].say


def test_a_bystanders_connection_cannot_switch_the_customers_product():
    state = session()
    submit(state, "제 휴대폰에서 모바일 데이터가 끊겨서 재부팅했어요.", goal="outage.next")
    submit(state, "옆 사람은 인터넷이 잘 되는데 제 폰은 계속 안 돼요.", goal="outage.next")
    assert state.telco_context.service("outage") == "휴대폰"
    assert "모뎀" not in combined(plans_for(state)[0])
    assert "재부팅" not in combined(plans_for(state)[0])
    submit(state, "네트워크 설정도 확인했지만 계속 끊깁니다.", goal="outage.next")
    assert "이관" in plans_for(state)[0].say


def test_no_registration_does_not_block_the_separate_quote_request():
    state = session()
    submit(
        state, "지금은 해지 접수하지 말아 주세요. 조건 조회만 하겠습니다.",
        goal="cancel.lookup",
    )
    assert "반환금" in plans_for(state)[0].say
    assert "별도 동의" in plans_for(state)[0].say
    assert not state.telco_context.work.done("consent")


def test_a_paraphrased_symptom_keeps_the_incident_in_scope():
    state = session()
    submit(state, "휴대전화 인터넷이 자꾸 멈췄다가 붙어요.", goal="outage.next")
    submit(state, "폰을 껐다 켰는데 계속 그래요. 그다음은요?", goal="outage.next")
    assert "설정" in plans_for(state)[0].say and "재부팅" not in combined(plans_for(state)[0])


def test_previous_channel_and_family_line_cannot_supply_this_accounts_verification():
    state = session()
    submit(state, "오전에 앱 상담에서 본인 인증을 끝냈어요. 지금도 유효한가요?", goal="billing.access")
    assert state.telco_context.work.external_identity_reported
    assert not state.telco_context.work.done("identity")
    submit(state, "이번 통화에서도 본인 확인을 마쳤어요. 휴대폰 이용료는 얼마죠?", goal="billing.account")
    assert state.telco_context.work.done("identity")
    submit(state, "가족 명의 회선의 청구 내역도 볼 수 있어요?", goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "명의자" in combined(plans_for(state)[0])


def test_an_unresolved_decision_cannot_advance_to_registration():
    state = session()
    submit(state, "해지 조건을 모두 확인하고 안내했어요.", goal="cancel.lookup")
    submit(state, "동의는 아직 못 받았어요. 접수할까요?", goal="cancel.proceed")
    assert not state.telco_context.work.done("consent")
    assert "보류" in combined(plans_for(state)[0])
    assert "동의" in combined(plans_for(state)[0])


@pytest.mark.parametrize(
    ("question", "goal"),
    [
        ("고객이 아직 동의하지 않았는데 지금 등록해도 괜찮을까요?", "cancel.lookup"),
        ("동의는 못 받았어요. 여기서 접수할 수 있나요?", "cancel.proceed"),
    ],
)
def test_registration_request_after_disclosure_prioritizes_consent(question, goal):
    state = session()
    submit(state, "인터넷 약정 종료일과 할인 반환금, 면제 조건을 조회했습니다.", goal="cancel.lookup")
    submit(state, "해지 조건을 모두 설명해 드렸습니다.", channel="agent")
    submit(state, question, goal=goal)
    work = state.telco_context.work
    assert work.done("disclosure") and not work.done("consent")
    assert work.contract_parts == {"expiry"}
    plan = plans_for(state)[0]
    assert plan.id == "cancel_hold"
    assert "동의" in plan.say and "보류" in plan.say
    assert "조회" not in combined(plan) and "남은 기간" not in combined(plan)

    submit(state, "접수 전에 남은 약정 기간은 얼마나 되는지 알려주세요.", goal="cancel.lookup")
    assert "남은 기간" in plans_for(state)[0].say
    assert not work.done("consent")


def test_a_regional_report_is_preserved_when_only_the_next_step_changes():
    state = session()
    submit(state, "지금 소나무동인데 전화가 안 돼요.", goal="outage.next")
    submit(state, "공지에는 이상 없고 휴대폰을 껐다 켜 봐도 그대로예요.", goal="outage.next")
    assert state.telco_context.outage_location == "소나무동"
    assert state.telco_context.outage.all_done("restart")
    assert "재부팅" not in combined(plans_for(state)[0])


def test_bill_details_read_back_are_not_requested_again():
    state = session()
    submit(state, "이번 달 청구액은 어떻게 확인하나요?", goal="billing.account")
    submit(state, "기본료와 사용료를 이미 읽어 주셨어요. 할인도 봐 주세요.", goal="billing.account")
    plan = plans_for(state)[0]
    assert "할인" in combined(plan)
    assert "기본료" not in combined(plan) and "사용료" not in combined(plan)
    submit(state, "다음에는 지난달 청구서를 봐 주세요.", goal="billing.account")
    assert "기본료" in combined(plans_for(state)[0])


@pytest.mark.parametrize(
    ("new_product", "expected"),
    [("스마트워치", "스마트워치 회선"), ("태블릿", "태블릿 회선"), ("데이터 전용 회선", "데이터 전용 회선")],
)
def test_a_different_product_cannot_inherit_a_previous_quote(new_product, expected):
    state = session()
    submit(state, "사무실 인터넷을 해지하려고요.", goal="cancel.lookup")
    submit(state, "약정 기간과 위약금, 면제 여부까지 모두 확인했어요.", goal="cancel.lookup")
    assert state.telco_context.work.lookup_complete
    submit(state, f"그건 미루고 {new_product} 약정 종료일을 알고 싶어요.", goal="cancel.lookup")
    assert state.telco_context.service("cancel") == expected
    assert not state.telco_context.work.has_conditions
    submit(state, "그 회선을 다음 주에 해지할 때는요?", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert expected in plan.say and "인터넷" not in combined(plan)
    assert plan.needs_review


def test_an_unqualified_internet_service_does_not_imply_a_residence():
    state = session()
    submit(state, "인터넷을 끊으려면 무슨 조건을 확인해야 하나요?", goal="cancel.lookup")
    assert state.telco_context.service("cancel") == "인터넷"
    assert "집 인터넷" not in combined(plans_for(state)[0])
    submit(state, "사업장 인터넷이요. 위약금은 확인했습니다.", goal="cancel.lookup")
    submit(state, "인터넷 약정은 아직 확인 전입니다.", goal="cancel.lookup")
    assert state.telco_context.service("cancel") == "사업장 인터넷"
    assert state.telco_context.work.done("refund")


def test_meaning_only_is_not_an_instruction_to_look_up_a_termination_quote():
    state = session()
    submit(state, "TV 약정 기간은 조회했습니다. 반환금은 아직 몰라요.", goal="cancel.lookup")
    submit(state, "고객이 할인 반환금의 뜻만 알려 달라고 하세요.", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert "돌려" in plan.say
    assert "조회" not in combined(plan)
    assert not state.telco_context.work.done("refund")


def test_an_explicit_receipt_and_confirmation_of_one_term_does_not_imply_the_others():
    state = session()
    submit(state, "약정 해지 조건을 물어봤어요.", goal="cancel.lookup")
    submit(state, "위약금은 안내받고 금액을 확인했어요.", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("refund") and work.disclosed == {"refund"}
    assert not work.done("contract") and not work.done("waiver") and not work.done("disclosure")
    assert "반환금" not in combined(plans_for(state)[0])
    submit(state, "약정 기간과 금액을 설명드렸습니다.", channel="agent")
    assert work.disclosed == {"contract", "refund"}
    assert not work.done("contract") and not work.done("consent")


def test_the_selected_phone_stays_in_scope_after_the_report_is_corrected():
    state = session()
    submit(state, "제 폰과 동료 폰 둘 다 끊겨요. 제 휴대폰부터 봐 주세요.", goal="outage.next")
    submit(state, "동료 폰은 재부팅했지만 제 폰은 안 했어요. 다음은요?", goal="outage.next")
    submit(state, "정정할게요. 재부팅한 건 제 폰이었어요. 계속 끊겨요.", goal="outage.next")
    plan = plans_for(state)[0]
    assert "본인 단말" in plan.say and "설정" in plan.say
    assert "다른 단말" not in combined(plan)
    submit(state, "이제 동료 폰도 봐 주세요.", goal="outage.next")
    assert "다른 단말" in plans_for(state)[0].say


def test_prior_termination_data_is_not_used_to_diagnose_a_new_connection():
    state = session()
    submit(state, "가게 인터넷 약정 조회를 부탁해요.", goal="cancel.lookup")
    submit(state, "인터넷 해지는 나중에 할게요. 휴대폰 통화가 안 돼요.", goal="outage.next")
    submit(state, "전원을 껐다 켜고 나서부터 통화 소리가 잘 들립니다.", goal="outage.next")
    assert state.telco_context.outage.all_done("restart")
    assert "재부팅" not in combined(plans_for(state)[0])
    assert "재발" in combined(plans_for(state)[0])


def test_an_expiry_answer_binds_only_to_the_matching_contract():
    state = session()
    submit(state, "이 휴대폰의 약정은 언제 만료되나요?", goal="cancel.lookup")
    submit(state, "계약 화면을 조회했더니 7월 9일에 끝나네요.", goal="cancel.lookup")
    assert state.telco_context.work.done("contract")
    assert str(state.telco_context.reported.contract_end) == "7월 9일"
    submit(state, "다른 상품인 집 전화는요?", goal="cancel.lookup")
    assert state.telco_context.reported.contract_end is None
    assert not state.telco_context.work.done("contract")


def test_account_and_product_comparisons_cannot_transfer_access():
    state = session()
    submit(state, "인터넷이랑 TV 요금을 비교해 주세요.", goal="billing.compare_account")
    assert all(word in plans_for(state)[0].say for word in ("인터넷", "TV"))
    submit(state, "본인 확인을 마쳤습니다. TV 청구서만 보겠습니다.", goal="billing.account")
    assert state.telco_context.work.done("identity")
    submit(state, "부모님 댁 건데 저희 집 걸로 변경해 주세요.", goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "본인 확인" in combined(plans_for(state)[0])


def test_an_unattributed_identity_report_does_not_establish_current_verification():
    state = session()
    submit(state, "본인 인증을 마쳤다고 들었어요. 요금을 볼 수 있나요?", goal="billing.account")
    assert not state.telco_context.work.done("identity")
    assert "유효한 확인 기록이 없을 때" in combined(plans_for(state)[0])


@pytest.mark.parametrize(
    "request_text",
    [
        "반환금 확인을 부탁해요. 해지하겠다는 뜻은 아니에요.",
        "접수는 나중에 동의하고 지금은 조건 조회만 해주세요.",
    ],
)
def test_negated_intent_does_not_displace_the_explicit_lookup_request(request_text):
    state = session()
    submit(state, request_text, goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert "조회" in plan.say and "별도 동의" in plan.say
    assert not state.telco_context.work.done("consent")


def test_a_new_line_for_the_same_product_needs_its_own_quote():
    state = session()
    submit(state, "휴대폰 해지 조건을 전부 조회했어요.", goal="cancel.lookup")
    assert state.telco_context.work.lookup_complete
    submit(state, "다른 휴대폰 회선도 반환금만 확인해 주세요.", goal="cancel.lookup")
    assert not state.telco_context.work.has_conditions
    assert state.telco_context.lookup_only
    assert "조회" in combined(plans_for(state)[0])


def test_a_short_month_reference_can_replace_a_previous_billing_period():
    state = session()
    submit(state, "지난달 고지서부터 봐 주세요.", goal="billing.account")
    submit(state, "정정할게요. 이달의 청구서가 궁금합니다.", goal="billing.account")
    assert state.telco_context.billing_period == "이번 달"
    assert "지난달" not in combined(plans_for(state)[0])
    assert "이번 달" in plans_for(state)[0].say


def test_a_comparison_to_the_usual_rate_requires_a_reference_period():
    state = session()
    submit(state, "사무실 인터넷의 기본료가 평소와 같은지 확인해 주세요.", goal="billing.account")
    plan = plans_for(state)[0]
    assert "기본료" in plan.say and "비교할 기간" in plan.say
    assert plan.needs_review


def test_a_suspected_cause_needs_evidence_from_the_current_account():
    state = session()
    submit(state, "이전 상담이 끝났어요. 다음 고객입니다. 청구 요금이 늘었다고 합니다.")
    submit(state, "본인 확인은 끝냈어요. 할인 때문이라고 안내해도 될까요?", goal="billing.account")
    plan = plans_for(state)[0]
    assert all(word in plan.say for word in ("사용량", "기본료", "할인", "원인", "비교"))
    assert "본인 확인을 진행" not in combined(plan)
    assert "할인 때문입니다" not in plan.say


def test_the_end_date_report_does_not_attest_to_a_remaining_period_at_a_new_date():
    state = session()
    submit(state, "인터넷 약정 만료일은 3월 18일이라고 확인했어요.", goal="cancel.lookup")
    submit(state, "그러면 3월 22일에 해지하면 비용은 얼마죠?", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert "조회한 약정 종료일과 남은 기간" not in combined(plan)
    assert "약정 종료일" in plan.say and "3월 22일" in plan.say
    assert "남은 기간" in plan.say and "대조" in plan.say
    assert not state.telco_context.work.done("refund")


def test_an_explanation_of_the_remaining_period_does_not_confirm_reading_out_the_end_date():
    state = session()
    submit(state, "해지 조건을 모두 조회했습니다.", goal="cancel.lookup")
    submit(state, "고객에게 남은 기간과 금액을 설명드렸어요.", channel="agent")
    submit(state, "상담 메모에 무엇을 남겨야 해요?", goal="cancel.lookup")
    text = plans_for(state)[0].say
    assert "남은 약정 기간" in text and "안내했다고" in text
    assert "종료일" not in text.split("안내했다고")[-1]
    assert not state.telco_context.work.done("consent")


def test_receiving_an_authentication_message_is_not_a_request_to_send_a_quote():
    state = session()
    submit(state, "고객이 인증 문자를 받았는데 본인 확인이 됐는지는 모릅니다. "
                  "해지 금액을 안내해도 될까요?", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert not state.telco_context.work.done("identity")
    assert "본인 확인" in combined(plan) and "권한" in combined(plan)
    assert "발송" not in combined(plan)
    assert "동의" in plan.say


def test_an_installation_question_is_scoped_to_the_requested_contract():
    state = session()
    submit(state, "인터넷 이전 설치가 어려워서 면제 조건을 알아보고 있어요.", goal="cancel.lookup")
    submit(state, "이사 갈 주소를 먼저 말씀드리면 될까요?", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert "주소" in plan.say and "설치" in plan.say and "면제" in combined(plan)
    assert plan.needs_review


def test_a_change_of_account_carries_the_requested_scope_but_not_the_previous_access():
    state = session()
    submit(state, "본인 인증을 마쳤습니다. 제 요금을 보고 싶어요.", goal="billing.account")
    submit(state, "아버지 댁 회선이 떠 있네요. 우리 집 계약의 명세서로 바꿔 주세요.", goal="billing.account")
    assert not state.telco_context.work.done("identity")
    text = combined(plans_for(state)[0])
    assert "회선" in text and "명의" in text and "조회 권한" in text
    submit(state, "이번 회선은 본인 확인을 마쳤어요.", goal="billing.account")
    assert "본인 확인 기록" in combined(plans_for(state)[0])


@pytest.mark.parametrize("day", ["지난달 9일", "5월 23일"])
def test_a_hypothetical_quote_uses_the_same_products_change_date(day):
    state = session()
    submit(state, f"{day}에 인터넷 요금제를 바꿨어요. 청구서에는 반영됐나요?", goal="billing.plan_change")
    submit(state, "그날 인터넷을 해지했다면 얼마를 냈을지도 확인할 수 있나요?", goal="cancel.lookup")
    plan = plans_for(state)[0]
    assert day in plan.say and "기준" in plan.say and "조회" in plan.say
    assert "희망일" not in plan.say and not state.telco_context.work.done("consent")
    submit(state, "다른 회선인 TV는 그때 해지했다면요?", goal="cancel.lookup")
    assert day not in combined(plans_for(state)[0])


def test_a_recovered_shared_incident_keeps_both_services_for_the_next_report():
    state = session()
    submit(state, "안방 TV가 멈추면서 와이파이도 동시에 끊겨요.", goal="outage.next")
    text = combined(plans_for(state)[0])
    assert "TV" in text and "와이파이" in text and "공지" in text
    submit(state, "모뎀을 껐다 켜니까 둘 다 정상이에요. 또 그러면 어떤 걸 적어 둘까요?", goal="outage.recurrence")
    text = combined(plans_for(state)[0])
    assert all(word in text for word in ("TV", "와이파이", "시각", "기록", "조치"))
    assert "재부팅" not in text and "표시등" not in text
    submit(state, "지금은 휴대폰 통화만 끊겨요.", goal="outage.next")
    assert "TV" not in combined(plans_for(state)[0])


def test_a_noncurrent_call_does_not_verify_the_current_account():
    state = session()
    submit(
        state, "어제 전화로 본인 확인도 하고 통화를 마쳤어요. 그 기록으로 요금을 볼 수 있나요?",
        goal="billing.account",
    )
    assert state.telco_context.work.external_identity_reported
    assert not state.telco_context.work.done("identity")
    assert "다른 채널" in combined(plans_for(state)[0])


def test_a_reported_unchecked_fee_and_waiver_are_explicitly_incomplete():
    state = session()
    submit(state, "인터넷 해지 조건을 보려고요.", goal="cancel.lookup")
    submit(state, "위약금과 면제 조건은 아직 확인 못 했어요. 어디에서 조회할 수 있나요?", goal="cancel.lookup")
    for step in ("refund", "waiver"):
        assert state.telco_context.work.reports[step].completed is False
    assert not state.telco_context.work.lookup_complete


def test_an_explicit_registration_request_after_disclosure_keeps_the_original_quote():
    state = session()
    submit(state, "인터넷 약정 만료일과 위약금, 면제 조건을 확인하고 안내했어요.", goal="cancel.lookup")
    submit(state, "말씀하신 조건으로 해지 접수를 해 주세요.", goal="cancel.lookup")
    work = state.telco_context.work
    assert work.done("disclosure") and work.done("consent")
    text = combined(plans_for(state)[0])
    assert "공식 절차" in text and "동의 기록" in text
    assert "남은 기간" not in text and "접수가 완료" not in text
    submit(state, "두 번째 회선은 약정이 얼마나 남았나요?", goal="cancel.lookup")
    assert not state.telco_context.work.done("consent")


def test_a_retained_service_does_not_replace_the_requested_contract():
    state = session()
    submit(
        state, "TV가 두 대인데 안방에 있는 것만 해지할게요. 거실 TV는 계속 쓰겠습니다.",
        goal="cancel.lookup",
    )
    assert state.telco_context.service("cancel") == "안방 TV"
    assert "안방 TV" in plans_for(state)[0].say
    submit(state, "거실 TV도 해지 조건을 봐 주세요.", goal="cancel.lookup")
    assert state.telco_context.service("cancel") == "거실 TV"


def test_network_switching_does_not_make_the_mobile_device_a_fixed_line_incident():
    state = session()
    submit(state, "와이파이와 휴대전화 테더링을 번갈아 써도 폰 인터넷은 끊겨요.", goal="outage.next")
    assert state.telco_context.service("outage") == "휴대폰"
    assert "단말" in combined(plans_for(state)[0])


def test_a_conditional_registration_request_cannot_supply_consent():
    state = session()
    submit(state, "해지 조건을 조회하고 전부 설명드렸습니다.", goal="cancel.lookup")
    submit(state, "만약 고객이 해지 신청해 주세요라고 했다면 어떻게 해요?", goal="cancel.proceed")
    assert not state.telco_context.work.done("consent")
    assert "보류" in combined(plans_for(state)[0])


def test_a_request_to_read_the_customers_bill_is_not_just_a_definition():
    state = session()
    submit(state, "부가서비스가 청구된 건가요?", goal="billing.account")
    submit(state, "명세서를 볼 수 없어서 제 사용료를 확인한 뒤 설명해 주시겠어요?", goal="billing.explain")
    assert state.telco_reading.goal == "account"
    text = combined(plans_for(state)[0])
    assert "본인 확인" in text and "사용료" in text
    submit(state, "명세서는 못 보지만 사용료가 무슨 뜻인지 설명만 해 주세요.", goal="billing.explain")
    assert state.telco_reading.goal == "explain"
    assert "본인 확인" not in combined(plans_for(state)[0])


@pytest.mark.parametrize("suggested", ["billing.account", "cancel.lookup", "outage.next"])
def test_an_unnamed_request_needs_a_subject_before_starting_a_workflow(suggested):
    state = session()
    submit(state, "고객이 무엇을 바꾸려는지 아직 말씀을 안 하셨어요. 어떻게 여쭤보죠?", goal=suggested)
    assert state.intent == "unknown" and state.telco_reading.goal == "clarify"
    assert not state.telco_context.work.reports
    submit(state, "바꾸려는 건 휴대폰 요금제래요. 변경 후 청구액이 궁금하대요.", goal="billing.account")
    assert state.intent == "billing"


def test_an_unattributed_payment_needs_a_service_before_an_account_lookup():
    state = session()
    submit(state, "자동이체로 빠져나간 돈이 많아요. 내역을 볼 수 있나요?", goal="billing.account")
    assert state.intent == "unknown"
    submit(state, "인터넷 요금 청구서 얘기입니다.", goal="billing.account")
    assert state.intent == "billing" and "본인 확인" in combined(plans_for(state)[0])
    submit(state, "자동이체 결제 내역도 보려면요?", goal="billing.account")
    assert state.intent == "billing"


def test_a_named_telecom_charge_can_start_a_billing_session():
    state = session()
    submit(state, "휴대폰 요금 자동이체 금액이 바뀌었는데 확인해 주세요.", goal="billing.account")
    assert state.intent == "billing"
    assert "본인 확인" in combined(plans_for(state)[0])


@pytest.mark.parametrize(
    ("text", "guess"),
    [
        ("아까 말한 그걸 취소해도 되나요?", "cancel.lookup"),
        ("이거 다른 걸로 변경해 주실 수 있나요?", "billing.account"),
        ("그 부분은 어떻게 처리하면 되죠?", "outage.next"),
    ],
)
def test_a_reference_needs_an_antecedent_in_the_current_contact(text, guess):
    state = session()
    submit(state, text, goal=guess)
    assert state.intent == "unknown" and state.telco_reading.goal == "clarify"
    assert not state.telco_context.work.reports
    submit(state, "인터넷 약정에 대한 문의입니다.", goal="cancel.lookup")
    submit(state, "그걸 취소하려고요.", goal="cancel.lookup")
    assert state.intent == "cancel"


@pytest.mark.parametrize(
    ("question", "report", "expected", "complete"),
    [
        ("오늘 해지하면 얼마냐고 물으시는데", "위약금과 면제 여부는 아직 확인 못 했어요.", {"refund", "waiver"}, False),
        ("다음 주에 끊으면 얼마인지 묻는데", "위약금과 면제 여부를 모두 조회했어요.", {"refund", "waiver"}, True),
        ("해지하면 얼마나 남는지 문의하시는데", "약정 종료일은 확인했어요.", {"contract"}, True),
    ],
)
def test_a_quoted_question_does_not_cancel_an_independent_report(question, report, expected, complete):
    state = session()
    submit(state, "인터넷 해지 문의입니다.", goal="cancel.lookup")
    submit(state, f"{question} {report}", channel="agent")
    steps = state.telco_context.work.reports
    assert set(steps) == expected
    assert all(steps[name].completed is complete for name in expected)
    assert not state.telco_context.work.done("disclosure")
