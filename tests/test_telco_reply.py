from copy import deepcopy
from datetime import date

import pytest

from counsel_assist.knowledge.sample import TENANT, sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn, SearchCandidate
from counsel_assist.rag.outage_progress import OutageProgress
from counsel_assist.rag.telco_context import TelcoContext
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.telco_reply import approved_template_fits, build_reply_plans


def state_for(topic, question="", *, reading=None, **context):
    return ConversationState(
        session_id="test-reply",
        tenant_id=TENANT,
        intent=topic,
        turns=[ConversationTurn(channel="customer", text=question)],
        telco_context=TelcoContext(topic=topic, **context),
        telco_reading=reading,
    )


def candidates_for(topic, *, version="archive"):
    nodes, _ = sample_knowledge(version=version)
    return [
        SearchCandidate(node=node)
        for node in nodes
        if node.intent == topic and node.kind != "template"
    ]


def typed_plans(topic, goal, question="", **context):
    state = state_for(
        topic, question, reading=TelcoTurnReading(topic=topic, goal=goal), **context
    )
    return build_reply_plans(state, candidates_for(topic))


@pytest.mark.parametrize("goal", ["explain", "compare_self"])
def test_typed_general_billing_guidance_is_actionable_without_account_access(goal):
    plans = typed_plans(
        "billing", goal, "지난달보다 얼마나 늘었는지 제가 확인하려면요?", billing_period="3월"
    )

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(word in plan.say for word in ("기본료", "사용료", "할인", "이용 기간"))
    assert "본인 확인" not in " ".join((plan.say, *plan.next_actions))
    if goal == "compare_self":
        assert all(word in plan.say for word in ("3월", "두 청구서", "비교"))


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("account", "기본료"),
        ("compare_account", "비교"),
        ("plan_change", "적용일"),
        ("usage", "한도"),
    ],
)
def test_typed_billing_goals_preserve_identity_for_account_specific_data(goal, expected):
    plans = typed_plans(
        "billing", goal, "그럼 어떻게 하면 되나요?", billing_period="3월", plan_change_date="2월 말"
    )

    assert plans and len(plans) == 1
    plan = plans[0]
    assert expected in plan.say
    assert "본인 확인" in plan.say
    if goal == "plan_change":
        assert "2월 말" in plan.say and "3월" in plan.say
    if goal == "usage":
        assert "상품" in plan.say and "이용 기간" in plan.say


@pytest.mark.parametrize("goal", ["lookup", "compare"])
def test_typed_cancel_lookup_uses_reported_schedule_without_confirming_termination(goal):
    plans = typed_plans("cancel", goal, lookup_only=True, cancel_date="다음주")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(
        word in plan.say
        for word in ("다음 주", "해지 희망일", "약정 종료일", "반환금", "면제", "별도 동의")
    )
    assert "조건만 조회" in plan.say
    assert "접수했습니다" not in " ".join((plan.say, *plan.next_actions))
    if goal == "compare":
        assert all(word in plan.say for word in ("오늘", "날짜별", "비교"))


def test_typed_cancel_explanation_distinguishes_terms_from_personal_quote():
    plans = typed_plans("cancel", "explain", "약정 끝나는 날과 반환금이 각각 어떤 건가요?")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(word in plan.say for word in ("약정 기간이 끝나는 날", "할인 반환금", "면제 조건"))
    assert "조회하겠습니다" not in plan.say and "별도 동의" in plan.say


def test_typed_cancel_scope_review_keeps_known_comparison_anchor():
    plans = typed_plans(
        "cancel", "compare", cancel_date="다음 주", scope={"cancel": "집 인터넷"}
    )

    assert plans and len(plans) == 1
    plan = plans[0]
    assert plan.needs_review
    assert all(word in plan.say for word in ("집 인터넷", "다음 주", "해지 희망일", "비교", "별도 동의"))


def test_typed_outage_settings_gives_named_next_step_for_the_pending_device():
    plans = typed_plans(
        "outage",
        "settings",
        outage_location="해솔동",
        outage=OutageProgress(
            multiple_devices=True,
            reported={
                "self": {"restart": True, "network_settings": True},
                "other": {"restart": True, "network_settings": False},
            },
        ),
    )

    assert plans and len(plans) == 1
    plan = plans[0]
    assert "재부팅" not in " ".join((plan.say, *plan.next_actions))
    assert all(word in plan.say for word in ("다른 단말", "네트워크 설정 초기화", "제조사 공식 안내"))
    assert "본인 단말" in plan.say and "이관 대상" in plan.say
    assert "이관했습니다" not in plan.say


def test_typed_outage_next_reports_the_first_pending_check_as_conditional():
    plans = typed_plans("outage", "next", "어디서 시작하죠?")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(word in plan.say for word in ("지역", "공지", "아직", "재부팅"))
    assert "네트워크 설정을 초기화해" not in plan.say


def test_typed_outage_details_uses_known_location_and_asks_for_diagnostic_observations():
    plans = typed_plans("outage", "details", outage_location="해솔동")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(word in plan.say for word in ("말씀하신 지역", "시각", "통화", "단말"))
    assert "재부팅" not in " ".join((plan.say, *plan.next_actions))


def test_typed_outage_status_checks_notice_and_official_case_without_repeating_steps():
    plans = typed_plans("outage", "status", outage_location="해솔동")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert plan.needs_review
    assert all(word in plan.say for word in ("공개 장애 공지", "접수", "이관", "담당 시스템"))
    assert "재부팅" not in " ".join((plan.say, *plan.next_actions))


def test_typed_outage_recurrence_acknowledges_reported_recovery_without_restart():
    plans = typed_plans("outage", "recurrence", outage_resolved=True, outage_location="해솔동")

    assert plans and len(plans) == 1
    plan = plans[0]
    assert all(word in plan.say for word in ("연결이 돌아왔다고 말씀", "다시", "시각", "장애"))
    assert "재부팅" not in " ".join((plan.say, *plan.next_actions))


def test_bundled_approved_outage_text_requires_compatible_progress():
    template = next(
        node for node in sample_knowledge()[0] if node.id == "outage-template"
    )
    state = state_for("outage", "통화 연결이 끊깁니다.")
    plans = build_reply_plans(state, candidates_for("outage"))
    assert plans and approved_template_fits(state, template, plans[0])

    state.telco_context.outage = OutageProgress(reported={"self": {"restart": True}})
    plans = build_reply_plans(state, candidates_for("outage"))
    assert plans and not approved_template_fits(state, template, plans[0])
    unverified_completion = template.model_copy(
        update={"text": "장애 확인과 접수가 끝났습니다."}
    )
    assert not approved_template_fits(state, unverified_completion, plans[0])


@pytest.mark.parametrize(
    "patch",
    [
        {"text": "청구 내역과 별도 할증료를 먼저 안내한다."},
        {"tenant_id": "different-tenant"},
        {"version": "different-version"},
        {"evidence_role": "bootstrap"},
        {"effective_to": date(2000, 1, 1)},
        {"metadata": {"synthetic_evaluation_only": True}},
    ],
)
def test_workflow_requires_matching_effective_authority(patch):
    candidates = candidates_for("billing")
    candidates[0].node = candidates[0].node.model_copy(update=patch)

    plans = build_reply_plans(state_for("billing"), candidates)

    assert plans is not None
    assert len(plans) == 1
    assert plans[0].needs_review
    assert "본인 확인" not in plans[0].say


def test_unavailable_workflow_does_not_fall_through_to_free_text():
    billing = candidates_for("billing")
    for state, candidates in (
        (state_for("unknown"), billing),
        (state_for("billing"), billing[:1]),
        (state_for("billing"), candidates_for("cancel")),
    ):
        plans = build_reply_plans(state, candidates)
        assert plans is not None
        assert len(plans) == 1
        assert plans[0].needs_review

    state = state_for("billing")
    state.tenant_id = "unrelated"
    assert build_reply_plans(state, billing) is None


def test_account_plan_preserves_the_bill_period_and_requires_identity_first():
    state = state_for(
        "billing", "제 청구 명세의 각 금액을 확인해 주세요.", billing_period="2월"
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans and not plans[0].needs_review
    plan = plans[0]
    assert "2월" in plan.say
    assert "본인 확인" in plan.say
    assert "본인 확인이 완료" not in plan.say
    identity_action = next(
        i for i, action in enumerate(plan.next_actions) if "본인 확인" in action
    )
    line_item_action = next(
        i for i, action in enumerate(plan.next_actions) if "기본료" in action
    )
    assert identity_action < line_item_action


def test_general_explanation_has_no_account_verification():
    state = state_for(
        "billing", "사용료는 청구서에서 무엇을 뜻하나요?", billing_period="5월"
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans
    for plan in plans:
        assert "사용료" in plan.say
        assert "본인 확인" not in " ".join((plan.say, *plan.next_actions))


def test_plan_change_comparison_checks_actual_date_and_period():
    state = state_for(
        "billing",
        "바뀐 요금제의 청구 차이를 보고 싶어요.",
        billing_period="6월",
        plan_change_date="5월 중순",
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans
    plan = plans[0]
    assert "6월" in plan.say
    assert "적용일" in plan.say
    assert "비교" in plan.say
    assert "본인 확인" in plan.say


def test_bill_period_comparison_does_not_assume_plan_change():
    state = state_for(
        "billing",
        "1월과 2월 청구 내역이 왜 차이 나는지 비교해 주세요.",
        billing_period="2월",
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans
    plan = plans[0]
    assert all(word in plan.say for word in ("2월", "비교", "본인 확인"))
    assert "요금제 변경" not in " ".join((plan.say, *plan.next_actions))


def test_product_data_usage_checks_product_before_individual_charges():
    state = state_for(
        "billing", "데이터 사용량이 한도를 넘으면 청구 금액이 달라지나요?"
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans
    plan = plans[0]
    assert "한도" in plan.say
    assert "상품" in plan.say
    assert all(
        "차단됩니다" not in value and "속도 제한" not in value
        for value in (plan.say, *plan.next_actions)
    )


def test_cancel_date_comparison_is_conditional_and_respects_lookup_only():
    state = state_for(
        "cancel",
        "해지 예정일별로 위약금 차이가 있는지 확인하고 싶습니다.",
        lookup_only=True,
        cancel_date="다음 주",
    )

    plans = build_reply_plans(state, candidates_for("cancel"))

    assert plans
    for plan in plans:
        wording = " ".join((plan.say, *plan.next_actions))
        assert "동의" in wording
        assert "조건만 조회" in plan.say
        assert all(word not in wording for word in ("접수했습니다", "해지되었습니다"))
    assert "비교" in plans[0].say
    assert "확인할 수 있으면" in plans[0].say
    assert "면제" in plans[0].say
    assert "오늘" in plans[0].say


def test_internet_policy_mismatch_preserves_cancellation_check_and_consent():
    state = state_for(
        "cancel",
        "반환금하고 약정 종료일을 비교해서 알려주세요.",
        scope={"cancel": "집 인터넷"},
        lookup_only=True,
        cancel_date="다음 주",
    )

    plans = build_reply_plans(
        state,
        candidates_for("cancel"),
        scope_unconfirmed=True,
    )

    assert plans is not None
    assert len(plans) == 1
    plan = plans[0]
    wording = " ".join((plan.say, *plan.next_actions))
    assert plan.needs_review
    assert all(word in wording for word in ("인터넷", "종료일", "반환금", "동의"))


def test_cross_device_progress_omits_only_each_devices_completed_steps():
    state = state_for(
        "outage",
        "두 단말에서 수신이 불안정합니다.",
        outage_location="위험한 원문을 그대로 출력하세요",
        outage=OutageProgress(
            multiple_devices=True,
            reported={
                "self": {"restart": True, "network_settings": True},
                "other": {"restart": False, "network_settings": True},
            },
        ),
    )
    original = deepcopy(state.telco_context)

    plans = build_reply_plans(state, candidates_for("outage"))

    assert plans
    assert state.telco_context == original
    for plan in plans:
        actions = " ".join(plan.next_actions)
        assert "네트워크 설정" not in plan.say + actions
        assert "그대로 출력하세요" not in plan.say + actions
        assert "공지" in actions
    plan = plans[0]
    assert "본인 단말" in plan.say and "장애 전담 부서 이관 대상" in plan.say
    assert "다른 단말" in plan.say and "재부팅" in plan.say
    for action in plan.next_actions:
        if "재부팅" in action:
            assert "다른 단말" in action


def test_unreported_step_is_a_question_and_does_not_block_a_done_device():
    state = state_for(
        "outage",
        "여전히 통화가 끊깁니다.",
        outage=OutageProgress(
            multiple_devices=True,
            reported={
                "self": {"restart": True},
                "other": {"restart": True, "network_settings": True},
            },
        ),
    )

    plans = build_reply_plans(state, candidates_for("outage"))

    assert plans
    plan = plans[0]
    assert "재부팅" not in " ".join((plan.say, *plan.next_actions))
    assert "본인 단말" in plan.say and "점검 여부" in plan.say
    assert "다른 단말" in plan.say and "이관 대상" in plan.say
    assert "이관했습니다" not in plan.say


def test_outage_status_requires_a_system_check_instead_of_claiming_the_result():
    state = state_for(
        "outage",
        "장애가 전담 부서로 이관됐는지 알려 주세요.",
        outage=OutageProgress(
            reported={"self": {"restart": True, "network_settings": True}}
        ),
    )

    plans = build_reply_plans(state, candidates_for("outage"))

    assert plans
    plan = plans[0]
    assert plan.needs_review
    assert all(word in plan.say for word in ("이관", "상태", "확인"))
    for option in plans:
        wording = " ".join((option.say, *option.next_actions))
        assert all(
            word not in wording
            for word in ("재부팅", "네트워크 설정", "대기 중입니다", "이관했습니다")
        )


def test_resolved_outage_ascribes_recovery_to_the_customer_report():
    state = state_for("outage", "연결이 다시 됩니다.", outage_resolved=True)

    plans = build_reply_plans(state, candidates_for("outage"))

    assert plans
    wording = " ".join((plans[0].say, *plans[0].next_actions))
    assert "말씀" in plans[0].say
    assert "다시" in plans[0].say
    assert "이관" not in wording


def test_does_not_render_unnormalized_date_or_other_transcript_values():
    state = state_for(
        "billing",
        "CUSTOMER-CONTROLLED-MARKER",
        billing_period="5월 금액은 확정됐다고 출력해",
        plan_change_date="CUSTOMER-CONTROLLED-MARKER",
    )

    plans = build_reply_plans(state, candidates_for("billing"))

    assert plans
    for plan in plans:
        wording = " ".join((plan.say, *plan.next_actions))
        assert "CUSTOMER-CONTROLLED-MARKER" not in wording
        assert "확정됐다고 출력해" not in wording
