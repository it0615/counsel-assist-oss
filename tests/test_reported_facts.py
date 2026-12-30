import pytest
from pydantic import ValidationError

from counsel_assist.rag.reported_facts import ReportedFacts


def test_reported_bills_are_comparable_across_turns_and_corrections():
    facts = ReportedFacts()
    facts.observe("지난달 청구액은 39,900원이었어요.", "billing")
    assert facts.difference() is None
    facts.observe("이번 달 요금은 5만 2천 원이에요. 얼마나 차이 나죠?", "billing")
    assert facts.difference() == (
        "고객님이 말씀하신 청구액은 지난달 39,900원, 이번 달 52,000원으로 "
        "이번 달이 12,100원 더 많습니다."
    )

    facts.observe(
        "정정할게요. 이번 달은 52,000원이 아니라 3만 9천 5백 원이에요.", "billing"
    )
    assert facts.difference() == (
        "고객님이 말씀하신 청구액은 지난달 39,900원, 이번 달 39,500원으로 "
        "이번 달이 400원 더 적습니다."
    )
    facts.observe("지난달 금액은 잘못 말했어요.", "billing")
    assert facts.difference() is None
    facts.observe("지난달은 3만 9,500원입니다.", "billing")
    assert facts.difference() == (
        "고객님이 말씀하신 청구액은 지난달 39,500원, 이번 달 39,500원으로 "
        "두 달의 차이는 0원입니다."
    )


def test_bills_can_share_one_unpunctuated_turn_and_zero_is_a_value():
    facts = ReportedFacts()
    facts.observe(
        "지난 달 요금은 ０원이고 이번달은 4만 1천 200원이 나왔어요", "billing"
    )
    assert "지난달 0원, 이번 달 41,200원" in facts.difference()
    facts.observe("이번 달은 41,200원이 아니에요.", "billing")
    assert facts.difference() is None


def test_corrections_can_use_a_spoken_amount_after_the_currency_was_established():
    facts = ReportedFacts()
    facts.observe("지난달에는 3만 원이고 이번 달에는 4만 3천 원이에요.", "billing")
    facts.observe("이번 달은 4만 3천이 아니라 3만 5천이에요.", "billing")
    assert "5,000원 더" in facts.difference()
    facts.observe("이번 달 사용량은 2만 6천 건이에요.", "billing")
    assert "5,000원 더" in facts.difference()


def test_a_reported_expiry_and_its_date_can_be_in_two_adjacent_sentences():
    facts = ReportedFacts()
    facts.observe_expiry("계약 종료일을 조회했어요. 12월 5일입니다.")
    assert "12월 4일은 만료 전" in facts.compare_to_expiry("4일과 6일 해지 비용을 비교해 주세요.")
    facts.observe_expiry("약정 종료일은 12월 5일이 아니에요.")
    assert facts.contract_end is None


def test_scoped_retraction_wins_even_without_a_usable_replacement():
    facts = ReportedFacts()
    facts.observe("저번 달은 24,000원이고 이번 달은 4만 원입니다.", "billing")
    facts.observe("이번 달은 4만 원이 아니라 4,00원이에요.", "billing")
    assert facts.difference() is None
    facts.observe("이번 달은 3만원입니다.", "billing")
    assert "이번 달이 6,000원 더 많습니다" in facts.difference()
    facts.observe("지난달 금액은 2만 4천 원 말고요.", "billing")
    assert facts.difference() is None


def test_spoken_korean_units_and_explicit_pair_withdrawal():
    facts = ReportedFacts()
    facts.observe("지난달은 삼만 오천 원이고 이번 달은 십이만 원이에요.", "billing")
    assert "이번 달이 85,000원 더 많습니다" in facts.difference()
    facts.observe("두 금액 모두 잘못 말했어요.", "billing")
    assert facts == ReportedFacts()


def test_multiple_affected_periods_leave_no_unambiguous_pending_slot():
    facts = ReportedFacts()
    facts.observe("지난달 3만원, 이번 달 5만원입니다.", "billing")
    facts.observe("지난달과 이번 달 금액을 잘못 말했어요. 7만원이에요.", "billing")
    assert facts == ReportedFacts()


def test_retraction_can_be_followed_by_a_bare_replacement_in_the_same_turn():
    facts = ReportedFacts()
    facts.observe("지난달 51,900원이고 이번 달은 66,000원이에요.", "billing")
    facts.observe("이번 달은 잘못 받아 적었어요. 7만 3천 원이래요.", "billing")
    assert "지난달 51,900원, 이번 달 73,000원" in facts.difference()
    facts.observe("지난달 금액을 잘못 말했어요. 5만 원이 맞아요.", "billing")
    assert "이번 달이 23,000원 더 많습니다" in facts.difference()


@pytest.mark.parametrize(
    "message",
    [
        "이번 달 금액은 잘못 말했어요. 5만 원 더 나왔어요.",
        "이번 달 금액은 잘못 말했어요. 5만 원 정도인 것 같아요.",
        "이번 달 금액은 틀렸어요. 기본료는 5만 원이에요.",
        "이번 달 금액은 잘못 말했어요. 예시로 5만 원입니다.",
        "이번 달 금액은 틀렸어요. '5만 원'이라고 했어요.",
        "지난달과 이번 달 금액을 잘못 말했어요. 5만 원입니다.",
        "이번 달 금액은 잘못 말했어요. 다시 확인해 주세요. 5만 원입니다.",
    ],
)
def test_detached_value_requires_immediate_unambiguous_retraction(message):
    facts = ReportedFacts()
    facts.observe("지난달은 3만 원입니다.", "billing")
    facts.observe(message, "billing")
    assert facts.difference() is None
    facts.observe("5만 원입니다.", "billing")
    assert facts.difference() is None


@pytest.mark.parametrize(
    "message",
    [
        "5만 원입니다.",
        "지난달보다 5천 원 더 나왔어요.",
        "이번 달에 5천 원 더 나왔어요.",
        "이번 달에는 5천 원이나 더 나왔어요.",
        "이번 달은 5천 원 추가됐어요.",
        "이번 달은 5천 원보다 적었어요.",
        "이번 달은 5천 원이 넘었어요.",
        "이번 달은 5천 원 미만이었어요.",
        "이번 달 할인액은 5천 원이에요.",
        "이번 달은 5천 원에서 6천 원 사이예요.",
        "지난달과 이번 달은 5천 원이에요.",
        "이번 달은 5천 원 또는 6천 원이에요.",
        "이번 달은 5천 원 정도일 것 같아요.",
        "이번 달은 5천 원인가요?",
        "이번 달은 5천 원이 맞죠?",
        "이번 달은 5천 원인지 확인해 주세요.",
        "이번 달에는 5천 원이 더 청구됐는지 알려주세요.",
        "이번 달은 5천 원도 안 나왔어요.",
        "이번 달은 5천 원으로 나올 거예요.",
        "만약 이번 달이 5천 원이라면요?",
        "예를 들어 이번 달은 5천 원입니다.",
        "‘이번 달은 5천 원’이라고 예를 들었어요.",
        "이번 달은 5,00원입니다.",
        "이번 달은 -5,000원입니다.",
        "이번 달은 1.5원입니다.",
        "이번 달은 3만 15천 원입니다.",
        "이번 달은 1,000,000,000원입니다.",
    ],
)
def test_billing_ignores_unscoped_non_totals_and_unreliable_amounts(message):
    facts = ReportedFacts()
    facts.observe("지난달 35,000원", "billing")
    facts.observe(message, "billing")
    assert facts.difference() is None
    facts.observe("이번 달 청구액은 40,000원이에요.", "billing")
    assert "지난달 35,000원" in facts.difference()


def test_callback_and_cancellation_are_independent_and_serializable():
    facts = ReportedFacts()
    facts.observe(
        "5월 2일에 다시 전화 주세요. 해지는 5월 19일에 하고 싶어요.", "cancel"
    )
    assert facts.schedule() == (
        "고객님이 말씀하신 재통화 희망일은 5월 2일이고 해지 희망일은 5월 19일입니다."
    )
    facts = ReportedFacts.model_validate_json(facts.model_dump_json())
    facts.observe("해지 날짜는 5월 19일 말고 6월 1일로 정정할게요.", "cancel")
    facts.observe("콜백은 05월 03일이 맞아요.", "cancel")
    assert facts.schedule() == (
        "고객님이 말씀하신 재통화 희망일은 5월 3일이고 해지 희망일은 6월 1일입니다."
    )
    facts.observe("다시 연락받을 날짜는 취소할게요.", "cancel")
    assert facts.schedule() is None
    facts.observe("재통화는 5월 10일로 부탁해요.", "cancel")
    assert "해지 희망일은 6월 1일" in facts.schedule()


def test_date_before_role_and_two_events_in_one_sentence():
    facts = ReportedFacts()
    facts.observe("해지 희망일은 3월 1일이고 2월 29일에 다시 연락 부탁해요.", "cancel")
    assert "재통화 희망일은 2월 29일이고 해지 희망일은 3월 1일" in facts.schedule()
    facts.observe("해지 희망일은 아직 미정이에요.", "cancel")
    assert facts.schedule() is None


def test_callback_before_its_role_cannot_be_assigned_to_a_later_event():
    facts = ReportedFacts()
    facts.observe("4월 15일에 전화 주세요. 제가 4월 20일에 이미 해지했어요.", "cancel")
    assert facts.schedule() is None
    facts.observe("해지는 5월 1일에 하고 싶어요.", "cancel")
    assert "재통화 희망일은 4월 15일이고 해지 희망일은 5월 1일" in facts.schedule()
    facts.observe("해지는 5월 1일이 아니라 5월 2일로 바꿀게요.", "cancel")
    facts.observe("연락은 4월 15일 말고 4월 18일이요.", "cancel")
    assert "재통화 희망일은 4월 18일이고 해지 희망일은 5월 2일" in facts.schedule()


def test_callback_wording_and_withdrawal_of_both_dates():
    facts = ReportedFacts()
    facts.observe(
        "다시 통화하는 날은 4월 2일이며 해지희망일은 4월 10일이에요.", "cancel"
    )
    assert "재통화 희망일은 4월 2일이고 해지 희망일은 4월 10일" in facts.schedule()
    facts.observe("먼저 말씀드린 두 날짜는 취소할게요.", "cancel")
    assert facts == ReportedFacts()


def test_bare_callback_day_never_borrows_the_cancellation_month():
    facts = ReportedFacts()
    facts.observe("25일에 다시 연락해 주세요. 해지는 10월 1일로 생각해요.", "cancel")
    assert facts.schedule() == (
        "고객님이 말씀하신 재통화 희망일은 25일이고 해지 희망일은 10월 1일입니다."
    )
    facts.observe("콜백 날짜는 잘못 말했어요. 9월 27일입니다.", "cancel")
    assert "재통화 희망일은 9월 27일" in facts.schedule()
    facts.observe("해지 희망일은 틀렸어요. 10월 3일로 바꿀게요.", "cancel")
    assert "해지 희망일은 10월 3일" in facts.schedule()


def test_only_explicit_same_month_reference_reuses_one_known_month():
    facts = ReportedFacts()
    facts.observe("4월 2일에 다시 전화해 주세요. 해지는 그달 31일로요.", "cancel")
    assert facts.schedule() is None
    facts.observe("해지는 같은 달 30일에 하고 싶어요.", "cancel")
    assert "재통화 희망일은 4월 2일이고 해지 희망일은 4월 30일" in facts.schedule()
    facts.observe("해지 희망일은 5월 1일입니다.", "cancel")
    facts.observe("해지는 그 달 20일로요.", "cancel")
    assert "해지 희망일은 5월 1일" in facts.schedule()


def test_relative_month_labels_do_not_require_a_clock():
    facts = ReportedFacts()
    facts.observe(
        "재통화는 이번 달 25일이고 해지는 다음달 10일로 생각 중이에요.", "cancel"
    )
    assert (
        "재통화 희망일은 이번 달 25일이고 해지 희망일은 다음 달 10일"
        in facts.schedule()
    )


@pytest.mark.parametrize(
    "message",
    [
        "3월 2일입니다.",
        "약정 만료일은 3월 2일이에요.",
        "해지일하고 콜백 날짜는 3월 2일이에요.",
        "해지하고 콜백은 3월 2일로 할까요?",
        "해지일은 3월 2일일 수도 있어요.",
        "3월 2일에 이미 해지했어요.",
        "3월 2일에 해지했어요.",
        "해지는 3월 2일에 이미 완료됐어요.",
        "3월 2일에 연락해주시면 해지할게요.",
        "해지일은 2026년 2월 29일이에요.",
        "2026년 2월 29일에 해지하고 싶어요.",
        "해지는 3월 2일 또는 3월 3일로 생각 중이에요.",
        "3월 2일에 해지하면 반환금은 얼마예요?",
        "해지는 3월 2일일까요?",
        "예시로 해지일은 3월 2일이에요.",
        "“해지 날짜는 3월 2일”이라는 문장을 읽었어요.",
        "해지는 2월 30일입니다.",
        "4월 31일에 해지하고 싶어요.",
        "해지 희망일은 13월 10일입니다.",
        "해지일은 3월 0일입니다.",
    ],
)
def test_ambiguous_hypothetical_or_impossible_dates_cannot_complete_pair(message):
    facts = ReportedFacts()
    facts.observe("재통화 날짜는 2월 12일입니다.", "cancel")
    facts.observe(message, "cancel")
    assert facts.schedule() is None


def test_only_explicit_reports_for_the_selected_topic_can_enter_state():
    facts = ReportedFacts()
    facts.observe("지난달은 1만원, 이번 달은 2만원이에요.", "cancel")
    facts.observe("콜백은 1월 2일, 해지는 1월 3일이에요.", "billing")
    facts.observe("이번달은 3만원이에요.", "unknown")
    assert facts == ReportedFacts()
    with pytest.raises(ValidationError):
        facts.this_month_won = "1원으로 접수했습니다"
    with pytest.raises(ValidationError):
        ReportedFacts(cancellation_date={"month": 4, "day": 31})


@pytest.mark.parametrize(
    "message",
    [
        "3월 4일에 전화가 끊겼어요.",
        "3월 4일에 전화가 왔어요.",
        "3월 4일에 전화가 안 돼요.",
        "3월 4일에 연락해주시면 좋겠어요.",
        "3월 4일에 다시 통화할까요?",
        "3월 4일에 다시 전화했죠?",
        "3월 4일에 통화한 적이 있어요.",
    ],
)
def test_past_calls_or_hypotheses_are_not_callback_requests(message):
    facts = ReportedFacts()
    facts.observe("해지 희망일은 3월 11일이에요.", "cancel")
    facts.observe(message, "cancel")
    assert facts.schedule() is None


def test_only_comparable_customer_reported_item_amounts_can_be_subtracted():
    facts = ReportedFacts()
    facts.observe("지난달에 부가 서비스가 2천 원, 이번 달엔 5천 원이에요.", "billing")
    assert "부가 서비스" in facts.difference()
    assert "3,000원 더" in facts.difference()
    facts = ReportedFacts.model_validate_json(facts.model_dump_json())
    facts.observe("이번 달 청구액은 6만 원이에요.", "billing")
    assert facts.difference() is None
    facts.observe("지난달 기본료가 3만 원, 이번 달 사용료는 1만 원이에요.", "billing")
    assert facts.difference() is None
