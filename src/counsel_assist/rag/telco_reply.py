"""Build consultation replies and agent actions from the same policy procedure."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from hashlib import sha256

from counsel_assist.knowledge.sample import TENANT, sample_knowledge
from counsel_assist.models import ConversationState, KnowledgeNode, SearchCandidate
from counsel_assist.rag.service_progress import TERMS, ContractPart, condition_fields
from counsel_assist.rag.store import is_effective
from counsel_assist.rag.telco_context import _LOOKUP, _PROCEED, TelcoContext
from counsel_assist.rag.telco_focus import BRIEF_REQUEST, parallel_topics, topic_evidence_clauses
from counsel_assist.rag.telco_goal import (
    DIFFERENCE_REQUEST, _BILLING_COMPARISON, _CANCEL_COMPARISON, _CANCEL_STATUS,
    _DATA_USAGE, _PLAN_CHANGE, asks_for_exemption_evidence, resolve_goal,
)


@dataclass(frozen=True)
class ReplyPlan:
    id: str
    purpose: str
    say: str
    next_actions: tuple[str, ...]
    needs_review: bool = False


def reported_summary(state: ConversationState) -> str | None:
    """Recompute the only numeric summaries this workflow can ascribe to the caller."""
    context, reading = state.telco_context, state.telco_reading
    if (
        state.tenant_id != TENANT or not context or not reading
        or reading.topic != state.intent or context.topic != state.intent or context.work.closed
    ):
        return None
    question = next((turn.text for turn in reversed(state.turns) if turn.channel == "customer"), "")
    if state.intent == "billing" and reading.goal == "difference" and DIFFERENCE_REQUEST.search(question):
        return context.reported.difference()
    if state.intent == "cancel" and reading.goal == "compare" and context.work.done("contract"):
        comparison = context.reported.compare_to_expiry(question)
        if comparison:
            return (
                f"{comparison}날짜별로 확인한 반환금과 면제 조건을 기록에서 대조하고, "
                f"빠진 항목만 조회해 금액과 근거를 안내하겠습니다. {_CANCEL_CONSENT}"
            )
    if state.intent == "cancel" and re.search(
        r"(?:일정|날짜|며칠).{0,18}(?:기록|정리|메모|구분|각각|한\s*줄)|"
        r"(?:기록|정리|메모).{0,18}(?:날짜|일정|며칠)", question
    ):
        return context.reported.schedule()
    return None


def grounded_customer_report(state: ConversationState, say: str) -> bool:
    """Bind dates and derived amounts to the exact server-rendered text."""
    if say == reported_summary(state):
        return True
    context = state.telco_context
    if (
        state.tenant_id != TENANT or state.intent != "cancel"
        or not context or context.topic != "cancel" or context.work.closed
        or not (context.reported.cancellation_date or context.hypothetical_quote)
        or str(context.reported.cancellation_date or context.hypothetical_quote) not in say
    ):
        return False
    question = next((t.text for t in reversed(state.turns) if t.channel == "customer" and t.final), "")
    goal = state.telco_reading.goal if state.telco_reading else resolve_goal(context, question, None)
    return any(plan.say == say for plan in _cancel_plans(context, question, goal))


_BUNDLED_TEMPLATES = {
    node.intent: (node.id, node.text)
    for node in sample_knowledge()[0]
    if node.kind == "template"
}
_TEMPLATE_DEFAULT_PLANS = {
    "billing": "billing_account",
    "cancel": "cancel_lookup",
    "outage": "outage_device_triage",
}


def approved_template_fits(
    state: ConversationState,
    template: KnowledgeNode,
    reply: ReplyPlan,
) -> bool:
    """Preserve an approved body when it is compatible with the computed procedure."""
    if template.text == reply.say:
        return True
    if reply.id != _TEMPLATE_DEFAULT_PLANS.get(state.intent) or (
        template.id,
        template.text,
    ) != _BUNDLED_TEMPLATES.get(state.intent):
        return False
    context = state.telco_context
    if context is None or context.work.closed:
        return False
    if state.intent == "billing":
        return not context.work.done("identity") and not context.work.external_identity_reported
    if state.intent == "cancel":
        return not context.work.has_conditions and not context.lookup_only
    if context.work.done("notice"):
        return False
    return not context.outage.multiple_devices and not any(
        context.outage.device_result(device, step) is True
        for device in ("self", "other")
        for step in ("restart", "network_settings")
    )


# Bind the replies to the bundled workflow in knowledge/sample.py. A different
# snapshot label can carry the same workflow, but a changed procedure needs review.
_WORKFLOW_BINDINGS = {
    "billing": (
        ("billing-action", "billing-check", "billing-policy"),
        "9ab5edc6e559423bb53bf87a671de037c270f548ea6a82827c52a127ef20a1a3",
    ),
    "cancel": (
        ("cancel-action", "cancel-check", "cancel-policy"),
        "4db5bd80161c2f6c0c7eecf40329788d7c6a4f57024f62c1fda203618fef75b1",
    ),
    "outage": (
        ("outage-action", "outage-check", "outage-escalation", "outage-policy"),
        "9be48e2810c1ebcaee0003fffc86699c60853af79c3f9fa72fd7290a9d31e882",
    ),
}
_WORKFLOW_FIELDS = {
    "id",
    "kind",
    "intent",
    "text",
    "entities",
    "source_type",
    "source_uri",
    "source_location",
    "execution_mode",
    "required_system",
    "permission",
    "preconditions",
}

_BILL_MONTH = r"(?:지난달|이번 달|(?:[1-9]|1[0-2])월)"
_PLAN_DATE = re.compile(rf"{_BILL_MONTH}(?:\s*(?:초|중순|말|마지막 날))?")
_CANCEL_SCHEDULES = {
    "오늘": "오늘",
    "내일": "내일",
    "모레": "모레",
    "이번주": "이번 주",
    "다음주": "다음 주",
    "이번달": "이번 달",
    "다음달": "다음 달",
}
_CANCEL_CONSENT = "해지 접수에는 조건 안내 뒤 고객님의 별도 동의가 필요합니다."
_CANCEL_CONSENT_ACTION = "조건을 안내하고 해지 접수는 고객의 별도 동의가 있을 때 검토한다."
_REGISTRATION_REQUEST = re.compile(
    r"(?:해지|신청).{0,8}(?:등록|접수|처리).{0,10}(?:되었|됐|완료|할\s*수|해\s*주|가능|상태)"
    r"|(?:접수|등록)(?:로|까지|를|은|는)?\s*(?:남길|할\s*수|해\s*줄|해\s*주|가능|해\s*도|할까요)"
)
_BILLING_ITEM = re.compile(r"기본료|사용료|할인")
_CAUSE_QUESTION = re.compile(
    r"(?:사용량|이용량|기본료|할인|로밍|사용료).{0,12}(?:때문|원인|영향|탓)"
    r"(?:이라고|이라서|인지|이어서|인\s*건지|인가|이\s*맞|이\s*있|에\s*그런)"
)
_TERM_EXPLANATION = re.compile(
    r"(?:무슨|무엇을?|뭘?)\s*뜻|의미|정의|무엇(?:인가요|인지)|뭐(?:예요|에요|죠)|"
    r"어디에\s*(?:표시|찍히|나오)|항목.{0,8}설명|(?:뜻|용어).{0,8}(?:알려|설명)"
)

_BILL_ITEM_ABSENCE = re.compile(
    r"(?:할인|사용료|기본료).{0,15}(?:안\s*보|보이지\s*않|없|표시되지\s*않|빠졌)"
)

_BILL_DEFERRED = re.compile(
    r"(?:조회|확인)(?:은|는|을|를)?\s*(?:나중에|다음에|이따)|(?:다시|나중에|다음에)\s*(?:상담|문의|전화)"
)

_OUTAGE_DETAILS = re.compile(
    r"기록|메모|재발|다시.{0,10}(?:생기|끊기)|(?:언제|어디서).{0,10}(?:확인|알려)"
)



def _matches_workflow(
    topic: str, tenant_id: str, candidates: list[SearchCandidate]
) -> bool:
    expected_ids, expected_digest = _WORKFLOW_BINDINGS[topic]
    relevant = [
        candidate
        for candidate in candidates
        if candidate.node.id in expected_ids
        or (
            candidate.node.tenant_id == tenant_id
            and candidate.node.kind in {"policy", "exception"}
            and candidate.node.intent == topic
        )
    ]
    nodes = sorted((candidate.node for candidate in relevant), key=lambda node: node.id)
    if tuple(node.id for node in nodes) != expected_ids:
        return False
    if len({node.version for node in nodes}) != 1:
        return False
    today = date.today()
    if any(
        candidate.rejection_reason
        or candidate.node.tenant_id != tenant_id
        or candidate.node.evidence_role != "authoritative"
        or not candidate.node.policy_eligible
        or not is_effective(candidate.node, today)
        or candidate.node.metadata.get("synthetic_evaluation_only")
        or candidate.node.metadata.get("required_conditions")
        for candidate in relevant
    ):
        return False
    content = json.dumps(
        [node.model_dump(mode="json", include=_WORKFLOW_FIELDS) for node in nodes],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(content.encode("utf-8")).hexdigest() == expected_digest


def _normalize_month(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = " ".join(value.split())
    return normalized if re.fullmatch(_BILL_MONTH, normalized) else None


def _account_access(context: TelcoContext) -> tuple[str, str]:
    """A report changes the next check, never the account access requirement."""
    if context.work.account == "other":
        return (
            "해당 회선의 명의자 본인 확인과 조회 권한을 별도로 확인한 뒤",
            "다른 명의의 회선은 명의자 본인 확인 기록과 조회 권한을 별도로 확인한다.",
        )
    if context.work.done("identity"):
        return (
            "이번 상담의 본인 확인 기록이 유효한지 살펴본 뒤",
            "이번 상담의 본인 확인 기록과 조회 권한이 유효한지 확인한다. 유효한 기록이 있으면 추가 인증을 생략한다.",
        )
    if context.work.external_identity_reported:
        return (
            "다른 채널의 인증만으로는 이 상담의 본인 확인을 대신할 수 없습니다. 이 상담에서 본인 확인 후",
            "다른 채널의 인증과 구분해 이번 상담의 본인 확인을 진행한다.",
        )
    if context.work.account_changed:
        return (
            "앞서 보던 명세와 구분해 요청하신 회선을 선택하고 명의자 본인 확인과 조회 권한을 확인한 뒤",
            "이전 회선의 명세를 닫고 요청한 회선의 명의자와 조회 권한을 확인한다. "
            "유효한 본인 확인 기록이 없을 때만 고객명과 생년월일로 본인 확인을 진행한다.",
        )
    return (
        "먼저 고객명과 생년월일로 본인 확인을 거친 뒤",
        "이번 상담에서 유효한 확인 기록이 없을 때만 고객명과 생년월일로 본인 확인을 진행한다.",
    )


def _billing_term_guide(context: TelcoContext, question: str) -> ReplyPlan | None:
    """Keep general invoice guidance independent of individual account access."""
    if re.search(r"일할\s*계산", question):
        return ReplyPlan(
            "billing_proration",
            "이용 기간에 따라 나뉘는 청구 항목 설명",
            "일할 계산은 이용한 날짜 수에 따라 해당 기간의 요금을 나눠 계산하는 방식입니다. "
            "청구서의 이용 시작일과 종료일을 살펴보세요. 어떤 항목에 적용되는지와 계산 기준은 해당 상품의 공식 안내에서 확인해야 합니다.",
            ("이용 기간과 상품별 일할 계산 기준을 확인해 설명한다.",),
            needs_review=True,
        )
    if context.billed_item and re.fullmatch(r"콘텐츠\s*이용료", context.billed_item):
        return ReplyPlan(
            "billing_content_guide",
            "청구서의 콘텐츠 이용 항목 읽기",
            "콘텐츠 이용료는 콘텐츠 이용과 관련해 표시되는 요금입니다. "
            "고지서의 이용 내역에서 이용 날짜와 항목명을 함께 살펴보세요. "
            "결제처나 청구 사유는 해당 상품의 공식 명세에서 확인해야 합니다.",
            ("청구서에 표시된 항목과 이용 기간을 설명하고 세부 기준은 공식 안내에서 확인한다.",),
            needs_review=True,
        )
    return None


def _billing_plans(
    context: TelcoContext, question: str, goal: str | None
) -> tuple[ReplyPlan, ...]:
    period = _normalize_month(context.billing_period)
    bill = f"{period} 청구" if period else "요청하신 청구"
    access, verify_identity = _account_access(context)
    item = context.billed_item
    if goal == "explain":
        guide = _billing_term_guide(context, question)
        if guide:
            return (guide,)

    if context.billing_seen and goal in {"account", "access", None}:
        remaining = context.remaining_billing_items()
        if remaining:
            pending = ", ".join(remaining)
            return (ReplyPlan(
                "billing_remaining",
                "먼저 확인한 내역은 기록을 참고하고 남은 청구 항목 확인",
                f"{access} {bill} 내역에서 아직 확인하지 않은 {pending} 항목을 살펴보겠습니다.",
                (verify_identity, f"이미 안내한 항목은 기록에서 대조하고 {pending} 내역만 확인한다."),
            ),)

    if _BILL_DEFERRED.search(question) and not re.search(r"지금\s*(?:조회|확인)해", question):
        subject = f"{item} 적용 여부와 " if item else ""
        return (ReplyPlan(
            "billing_later",
            "고객이 추후 상담에서 확인할 항목",
            f"다음 상담에서 청구 기간과 {subject}확인하려는 금액을 말씀해 주세요. "
            "개별 청구액을 안내할 때는 그 상담의 본인 확인 기록과 조회 권한을 확인합니다.",
            ("고객이 문의한 항목을 기록하고 개별 내역 조회는 고객이 요청할 때까지 보류한다.",),
        ),)
    if goal not in {"access", "usage", "plan_change"} and _BILL_ITEM_ABSENCE.search(question) and not re.search(
        r"(?:청구서|명세서|고지서)(?:가|는|도)?\s*없", question
    ):
        return (ReplyPlan(
            "billing_missing_item",
            "청구서에 항목이 보이지 않을 때 확인할 사항",
            "청구서에 항목이 보이지 않는다는 이유만으로 적용 여부를 단정하기 어렵습니다. "
            "해당 기간의 기본료, 사용료, 할인 내역을 확인해 보세요.",
            ("해당 청구 기간에 표시된 항목과 빠진 항목을 구분해 안내한다.",),
        ),)
    prior = context.topic_history.get("billing", [])
    brief = prior and BRIEF_REQUEST.search(prior[-1])
    previous_discount = item and item.endswith("할인") and any(
        re.search(r"지난\s*달|전월|저번\s*달", turn) and "할인" in turn for turn in prior[:-1]
    )
    if item and item.endswith("할인") and re.search(r"한도|정액|상한|공통|무조건|전부|항상|일괄", question):
        actions = ("해당 상품의 할인 조건과 적용 한도를 공식 기준에서 확인한다.",)
        wording = "현재 근거로는 공통 할인 한도나 일괄 적용 여부를 확정할 수 없어 해당 상품의 공식 할인 기준을 확인해야 합니다."
        if brief and previous_discount:
            wording = (
                "공통 할인 한도를 확정할 근거가 없어 상품의 공식 기준을 살펴보고, "
                f"{access} 지난달 할인이 {bill}에도 적용됐는지 안내드리겠습니다."
            )
            actions += (verify_identity, "조회 권한 확인 뒤 두 기간의 할인 적용 내역을 대조한다.")
        return (ReplyPlan(
            "billing_discount_limit",
            "할인 한도 또는 일괄 적용 여부를 확인하는 요청",
            wording,
            actions,
            needs_review=True,
        ),)
    if context.work.previous_identity_reported and re.search(
        r"(?:어느|어떤|몇\s*번째).{0,10}(?:통화|상담|고객)", question
    ):
        return (ReplyPlan(
            "billing_contact_access",
            "상담별 본인 확인 기록과 개별 내역 공개 범위 구분",
            "이전 상담에서 본인 확인을 마쳤다는 보고가 있었습니다. "
            "이번 상담에서는 본인 확인 기록을 별도로 확인한 뒤에만 계정별 금액을 안내할 수 있습니다.",
            (verify_identity, "이번 상담의 확인 기록과 권한을 기준으로 안내 범위를 판단한다."),
            needs_review=True,
        ),)
    if BRIEF_REQUEST.search(question) and goal in {"account", None}:
        subject = f"{item} 적용 내역" if item else "기본료, 사용료, 할인 내역"
        if previous_discount:
            subject = "지난달에 받으신 할인이 이번 달에도 적용됐는지"
            return (ReplyPlan(
                "billing_brief_comparison",
                "두 기간의 할인 적용을 한 문장으로 확인",
                f"{access} {subject} 확인하겠습니다.",
                (verify_identity, "두 청구 기간의 할인 항목과 적용 여부를 비교한다."),
            ),)
        return (ReplyPlan(
            "billing_brief",
            "개별 청구 항목의 확인 절차를 한 문장으로 안내",
            f"{access} 이번 청구서의 {subject}을 확인해 드리겠습니다.",
            (verify_identity, "요청한 청구 항목의 실제 적용 내역을 확인한다."),
        ),)

    if goal == "access":
        return (ReplyPlan(
            "billing_access",
            "개별 청구 정보 열람에 필요한 권한과 본인 확인",
            f"{access} 실제 청구액을 안내할 수 있습니다. "
            "확인 기록이 유효한지 알 수 없다면 금액 안내를 보류하겠습니다.",
            (verify_identity, "유효한 확인 기록과 조회 권한이 있을 때만 고객별 금액을 안내한다."),
        ),)
    requested = f" 특히 {item} 항목의 표시와 적용 내역을 확인하겠습니다." if item else ""
    if item and item.startswith("로밍"):
        requested = " 사용료 상세 내역에서 로밍 항목을 찾아 실제 이용 금액과 비교하겠습니다."
    if item and re.match(r"국제\s*전화", item):
        requested = " 사용료 상세 내역에서 국제전화 항목과 해당 기간에 청구된 금액을 확인하겠습니다."
    if item == "테더링":
        requested = " 사용료 상세 내역에서 테더링 관련 이용량과 추가 요금 항목을 확인하겠습니다."
    if item and item.endswith("할인"):
        requested = f" {item}의 이름과 적용 금액을 함께 확인하겠습니다."
    # A request to inspect one bill can also ask whether a proposed cause is
    # supported. Keep the account lookup goal and require comparative evidence.
    cause_action = ()
    if _CAUSE_QUESTION.search(question):
        requested += (
            " 이 회선에서 비교할 청구 기간을 정하고 기본료, 사용량과 할인 내역을 기간별로 비교한 뒤 "
            "확인된 근거에 따라 요금이 달라진 원인을 설명드리겠습니다."
        )
        cause_action = (
            "해당 계정의 기본료, 사용량과 할인 내역을 기간별로 비교해 확인된 원인만 설명한다.",
        )
    account = ReplyPlan(
        "billing_account",
        "고객 본인의 청구 내역 확인 요청",
        f"{access} {bill} 내역에서 기본료, 사용료, 할인 내역을 차례로 살펴보겠습니다.{requested}",
        (
            "요청한 회선과 청구 기간을 확인한다.",
            verify_identity,
            f"유효한 본인 확인 뒤 {bill} 내역의 조회 가능 여부와 기본료, 사용료, 할인을 순서대로 확인한다.",
            *((f"요청한 {item} 항목의 표시와 적용 내역을 대조한다.",) if item else ()),
            *cause_action,
        ),
    )
    explain = ReplyPlan(
        "billing_explain",
        "고객 계정 조회 없이 청구 항목의 뜻이나 확인 순서 안내",
        "청구서의 이용 기간을 먼저 확인해 주세요. 기본료는 요금제의 기본 금액이고, "
        "사용료는 이용 내역에 따라 청구된 금액, 할인은 청구에서 차감된 금액입니다. "
        "세 항목을 차례로 보면서 해당 기간에 어떤 이용 내역과 할인이 들어 있는지 확인해 보세요.",
        ("청구서의 이용 기간과 기본료, 사용료, 할인 항목을 읽는 순서를 안내한다.",),
    )

    if goal == "account" and context.previous_topic != "unknown" and re.search(
        r"(?:미뤄\s*둔|보류한|남은|아까).{0,10}(?:문의|질문|건|문제)", question
    ):
        history = context.topic_history.get("billing", [])[:-1]
        if history and re.search(r"(?:요금|청구).{0,16}(?:올랐|늘|높|많아|더\s*나왔)", history[-1]):
            return (ReplyPlan(
                "billing_resumed_question",
                "보류한 청구 증가 원인 문의를 재개",
                f"앞서 문의하신 내용은 이번 달 요금이 늘어난 이유입니다. "
                f"{access} 기본료, 사용료와 할인 내역을 비교해 보겠습니다.",
                (verify_identity, "해당 기간의 기본료, 사용료, 할인 내역을 앞선 청구 기간과 대조한다."),
            ),)
    if goal == "account":
        return (account,)
    if goal == "explain":
        if item and item.endswith("할인"):
            return (ReplyPlan(
                "billing_discount_guide",
                "고객이 읽는 청구서의 할인 항목",
                "청구서의 이용 기간과 할인 항목을 확인해 보세요. 할인 이름으로 적용된 항목을 찾고, "
                "해당 항목에 표시된 금액을 보면 청구액에서 얼마가 차감됐는지 확인할 수 있습니다.",
                ("고객이 직접 확인할 수 있도록 할인 항목 이름과 표시 금액을 함께 안내한다.",),
            ),)
        if item and item not in {"기본료", "사용료", "할인"}:
            return (ReplyPlan(
                "billing_item_guide",
                "고객이 직접 청구서에서 찾으려는 항목",
                f"청구서에서 이용 기간을 먼저 확인하고 사용료와 할인 상세 내역에서 ‘{item}’ 항목을 찾아보세요. "
                "표시 이름이 다르면 상품별 청구서의 항목 설명을 함께 확인해 주세요.",
                (f"청구서의 이용 기간과 {item} 항목을 직접 찾는 방법을 안내한다.",),
            ),)
        return (explain,)
    if goal == "compare_self":
        reference = f"{period} 청구서와 비교할 청구서" if period else "비교할 두 청구서"
        return (ReplyPlan(
            "billing_compare_self",
            "고객이 직접 두 청구서를 항목별로 비교하는 방법 안내",
            f"{reference}를 준비해 주세요. 두 청구서에 적힌 이용 기간을 먼저 대조한 뒤 "
            "기본료, 사용료, 할인 금액을 항목별로 비교해 보세요. 차이가 난 항목에서 "
            "이용 내역과 적용된 할인을 확인하면 어느 항목에서 금액이 달라졌는지 볼 수 있습니다.",
            ("두 청구서의 이용 기간을 맞춰 보고 기본료, 사용료, 할인의 차이를 항목별로 찾는 방법을 안내한다.",),
        ),)
    if goal == "usage" or (goal is None and _DATA_USAGE.search(question)):
        if re.search(r"잔량|잔여량|남은\s*(?:양|데이터|용량)|얼마나\s*남", question):
            return (ReplyPlan(
                "billing_usage_remaining",
                "해당 기간에 남은 데이터 확인",
                "가입 상품의 데이터 한도와 이번 이용 기간을 먼저 살펴보겠습니다. "
                f"{access} 공식 사용량 내역에서 현재 사용량과 잔여량을 확인하겠습니다. "
                "한도와 사용량을 같은 기간 기준으로 대조하고 추가 제공량이 있는지도 확인해야 합니다.",
                (verify_identity, "같은 이용 기간의 제공량과 사용량, 잔여량 표시를 대조한다."),
                needs_review=True,
            ),)
        usage = ReplyPlan(
            "billing_product_usage",
            "상품별 사용량, 한도 또는 초과 조건 문의",
            "가입 상품과 이용 기간을 확인해 주세요. 한도와 초과 시 요금 조건은 상품 안내나 약관에서 확인하겠습니다. "
            f"{access} 기본료, 사용료와 할인 내역을 대조해 실제 사용량과 요금의 관계를 확인하겠습니다.",
            (
                "가입 상품과 고객이 문의한 이용 기간을 확인한다.",
                "상품 약관에서 사용량 한도와 초과 시 적용되는 요금 조건을 확인한다.",
                verify_identity,
                "조회 권한이 확인되면 기본료, 사용료와 할인 내역을 비교한다.",
            ),
        )
        return (usage,) if goal else (usage, account, explain)
    if goal is None and _BILLING_ITEM.search(question) and _TERM_EXPLANATION.search(question):
        return (explain,)
    reported_change = " ".join((context.plan_change_date or "").split())
    change_date = reported_change if _PLAN_DATE.fullmatch(reported_change) else None
    if goal == "plan_change" or (goal is None and (change_date or _PLAN_CHANGE.search(question))):
        starting_point = f"말씀하신 {change_date}의 변경 시점을 참고해 " if change_date else ""
        compare = ReplyPlan(
            "billing_compare_change",
            "요금제 변경 전후 또는 적용일과 청구 기간을 비교하는 요청",
            f"{access} {bill} 내역에서 요금제 변경 전후를 비교하겠습니다. "
            f"{starting_point}실제 적용일과 청구서의 이용 기간을 대조하고, "
            "조회할 수 있는 기본료, 사용료, 할인 내역의 차이를 살펴보겠습니다.",
            (
                "비교할 회선과 청구 기간을 확인한다.",
                verify_identity,
                f"본인 확인 뒤 {starting_point}실제 적용일과 요청한 청구 기간을 대조한다.",
                "조회할 수 있는 기간의 기본료, 사용료, 할인 내역을 비교해 안내한다.",
            ),
        )
        return (compare,) if goal else (compare, account)
    bill_periods = f"{period} 청구 내역과 비교할 기간" if period else "비교할 청구 기간"
    focus = f" 특히 {item}의 표시 금액을 두 기간에 걸쳐 대조하겠습니다." if item else ""
    compare = ReplyPlan(
        "billing_compare_periods",
        "두 청구 기간 사이의 기본료, 사용료와 할인 내역 차이 확인",
        f"{bill_periods}부터 확인하겠습니다. "
        f"{access} 조회 가능한 기간의 기본료, 사용료, 할인 내역을 비교해 드리겠습니다. "
        f"사용량과 적용 내역을 대조한 뒤 요금이 달라진 원인을 안내하겠습니다.{focus}",
        (
            "비교에 필요한 회선과 청구 기간을 확인한다.",
            verify_identity,
            "본인 확인 뒤 조회 가능한 청구서의 기본료, 사용료, 할인 내역과 사용량을 기간별로 비교한다.",
            *((f"두 기간의 {item} 항목을 대조한다.",) if item else ()),
        ),
    )
    if goal in {"difference", "compare_account"}:
        return (compare,)
    if _BILLING_COMPARISON.search(question):
        return compare, account
    return account, explain, compare


def _cancel_schedule(context: TelcoContext) -> str | None:
    if context.reported.cancellation_date:
        return str(context.reported.cancellation_date)
    return _CANCEL_SCHEDULES.get("".join((context.cancel_date or "").split()))


_TERM_LABELS = {
    "contract": "약정 종료일과 남은 기간",
    "refund": "할인 반환금",
    "waiver": "면제 조건",
}


def _reported_contract(parts: set[ContractPart]) -> str:
    if parts == {"expiry"}:
        return "약정 종료일"
    if parts == {"remaining"}:
        return "남은 약정 기간"
    return _TERM_LABELS["contract"] if parts else "약정 정보"


def _cancel_access(context: TelcoContext) -> tuple[str, str]:
    if context.work.done("identity"):
        separate = "이전 상담의 인증과 구분해 " if context.work.external_identity_reported else ""
        return (
            f"{separate}이번 통화의 본인 확인 기록과 조회 권한을 확인한 뒤 ",
            _account_access(context)[1],
        )
    if context.work.external_identity_reported:
        return (
            "이전 상담이나 다른 채널의 인증과 별도로 이번 상담의 본인 확인 기록과 조회 권한을 확인한 뒤 ",
            _account_access(context)[1],
        )
    return "", "이번 상담의 조회 권한을 확인한다."


_CANCEL_RESULT = "공식 처리 기록에서 접수 여부와 실제 해지 완료 여부를 구분해 확인하겠습니다."
_CANCEL_RESULT_ACTION = "공식 처리 기록에서 접수 상태와 최종 처리 결과를 구분하고 확인된 내용만 안내한다."


def _cancel_status(context: TelcoContext) -> ReplyPlan:
    service = context.service("cancel") or "해당 상품"
    stop = (
        "접수 전이면 해지 절차를 중단하고, 이미 접수된 건은 취소 가능 여부를 확인해 "
        "가능할 때 담당자에게 취소 요청을 전달하겠습니다."
        if context.work.cancellation_paused else ""
    )
    return ReplyPlan(
        "cancel_status",
        "기존 해지 신청의 접수 상태와 처리 결과 확인",
        f"{service}의 해지 신청은 {_CANCEL_RESULT} {stop}".strip(),
        (
            "이번 상담의 본인 확인 기록과 신청 내역 접근 권한을 확인한다.",
            _CANCEL_RESULT_ACTION,
            *(("접수 전에는 절차를 중단한다. 접수 후에는 취소 가능 여부를 확인하고 가능한 경우 담당자에게 취소 요청을 전달한다.",) if stop else ()),
        ),
        needs_review=True,
    )


def _continue_cancellation(context: TelcoContext, goal: str | None, question: str) -> ReplyPlan:
    work = context.work
    pending = [_TERM_LABELS[step] for step in TERMS if not work.done(step)]
    undisclosed = [
        _reported_contract(work.contract_parts) if step == "contract" else _TERM_LABELS[step]
        for step in TERMS if work.done(step) and step not in work.disclosed
    ]
    service_review = context.needs_service_review("cancel")
    service = context.service("cancel")
    subject = f"{service}에 대해 " if service else ""
    access, check_access = _cancel_access(context)
    prefix = f"{access}{subject}"
    anchor = _cancel_schedule(context)
    basis = f"말씀하신 {anchor} 기준으로" if anchor else "해지 희망일 기준으로"
    if goal == "compare":
        missing_date = "" if work.done("contract") else "약정 종료일을 먼저 확인하고 "
        return ReplyPlan(
            "cancel_compare_remaining",
            "기존 조건과 다른 해지 희망일의 조건 비교",
            f"{prefix}{missing_date}확인한 조건은 기록에서 가져오고, 약정 만료 전후 등 비교할 날짜에 "
            f"빠진 반환금과 면제 조건만 추가로 살펴보겠습니다. {_CANCEL_CONSENT}",
            (
                check_access,
                f"{missing_date}기존 조회 기록의 상품과 기준일을 확인하고 다른 날짜에 필요한 항목만 조회한다.",
                "날짜별 금액과 근거를 비교해 안내한다.",
                _CANCEL_CONSENT_ACTION,
            ),
            needs_review=service_review,
        )
    remaining_period = work.contract_parts == {"expiry"} and "remaining" not in work.disclosed_contract_parts
    # A registration decision depends on consent. A missing duration still matters
    # for a quote, but is not a reason to restart the lookup when consent is absent.
    registration = goal == "proceed" or _REGISTRATION_REQUEST.search(question)
    if work.done("disclosure") and (registration or work.done("consent")):
        if not work.done("consent"):
            return _cancel_hold(service_review)
        remaining_period = False
    if pending or undisclosed or remaining_period:
        parts = []
        actions = [check_access, "이미 확인한 항목의 상품과 기준일을 기록에서 확인한다."]
        if undisclosed:
            remaining = ", ".join(undisclosed)
            parts.append(f"앞서 조회한 {remaining} 항목은 기록에서 확인해 설명드리겠습니다.")
            actions.append(f"조회 기록에서 아직 안내하지 않은 {remaining}의 내용과 근거를 찾아 고객에게 안내한다.")
        if remaining_period:
            parts.append(f"{basis} 약정 종료일과 대조해 남은 기간을 확인하겠습니다.")
            actions.append("기존 약정 종료일과 요청한 기준일을 대조해 남은 기간을 확인한다.")
        if pending:
            remaining = ", ".join(pending)
            date_hint = f"{basis} " if anchor and not remaining_period else ""
            parts.append(f"{date_hint}아직 확인하지 않은 {remaining} 항목만 살펴보겠습니다.")
            actions.append(f"{basis} 남은 항목만 조회한다. {remaining}")
        actions.append("확인한 금액과 근거를 안내하고 별도 동의 전에는 접수하지 않는다.")
        return ReplyPlan(
            "cancel_remaining_conditions" if pending or remaining_period else "cancel_explain_record",
            "조회한 항목은 설명하고 미확인 조건만 조회",
            f"{prefix}{' '.join(parts)} {_CANCEL_CONSENT}",
            tuple(actions),
            needs_review=service_review,
        )
    if context.lookup_only or ("consent" in work.reports and not work.done("consent")):
        return _cancel_hold(service_review)
    return ReplyPlan(
        "cancel_after_disclosure",
        "조건 안내 뒤 별도 동의와 실제 접수 결과 확인",
        f"{prefix}안내한 조건과 별도 동의 기록을 대조하겠습니다. 동의가 확인되기 전에는 해지 접수를 보류합니다. "
        f"{_CANCEL_RESULT} 반환금과 면제 여부는 안내한 근거에 따라 말씀드리겠습니다.",
        (
            check_access,
            "안내한 금액과 근거, 그 이후의 별도 동의 기록을 확인한다.",
            "기존 신청이 없고 별도 동의가 확인된 경우에만 해지 권한이 있는 담당자가 공식 절차를 진행한다.",
            _CANCEL_RESULT_ACTION,
            "반환금의 자동 면제를 전제하지 않고 상담 화면에 나온 금액과 근거만 안내한다.",
        ),
        needs_review=True,
    )


def _cancel_hold(needs_review: bool) -> ReplyPlan:
    return ReplyPlan(
        "cancel_hold",
        "안내한 조건을 유지하고 해지 접수는 보류",
        "안내드린 조건에 대한 별도 동의가 확인될 때까지 새 해지 접수는 보류하겠습니다. "
        f"기존 신청이 있다면 {_CANCEL_RESULT}",
        ("안내한 금액과 근거를 기록하고 고객의 별도 동의 전까지 해지 접수를 보류한다.", _CANCEL_RESULT_ACTION),
        needs_review=needs_review,
    )


def _cancel_registration(context: TelcoContext) -> ReplyPlan:
    service = context.service("cancel") or "해당 상품"
    anchor = _cancel_schedule(context)
    date_hint = f"말씀하신 {anchor} 기준으로 " if anchor else ""
    access, check_access = _cancel_access(context)
    return ReplyPlan(
        "cancel_registration_review",
        "해지 신청의 접수 상태와 별도 동의 기록 확인",
        f"{access}{service}의 해지 신청은 {_CANCEL_RESULT} "
        "이 상담 도구에서는 직접 해지를 등록하거나 처리 상태를 바꿀 수 없습니다. "
        f"접수 전이라면 {date_hint}약정 기간과 할인 반환금, 면제 조건의 안내 기록과 "
        "그 이후의 별도 동의 기록을 확인하겠습니다.",
        (
            check_access,
            _CANCEL_RESULT_ACTION,
            f"이미 접수된 신청은 중복 등록하지 않는다. 미접수 시 {service}의 적용 정책과 해지 희망일을 확인한다.",
            "기존 안내 기록과 대조해 빠진 조건과 금액의 근거만 보완하고 안내 후 별도 동의가 확인될 때까지 접수를 보류한다.",
            "별도 동의가 확인되면 권한이 있는 담당자가 공식 절차를 검토한다.",
        ),
        needs_review=True,
    )


def _cancel_plans(
    context: TelcoContext, question: str, goal: str | None, *, scope_unconfirmed: bool = False
) -> tuple[ReplyPlan, ...]:
    if _CANCEL_STATUS.search(question):
        return (_cancel_status(context),)
    if goal == "explain":
        return (_cancel_explanation(context, context.request_text or question),)
    if context.work.has_conditions and re.search(r"메모|기록|상담\s*일지|인계", question):
        return (_cancel_record(context),)
    if re.search(
        r"(?:해지|결정|신청|날짜|접수).{0,18}(?:나중에|그때|미뤄|미루|그\s*자리에서).{0,16}(?:정할|정해|결정|해도|될까요)"
        r"|(?:그\s*자리에서|즉시|바로).{0,12}(?:결정|정해야)"
        r"|(?:문자|메시지)(?:로|를|을)?\s*(?:받아\s*보|보내\s*주|받고\s*나서|받을\s*수)", question,
    ) and not re.search(r"(?:조회|확인)(?:해\s*주|만|부터|까지만)", question):
        return (_cancel_decision(context, question),)
    if context.work.cancellation_paused:
        service = context.service("cancel") or "해당 상품"
        return (ReplyPlan(
            "cancel_paused",
            "해지 중단 또는 철회 요청",
            f"{service}의 해지 요청은 보류하겠습니다. 아직 접수 전이면 절차를 중단하고 "
            "이미 접수된 건이 있는지는 담당 시스템에서 확인하겠습니다.",
            (
                "해지 신청 의사 철회를 기록하고 미접수 절차를 중단한다.",
                "접수된 신청이 있으면 담당자에게 취소 가능 여부를 확인한다.",
            ),
            needs_review=True,
        ),)

    if context.hypothetical_quote and not context.work.has_conditions:
        service = context.service("cancel") or "해당 상품"
        access, check_access = _cancel_access(context)
        day = context.hypothetical_quote
        return (ReplyPlan(
            "cancel_historical_quote",
            "상품 변경일 기준으로 해지 조건을 조회할 수 있는지 확인",
            f"{access}{service}의 상품 변경일인 {day}을 기준으로 당시 해지 조건을 조회할 수 있는지 확인하겠습니다. "
            "조회가 가능하면 그날의 약정 잔여 기간, 할인 반환금과 면제 조건을 근거와 함께 안내하겠습니다.",
            (
                check_access,
                f"{service}의 {day} 기준 과거 약정과 금액의 조회 가능 여부를 확인한다.",
                "해지 조건을 비교하기 위한 요청으로 기록하고 실제 접수는 보류한다.",
            ),
            needs_review=True,
        ),)

    # Registration questions concern the official record even when the product
    # needs review. The request itself never supplies a missing prerequisite.
    if goal == "proceed" and _LOOKUP.search(question) and not context.work.done("consent"):
        # Quoted instructions can restrict the scope but never supply consent.
        return (ReplyPlan(
            "cancel_inquiry_only",
            "조건 안내와 실제 접수 구분",
            f"지금 말씀하신 범위는 해지 조건 문의로 기록해 주세요. {_CANCEL_CONSENT}",
            ("조건 문의와 실제 신청을 구분해 기록하고 별도 동의 전에는 접수를 보류한다.",),
            needs_review=True,
        ),)
    if not context.lookup_only and goal != "compare" and (
        goal == "proceed" or _REGISTRATION_REQUEST.search(question) or _PROCEED.search(question)
    ):
        if context.work.done("disclosure"):
            return (_continue_cancellation(context, "proceed", question),)
        return (_cancel_registration(context),)
    if scope_unconfirmed or context.needs_service_review("cancel"):
        return (_service_review(context, "cancel", goal, question),)
    if context.work.has_conditions and goal != "explain":
        return (_continue_cancellation(context, goal, question),)
    anchor = _cancel_schedule(context)
    schedule = (
        f"말씀하신 {anchor} 일정에 맞춰 실제 해지 희망일을 확인하겠습니다. "
        if anchor
        else ""
    )
    scope = "요청하신 조건만 조회하겠습니다. " if context.lookup_only else ""
    scope_action = f"말씀하신 {anchor} 일정과 실제 해지 희망일" if anchor else "해지 희망일"
    access, check_access = _cancel_access(context)
    if not access and re.search(
        r"인증\s*문자|본인\s*(?:확인|인증).{0,16}(?:됐는지|끝났는지|여부|불확실|모르|아직|안\s*됐)",
        question,
    ):
        access = "이번 상담의 본인 확인 기록과 조회 권한을 확인한 뒤 "
        check_access = "인증 문자 수신 여부와 구분해 이번 상담의 본인 확인 기록과 조회 권한을 확인한다."
    if access:
        scope = f"{access}요청하신 범위를 살펴보겠습니다. " + scope
    lookup = ReplyPlan(
        "cancel_lookup",
        "약정 종료일, 할인 반환금과 면제 조건 조회",
        f"{scope}{schedule}공식 조회 화면에서 약정 종료일과 남은 기간을 확인하고, 해지 희망일 기준으로 "
        f"적용되는 할인 반환금과 면제 조건을 조회하겠습니다. {_CANCEL_CONSENT}",
        (
            *((check_access,) if access else ()),
            f"조회 권한과 {scope_action}, 요청한 상품의 약정 시작일과 종료일을 확인한다.",
            "해지 희망일 기준의 할인 반환금과 면제 조건을 조회하고 확인된 금액과 근거를 안내한다.",
            _CANCEL_CONSENT_ACTION,
        ),
    )
    compare = ReplyPlan(
        "cancel_compare_dates",
        "오늘과 해지 희망일 등 요청 날짜 또는 약정 종료일 전후의 조건 비교",
        f"{scope}{schedule}약정 종료일을 확인한 뒤 오늘과 해지 희망일, "
        "또는 약정 종료일 전후 등 비교할 날짜를 정하겠습니다. 날짜별 할인 반환금과 "
        f"면제 조건을 확인할 수 있으면 조회된 금액과 근거를 비교해 드리겠습니다. {_CANCEL_CONSENT}",
        (
            *((check_access,) if access else ()),
            f"{scope_action}, 약정 종료일과 고객이 비교할 날짜를 확인한다.",
            "날짜별 할인 반환금과 면제 조건을 확인할 수 있는 경우 조회된 근거를 비교한다.",
            _CANCEL_CONSENT_ACTION,
        ),
    )
    if goal in {"lookup", "schedule"}:
        if asks_for_exemption_evidence(question):
            return (ReplyPlan(
                "cancel_policy_review",
                "신청 사유별 면제 기준 확인",
                "해당 사유의 면제 기준이 불분명하면 담당 부서에 적용 요건과 필요한 증빙을 확인하겠습니다. "
                f"{_CANCEL_CONSENT}",
                ("담당 부서에 해당 상품의 면제 사유, 기준과 필요 증빙을 확인한다.", _CANCEL_CONSENT_ACTION),
                needs_review=True,
            ),)
        if re.search(r"(?:면제|반환금|위약금).{0,14}(?:맞|없|확정|그냥|무조건|자동|될|돼|보장|해당|조건|사유)", question):
            return (ReplyPlan(
                "cancel_eligibility",
                "개별 약정의 반환금과 면제 가능 여부 확인",
                "현재 말씀만으로 면제나 반환금 액수를 확정할 근거가 없습니다. " + lookup.say
                + " 해당 사유의 적용 기준이 문서에 없으면 담당 부서에 확인할 때까지 판단을 보류하겠습니다.",
                (*lookup.next_actions, "면제 기준이 불명확하면 담당 부서에 적용 사유와 증빙 요건을 확인한다."),
            ),)
        return (lookup,)
    if goal == "compare":
        return (compare,)
    if context.cancel_date or _CANCEL_COMPARISON.search(question):
        return compare, lookup
    return lookup, compare


def _cancel_record(context: TelcoContext) -> ReplyPlan:
    work = context.work
    checked = ", ".join(
        _reported_contract(work.contract_parts) if step == "contract" else _TERM_LABELS[step]
        for step in TERMS if work.done(step)
    )
    disclosed = ", ".join(
        _reported_contract(work.disclosed_contract_parts) if step == "contract" else _TERM_LABELS[step]
        for step in TERMS if step in work.disclosed
    )
    text = "상담 메모에 상품과 기준일, 확인한 조건과 고객에게 설명한 내용을 구분해 적어 주세요. "
    if checked:
        text += f"조회했다고 말씀하신 항목은 {checked}입니다. "
    if disclosed:
        text += f"안내했다고 말씀하신 항목은 {disclosed}입니다. "
    return ReplyPlan(
        "cancel_record",
        "해지 조건 조회 및 고객 안내 내역 기록",
        f"{text}확인하지 않은 항목과 고객의 결정 여부도 남겨 주세요. {_CANCEL_CONSENT}",
        (
            "실제 조회 기록의 기준일, 금액, 근거와 고객에게 안내한 범위를 구분해 기록한다.",
            "고객의 의사와 별도 동의 여부를 기록하고 동의 전에는 접수를 보류한다.",
        ),
        needs_review=context.needs_service_review("cancel"),
    )


def _cancel_decision(context: TelcoContext, question: str) -> ReplyPlan:
    delivery = ""
    if re.search(r"문자|메시지", question):
        delivery = "문자로 보낼 수 있는 항목과 발송 권한은 공식 안내에서 먼저 확인하겠습니다. "
    return ReplyPlan(
        "cancel_decision",
        "해지 여부를 나중에 정하고 조건을 다시 확인하는 절차",
        "조건을 검토하신 뒤 해지 여부와 희망일을 정하셔도 됩니다. "
        f"{delivery}희망일이 바뀌면 그 날짜에 적용되는 금액과 면제 조건을 확인해 안내하겠습니다. {_CANCEL_CONSENT}",
        ("고객이 결정할 때까지 접수를 보류하고 달라진 기준일에 필요한 조건만 확인한다.",),
        needs_review=bool(delivery) or context.needs_service_review("cancel"),
    )


def _cancel_explanation(context: TelcoContext, question: str) -> ReplyPlan:
    if "waiver" in condition_fields(question, "cancel"):
        return ReplyPlan(
            "cancel_waiver_policy",
            "면제 규정과 개별 적용 여부 구분",
            "면제 조건은 할인 반환금을 내지 않아도 되는지 판단하는 기준입니다. "
            "상품별 면제 조건을 확인하기 전에는 특정 사유만으로 면제를 확정할 수 없습니다. "
            "공식 기준에 명시되지 않은 경우 담당 부서에서 요건과 필요한 증빙을 확인해야 합니다.",
            ("상품별 면제 조건과 증빙 요건을 확인한다. 근거가 없으면 판단을 보류하고 담당 부서에 문의한다.",),
            needs_review=True,
        )
    return ReplyPlan(
        "cancel_explain",
        "개별 계약의 금액을 조회하지 않고 해지 관련 용어를 설명",
        "계약 기간과 할인 약정 기간은 상품에 따라 다를 수 있습니다. 약정 종료일은 약정 기간이 끝나는 날입니다. "
        "약정 중 해지할 때 그동안 받은 할인 중 돌려줘야 할 금액을 할인 반환금이라고 합니다. "
        "면제 조건은 이 반환금을 내지 않아도 되는지 판단하는 기준입니다. "
        "단말기 할부금은 기기값 중 남은 할부 금액입니다. "
        f"{_CANCEL_CONSENT}",
        ("고객이 물은 용어의 뜻을 설명하고 개별 금액 안내는 고객이 요청할 때까지 보류한다.",),
        needs_review=context.needs_service_review("cancel"),
    )


_OUTAGE_CAPTURE = "증상이 생긴 시각이나 시간대, 통화·문자·데이터 중 영향을 받은 기능, 문제가 생긴 단말"
_OUTAGE_CAPTURE_ACTION = "이미 전달받은 증상 정보를 기록하고 시각, 장소, 기능, 단말 중 빠진 항목을 확인한다."
_RESET_REFERENCE = "초기화 전에는 기종별 제조사 공식 안내에서 초기화되는 항목과 진행 방법을 확인해 주세요."
_RESET_REFERENCE_ACTION = "초기화 전에 사용 중인 단말의 제조사 공식 안내로 기종별 영향과 진행 방법을 확인한다."


def _outage_plans(
    context: TelcoContext, question: str, goal: str | None
) -> tuple[ReplyPlan, ...]:
    site = context.site
    place = f"말씀하신 {site}" if site else "말씀하신 지역"
    if context.work.done("notice"):
        region_say = f"지역 장애나 공지에 관해 앞서 확인한 내용과 {place}에서 나타난 증상을 함께 살펴보겠습니다."
        region_action = f"지역 장애나 공지에 관해 확인한 내용과 {place}의 증상을 함께 기록한다."
        capture = f"확인에 필요한 정보는 {_OUTAGE_CAPTURE}입니다."
    elif context.outage_location or site:
        region_say = f"{place}에 해당하는 공개 장애 공지를 통신사 공식 안내에서 확인하겠습니다."
        region_action = f"고객이 알려주신 {site or '지역'}의 공개 장애 공지를 조회한다."
        capture = f"확인에 필요한 정보는 {_OUTAGE_CAPTURE}입니다."
    else:
        region_say = "증상이 생긴 지역을 알려주시면 해당 지역의 공개 장애 공지를 확인하겠습니다."
        region_action = "증상이 발생한 장소를 확인하고 해당 지역의 공개 장애 공지를 조회한다."
        capture = f"확인에 필요한 정보는 증상이 생긴 장소, {_OUTAGE_CAPTURE}입니다."
    if goal == "status":
        return (_outage_status(region_say, region_action, question),)
    if goal == "recurrence" or (context.outage_resolved is True and goal in {None, "next"}):
        return (_outage_recurrence(context, region_action),)
    if goal == "details":
        if context.outage.multiple_devices:
            capture = "본인 단말과 다른 단말의 증상, 발생 시각과 각 단말에서 이미 시도한 조치 및 결과를 구분해 기록해 주세요."
        return (ReplyPlan(
            "outage_capture_symptoms",
            "장애 공지와 추가 진단을 위해 필요한 증상 정보 안내",
            f"{region_say} {capture}",
            (_OUTAGE_CAPTURE_ACTION, "단말별로 시도한 조치와 결과를 구분해 기록한다.", region_action),
        ),)
    if context.outage_resolved is True and goal == "settings":
        return (ReplyPlan(
            "outage_settings_reference",
            "회복이 보고된 단말의 네트워크 설정 초기화 영향 문의",
            "연결이 돌아왔다고 말씀해 주셨군요. 네트워크 설정 초기화의 영향은 사용 중인 단말의 제조사 공식 안내에서 기종별로 확인해 주세요.",
            (_RESET_REFERENCE_ACTION,),
        ),)

    progress = context.outage
    if progress.multiple_devices:
        devices = tuple((slot, progress.label(slot)) for slot in ("self", "other"))
    else:
        device = progress.active_device or "self"
        devices = ((device, progress.label(device) if progress.device_roles else "단말"),)
    recap = goal == "recap"
    if recap:
        facts = progress.facts()
        if context.work.done("notice"):
            facts.insert(0, "지역 장애 또는 공지 확인 완료 보고")
        records = ", ".join(facts) if facts else "보고된 점검 내역을 확인해 주세요"
        if not re.search(r"다음|남은|이어서|지금|또\s*뭘|뭘\s*더", question):
            return (ReplyPlan(
                "outage_recap",
                "고객이 보고한 점검 대상과 조치 내역",
                f"말씀하신 점검 내역은 다음과 같습니다. {records}.",
                ("보고한 단말별 점검 내역과 증상만 인계 메모에 남긴다.",),
            ),)
        region_say = f"말씀하신 점검 내역은 {records}입니다. {region_say}"
        goal = "next"
    selected = progress.requested_device
    if re.search(r"(?:부터|만|먼저).{0,12}(?:할|해|알려|볼|확인)", question):
        selected = progress.active_device
    if progress.multiple_devices and selected:
        devices = tuple(row for row in devices if row[0] == selected)
    device_guidance = [
        _outage_device_guidance(
            label,
            progress.device_result(device, "restart"),
            progress.device_result(device, "network_settings"),
        )
        for device, label in devices
        if not progress.recovered(device)
    ]
    if not device_guidance:
        return (_outage_recurrence(context, region_action),)
    pending_settings = any(
        progress.device_result(device, "restart") is True
        and progress.device_result(device, "network_settings") is not True
        for device, _ in devices
        if not progress.recovered(device)
    )
    actions = (
        region_action,
        *(action for _, pending in device_guidance for action in pending),
        *((_RESET_REFERENCE_ACTION,) if pending_settings else ()),
    )
    instructions = " ".join(say for say, _ in device_guidance)
    if not recap and re.search(r"(?:재부팅|껐다\s*켜).{0,12}(?:했었|했는지|했나요|했죠)", question):
        verified = [label for device, label in devices if progress.device_result(device, "restart") is True]
        if verified:
            instructions = f"{', '.join(verified)}의 재부팅은 하셨다고 말씀하셨습니다. {instructions}"
    recovered = [label for device, label in devices if progress.recovered(device)]
    if recovered:
        instructions = (
            f"{', '.join(recovered)}의 연결은 돌아왔다고 말씀하셨습니다. "
            f"지금은 증상이 남은 단말만 살펴보겠습니다. {instructions}"
        )
    reset_reference = f" {_RESET_REFERENCE}" if pending_settings else ""
    if goal == "next" and "이관" not in instructions and re.search(r"어디|연락|이관|전담", question):
        instructions += " 기본 점검 뒤에도 증상이 이어지면 장애 전담 부서로 이관을 요청해 주세요."
    diagnose = ReplyPlan(
        "outage_device_triage",
        "발생 지역 공지와 단말별로 남은 점검 또는 이관 조건 안내",
        f"{region_say} {instructions}{reset_reference}",
        actions,
    )
    if goal == "next" and not _DATA_USAGE.search(question):
        return (diagnose,)
    if goal == "settings":
        reference = (
            "저장된 와이파이나 블루투스 연결 정보는 기종에 따라 지워질 수 있습니다. "
            "이 경우 다시 연결해야 할 수 있습니다. 모든 정보가 지워진다고 단정할 근거는 없습니다. "
            "초기화 전에 제조사의 공식 안내에서 기종별 와이파이와 블루투스 설정에 미치는 영향을 확인해 주세요. "
            if not pending_settings or re.search(r"지워|삭제|사라|영향|없어|없애|비밀번호|연결\s*정보", question)
            else ""
        )
        return (ReplyPlan(
            "outage_settings_reference",
            "단말별로 남은 조치와 네트워크 설정 초기화 전 확인 방법 안내",
            f"{reference}{diagnose.say}" + (
                " 재부팅 후에도 증상이 남으면 네트워크 설정 상태를 확인해 주세요."
                if not pending_settings and not progress.all_done("network_settings") else ""
            ),
            actions if pending_settings else (*actions, _RESET_REFERENCE_ACTION),
        ),)
    observe = ReplyPlan(
        "outage_capture_symptoms",
        "간헐 증상이나 단말 비교에 필요한 발생 정보 요청",
        f"{capture} {instructions}{reset_reference}",
        (_OUTAGE_CAPTURE_ACTION, *actions),
    )
    if _DATA_USAGE.search(question):
        return (
            ReplyPlan(
                "outage_separate_usage",
                "통신 장애 여부와 데이터 사용량 또는 초과 조건을 함께 확인",
                f"{region_say} 데이터 사용량과 한도는 가입 상품과 이용 기간을 확인한 뒤 별도로 살펴보겠습니다. "
                f"{instructions}{reset_reference}",
                (
                    *actions,
                    "가입 상품, 이용 기간, 데이터 한도와 초과 시 조건을 확인한다.",
                    _account_access(context)[1],
                ),
            ),
            diagnose,
        )
    if _OUTAGE_DETAILS.search(question):
        return observe, diagnose
    return diagnose, observe


def _outage_device_guidance(
    device: str, restart: bool | None, settings: bool | None
) -> tuple[str, tuple[str, ...]]:
    escalation = f"{device}에 증상이 지속되고 기본 점검이 끝났으면 장애 전담 부서 이관을 검토한다."
    if restart is not True:
        condition = "아직 재부팅하지 않았다면 " if restart is None else ""
        return f"{device}은 {condition}먼저 재부팅하고 증상이 이어지는지 확인해 주세요.", (
            f"{device}의 재부팅이 남아 있으면 안내하고 증상이 이어지는지 확인한다.",
            escalation,
        )
    if settings is not True:
        condition = f"{device}의 네트워크 설정 점검 여부를 알려주세요. " if settings is None else ""
        return (
            f"{condition}{device}에서 증상이 계속되고 점검이 남아 있다면 ‘네트워크 설정 초기화’ 항목을 확인해 주세요.",
            (f"{device}에 증상이 계속되고 네트워크 설정 점검이 남아 있으면 초기화 항목을 안내한다.", escalation),
        )
    return f"{device}에 증상이 계속되면 장애 전담 부서 이관 대상입니다.", (escalation,)


def _outage_recurrence(context: TelcoContext, region_action: str) -> ReplyPlan:
    location = "" if context.outage_location or context.outage_site else "장소와 "
    notice = "앞서 확인한 지역 장애 정보와 증상을 함께 살펴보겠습니다." if context.work.done("notice") else "그 지역에 올라온 장애 공지를 먼저 확인하겠습니다."
    if (context.outage_resolved is True or context.outage.recovered("self")) and not context.outage.all_done("network_settings"):
        return ReplyPlan(
            "outage_reported_recovery",
            "연결 회복 보고를 반영하고 증상이 다시 나타날 때 확인할 정보 안내",
            "연결이 돌아왔다고 말씀해 주셨군요. 같은 증상이 다시 나타나면 "
            f"{location}발생 시각, 영향을 받은 기능과 단말을 장애 상담에 알려주세요. "
            f"{notice}",
            (
                f"증상이 재발하면 고객이 알려주신 지역과 증상 정보를 활용한다. {_OUTAGE_CAPTURE_ACTION}",
                f"재발 시 {region_action}",
            ),
        )
    escalation = "기본 점검을 마친 단말의 증상이 이어지면 장애 전담 부서 이관을 검토한다."
    return ReplyPlan(
        "outage_recurrence",
        "증상이 다시 나타나거나 계속될 때 연락할 곳과 이관 조건 안내",
        f"같은 증상이 반복되거나 계속되면 {location}발생 시각, 영향을 받은 기능과 단말을 장애 상담에 알려주세요. "
        f"{notice} 기본 점검을 마친 단말에서 증상이 이어지면 장애 전담 부서 이관을 검토하겠습니다.",
        (
            _OUTAGE_CAPTURE_ACTION,
            region_action,
            escalation,
        ),
    )


def _outage_status(region_say: str, region_action: str, question: str) -> ReplyPlan:
    assignment = "와 기사 배정 여부" if "배정" in question else ""
    return ReplyPlan(
        "outage_verify_status",
        "장애 접수 또는 이관 상태를 공식 시스템에서 확인하는 요청",
        f"{region_say} 이 상담에서는 실시간 접수 여부를 확정할 수 없습니다. "
        f"장애 접수와 전담 부서 이관 상태{assignment}는 담당 시스템에서 확인한 뒤 안내하겠습니다.",
        (
            region_action,
            f"담당 시스템에서 해당 장애 건의 접수 여부와 장애 전담 부서 이관 상태{assignment}를 확인한다.",
        ),
        needs_review=True,
    )


def _service_review(
    context: TelcoContext, topic: str, goal: str | None, question: str
) -> ReplyPlan:
    service = context.service(topic) or "해당 상품"
    if topic == "cancel":
        if context.work.has_conditions:
            return _continue_cancellation(context, goal, question)
        access, check_access = _cancel_access(context)
        scope = "요청하신 조건 조회 범위에서 " if context.lookup_only else ""
        anchor = _cancel_schedule(context)
        schedule = (
            f"말씀하신 {anchor} 일정을 참고해 실제 해지 희망일을 확인하겠습니다. "
            if goal in {"lookup", "compare"} and anchor
            else ""
        )
        comparison = (
            "비교할 날짜별로 할인 반환금과 면제 조건을 조회할 수 있으면 비교해 드리겠습니다. "
            if goal == "compare"
            else ""
        )
        installation = ""
        if "인터넷" in service and re.search(
            r"이전\s*설치|(?:새|이사\s*(?:할|갈))\s*주소|설치(?:가|는|를)?\s*(?:안|불가|가능|못|할\s*수\s*없)"
            r"|이전\s*가능|제공\s*불가",
            question,
        ):
            installation = "새 주소의 설치 가능 여부와 이전 설치가 어려울 때 적용되는 면제 요건을 함께 확인하겠습니다. "
            if re.search(r"주소.{0,14}(?:알려|말씀|불러|드리|필요)", question):
                installation += "주소는 설치 가능 여부를 확인할 때 공식 조회 절차에 따라 알려주세요. "
        return ReplyPlan(
            "cancel_verify_service_scope",
            "해지 문의에서 실제 가입 상품의 약정과 조건 조회 범위 확인",
            f"{access}{service}에 적용되는 약정을 먼저 확인하겠습니다. {schedule}"
            f"{scope}약정 종료일과 할인 반환금, 면제 조건을 확인할 수 있는지 살펴보겠습니다. "
            f"{installation}{comparison}{_CANCEL_CONSENT}",
            (
                check_access,
                f"{service}의 약정과 적용 정책을 확인한다.",
                "조회 요청 범위에서 해지 희망일, 약정 종료일, 할인 반환금과 면제 조건을 확인할 수 있는지 검토한다.",
                *(("이전 주소와 새 주소의 설치 가능 여부를 확인하고 해당 상품의 면제 기준을 검토한다.",) if installation else ()),
                _CANCEL_CONSENT_ACTION,
            ),
            needs_review=True,
        )
    if topic == "billing":
        period = _normalize_month(context.billing_period)
        bill = f"{period} 청구 항목" if period else "요청하신 청구 항목"
        access, check_access = _account_access(context)
        if context.billing_seen and goal in {"account", "access", None}:
            remaining = context.remaining_billing_items()
            if remaining:
                pending = ", ".join(remaining)
                return ReplyPlan(
                    "billing_service_remaining",
                    "해당 상품의 남은 청구 항목",
                    f"{access} {service}의 {bill} 중 남은 {pending}의 적용 내역을 확인하겠습니다.",
                    (check_access, f"기존 안내 내용을 참고해 {service}의 {pending} 내역만 확인한다."),
                    needs_review=True,
                )
        item = f" 중 {context.billed_item} 부과 여부" if context.billed_item else ""
        subject = f"{bill}{item}를" if item else f"{bill}을"
        if goal in {"explain", "compare_self"}:
            guide = _billing_plans(context, question, goal)[0]
            return ReplyPlan(
                "billing_review_guide",
                guide.purpose,
                f"{service} 청구서를 기준으로 안내드리겠습니다. {guide.say}",
                (*guide.next_actions, f"{service}의 항목별 적용 기준은 공식 안내에서 확인한다."),
                needs_review=True,
            )
        if goal in {"compare_account", "plan_change"}:
            basis = (
                "상품 변경의 실제 적용일과 청구서에 표시된 이용 기간을 대조하겠습니다. "
                if goal == "plan_change" else ""
            )
            scope = "상품별로 " if ", " in service else ""
            return ReplyPlan(
                "billing_service_comparison",
                "상품별 청구 기준과 비교 기간 확인",
                f"{access} {service}의 청구 기준을 확인하고 {bill}과 비교할 기간을 정하겠습니다. "
                f"{basis}{scope}청구서에 표시된 {context.billed_item or '기본료, 사용료, 할인'} 금액의 차이를 기간별로 대조하겠습니다.",
                (check_access, f"{basis}{service}의 청구 기간과 해당 항목의 금액을 기간별로 비교한다."),
                needs_review=True,
            )
        return ReplyPlan(
            "billing_verify_service_scope",
            "청구 문의에서 해당 상품의 정책과 요청 범위 확인",
            f"{access} {service}에 적용되는 청구 기준과 {subject} 확인하겠습니다. "
            "해당 상품의 청구서에 표시된 기본료, 사용료와 할인 내역을 순서대로 살펴보겠습니다.",
            (check_access, f"{service}의 청구 정책과 {subject} 확인할 수 있는지 검토한다."),
            needs_review=True,
        )
    affected = service.replace(", ", " 및 ")
    if goal == "status":
        location = f"말씀하신 {context.site}" if context.site else "해당 지역"
        ask = "" if context.site or context.outage_location else "증상이 생긴 지역을 알려주시면 "
        notice = f"{ask}{location}의 {affected} 장애 공지를 공식 안내에서 확인하겠습니다."
        action = f"발생 지역과 시간대에 해당하는 {affected} 장애 공지를 확인한다."
        if not re.search(r"공지|공고|게시", question) or re.search(r"접수|이관|배정|처리", question):
            if context.work.done("notice"):
                notice = f"앞서 확인하신 지역 장애 정보를 {affected} 문의에 참고하겠습니다."
                action = f"전달받은 지역 장애 정보를 {affected} 상담 기록과 대조한다."
            return _outage_status(notice, action, question)
        return ReplyPlan(
            "outage_service_notice",
            "상품과 지역에 해당하는 공개 장애 공지 확인",
            f"현재 공지 여부는 아직 확인되지 않았습니다. {notice}",
            (action,),
            needs_review=True,
        )
    if goal == "details":
        place = "" if context.site or context.outage_location else "발생 지역과 "
        return ReplyPlan(
            "outage_service_details",
            "해당 상품의 장애 신고에 필요한 증상과 기기 정보",
            "먼저 대략적인 발생 지역으로 확인하고, 더 좁은 위치가 필요한 경우에만 추가로 여쭙겠습니다. "
            f"{affected} 장애를 신고할 때는 {place}시간대, 문제가 생긴 기기 종류와 모델명, "
            "연결 방식과 구체적인 증상, 이미 해 본 조치와 결과 중 아직 기록하지 않은 내용만 알려주세요.",
            (f"{affected}의 기기별 증상과 점검 결과를 기록하고 빠진 정보만 확인한다.",),
            needs_review=True,
        )
    if goal == "settings":
        return ReplyPlan(
            "outage_service_settings",
            "연결 기기의 네트워크 설정 초기화 영향 확인",
            f"{affected}에 연결된 기기의 네트워크 설정을 초기화하면 기종과 운영체제에 따라 "
            f"저장된 와이파이 연결 정보가 지워져 다시 연결해야 할 수 있습니다. {_RESET_REFERENCE}",
            (_RESET_REFERENCE_ACTION,),
            needs_review=True,
        )
    if goal == "recap":
        facts = context.outage.facts()
        if context.work.done("notice"):
            facts.insert(0, "지역 장애 정보 확인 완료 보고")
        record = ", ".join(facts) if facts else "완료 여부를 확인할 수 있는 점검 기록이 아직 없습니다"
        return ReplyPlan(
            "outage_service_recap",
            "해당 상품에서 보고된 점검 내역 정리",
            f"{affected} 관련해서 말씀하신 내용을 정리하겠습니다. {record}.",
            ("고객이 보고한 조치와 결과만 기록하고 확인되지 않은 단계는 구분한다.",),
            needs_review=True,
        )
    if goal == "recurrence" or context.outage_resolved is True or context.outage.recovered("self"):
        shared = "두 서비스에서 동시에 발생했는지와 " if ", " in service else ""
        return ReplyPlan(
            "outage_service_recurrence",
            "장애 재발 시 기록할 정보와 문의할 곳",
            f"{affected}에 다시 문제가 생기면 {shared}발생 시각과 장소, 기기별 증상, "
            "이미 해 본 조치와 결과를 기록해 가입 통신사의 해당 상품 장애 상담 창구로 알려주세요.",
            (f"{affected}의 재발 시각, 증상과 조치 결과를 기록하고 공식 장애 상담 창구를 확인한다.",),
            needs_review=True,
        )
    if ", " in service:
        return ReplyPlan(
            "outage_shared_services",
            "두 서비스의 공통 장애 여부와 점검 범위 확인",
            f"{affected}에 문제가 생긴 시각과 장소를 확인하고 해당 지역의 장애 공지를 살펴보겠습니다. "
            "두 서비스에 연결된 장비와 각 증상을 구분해 담당 부서에 점검을 요청하겠습니다.",
            ("서비스별 증상과 공통으로 연결된 장비를 구분해 기록한다.", "해당 지역의 장애 공지와 점검 범위를 확인한다."),
            needs_review=True,
        )
    if "인터넷" in service:
        return ReplyPlan(
            "outage_fixed_line_review",
            "인터넷 연결 문제의 증상과 해당 상품의 공지 확인",
            f"{service}에서 다른 기기도 같은 증상인지, 모뎀 표시등과 유선 연결 상태는 어떤지 알려주세요. "
            "전달받은 정보로 해당 상품의 장애 공지와 점검 창구를 확인하겠습니다.",
            (
                "다른 기기의 연결 상태와 모뎀 표시등, 유선 연결 상태 등 보고된 증상을 기록한다.",
                f"{service}의 장애 공지와 공식 점검 창구를 확인한다.",
            ),
            needs_review=True,
        )
    return ReplyPlan(
        "outage_verify_service_scope",
        "통신 장애 문의에서 영향받은 실제 상품과 지역의 공지 확인",
        f"{service} 기준으로 안내할 수 있도록 가입 서비스와 증상이 생긴 장소를 확인하겠습니다. 해당 상품의 장애 공지도 함께 살펴보겠습니다.",
        (
            f"{service}의 가입 상품, 증상 발생 장소와 해당 상품의 공개 장애 공지를 확인한다.",
        ),
        needs_review=True,
    )


_REVIEW = ReplyPlan(
    "verify_workflow",
    "문의 대상과 처리 기준을 확인해야 하는 경우",
    "어떤 상품과 항목에 대한 문의인지 확인한 뒤 적용되는 기준을 안내하겠습니다.",
    ("고객이 문의한 상품과 요청 범위를 확인하고 적용 가능한 정책을 찾아 검토한다.",),
    needs_review=True,
)


def prior_topic_question(state: ConversationState) -> ConversationState | None:
    """Project a distinct earlier question onto its own topic and policy scope."""
    context = state.telco_context
    if (
        state.tenant_id != TENANT or not context or context.work.closed
        or context.previous_topic not in _WORKFLOW_BINDINGS
        or context.previous_topic == state.intent or not state.turns
    ):
        return None
    latest = state.turns[-1]
    if not latest.final or latest.channel != "customer" or BRIEF_REQUEST.search(latest.text):
        return None
    prior = context.previous_topic
    for topic, clause in topic_evidence_clauses(latest.text):
        if topic != prior or not clause.endswith(("?", "？")):
            continue
        if re.search(r"나중에|잠시\s*두고|보류|미루|그만|말고", clause):
            continue
        return state.model_copy(update={
            "intent": prior,
            "intent_candidates": {prior: 1.0},
            "turns": [latest.model_copy(update={"text": clause})],
            "telco_context": context.model_copy(update={"topic": prior}),
            "telco_reading": None,
        })
    return None


def combine_requests(
    plans: tuple[ReplyPlan, ...],
    previous: ConversationState,
    candidates: list[SearchCandidate],
) -> tuple[tuple[ReplyPlan, ...], list[SearchCandidate]]:
    """Answer the other question only under its own verified workflow."""
    if not _matches_workflow(previous.intent, previous.tenant_id, candidates):
        return plans, []
    previous_plans = build_reply_plans(previous, candidates)
    if not previous_plans:
        return plans, []
    first = previous_plans[0]
    combined = tuple(
        ReplyPlan(
            plan.id, plan.purpose,
            f"{first.say} {plan.say}",
            (*first.next_actions, *plan.next_actions),
            first.needs_review or plan.needs_review,
        )
        for plan in plans
    )
    return combined, candidates


def build_reply_plans(
    state: ConversationState,
    candidates: list[SearchCandidate],
    *,
    scope_unconfirmed: bool = False,
) -> tuple[ReplyPlan, ...] | None:
    """Return valid replies in fallback order for the managed demo tenant."""
    if state.tenant_id != TENANT:
        return None
    context = state.telco_context
    topic = state.intent
    if context is None or context.topic != topic or topic not in _WORKFLOW_BINDINGS:
        return (_REVIEW,)
    reading = state.telco_reading
    if reading is not None and reading.topic != topic:
        return (_REVIEW,)
    goal = reading.goal if reading is not None else None
    if context.work.closed:
        return (ReplyPlan(
            "contact_closed",
            "종료된 상담의 기록 정리",
            "통화가 끝났다면 말씀하신 내용은 상담 기록에 정리해 주세요.",
            ("해당 통화에서 보고한 결과와 종료 여부를 기록한다.",),
            needs_review=True,
        ),)
    question = next(
        (
            turn.text
            for turn in reversed(state.turns)
            if turn.channel == "customer" and turn.final
        ),
        "",
    )
    if reading is None:
        goal = resolve_goal(context, question, None)
    if (
        context.request_text and context.request_goal == goal and BRIEF_REQUEST.search(question)
        and goal not in {"account", "difference", "proceed", "schedule"}
    ):
        # A wording change does not erase the object of the last request.
        question = context.request_text
    if topic == "billing" and goal == "difference" and not context.reported.difference():
        return (ReplyPlan(
            "billing_clarify_difference",
            "비교할 금액과 기간 확인",
            "같은 항목의 두 금액을 정확히 구분하기 어렵습니다. "
            "비교할 두 기간과 각 금액을 원 단위 숫자로 알려 주세요.",
            ("각 금액의 기간과 항목을 대조하고 두 값이 명확할 때만 차액을 계산한다.",),
            needs_review=True,
        ),)
    if scope_unconfirmed or context.needs_service_review(topic):
        if topic == "cancel":
            return _cancel_plans(context, question, goal, scope_unconfirmed=True)
        if topic == "billing" and goal == "difference" and (summary := reported_summary(state)):
            return (ReplyPlan(
                "billing_service_difference",
                "고객이 직접 제공한 두 청구액의 차이",
                summary,
                ("고객이 제공한 금액끼리만 비교하고 실제 청구 내역과 구분한다.",),
                needs_review=True,
            ),)
        return (_service_review(context, topic, goal, question),)
    if not _matches_workflow(topic, state.tenant_id, candidates):
        return (_REVIEW,)
    summary = reported_summary(state)
    if summary:
        if topic == "cancel" and goal == "compare":
            comparison = _continue_cancellation(context, goal, question)
            return (ReplyPlan(
                "cancel_expiry_comparison",
                "고객이 알려준 약정 종료일과 해지일 비교",
                summary,
                comparison.next_actions,
                needs_review=comparison.needs_review,
            ),)
        return (ReplyPlan(
            "customer_report_summary",
            "고객이 직접 알려준 수치와 일정 정리",
            summary,
            ("고객이 말한 최신 값과 정정 내용을 대조해 상담 기록에 남긴다.",),
        ),)
    if topic == "billing":
        plans = _billing_plans(context, question, goal)
        if "cancel" in parallel_topics(question) and not BRIEF_REQUEST.search(question):
            # The other request has a different policy. Keep it as an open task
            # until that policy is retrieved for the next turn.
            return tuple(
                ReplyPlan(
                    plan.id, plan.purpose,
                    f"{plan.say} 함께 문의하신 해지 비용은 해당 계약의 조건을 따로 확인하겠습니다.",
                    (*plan.next_actions, "해지 비용 문의도 기록하고 해당 계약의 정책을 확인한다."),
                    plan.needs_review,
                )
                for plan in plans
            )
        return plans
    if topic == "cancel":
        return _cancel_plans(context, question, goal)
    return _outage_plans(context, question, goal)
