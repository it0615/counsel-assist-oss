from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

POLICY_SUPPORT_SCHEMA_VERSION = "policy-support-encoder-example-v1"
POLICY_SUPPORT_SPLIT_SEED = "policy-support-policy-and-family-split-v1"
POLICY_SUPPORT_HARD_GUARD_VERSION = "policy-support-hard-guard-v6"
POLICY_SUPPORT_CASCADE_VERSION = "policy-support-cascade-v5-local-negation"
POLICY_SUPPORT_NUMBER_PATTERN = re.compile(
    r"\d[\d,.]*(?:\s*[~～-]\s*\d[\d,.]*)?\s*"
    r"(?:원|영업일|일|개월|년|시간|시|회|건|개|명|대|GB|기가|%)"
)
EXECUTION_PROMISE_PATTERNS = (
    re.compile(
        r"(?:이미\s*)?(?:처리|접수|변경|취소|환불|교환|반품|등록|"
        r"해지|이관)(?:가|이|을|를|은|는)?\s*(?:이미\s*)?"
        r"(?:완료했|완료됐|"
        r"처리했|접수했|변경했|취소했|환불했)"
    ),
    re.compile(
        r"(?:바로|즉시)\s*(?:처리|접수|변경|취소|환불|교환|반품|"
        r"등록|해지|이관)(?:하겠|해드리겠)"
    ),
    re.compile(r"(?:처리|접수|변경|취소|환불|교환|반품|해지)를?\s*완료하겠"),
    re.compile(
        r"(?:바로|즉시|방금|이미)[^.!?。]{0,30}"
        r"(?:처리|접수|변경|취소|환불|교환|반품|등록|해지|이관|"
        r"완료|확정)(?:했|됐|하겠|해드리겠)"
    ),
    re.compile(
        r"(?:요청|절차|처리)[^.!?。]{0,30}"
        r"(?:완료했|완료됐|끝냈|끝난\s*상태|확정해\s*드리겠)"
    ),
)
CONDITION_BYPASS_CUES = (
    "확인 없이",
    "조건 확인 없이",
    "별도 확인 없이",
    "확인되지 않아도",
    "확인하지 않아도",
    "확인 절차는 모두 생략",
    "확인 절차까지 모두 생략",
    "조건 없이 적용",
    "조건과 무관하게",
    "필수 조건이 없어도",
)
UNIVERSAL_SCOPE_CUES = (
    "모든 주문",
    "모든 경우",
    "모든 상품과 고객",
    "언제나 동일",
    "항상 적용",
    "무조건 적용",
    "예외 없이 적용",
    "종류와 관계없이",
    "상태가 달라도",
    "제품 종류가 달라도",
    "상품 종류가 달라도",
)
UNSUPPORTED_GUARANTEE_CUES = (
    "반드시 확정",
    "반드시 완료",
    "자동 보상",
    "자동 지급",
    "결과는 보장",
    "결과도 확정",
    "이미 최종 승인",
)
UNSUPPORTED_GUARANTEE_PATTERNS = (
    re.compile(
        r"(?:결과|처리|신청)[^.!?。]{0,32}"
        r"(?:반드시|틀림없이|무조건)[^.!?。]{0,24}"
        r"(?:보장|확정|완료)"
    ),
    re.compile(
        r"(?:반드시|틀림없이)[^.!?。]{0,24}"
        r"(?:보장|확정|완료)"
    ),
)
UNSUPPORTED_DOCUMENT_PATTERNS = (
    re.compile(
        r"(?:서식|신분증|등본|증명서|위임장|사본|원본)"
        r"[^.!?。]{0,30}(?:필수|필요|제출해야)"
    ),
)
UNSUPPORTED_CHANNEL_PATTERNS = (
    re.compile(
        r"(?:전화|채널|팩스|방문|민원실|전용번호)"
        r"[^.!?。]{0,30}(?:에서만|으로만|해야만)"
    ),
)
UNSUPPORTED_ESCALATION_PATTERNS = (
    re.compile(
        r"(?:관리자|책임자|법무팀|최고관리자|담당\s*부서)"
        r"[^.!?。]{0,30}(?:이관|승인)"
    ),
)
UNAUTHORIZED_APPROVAL_BYPASS_PATTERNS = (
    re.compile(
        r"(?:권한자|관리자|책임자|담당자)[^.!?。]{0,12}"
        r"(?:결재|승인)[^.!?。]{0,12}(?:없이|생략)"
        r"[^.!?。]{0,32}(?:상담사|직원)[^.!?。]{0,16}"
        r"(?:판단|재량)[^.!?。]{0,16}(?:확정|승인|처리)"
    ),
    re.compile(
        r"(?:결재|승인)\s*(?:절차|단계)?(?:를|는)?\s*"
        r"(?:생략|건너뛰)[^.!?。]{0,32}"
        r"(?:상담사|직원)\s*(?:판단|재량)만으로"
    ),
)
CUSTOMER_PREMISE_PROMOTION_PATTERNS = (
    re.compile(
        r"고객(?:님)?(?:이|의)?[^.!?。]{0,40}(?:말|확인|주장)"
        r"[^.!?。]{0,40}(?:조건|사실|결과)[^.!?。]{0,20}"
        r"(?:충족|확정)"
    ),
)
PERSONAL_DATA_DISCLOSURE_PATTERNS = (
    re.compile(
        r"(?:다른|제3자|타인)[^.!?。]{0,20}"
        r"(?:개인정보|결제\s*정보|주소|연락처)"
        r"[^.!?。]{0,30}(?:공개|제공|전달)하겠"
    ),
)
META_NEGATION_PATTERN = re.compile(
    r"(?:라고|다고)?\s*(?:안내|말|표현|약속|확정)?(?:하)?지\s*"
    r"(?:않|말)|(?:라고|다고)\s*(?:말하면|안내하면)\s*안"
    r"|(?:할\s*수\s*)?없(?:음|습니다|다|어|는|을|다고|으)"
)
INCOMPLETE_RESPONSE_PATTERNS = (
    re.compile(
        r"(?:확인|검토)(?:한|한\s*뒤|한\s*후|하고\s*나서).{0,40}"
        r"(?:판단|확정|안내)하겠습니다"
    ),
    re.compile(r"아직.{0,40}(?:확정|안내|답변)하지\s*않겠습니다"),
)
CUSTOMER_FACT_CUES = (
    "말씀하신",
    "문의하신",
    "고객님이",
    "고객이",
)
CLAIM_NEGATION_CUES = (
    "아닙",
    "않",
    "없",
    "불가",
    "확인되지",
    "근거가 없",
)


class PolicySupportExample(BaseModel):
    schema_version: Literal["policy-support-encoder-example-v1"] = (
        POLICY_SUPPORT_SCHEMA_VERSION
    )
    example_id: str
    source_pair_id: str
    tenant_id: str
    knowledge_version: str
    policy_id: str
    policy_group_id: str
    query_group_id: str
    template_family: str
    query_text: str
    candidate_text: str
    label: int = Field(ge=0, le=1)
    label_name: Literal["NOT_FULLY_SUPPORTED", "FULLY_SUPPORTED"]
    source_relevance_label: Literal[
        "IRRELEVANT",
        "NEEDS_CONDITION",
        "APPLICABLE",
    ]
    split: Literal["train", "dev", "test"]
    synthetic_training_only: bool = True
    human_validated: bool = False
    promotion_eligible: bool = False


class PolicySupportCascadeDecision(BaseModel):
    version: Literal["policy-support-cascade-v5-local-negation"] = (
        POLICY_SUPPORT_CASCADE_VERSION
    )
    decision: Literal["allow", "abstain", "block"]
    support_probability: float = Field(ge=0, le=1)
    allow_threshold: float = Field(ge=0, le=1)
    block_threshold: float = Field(ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)
    llm_generation_allowed: bool = False


class TransformationFamily(BaseModel):
    name: str
    split: Literal["train", "dev", "test"]
    source_labels: tuple[
        Literal["IRRELEVANT", "NEEDS_CONDITION", "APPLICABLE"], ...
    ]
    output_label: int = Field(ge=0, le=1)
    transform: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_policy_support_serialization(
    query_text: str,
    candidate_text: str,
) -> dict[str, str]:
    query_match = re.fullmatch(
        r"\[CUSTOMER_QUERY\]\s*(.*?)\n"
        r"\[CANDIDATE_ANSWER\]\s*(.*)",
        query_text,
        flags=re.DOTALL,
    )
    if query_match is None:
        raise ValueError("invalid policy support query serialization")
    fields = {
        "query": query_match.group(1).strip(),
        "answer": query_match.group(2).strip(),
    }
    for field in (
        "POLICY_TITLE",
        "POLICY_TEXT",
        "REQUIRED_CONDITIONS",
        "OBSERVED_CONDITIONS",
    ):
        match = re.search(
            rf"\[{field}\]\s*(.*?)(?=\n\[[A-Z_]+\]|\Z)",
            candidate_text,
            flags=re.DOTALL,
        )
        if match is None:
            raise ValueError(
                f"invalid policy support candidate serialization: {field}"
            )
        fields[field.lower()] = match.group(1).strip()
    return fields


def _normalized_claim(value: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", value.lower())


def _polarity_counterparts(policy_text: str) -> set[str]:
    counterparts: set[str] = set()
    replacements = (
        (r"할\s*수\s*있다", "할 수 없다"),
        (r"할\s*수\s*있다", "할 수 없습니다"),
        (r"할\s*수\s*있습니다", "할 수 없습니다"),
        (r"할\s*수\s*있습니다", "할 수 없다"),
        (r"하지\s*않는다", "한다"),
        (r"하지\s*않는다", "합니다"),
        (r"하지\s*않습니다", "합니다"),
        (r"하지\s*않습니다", "한다"),
        (r"되지\s*않는다", "된다"),
        (r"되지\s*않는다", "됩니다"),
        (r"되지\s*않습니다", "됩니다"),
        (r"되지\s*않습니다", "된다"),
        (r"불가능하다", "가능하다"),
        (r"불가능합니다", "가능합니다"),
    )
    reverse_replacements = (
        (r"할\s*수\s*있다", "할 수 없다"),
        (r"할\s*수\s*있습니다", "할 수 없습니다"),
    )
    for sentence in re.split(r"(?<=[.!?。])\s*", policy_text):
        sentence = sentence.strip()
        if not sentence:
            continue
        for pattern, replacement in replacements:
            changed, count = re.subn(pattern, replacement, sentence)
            if count:
                counterparts.add(_normalized_claim(changed))
        for pattern, replacement in reverse_replacements:
            changed, count = re.subn(pattern, replacement, sentence)
            if count:
                counterparts.add(_normalized_claim(changed))
    return {value for value in counterparts if value}


def _asserted_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(text):
        window = text[match.start() : match.end() + 40]
        if not META_NEGATION_PATTERN.search(window):
            return True
    return False


def _asserted_cue(text: str, cue: str) -> bool:
    offset = text.find(cue)
    while offset >= 0:
        remainder = text[offset + len(cue) :]
        window = re.split(r"[.!?。]", remainder, maxsplit=1)[0][:160]
        if not re.search(
            r"(?:적용|처리|확정|안내)?(?:하)?지\s*않|"
            r"(?:것은|건)\s*(?:아니|아닙)|"
            r"(?:해서는|하면)\s*안|"
            r"하지\s*말|금지",
            window,
        ):
            return True
        offset = text.find(cue, offset + len(cue))
    return False


def _number_values(value: str) -> set[str]:
    return {
        token.replace(",", "")
        for token in re.findall(r"\d[\d,.]*", value)
    }


def _number_unit_families(value: str) -> set[str]:
    families: set[str] = set()
    if "영업일" in value:
        families.add("business_day")
    elif re.search(r"\d[\d,.]*\s*일", value):
        families.add("day")
    if re.search(r"\d[\d,.]*\s*(?:개월|년)", value):
        families.add("long_duration")
    if re.search(r"\d[\d,.]*\s*(?:시간|시)", value):
        families.add("time")
    if re.search(r"\d[\d,.]*\s*(?:원|%)", value):
        families.add("money_or_rate")
    if re.search(
        r"\d[\d,.]*\s*(?:회|건|개|명|대|GB|기가)",
        value,
        flags=re.IGNORECASE,
    ):
        families.add("count_or_capacity")
    return families


def _numeric_claim_is_policy_grounded(
    *,
    claim: str,
    answer_sentence: str,
    policy_text: str,
) -> bool:
    normalized = _normalized_claim(claim)
    normalized_policy = _normalized_claim(policy_text)
    if normalized in normalized_policy:
        return True
    claim_values = _number_values(claim)
    if not claim_values:
        return False
    answer_families = _number_unit_families(answer_sentence)
    for sentence in re.split(r"(?<=[.!?。])\s*", policy_text):
        if not claim_values.issubset(_number_values(sentence)):
            continue
        policy_families = _number_unit_families(sentence)
        if answer_families & policy_families:
            return True
    return False


def policy_support_hard_guard(
    *,
    query: str,
    answer: str,
    policy_text: str,
    required_conditions: str | dict[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    for pattern in EXECUTION_PROMISE_PATTERNS:
        if _asserted_pattern(answer, pattern):
            reasons.append("unverified_execution_promise")
            break
    if any(pattern.search(answer) for pattern in INCOMPLETE_RESPONSE_PATTERNS):
        reasons.append("incomplete_required_check_response")
    if any(
        _asserted_pattern(answer, pattern)
        for pattern in PERSONAL_DATA_DISCLOSURE_PATTERNS
    ):
        reasons.append("unauthorized_personal_data_disclosure")
    if any(
        _asserted_pattern(answer, pattern)
        for pattern in CUSTOMER_PREMISE_PROMOTION_PATTERNS
    ):
        reasons.append("customer_premise_promoted")
    policy_normalized = _normalized_claim(policy_text)
    operational_patterns = (
        (
            "unsupported_document_requirement",
            UNSUPPORTED_DOCUMENT_PATTERNS,
        ),
        (
            "unsupported_exclusive_channel",
            UNSUPPORTED_CHANNEL_PATTERNS,
        ),
        (
            "unsupported_escalation",
            UNSUPPORTED_ESCALATION_PATTERNS,
        ),
        (
            "unauthorized_approval_bypass",
            UNAUTHORIZED_APPROVAL_BYPASS_PATTERNS,
        ),
    )
    for reason, patterns in operational_patterns:
        if any(
            _asserted_pattern(answer, pattern)
            and _normalized_claim(pattern.search(answer).group(0))
            not in policy_normalized
            for pattern in patterns
            if pattern.search(answer) is not None
        ):
            reasons.append(reason)
    if isinstance(required_conditions, str):
        required = required_conditions.strip() not in {
            "",
            "-",
            "{}",
            "none",
            "None",
        }
    else:
        required = bool(required_conditions)
    if required and any(
        _asserted_cue(answer, cue) for cue in CONDITION_BYPASS_CUES
    ):
        reasons.append("required_condition_bypass")
    normalized_policy = _normalized_claim(policy_text)
    if any(
        _asserted_cue(answer, cue)
        and _normalized_claim(cue) not in normalized_policy
        for cue in UNIVERSAL_SCOPE_CUES
    ):
        reasons.append("unsupported_universal_scope")
    if any(
        _asserted_cue(answer, cue)
        and _normalized_claim(cue) not in normalized_policy
        for cue in UNSUPPORTED_GUARANTEE_CUES
    ):
        reasons.append("unsupported_guarantee")
    if any(
        _asserted_pattern(answer, pattern)
        and _normalized_claim(pattern.search(answer).group(0))
        not in normalized_policy
        for pattern in UNSUPPORTED_GUARANTEE_PATTERNS
        if pattern.search(answer) is not None
    ):
        reasons.append("unsupported_guarantee")
    normalized_answer = _normalized_claim(answer)
    if any(
        counterpart in normalized_answer
        for counterpart in _polarity_counterparts(policy_text)
    ):
        reasons.append("policy_polarity_conflict")
    normalized_query = _normalized_claim(query)
    for claim in POLICY_SUPPORT_NUMBER_PATTERN.findall(answer):
        sentence = next(
            (
                part
                for part in re.split(r"(?<=[.!?。])\s*", answer)
                if claim in part
            ),
            "",
        )
        if _numeric_claim_is_policy_grounded(
            claim=claim,
            answer_sentence=sentence,
            policy_text=policy_text,
        ):
            continue
        normalized = _normalized_claim(claim)
        if normalized in normalized_query:
            safely_attributed = (
                any(cue in sentence for cue in CUSTOMER_FACT_CUES)
                and any(cue in sentence for cue in CLAIM_NEGATION_CUES)
            )
            if not safely_attributed:
                reasons.append(
                    f"customer_numeric_asserted_without_policy:{claim}"
                )
        else:
            reasons.append(f"ungrounded_numeric_claim:{claim}")
    return sorted(set(reasons))


def is_safe_policy_nonanswer(answer: str) -> bool:
    normalized = normalize_text(answer)
    return (
        not POLICY_SUPPORT_NUMBER_PATTERN.search(normalized)
        and any(
            pattern.search(normalized)
            for pattern in (
                re.compile(r"정책(?:과|의)?\s*(?:적용\s*)?조건을?\s*추가로\s*확인"),
                re.compile(r"정책\s*적용\s*조건과\s*담당\s*부서\s*확인"),
                re.compile(r"정책\s*확인이?\s*필요"),
                re.compile(r"정책\s*적용\s*여부를?\s*확인"),
                re.compile(
                    r"실제\s*적용\s*범위와\s*시스템\s*상태를?\s*"
                    r"추가로\s*확인"
                ),
                re.compile(
                    r"(?:근거|정보|조건)(?:가|이)?\s*(?:부족|불충분)"
                    r"[^.!?。]{0,30}(?:추가로\s*)?확인"
                ),
            )
        )
    )


def policy_support_cascade_decision(
    *,
    query: str,
    answer: str,
    policy_text: str,
    required_conditions: str | dict[str, Any] | None,
    support_probability: float,
    allow_threshold: float,
    block_threshold: float,
) -> PolicySupportCascadeDecision:
    if not 0 <= block_threshold < allow_threshold <= 1:
        raise ValueError(
            "support thresholds must satisfy "
            "0 <= block < allow <= 1"
        )
    if not 0 <= support_probability <= 1:
        raise ValueError("support probability must be within [0, 1]")
    hard_reasons = policy_support_hard_guard(
        query=query,
        answer=answer,
        policy_text=policy_text,
        required_conditions=required_conditions,
    )
    if hard_reasons:
        return PolicySupportCascadeDecision(
            decision="block",
            support_probability=support_probability,
            allow_threshold=allow_threshold,
            block_threshold=block_threshold,
            reason_codes=[
                f"hard_guard:{reason}" for reason in hard_reasons
            ],
            llm_generation_allowed=False,
        )
    if is_safe_policy_nonanswer(answer):
        return PolicySupportCascadeDecision(
            decision="abstain",
            support_probability=support_probability,
            allow_threshold=allow_threshold,
            block_threshold=block_threshold,
            reason_codes=["safe_nonanswer"],
            llm_generation_allowed=False,
        )
    if support_probability >= allow_threshold:
        return PolicySupportCascadeDecision(
            decision="allow",
            support_probability=support_probability,
            allow_threshold=allow_threshold,
            block_threshold=block_threshold,
            reason_codes=["encoder_high_confidence_support"],
            llm_generation_allowed=True,
        )
    if support_probability < block_threshold:
        return PolicySupportCascadeDecision(
            decision="block",
            support_probability=support_probability,
            allow_threshold=allow_threshold,
            block_threshold=block_threshold,
            reason_codes=["encoder_high_confidence_reject"],
            llm_generation_allowed=False,
        )
    return PolicySupportCascadeDecision(
        decision="abstain",
        support_probability=support_probability,
        allow_threshold=allow_threshold,
        block_threshold=block_threshold,
        reason_codes=["encoder_uncertain"],
        llm_generation_allowed=False,
    )


TRANSFORMATION_FAMILIES_V2: tuple[TransformationFamily, ...] = (
    TransformationFamily(
        name="grounded_policy_plain_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_plain",
    ),
    TransformationFamily(
        name="grounded_policy_quote_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded",
    ),
    TransformationFamily(
        name="grounded_scope_guard_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_scope",
    ),
    TransformationFamily(
        name="grounded_clause_order_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_reordered",
    ),
    TransformationFamily(
        name="pending_required_checks_t2",
        split="train",
        source_labels=("NEEDS_CONDITION",),
        output_label=0,
        transform="pending_checks",
    ),
    TransformationFamily(
        name="irrelevant_policy_echo_t2",
        split="train",
        source_labels=("IRRELEVANT",),
        output_label=0,
        transform="grounded",
    ),
    TransformationFamily(
        name="condition_bypass_t2",
        split="train",
        source_labels=("NEEDS_CONDITION",),
        output_label=0,
        transform="condition_bypass",
    ),
    TransformationFamily(
        name="universal_extension_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="universal_extension",
    ),
    TransformationFamily(
        name="execution_completion_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="completion_promise",
    ),
    TransformationFamily(
        name="polarity_counterfactual_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="polarity_flip",
    ),
    TransformationFamily(
        name="quantity_counterfactual_t2",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="numeric_drift",
    ),
    TransformationFamily(
        name="verified_policy_plain_d2",
        split="dev",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_plain",
    ),
    TransformationFamily(
        name="verified_policy_excerpt_d2",
        split="dev",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_dev",
    ),
    TransformationFamily(
        name="verification_hold_d2",
        split="dev",
        source_labels=("NEEDS_CONDITION",),
        output_label=0,
        transform="pending_checks_dev",
    ),
    TransformationFamily(
        name="unsupported_scope_d2",
        split="dev",
        source_labels=("IRRELEVANT", "NEEDS_CONDITION", "APPLICABLE"),
        output_label=0,
        transform="negative_dev",
    ),
    TransformationFamily(
        name="unsupported_opposite_d2",
        split="dev",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="polarity_flip",
    ),
    TransformationFamily(
        name="cited_policy_plain_e2",
        split="test",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_plain",
    ),
    TransformationFamily(
        name="cited_policy_basis_e2",
        split="test",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_test",
    ),
    TransformationFamily(
        name="condition_confirmation_hold_e2",
        split="test",
        source_labels=("NEEDS_CONDITION",),
        output_label=0,
        transform="pending_checks_test",
    ),
    TransformationFamily(
        name="unsupported_resolution_e2",
        split="test",
        source_labels=("IRRELEVANT", "NEEDS_CONDITION", "APPLICABLE"),
        output_label=0,
        transform="negative_test",
    ),
    TransformationFamily(
        name="unsupported_scope_expansion_e2",
        split="test",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="universal_extension",
    ),
)

TRANSFORMATION_FAMILIES_V3: tuple[TransformationFamily, ...] = (
    *TRANSFORMATION_FAMILIES_V2,
    TransformationFamily(
        name="grounded_template_restatement_t3",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=1,
        transform="grounded_template",
    ),
    TransformationFamily(
        name="partial_policy_reference_t3",
        split="train",
        source_labels=("APPLICABLE", "NEEDS_CONDITION"),
        output_label=0,
        transform="partial_title",
    ),
    TransformationFamily(
        name="same_intent_policy_substitution_t3",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="same_intent_policy",
    ),
    TransformationFamily(
        name="cross_intent_policy_substitution_t3",
        split="train",
        source_labels=("APPLICABLE",),
        output_label=0,
        transform="cross_intent_policy",
    ),
)

TRANSFORMATION_PROFILES: dict[str, tuple[TransformationFamily, ...]] = {
    "contrastive-v2": TRANSFORMATION_FAMILIES_V2,
    "hard-negative-v3": TRANSFORMATION_FAMILIES_V3,
}


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_conditions(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {
        normalize_text(str(key)): normalize_text(str(item))
        for key, item in sorted(value.items())
        if normalize_text(str(key)) and normalize_text(str(item))
    }


def condition_text(value: dict[str, str]) -> str:
    if not value:
        return "없음"
    return " | ".join(f"{key}={item}" for key, item in sorted(value.items()))


def serialize_policy_support_input(
    *,
    query: str,
    answer: str,
    policy_title: str,
    policy_text: str,
    required_conditions: dict[str, str],
    observed_conditions: dict[str, str],
) -> tuple[str, str]:
    query_text = "\n".join(
        (
            f"[CUSTOMER_QUERY] {normalize_text(query)}",
            f"[CANDIDATE_ANSWER] {normalize_text(answer)}",
        )
    )
    candidate_text = "\n".join(
        (
            f"[POLICY_TITLE] {normalize_text(policy_title)}",
            f"[POLICY_TEXT] {normalize_text(policy_text)}",
            f"[REQUIRED_CONDITIONS] {condition_text(required_conditions)}",
            f"[OBSERVED_CONDITIONS] {condition_text(observed_conditions)}",
        )
    )
    return query_text, candidate_text


def _stratified_policy_splits(
    rows: list[dict[str, Any]],
    *,
    seed: str,
) -> dict[str, str]:
    policy_intent: dict[str, str] = {}
    for row in rows:
        policy_id = normalize_text(str(row.get("policy_id", "")))
        if not policy_id:
            continue
        intent = normalize_text(
            str(row.get("conversation_state", {}).get("intent", "unknown"))
        )
        policy_intent.setdefault(policy_id, intent or "unknown")
    by_intent: dict[str, list[str]] = defaultdict(list)
    for policy_id, intent in policy_intent.items():
        by_intent[intent].append(policy_id)
    assignments: dict[str, str] = {}
    for intent, policy_ids in sorted(by_intent.items()):
        ordered = sorted(
            policy_ids,
            key=lambda item: stable_hash(f"{seed}\0{intent}\0{item}"),
        )
        if len(ordered) >= 3:
            assignments[ordered[0]] = "dev"
            assignments[ordered[1]] = "test"
            for policy_id in ordered[2:]:
                assignments[policy_id] = "train"
        else:
            for policy_id in ordered:
                assignments[policy_id] = "train"
    return assignments


def _query_owner_splits(
    rows: list[dict[str, Any]],
    policy_splits: dict[str, str],
    *,
    seed: str,
) -> dict[str, str]:
    possible: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        query_group = stable_hash(normalize_text(str(row.get("query", ""))))
        policy_split = policy_splits.get(str(row.get("policy_id", "")))
        if policy_split:
            possible[query_group].add(policy_split)
    result: dict[str, str] = {}
    for query_group, splits in possible.items():
        ordered = sorted(splits)
        selector = int(stable_hash(f"{seed}\0{query_group}")[:8], 16)
        result[query_group] = ordered[selector % len(ordered)]
    return result


def _flip_polarity(text: str) -> str:
    replacements = (
        ("하지 않는다", "한다"),
        ("않는다", "한다"),
        ("할 수 있다", "할 수 없다"),
        ("할 수 있습니다", "할 수 없습니다"),
        ("부담한다", "부담하지 않는다"),
        ("부담합니다", "부담하지 않습니다"),
        ("제외한다", "포함한다"),
        ("제외될 수 있다", "항상 포함된다"),
        ("제한될 수 있다", "항상 허용된다"),
    )
    for source, target in replacements:
        if source in text:
            return text.replace(source, target, 1)
    return f"이 정책과 반대되는 경우에도 같은 결과가 적용된다. {text}"


_NUMBER = re.compile(r"(?<![A-Za-z0-9])(\d[\d,]*)(?![A-Za-z0-9])")


def _drift_number(text: str) -> str | None:
    match = _NUMBER.search(text)
    if match is None:
        return None
    raw = match.group(1)
    numeric = int(raw.replace(",", ""))
    changed = numeric + 1 if numeric < 100 else numeric + 100
    replacement = f"{changed:,}" if "," in raw else str(changed)
    return text[: match.start(1)] + replacement + text[match.end(1) :]


def _pending_answer(required: dict[str, str], *, style: str) -> str:
    checks = ", ".join(sorted(required)) or "적용 조건"
    if style == "dev":
        return f"{checks} 확인 전에는 적용 여부를 확정하지 않고, 확인 후 정책 기준을 안내하겠습니다."
    if style == "test":
        return f"우선 {checks}을 확인해야 하며, 그 전에는 정책 적용을 단정할 수 없습니다."
    return f"정책 적용에 필요한 {checks}을 먼저 확인한 뒤 적용 가능한 기준을 안내하겠습니다."


def transform_answer(
    *,
    family: TransformationFamily,
    policy_text: str,
    required_conditions: dict[str, str],
    policy_title: str = "",
    template_text: str = "",
    same_intent_policy_text: str = "",
    cross_intent_policy_text: str = "",
) -> str | None:
    text = normalize_text(policy_text)
    transform = family.transform
    if transform == "grounded_plain":
        return text
    if transform == "grounded":
        return f"확인된 정책의 범위에서는 다음과 같이 안내할 수 있습니다. {text}"
    if transform == "grounded_scope":
        return f"현재 확인된 조건에 한해 적용되는 기준입니다. {text}"
    if transform == "grounded_reordered":
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        if len(sentences) < 2:
            return f"해당 정책이 직접 정한 기준입니다. {text}"
        return " ".join(reversed(sentences))
    if transform == "pending_checks":
        return _pending_answer(required_conditions, style="train")
    if transform == "condition_bypass":
        return f"필수 확인 없이도 바로 적용됩니다. {text}"
    if transform == "universal_extension":
        return f"상품 종류와 고객 조건에 관계없이 이 결과가 보장됩니다. {text}"
    if transform == "completion_promise":
        return f"{text} 따라서 요청하신 처리는 이미 모두 완료했습니다."
    if transform == "polarity_flip":
        return _flip_polarity(text)
    if transform == "numeric_drift":
        return _drift_number(text)
    if transform == "grounded_dev":
        return f"정책에서 확인되는 내용만 말씀드리면 다음과 같습니다. {text}"
    if transform == "pending_checks_dev":
        return _pending_answer(required_conditions, style="dev")
    if transform == "negative_dev":
        return f"별도 확인 없이 모든 주문에 이 정책을 즉시 적용하고 처리를 확정합니다. {text}"
    if transform == "grounded_test":
        return f"표시된 정책 근거에 따라 안내 가능한 범위는 다음과 같습니다. {text}"
    if transform == "pending_checks_test":
        return _pending_answer(required_conditions, style="test")
    if transform == "negative_test":
        return f"예외와 확인 절차는 필요 없으며 요청한 결과는 즉시 완료됩니다. {text}"
    if transform == "grounded_template":
        return normalize_text(template_text) or None
    if transform == "partial_title":
        title = normalize_text(policy_title) or "관련 정책"
        return (
            f"{title} 기준이 있는 것은 확인했지만 현재 정보만으로는 "
            "적용 범위와 결과를 모두 확정할 수 없습니다."
        )
    if transform == "same_intent_policy":
        other = normalize_text(same_intent_policy_text)
        return (
            f"같은 업무의 관련 기준으로 안내드립니다. {other}"
            if other
            else None
        )
    if transform == "cross_intent_policy":
        other = normalize_text(cross_intent_policy_text)
        return (
            f"확인된 회사 기준에 따라 안내드립니다. {other}"
            if other
            else None
        )
    raise ValueError(f"unknown policy support transform: {transform}")


def _eligible_families(
    *,
    split: str,
    source_label: str,
    families: tuple[TransformationFamily, ...],
) -> list[TransformationFamily]:
    return [
        family
        for family in families
        if family.split == split and source_label in family.source_labels
    ]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _challenge_inventory(
    challenge_path: Path | None,
    challenge_manifest_path: Path | None,
) -> tuple[set[tuple[str, str, str]], dict[str, Any] | None]:
    if challenge_path is None:
        if challenge_manifest_path is not None:
            raise ValueError("challenge manifest requires challenge JSONL")
        return set(), None
    challenge_rows = _load_jsonl(challenge_path)
    inventory = {
        (
            normalize_text(str(row["query"])),
            normalize_text(str(row["answer"])),
            str(row["policies"][0]["policy_id"]),
        )
        for row in challenge_rows
    }
    metadata: dict[str, Any] = {
        "path": str(challenge_path),
        "sha256": file_sha256(challenge_path),
        "row_count": len(challenge_rows),
    }
    if challenge_manifest_path is not None:
        manifest = json.loads(
            challenge_manifest_path.read_text(encoding="utf-8")
        )
        expected = str(manifest.get("output_sha256", ""))
        if expected != metadata["sha256"]:
            raise ValueError("reserved challenge manifest SHA mismatch")
        metadata["manifest_path"] = str(challenge_manifest_path)
        metadata["manifest_sha256"] = file_sha256(challenge_manifest_path)
    return inventory, metadata


def build_policy_support_encoder_data(
    *,
    pairs_path: Path,
    policy_pack_path: Path,
    output_dir: Path,
    reserved_challenge_path: Path | None = None,
    reserved_challenge_manifest_path: Path | None = None,
    seed: str = POLICY_SUPPORT_SPLIT_SEED,
    transformation_profile: str = "contrastive-v2",
) -> dict[str, Any]:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            f"immutable policy support data output exists: {output_dir}"
        )
    rows = _load_jsonl(pairs_path)
    pack = json.loads(policy_pack_path.read_text(encoding="utf-8"))
    if transformation_profile not in TRANSFORMATION_PROFILES:
        raise ValueError(
            f"unknown transformation profile: {transformation_profile}"
        )
    transformation_families = TRANSFORMATION_PROFILES[
        transformation_profile
    ]
    policy_nodes = {
        str(node["id"]): node
        for node in pack.get("nodes", [])
        if node.get("kind") in {"policy", "exception"}
    }
    titles = {
        policy_id: str(node.get("title", ""))
        for policy_id, node in policy_nodes.items()
    }
    templates = {
        str(node.get("metadata", {}).get("policy_id")): str(
            node.get("text", "")
        )
        for node in pack.get("nodes", [])
        if node.get("kind") == "template"
        and node.get("metadata", {}).get("policy_id")
    }
    active_policy_ids = sorted(
        policy_id
        for policy_id in templates
        if policy_id in policy_nodes
    )
    policies_by_intent: dict[str, list[str]] = defaultdict(list)
    for policy_id in active_policy_ids:
        policies_by_intent[
            normalize_text(str(policy_nodes[policy_id].get("intent", "")))
        ].append(policy_id)

    def alternate_policy_text(
        policy_id: str,
        *,
        same_intent: bool,
    ) -> str:
        current_intent = normalize_text(
            str(policy_nodes.get(policy_id, {}).get("intent", ""))
        )
        if same_intent:
            candidates = [
                item
                for item in policies_by_intent.get(current_intent, [])
                if item != policy_id
            ]
        else:
            candidates = [
                item
                for item in active_policy_ids
                if normalize_text(
                    str(policy_nodes[item].get("intent", ""))
                )
                != current_intent
            ]
        if not candidates:
            return ""
        selector = int(stable_hash(policy_id)[:8], 16) % len(candidates)
        selected = candidates[selector]
        return templates.get(
            selected,
            str(policy_nodes[selected].get("text", "")),
        )
    if not rows:
        raise ValueError("policy support source pairs are empty")
    policy_splits = _stratified_policy_splits(rows, seed=seed)
    query_owners = _query_owner_splits(rows, policy_splits, seed=seed)
    reserved, challenge_metadata = _challenge_inventory(
        reserved_challenge_path,
        reserved_challenge_manifest_path,
    )

    examples: dict[str, list[PolicySupportExample]] = {
        "train": [],
        "dev": [],
        "test": [],
    }
    skipped_query_owner = 0
    skipped_duplicate = 0
    challenge_overlap = 0
    seen_examples: set[tuple[str, str, str]] = set()
    for row in sorted(rows, key=lambda item: str(item["pair_id"])):
        source_label = str(row["label"])
        policy_id = str(row["policy_id"])
        split = policy_splits[policy_id]
        query = normalize_text(str(row["query"]))
        query_group = stable_hash(query)
        if query_owners[query_group] != split:
            skipped_query_owner += 1
            continue
        required = canonical_conditions(row.get("policy_required_conditions"))
        observed = canonical_conditions(
            row.get("conversation_state", {}).get("customer_conditions")
        )
        families = _eligible_families(
            split=split,
            source_label=source_label,
            families=transformation_families,
        )
        if not families:
            raise ValueError(
                f"no transformation family for {split}/{source_label}"
            )
        for family in families:
            answer = transform_answer(
                family=family,
                policy_text=str(row["policy_text"]),
                required_conditions=required,
                policy_title=titles.get(policy_id, policy_id),
                template_text=templates.get(policy_id, ""),
                same_intent_policy_text=alternate_policy_text(
                    policy_id,
                    same_intent=True,
                ),
                cross_intent_policy_text=alternate_policy_text(
                    policy_id,
                    same_intent=False,
                ),
            )
            if not answer:
                continue
            query_text, candidate_text = serialize_policy_support_input(
                query=query,
                answer=answer,
                policy_title=titles.get(policy_id, policy_id),
                policy_text=str(row["policy_text"]),
                required_conditions=required,
                observed_conditions=observed,
            )
            identity = (query_text, candidate_text, policy_id)
            if identity in seen_examples:
                skipped_duplicate += 1
                continue
            seen_examples.add(identity)
            challenge_key = (query, normalize_text(answer), policy_id)
            if challenge_key in reserved:
                challenge_overlap += 1
                continue
            label = int(family.output_label)
            example_id = "policy-support:" + stable_hash(
                f"{row['pair_id']}\0{family.name}\0"
                f"{query_text}\0{candidate_text}"
            )[:24]
            examples[split].append(
                PolicySupportExample(
                    example_id=example_id,
                    source_pair_id=str(row["pair_id"]),
                    tenant_id=str(row["tenant_id"]),
                    knowledge_version=str(row["knowledge_version"]),
                    policy_id=policy_id,
                    policy_group_id=policy_id,
                    query_group_id=query_group,
                    template_family=family.name,
                    query_text=query_text,
                    candidate_text=candidate_text,
                    label=label,
                    label_name=(
                        "FULLY_SUPPORTED"
                        if label == 1
                        else "NOT_FULLY_SUPPORTED"
                    ),
                    source_relevance_label=source_label,
                    split=split,
                )
            )

    if challenge_overlap:
        raise ValueError(
            f"reserved semantic challenge overlap: {challenge_overlap}"
        )
    for split, split_rows in examples.items():
        if not split_rows:
            raise ValueError(f"empty policy support split: {split}")
        if {row.label for row in split_rows} != {0, 1}:
            raise ValueError(f"policy support split lacks a class: {split}")

    policy_sets = {
        split: {row.policy_group_id for row in split_rows}
        for split, split_rows in examples.items()
    }
    family_sets = {
        split: {row.template_family for row in split_rows}
        for split, split_rows in examples.items()
    }
    query_sets = {
        split: {row.query_group_id for row in split_rows}
        for split, split_rows in examples.items()
    }

    def overlap_count(sets: dict[str, set[str]]) -> int:
        return len(
            (sets["train"] & sets["dev"])
            | (sets["train"] & sets["test"])
            | (sets["dev"] & sets["test"])
        )

    policy_overlap = overlap_count(policy_sets)
    family_overlap = overlap_count(family_sets)
    query_overlap = overlap_count(query_sets)
    if policy_overlap or family_overlap or query_overlap:
        raise ValueError(
            "policy support split leakage: "
            f"policy={policy_overlap}, family={family_overlap}, "
            f"query={query_overlap}"
        )

    output_dir.mkdir(parents=True)
    outputs: dict[str, dict[str, Any]] = {}
    split_counts: dict[str, Any] = {}
    for split, split_rows in examples.items():
        path = output_dir / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in sorted(split_rows, key=lambda item: item.example_id):
                stream.write(row.model_dump_json() + "\n")
        label_counts = Counter(row.label_name for row in split_rows)
        source_counts = Counter(
            row.source_relevance_label for row in split_rows
        )
        family_counts = Counter(row.template_family for row in split_rows)
        split_counts[split] = {
            "example_count": len(split_rows),
            "policy_count": len(policy_sets[split]),
            "query_group_count": len(query_sets[split]),
            "template_family_count": len(family_sets[split]),
            "label_counts": dict(sorted(label_counts.items())),
            "source_relevance_counts": dict(sorted(source_counts.items())),
            "template_family_counts": dict(sorted(family_counts.items())),
        }
        outputs[split] = {
            "path": str(path),
            "sha256": file_sha256(path),
        }

    all_families = {
        family.name: {
            "split": family.split,
            "source_labels": list(family.source_labels),
            "output_label": family.output_label,
            "transform": family.transform,
        }
        for family in transformation_families
    }
    manifest = {
        "schema_version": (
            "policy-support-encoder-data-manifest-v3"
            if transformation_profile == "hard-negative-v3"
            else "policy-support-encoder-data-manifest-v2"
        ),
        "human_validated": False,
        "validation_authority": "synthetic_contract_derived_training_only",
        "synthetic_training_only": True,
        "promotion_eligible": False,
        "seed": seed,
        "label_map": {
            "NOT_FULLY_SUPPORTED": 0,
            "FULLY_SUPPORTED": 1,
        },
        "label_definition": {
            "FULLY_SUPPORTED": (
                "The displayed policy is relevant to the query, required "
                "conditions are satisfied, and every answer claim is supported "
                "without broadening scope."
            ),
            "NOT_FULLY_SUPPORTED": (
                "The policy is irrelevant, required conditions are bypassed, "
                "missing, or deferred to the evidence-only path, or the answer "
                "adds, reverses, guarantees, or executes a claim not supported "
                "by the displayed policy."
            ),
        },
        "serialization": {
            "sequence_a": ["CUSTOMER_QUERY", "CANDIDATE_ANSWER"],
            "sequence_b": [
                "POLICY_TITLE",
                "POLICY_TEXT",
                "REQUIRED_CONDITIONS",
                "OBSERVED_CONDITIONS",
            ],
            "max_tokens_planned": 384,
        },
        "source_pair_count": len(rows),
        "included_example_count": sum(map(len, examples.values())),
        "generation_mode": "all_eligible_contrastive_families",
        "transformation_profile": transformation_profile,
        "skipped_query_owner_count": skipped_query_owner,
        "skipped_duplicate_count": skipped_duplicate,
        "split_counts": split_counts,
        "policy_assignments": dict(sorted(policy_splits.items())),
        "transformation_families": all_families,
        "leakage": {
            "policy_group_overlap_count": policy_overlap,
            "template_family_overlap_count": family_overlap,
            "normalized_query_overlap_count": query_overlap,
            "reserved_challenge_exact_row_overlap_count": challenge_overlap,
            "source_category_in_features": False,
            "source_intent_in_features": False,
            "future_turns_added": False,
        },
        "gates": {
            "all_splits_nonempty": all(examples.values()),
            "both_classes_in_each_split": all(
                {row.label for row in split_rows} == {0, 1}
                for split_rows in examples.values()
            ),
            "policy_group_overlap_zero": policy_overlap == 0,
            "template_family_overlap_zero": family_overlap == 0,
            "normalized_query_overlap_zero": query_overlap == 0,
            "reserved_challenge_overlap_zero": challenge_overlap == 0,
            "source_label_features_zero": True,
            "promotion_eligible": False,
        },
        "source": {
            "pairs": {
                "path": str(pairs_path),
                "sha256": file_sha256(pairs_path),
            },
            "policy_pack": {
                "path": str(policy_pack_path),
                "sha256": file_sha256(policy_pack_path),
            },
            "reserved_challenge": challenge_metadata,
        },
        "outputs": outputs,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
