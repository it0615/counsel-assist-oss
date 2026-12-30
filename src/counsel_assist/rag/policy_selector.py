from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field


PERSONAL_DATA_AUTHORIZATION = "personal_data_authorization"
ACCOUNT_PROFILE_PROCEDURE = "account_profile_procedure"
IDENTITY_CREDENTIAL_MAINTENANCE = "identity_credential_maintenance"
GIFT_CARD_SERVICE = "gift_card_service"
DEFECT_EXCHANGE_REMEDY = "defect_exchange_remedy"

ALLOWED_POLICY_ROLES = frozenset(
    {
        "domain_rule",
        "guard",
        "procedure",
        "eligibility",
        "timing",
        "fee",
        "remedy",
        "exception",
        "escalation",
    }
)

ALLOWED_DECISION_FOCUSES = frozenset(
    {
        PERSONAL_DATA_AUTHORIZATION,
        ACCOUNT_PROFILE_PROCEDURE,
        IDENTITY_CREDENTIAL_MAINTENANCE,
        GIFT_CARD_SERVICE,
        DEFECT_EXCHANGE_REMEDY,
        "address_change_lifecycle",
    }
)

_HIGH_CONFIDENCE_FOCUS_PATTERNS: dict[str, tuple[str, ...]] = {
    GIFT_CARD_SERVICE: (
        "상품권",
        "기프트카드",
        "기프트 카드",
    ),
    IDENTITY_CREDENTIAL_MAINTENANCE: (
        "본인 인증 정보 변경",
        "본인인증 정보 변경",
        "본인 인증정보 변경",
        "본인 인증 정보 수정",
        "본인인증 정보 수정",
        "본인 인증자료 수정",
        "본인 인증 자료 수정",
        "본인 확인 정보 변경",
        "본인확인 정보 변경",
    ),
    PERSONAL_DATA_AUTHORIZATION: (
        "본인 확인",
        "본인확인",
        "본인 인증",
        "본인인증",
        "인증 없이",
        "인증없이",
        "인증을 먼저",
        "인증이 선행",
        "어떤 증빙",
    ),
    ACCOUNT_PROFILE_PROCEDURE: (
        "마이페이지",
        "회원정보",
        "회원 정보",
        "계정복구",
        "계정 복구",
        "로그인 불가",
        "로그인이 안",
        "회원 전화번호",
    ),
}

_MEDIUM_CONFIDENCE_FOCUS_PATTERNS: dict[str, tuple[str, ...]] = {
    PERSONAL_DATA_AUTHORIZATION: (
        "개인정보",
        "민감 정보",
        "민감한 내용",
        "개인 데이터",
        "주문 내역",
        "주문 목록",
        "주문 상세",
        "결제 내역",
        "결제 수단",
        "카드 번호",
        "주소록",
    ),
}


class QueryFocusResult(BaseModel):
    focuses: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason_codes: list[str] = Field(default_factory=list)


class PrimaryContractSelection(BaseModel):
    selected_id: str | None = None
    reason_code: str
    query_focuses: list[str] = Field(default_factory=list)
    focus_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_top_id: str | None = None
    raw_top_score: float | None = None
    selected_score: float | None = None
    score_gap: float | None = None
    eligible_ids: list[str] = Field(default_factory=list)
    focus_matched_ids: list[str] = Field(default_factory=list)


def validate_policy_decision_metadata(metadata: Mapping[str, Any]) -> None:
    role = str(metadata.get("policy_role", "")).strip()
    if role and role not in ALLOWED_POLICY_ROLES:
        raise ValueError(f"unknown policy_role: {role}")
    raw_focuses = metadata.get("decision_focuses", [])
    if not isinstance(raw_focuses, list):
        raise ValueError("decision_focuses must be a list")
    focuses = [str(value).strip() for value in raw_focuses]
    if any(not value for value in focuses):
        raise ValueError("decision_focuses cannot contain blank values")
    unknown = sorted(set(focuses) - ALLOWED_DECISION_FOCUSES)
    if unknown:
        raise ValueError(f"unknown decision_focuses: {unknown}")
    if len(focuses) != len(set(focuses)):
        raise ValueError("decision_focuses must be unique")


def infer_query_focus(query: str) -> QueryFocusResult:
    normalized = " ".join(str(query).lower().split())
    if not normalized:
        return QueryFocusResult(reason_codes=["empty_query"])

    high_matches: dict[str, list[str]] = {}
    medium_matches: dict[str, list[str]] = {}
    credential_change = re.search(
        r"본인\s*(?:인증|확인)\s*(?:정보|자료|기록)"
        r"(?:를|을|의)?\s*(?:변경|수정|정정|바꾸)",
        normalized,
    )
    if credential_change:
        high_matches[IDENTITY_CREDENTIAL_MAINTENANCE] = [
            credential_change.group(0)
        ]
    if (
        "교환" in normalized
        and any(
            value in normalized
            for value in ("손상", "파손", "불량", "하자")
        )
        and any(
            value in normalized
            for value in ("배송비", "비용", "부담", "환불")
        )
    ):
        high_matches[DEFECT_EXCHANGE_REMEDY] = [
            "defect+exchange+remedy"
        ]
    for focus, patterns in _HIGH_CONFIDENCE_FOCUS_PATTERNS.items():
        matched = [pattern for pattern in patterns if pattern in normalized]
        if matched:
            high_matches[focus] = matched
    for focus, patterns in _MEDIUM_CONFIDENCE_FOCUS_PATTERNS.items():
        matched = [pattern for pattern in patterns if pattern in normalized]
        if matched:
            medium_matches[focus] = matched

    exclusive_uncovered = (
        IDENTITY_CREDENTIAL_MAINTENANCE,
        GIFT_CARD_SERVICE,
    )
    prioritized = next(
        (
            focus
            for focus in exclusive_uncovered
            if focus in high_matches
        ),
        None,
    )
    if prioritized:
        high_matches = {
            prioritized: high_matches[prioritized]
        }
    matches = high_matches or medium_matches
    confidence = 0.98 if high_matches else (0.9 if medium_matches else 0.0)
    focuses = sorted(matches)
    reasons = [
        f"query_focus:{focus}:{pattern}"
        for focus in focuses
        for pattern in matches[focus]
    ]
    if len(focuses) > 1:
        reasons.append("query_focus_ambiguous")
    if not focuses:
        reasons.append("query_focus_not_detected")
    return QueryFocusResult(
        focuses=focuses,
        confidence=confidence,
        reason_codes=reasons,
    )


def policy_condition_mismatches(
    required_conditions: Mapping[str, Any],
    customer_conditions: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    mismatches: list[str] = []
    missing: list[str] = []
    for key, expected in sorted(required_conditions.items()):
        if key not in customer_conditions:
            missing.append(str(key))
        elif customer_conditions[key] != expected:
            mismatches.append(str(key))
    return mismatches, missing


def select_primary_with_contract(
    candidates: Sequence[Mapping[str, Any]],
    *,
    query: str,
    customer_conditions: Mapping[str, Any],
    score_key: str,
    maximum_focus_override_gap: float = 0.25,
) -> PrimaryContractSelection:
    """Select one PRIMARY candidate after deterministic policy checks.

    `maximum_focus_override_gap` is expressed in the caller's score space.  For
    production probabilities the default permits only a close semantic
    candidate to be reordered.  Offline logit-based evaluations should pass an
    explicit, pre-declared tolerance.
    """

    if maximum_focus_override_gap < 0:
        raise ValueError("maximum_focus_override_gap must be non-negative")

    eligible: list[Mapping[str, Any]] = []
    for candidate in candidates:
        metadata = candidate.get("policy_metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("policy_metadata must be an object")
        validate_policy_decision_metadata(metadata)
        required = candidate.get("policy_required_conditions", {})
        state_required = required if isinstance(required, Mapping) else {}
        mismatches, _ = policy_condition_mismatches(
            state_required,
            customer_conditions,
        )
        if not mismatches:
            eligible.append(candidate)

    if not eligible:
        return PrimaryContractSelection(
            reason_code="no_condition_compatible_candidate",
        )

    ranked = sorted(
        eligible,
        key=lambda row: (-float(row[score_key]), str(row["policy_id"])),
    )
    raw_top = ranked[0]
    focus = infer_query_focus(query)
    focus_matches: list[Mapping[str, Any]] = []
    if len(focus.focuses) == 1 and focus.confidence >= 0.9:
        target = focus.focuses[0]
        for candidate in ranked:
            metadata = candidate.get("policy_metadata", {})
            candidate_focuses = {
                str(value)
                for value in metadata.get("decision_focuses", [])
            }
            if target in candidate_focuses:
                focus_matches.append(candidate)

    if (
        focus.focuses
        in (
            [IDENTITY_CREDENTIAL_MAINTENANCE],
            [GIFT_CARD_SERVICE],
        )
        and focus.confidence >= 0.9
        and not focus_matches
    ):
        return PrimaryContractSelection(
            reason_code="query_focus_uncovered",
            query_focuses=focus.focuses,
            focus_confidence=focus.confidence,
            raw_top_id=str(raw_top["policy_id"]),
            raw_top_score=float(raw_top[score_key]),
            eligible_ids=[str(row["policy_id"]) for row in ranked],
        )

    selected = raw_top
    reason = "encoder_score"
    if len(focus_matches) == 1:
        matched = focus_matches[0]
        gap = float(raw_top[score_key]) - float(matched[score_key])
        if gap <= maximum_focus_override_gap:
            selected = matched
            reason = (
                "policy_focus_confirmed"
                if matched["policy_id"] == raw_top["policy_id"]
                else "policy_focus_override"
            )
        else:
            reason = "policy_focus_gap_exceeded"

    return PrimaryContractSelection(
        selected_id=str(selected["policy_id"]),
        reason_code=reason,
        query_focuses=focus.focuses,
        focus_confidence=focus.confidence,
        raw_top_id=str(raw_top["policy_id"]),
        raw_top_score=float(raw_top[score_key]),
        selected_score=float(selected[score_key]),
        score_gap=float(raw_top[score_key]) - float(selected[score_key]),
        eligible_ids=[str(row["policy_id"]) for row in ranked],
        focus_matched_ids=[
            str(row["policy_id"])
            for row in focus_matches
        ],
    )
