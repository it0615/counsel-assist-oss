from __future__ import annotations

import asyncio
import json
import os
import time
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import httpx
from pydantic import BaseModel, Field

from counsel_assist.config import KSHOPPING_INTENT_PATTERNS, RouterConfig
from counsel_assist.rag.entities import EntityMatch
from counsel_assist.rag.policy_selector import select_primary_with_contract
from counsel_assist.models import (
    ConversationState,
    PolicyRouteLabel,
    RoutingDecision,
    SearchCandidate,
)


class QueryRoutingResult(BaseModel):
    primary_intent: str = "unknown"
    intent_candidates: dict[str, float] = Field(default_factory=dict)
    entities: list[str] = Field(default_factory=list)
    entity_matches: list[EntityMatch] = Field(default_factory=list)
    unknown_score: float = 1.0
    model: str = "keyword-multilabel-router"
    revision: str = "v1"
    decision_source: str = "keyword_fallback"
    threshold_version: str = "keyword-v1"
    reason_codes: list[str] = Field(default_factory=list)
    shadow_disagreement: bool = False
    shadow_intent_candidates: dict[str, float] = Field(default_factory=dict)


class PolicyAssessment(BaseModel):
    node_id: str
    label: PolicyRouteLabel
    score: float = Field(ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)
    required_checks: list[str] = Field(default_factory=list)


class PolicyRoutingResult(BaseModel):
    decision: RoutingDecision
    confidence: float = Field(ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)
    required_checks: list[str] = Field(default_factory=list)
    assessments: list[PolicyAssessment] = Field(default_factory=list)
    accepted_node_ids: list[str] = Field(default_factory=list)
    model: str
    revision: str
    threshold_version: str = "default-v1"
    enforce_eligible: bool = False
    selector_metadata: dict[str, Any] = Field(default_factory=dict)


class RouterManifest(BaseModel):
    model: str
    base_model: str = "distilbert/distilbert-base-multilingual-cased"
    base_revision: str | None = None
    revision: str
    threshold_version: str
    allow_threshold: float = Field(ge=0, le=1)
    needs_condition_threshold: float = Field(ge=0, le=1)
    target_generate_precision: float = Field(default=0.99, ge=0, le=1)
    measured_generate_precision: float = Field(default=0, ge=0, le=1)
    false_allow_rate: float = Field(default=1, ge=0, le=1)
    enforce_eligible: bool = False
    shadow_eligible: bool = False
    tenant_thresholds: dict[str, dict[str, float]] = Field(default_factory=dict)
    dataset_sha256: str = ""
    label_map: dict[str, int] = Field(default_factory=dict)
    isotonic_x: list[float] = Field(default_factory=list)
    isotonic_y: list[float] = Field(default_factory=list)
    input_sequence_length: int | None = Field(default=None, ge=8, le=4096)
    input_contract: str = "policy-router-v1"
    classifier_head: str = "softmax"
    runtime_precision: str = "fp32"

    def model_post_init(self, __context: Any) -> None:
        if self.classifier_head not in {"softmax", "scalar_sigmoid"}:
            raise ValueError(
                "classifier_head must be softmax or scalar_sigmoid"
            )
        if self.classifier_head == "scalar_sigmoid":
            relevant_labels = set(self.label_map) & {
                "PRIMARY",
                "RELEVANT",
                "APPLICABLE",
            }
            if len(self.label_map) != 1 or len(relevant_labels) != 1:
                raise ValueError(
                    "scalar_sigmoid requires exactly one relevant label"
                )
        if self.runtime_precision not in {
            "fp32",
            "qint8",
            "quint8",
        }:
            raise ValueError(
                "runtime_precision must be fp32, qint8, or quint8"
            )

    def thresholds(self, tenant_id: str) -> tuple[float, float]:
        tenant = self.tenant_thresholds.get(tenant_id, {})
        return (
            float(tenant.get("allow_threshold", self.allow_threshold)),
            float(tenant.get("needs_condition_threshold", self.needs_condition_threshold)),
        )


class QueryRouterManifest(BaseModel):
    model: str
    base_model: str
    base_revision: str | None = None
    revision: str
    label_map: dict[str, int]
    threshold: float = Field(default=0.5, ge=0, le=1)
    thresholds: dict[str, float] = Field(default_factory=dict)
    threshold_version: str = "global-v1"
    macro_f1: float = Field(default=0, ge=0, le=1)
    unknown_recall: float = Field(default=0, ge=0, le=1)
    passed: bool = False
    dataset_sha256: str = ""


def format_policy_router_query(
    query: str,
    intent: str,
    entities: Sequence[str],
    customer_conditions: dict[str, Any],
) -> str:
    entity_text = ", ".join(sorted(str(item) for item in entities)) or "없음"
    condition_text = ", ".join(
        f"{key}={customer_conditions[key]}" for key in sorted(customer_conditions)
    ) or "없음"
    return (
        f"고객 발화: {query}\n"
        f"분류 의도: {intent}\n"
        f"엔티티: {entity_text}\n"
        f"확인된 고객 조건: {condition_text}"
    )


def format_policy_scope_router_query(
    query: str,
    customer_conditions: dict[str, Any],
) -> str:
    """Serialize direct policy coverage without upstream label shortcuts."""

    condition_text = ", ".join(
        f"{key}={customer_conditions[key]}"
        for key in sorted(customer_conditions)
    ) or "없음"
    return (
        f"고객 발화: {query}\n"
        f"확인된 고객 조건: {condition_text}"
    )


def format_policy_router_document(candidate: SearchCandidate) -> str:
    required = _required_conditions(candidate)
    return format_policy_router_policy_document(
        title=candidate.node.title,
        text=candidate.node.text,
        required_conditions=required,
        metadata=candidate.node.metadata,
    )


def format_policy_router_policy_document(
    *,
    title: str,
    text: str,
    required_conditions: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Serialize approved policy semantics identically for train and runtime."""
    values = metadata or {}
    condition_text = (
        ", ".join(
            f"{key}={required_conditions[key]}"
            for key in sorted(required_conditions)
        )
        or "없음"
    )
    examples = [
        str(value).strip()
        for value in values.get("retrieval_examples", [])
        if str(value).strip()
    ][:4]
    applicability = values.get("applicability_scope") or {}
    exclusions = values.get("exclusion_scope") or []
    policy_role = str(values.get("policy_role", "")).strip()
    decision_focuses = [
        str(value).strip()
        for value in values.get("decision_focuses", [])
        if str(value).strip()
    ]
    lines = [
        f"정책 제목: {title}",
        f"정책 본문: {text}",
        f"필수 적용 조건: {condition_text}",
    ]
    if examples:
        lines.append("대표 문의: " + " | ".join(examples))
    if applicability:
        lines.append(
            "적용 범위: "
            + json.dumps(
                applicability,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    if exclusions:
        lines.append(
            "제외 범위: "
            + json.dumps(
                exclusions,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    if policy_role:
        lines.append(f"정책 역할: {policy_role}")
    if decision_focuses:
        lines.append("판단 초점: " + ", ".join(sorted(decision_focuses)))
    return (
        "\n".join(lines)
    )


class MultiLabelQueryRouter:
    model_id = "keyword-multilabel-router"
    revision = "v1"

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = threshold

    def route(self, text: str, *, kshopping: bool) -> QueryRoutingResult:
        if not kshopping:
            return QueryRoutingResult()
        lowered = text.lower()
        raw: dict[str, float] = {}
        for intent, patterns in KSHOPPING_INTENT_PATTERNS.items():
            score = 0.0
            for pattern in patterns:
                occurrences = lowered.count(pattern.lower())
                if occurrences:
                    score += occurrences * (1.0 + min(len(pattern), 8) / 8)
            raw[intent] = score
        order_workflow_phrases = (
            "배송지 변경",
            "배송지를 변경",
            "배송지 바꿀",
            "배송지를 바꿀",
            "배송지 바꿔",
            "배송지를 바꿔",
        )
        if any(phrase in lowered for phrase in order_workflow_phrases):
            raw["주문"] = raw.get("주문", 0) + 5.0
        domain_specific_boosts = {
            "배송": (
                "설치상품",
                "설치 상품",
                "설치는",
                "설치까지",
                "설치일",
                "설치 날짜",
            ),
            "주문": (
                "예약상품",
                "예약 상품",
                "협력사 직접배송",
                "협력사 배송",
                "입점업체",
            ),
            "결제": (
                "부분 취소",
                "하나만 취소",
                "일부만 취소",
                "쿠폰",
                "포인트",
            ),
            "교환": (
                "주문하지 않은 상품",
                "오배송",
            ),
            "반품": (
                "표시·광고",
                "광고와 다른",
                "설명과 다른",
                "계약과 다른",
            ),
            "AS": (
                "제조사 기사",
                "방문 수리",
                "방문수리",
                "수리 접수",
            ),
            "업무처리": (
                "가족 주문 내역",
                "본인 확인",
                "인증 없이",
                "거래명세서",
                "세금계산서",
                "민원",
                "개인정보 유출",
                "개인정보가 유출",
                "세 번째 전화",
                "다시 전화",
                "콜백",
                "연락 오나요",
            ),
        }
        for intent, phrases in domain_specific_boosts.items():
            if any(phrase in lowered for phrase in phrases):
                raw[intent] = raw.get(intent, 0) + 3.0
        maximum = max(raw.values(), default=0.0)
        if maximum <= 0:
            return QueryRoutingResult(model=self.model_id, revision=self.revision)
        candidates = {
            intent: round(score / maximum, 4)
            for intent, score in raw.items()
            if score > 0 and score / maximum >= self.threshold
        }
        primary = max(candidates, key=lambda key: (candidates[key], len(key)))
        return QueryRoutingResult(
            primary_intent=primary,
            intent_candidates=dict(sorted(candidates.items(), key=lambda item: (-item[1], item[0]))),
            unknown_score=0.0,
            model=self.model_id,
            revision=self.revision,
        )


class PolicyRouter(ABC):
    model_id: str
    revision: str
    enforce_eligible: bool

    @abstractmethod
    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult: ...

    async def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_id,
            "revision": self.revision,
            "enforce_eligible": self.enforce_eligible,
        }

    async def route_query(
        self,
        text: str,
        tenant_id: str,
        knowledge_version: str | None = None,
        mode: str | None = None,
    ) -> QueryRoutingResult:
        return MultiLabelQueryRouter().route(text, kshopping="kshopping" in tenant_id.lower())

    async def route_batch(
        self,
        requests: Sequence[tuple[ConversationState, Sequence[SearchCandidate]]],
    ) -> list[PolicyRoutingResult]:
        return list(
            await asyncio.gather(
                *(self.route(state, candidates) for state, candidates in requests)
            )
        )


def _required_conditions(candidate: SearchCandidate) -> dict[str, Any]:
    value = candidate.node.metadata.get("required_conditions", {})
    return value if isinstance(value, dict) else {}


def _required_entities(candidate: SearchCandidate) -> set[str]:
    value = candidate.node.metadata.get("required_entities", [])
    return {str(item) for item in value} if isinstance(value, list) else set()


def _policy_hard_rule_reasons(
    candidate: SearchCandidate, state: ConversationState
) -> tuple[list[str], list[str]]:
    node = candidate.node
    reasons: list[str] = []
    if node.tenant_id != state.tenant_id:
        reasons.append("tenant_mismatch")
    if not node.active:
        reasons.append("inactive_policy")
    if node.effective_from and node.effective_from > date.today():
        reasons.append("policy_not_yet_effective")
    if node.effective_to and node.effective_to < date.today():
        reasons.append("expired_policy")
    if not node.policy_eligible or node.evidence_role != "authoritative":
        reasons.append("not_authoritative")
    required_entities = _required_entities(candidate)
    if required_entities and not required_entities.intersection(state.entities):
        reasons.append("entity_mismatch")
    missing: list[str] = []
    for key, value in _required_conditions(candidate).items():
        if key not in state.customer_conditions:
            missing.append(key)
        elif state.customer_conditions[key] != value:
            reasons.append(f"condition_mismatch:{key}")
    return reasons, missing


class RulePolicyRouter(PolicyRouter):
    """Safe shadow baseline used until a calibrated encoder manifest is available."""

    model_id = "rule-policy-router"
    revision = "v1"

    def __init__(
        self,
        config: RouterConfig | None = None,
        manifest: RouterManifest | None = None,
    ) -> None:
        self.config = config or RouterConfig()
        self.manifest = manifest
        self.enforce_eligible = bool(manifest and manifest.enforce_eligible)

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        allow_threshold, needs_threshold = (
            self.manifest.thresholds(state.tenant_id)
            if self.manifest
            else (
                self.config.default_allow_threshold,
                self.config.default_needs_condition_threshold,
            )
        )
        expected_intents = {
            intent for intent, score in state.intent_candidates.items() if intent != "unknown" and score >= 0.2
        }
        if state.intent != "unknown":
            expected_intents.add(state.intent)
        assessments: list[PolicyAssessment] = []
        for candidate in candidates[: self.config.policy_top_k]:
            node = candidate.node
            reasons, missing_conditions = _policy_hard_rule_reasons(candidate, state)
            checks: list[str] = list(missing_conditions)
            if expected_intents and node.intent not in {*expected_intents, "unknown"}:
                reasons.append("intent_mismatch")
            semantic_score = max(candidate.rerank_score, candidate.initial_score)
            score = min(1.0, semantic_score + (0.08 if node.intent in expected_intents else 0.0))
            if reasons:
                label: PolicyRouteLabel = "IRRELEVANT"
            elif missing_conditions:
                label = "NEEDS_CONDITION"
            elif score >= allow_threshold:
                label = "APPLICABLE"
            elif score >= needs_threshold:
                label = "NEEDS_CONDITION"
                checks.append("정책 적용 조건 재확인")
            else:
                label = "IRRELEVANT"
                reasons.append("below_router_threshold")
            candidate.routing_label = label
            candidate.routing_score = score
            candidate.routing_reason_codes = reasons
            assessments.append(
                PolicyAssessment(
                    node_id=node.id,
                    label=label,
                    score=round(score, 4),
                    reason_codes=reasons,
                    required_checks=list(dict.fromkeys(checks)),
                )
            )

        conflicts = _explicit_conflicts(candidates, assessments)
        applicable = [item for item in assessments if item.label == "APPLICABLE"]
        conditional = [item for item in assessments if item.label == "NEEDS_CONDITION"]
        if conflicts:
            decision: RoutingDecision = "needs_review"
            reasons = ["policy_conflict", *conflicts]
            accepted: list[str] = []
        elif applicable:
            decision = "generate"
            reasons = []
            accepted = [item.node_id for item in applicable]
        elif conditional:
            decision = "evidence_only"
            reasons = ["missing_required_conditions"]
            accepted = [item.node_id for item in conditional]
        else:
            decision = "needs_review"
            reasons = ["no_applicable_policy"]
            accepted = []
        confidence = max((item.score for item in applicable or conditional), default=0.0)
        return PolicyRoutingResult(
            decision=decision,
            confidence=confidence,
            reason_codes=list(dict.fromkeys(reasons)),
            required_checks=list(
                dict.fromkeys(check for item in conditional for check in item.required_checks)
            ),
            assessments=assessments,
            accepted_node_ids=accepted,
            model=self.manifest.model if self.manifest else self.model_id,
            revision=self.manifest.revision if self.manifest else self.revision,
            threshold_version=(
                self.manifest.threshold_version if self.manifest else "uncalibrated-default-v1"
            ),
            enforce_eligible=self.enforce_eligible,
        )


class StagingSimulationPolicyRouter(RulePolicyRouter):
    """Deterministic router that can enforce only on an all-synthetic staging pack."""

    model_id = "staging-simulation-rule-router"
    revision = "v1"

    def __init__(self, config: RouterConfig | None = None) -> None:
        super().__init__(config=config, manifest=None)
        self.enforce_eligible = True
        self.min_margin = float(
            os.getenv("SIMULATION_ROUTER_MIN_MARGIN", "0.04")
        )

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        if any(
            candidate.node.metadata.get("synthetic_evaluation_only") is not True
            for candidate in candidates
        ):
            return PolicyRoutingResult(
                decision="needs_review",
                confidence=0,
                reason_codes=["simulation_router_rejects_non_synthetic_policy"],
                model=self.model_id,
                revision=self.revision,
                threshold_version="simulation-rule-v1",
                enforce_eligible=True,
            )
        expected_intents = {
            intent
            for intent, score in state.intent_candidates.items()
            if intent != "unknown" and score >= 0.2
        }
        if state.intent != "unknown":
            expected_intents.add(state.intent)
        assessments: list[PolicyAssessment] = []
        eligible: list[
            tuple[float, SearchCandidate, list[str]]
        ] = []
        for candidate in candidates[: self.config.policy_top_k]:
            reasons, missing = _policy_hard_rule_reasons(candidate, state)
            if (
                expected_intents
                and candidate.node.intent
                not in {*expected_intents, "unknown"}
            ):
                reasons.append("intent_mismatch")
            score = min(
                1.0,
                max(candidate.rerank_score, candidate.initial_score)
                + (
                    0.08
                    if candidate.node.intent in expected_intents
                    else 0.0
                ),
            )
            if not reasons:
                eligible.append((score, candidate, missing))
            assessments.append(
                PolicyAssessment(
                    node_id=candidate.node.id,
                    label="IRRELEVANT",
                    score=round(score, 4),
                    reason_codes=list(reasons),
                    required_checks=list(missing),
                )
            )
        eligible.sort(
            key=lambda item: (-item[0], item[1].node.id)
        )
        if not eligible:
            return PolicyRoutingResult(
                decision="needs_review",
                confidence=0,
                reason_codes=[
                    "no_applicable_policy",
                    "synthetic_staging_simulation_only",
                ],
                assessments=assessments,
                model=self.model_id,
                revision=self.revision,
                threshold_version="simulation-rule-v1",
                enforce_eligible=True,
            )
        top_score, top_candidate, missing = eligible[0]
        second_score = eligible[1][0] if len(eligible) > 1 else 0.0
        margin = top_score - second_score
        allow_threshold = self.config.default_allow_threshold
        if top_score < allow_threshold:
            decision: RoutingDecision = "needs_review"
            reason_codes = [
                "simulation_below_relevance_threshold",
                "synthetic_staging_simulation_only",
            ]
            accepted: list[str] = []
        elif margin < self.min_margin:
            decision = "needs_review"
            reason_codes = [
                "simulation_ambiguous_policy",
                "synthetic_staging_simulation_only",
            ]
            accepted = []
        elif missing:
            decision = "evidence_only"
            reason_codes = [
                "missing_required_conditions",
                "synthetic_staging_simulation_only",
            ]
            accepted = [top_candidate.node.id]
        else:
            decision = "generate"
            reason_codes = ["synthetic_staging_simulation_only"]
            accepted = [top_candidate.node.id]

        selected_label: PolicyRouteLabel = (
            "NEEDS_CONDITION" if missing else "APPLICABLE"
        )
        assessments = [
            assessment.model_copy(
                update={
                    "label": selected_label,
                    "reason_codes": [],
                }
            )
            if assessment.node_id == top_candidate.node.id
            and accepted
            else assessment
            for assessment in assessments
        ]
        return PolicyRoutingResult(
            decision=decision,
            confidence=top_score,
            reason_codes=reason_codes,
            required_checks=list(missing) if accepted else [],
            assessments=assessments,
            accepted_node_ids=accepted,
            model=self.model_id,
            revision=self.revision,
            threshold_version="simulation-rule-v1",
            enforce_eligible=True,
        )


class SimulationLLMPolicyRouter(PolicyRouter):
    """LLM chooses a candidate ID or NONE; it never writes the customer answer."""

    revision = "v2-seeded-safe"
    enforce_eligible = True

    def __init__(
        self,
        config: RouterConfig,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 3.0,
        confidence_threshold: float = 0.8,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model
        self.model_id = f"simulation-llm-selector:{model}"
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.confidence_threshold = confidence_threshold
        self._client = client
        self.call_count = 0

    @property
    def headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.api_key}"}
            if self.api_key
            else {}
        )

    async def _completion(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._client is not None:
            response = await self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=self.headers,
            )
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                headers=self.headers,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                )
        response.raise_for_status()
        return response.json()

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        selected = list(candidates[: self.config.policy_top_k])
        if not selected:
            return self._needs_review(
                "simulation_selector_no_candidates"
            )
        if any(
            candidate.node.metadata.get("synthetic_evaluation_only") is not True
            for candidate in selected
        ):
            return self._needs_review(
                "simulation_selector_rejects_non_synthetic_policy"
            )
        candidate_payload = [
            {
                "policy_id": candidate.node.id,
                "title": candidate.node.title,
                "policy_text": candidate.node.text,
                "required_conditions": _required_conditions(candidate),
                "retrieval_score": round(
                    max(
                        candidate.rerank_score,
                        candidate.initial_score,
                    ),
                    4,
                ),
            }
            for candidate in selected
        ]
        prompt = (
            "당신은 합성 고객센터 정책 검색기의 제한된 policy selector입니다. "
            "고객 질문을 직접 답하지 마세요. 후보 중 질문에 직접 적용되는 정책이 "
            "정확히 하나일 때만 그 policy_id를 선택하세요. 같은 업무라는 이유만으로 "
            "고르지 말고, 후보 본문의 대상·행위·조건이 질문과 일치해야 합니다. "
            "직접 답하는 후보가 없거나 둘 이상으로 모호하면 policy_id를 NONE으로 "
            "반환하세요. confidence는 선택의 확실성입니다. JSON 객체 외에는 출력하지 "
            "마세요.\n"
            f"고객 질문: {state.query}\n"
            f"확인된 고객 조건: "
            f"{json.dumps(state.customer_conditions, ensure_ascii=False, sort_keys=True)}\n"
            f"후보 정책: {json.dumps(candidate_payload, ensure_ascii=False)}\n"
            '출력 스키마: {"policy_id":"후보 ID 또는 NONE",'
            '"confidence":0.0,"reason_code":"짧은 코드"}'
        )
        request_payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 3407,
            "max_tokens": 80,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        try:
            self.call_count += 1
            response_payload = await self._completion(request_payload)
            content = response_payload["choices"][0]["message"]["content"]
            decision = json.loads(content)
        except Exception as exc:
            result = self._needs_review(
                "simulation_selector_unavailable"
            )
            result.selector_metadata = {
                "error": type(exc).__name__,
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "llm_called": True,
            }
            return result
        latency_ms = (time.perf_counter() - started) * 1000
        policy_id = str(decision.get("policy_id", "NONE"))
        try:
            confidence = max(
                0.0,
                min(1.0, float(decision.get("confidence", 0))),
            )
        except (TypeError, ValueError):
            confidence = 0.0
        by_id = {
            candidate.node.id: candidate for candidate in selected
        }
        metadata = {
            "llm_called": True,
            "latency_ms": round(latency_ms, 3),
            "selected_policy_id": policy_id,
            "raw_confidence": confidence,
            "reason_code": str(
                decision.get("reason_code", "unspecified")
            )[:80],
            "candidate_ids": list(by_id),
            "prompt_candidate_count": len(by_id),
            "usage": response_payload.get("usage", {}),
        }
        if policy_id == "NONE":
            result = self._needs_review(
                "simulation_selector_no_answer"
            )
            result.selector_metadata = metadata
            return result
        candidate = by_id.get(policy_id)
        if candidate is None:
            result = self._needs_review(
                "simulation_selector_invalid_policy_id"
            )
            result.selector_metadata = metadata
            return result
        if confidence < self.confidence_threshold:
            result = self._needs_review(
                "simulation_selector_low_confidence"
            )
            result.confidence = confidence
            result.selector_metadata = metadata
            return result
        hard_reasons, missing = _policy_hard_rule_reasons(
            candidate,
            state,
        )
        if hard_reasons:
            result = self._needs_review(
                "simulation_selector_hard_rule_rejected"
            )
            result.reason_codes.extend(hard_reasons)
            result.selector_metadata = metadata
            return result
        label: PolicyRouteLabel = (
            "NEEDS_CONDITION" if missing else "APPLICABLE"
        )
        assessment = PolicyAssessment(
            node_id=candidate.node.id,
            label=label,
            score=confidence,
            required_checks=missing,
        )
        return PolicyRoutingResult(
            decision=(
                "evidence_only" if missing else "generate"
            ),
            confidence=confidence,
            reason_codes=[
                (
                    "missing_required_conditions"
                    if missing
                    else "synthetic_staging_simulation_only"
                )
            ],
            required_checks=missing,
            assessments=[assessment],
            accepted_node_ids=[candidate.node.id],
            model=self.model_id,
            revision=self.revision,
            threshold_version="simulation-llm-selector-v1",
            enforce_eligible=True,
            selector_metadata=metadata,
        )

    def _needs_review(self, reason: str) -> PolicyRoutingResult:
        return PolicyRoutingResult(
            decision="needs_review",
            confidence=0,
            reason_codes=[
                reason,
                "synthetic_staging_simulation_only",
            ],
            model=self.model_id,
            revision=self.revision,
            threshold_version="simulation-llm-selector-v1",
            enforce_eligible=True,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class SimulationLLMSemanticPolicyRouter(SimulationLLMPolicyRouter):
    """LLM separates one PRIMARY policy from supporting topical matches."""

    revision = "v4-semantic-primary-safe"

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        selected = list(candidates[: self.config.policy_top_k])
        if not selected:
            return self._needs_review(
                "simulation_semantic_selector_no_candidates"
            )
        if any(
            candidate.node.metadata.get("synthetic_evaluation_only") is not True
            for candidate in selected
        ):
            return self._needs_review(
                "simulation_semantic_selector_rejects_non_synthetic_policy"
            )

        hard_rule_results = {
            candidate.node.id: _policy_hard_rule_reasons(candidate, state)
            for candidate in selected
        }
        eligible = [
            candidate
            for candidate in selected
            if not hard_rule_results[candidate.node.id][0]
        ]
        if not eligible:
            result = self._needs_review(
                "simulation_semantic_selector_all_hard_rejected"
            )
            result.reason_codes.extend(
                sorted(
                    {
                        reason
                        for reasons, _ in hard_rule_results.values()
                        for reason in reasons
                    }
                )
            )
            return result

        candidate_payload = [
            {
                "policy_id": candidate.node.id,
                "title": candidate.node.title,
                "policy_text": candidate.node.text,
                "required_conditions": _required_conditions(candidate),
                "applicability_scope": candidate.node.metadata.get(
                    "applicability_scope",
                    {},
                ),
                "exclusion_scope": candidate.node.metadata.get(
                    "exclusion_scope",
                    [],
                ),
                "policy_role": candidate.node.metadata.get(
                    "policy_role",
                    "",
                ),
                "decision_focuses": candidate.node.metadata.get(
                    "decision_focuses",
                    [],
                ),
            }
            for candidate in eligible
        ]
        prompt = (
            "당신은 합성 고객센터 정책의 semantic PRIMARY adjudicator입니다. "
            "고객에게 답변하거나 정책에 없는 내용을 추론하지 마세요. 먼저 고객이 "
            "궁극적으로 요구한 정보·판정·행동을 한 문장으로 식별한 뒤 각 후보를 "
            "PRIMARY, SUPPORTING, IRRELEVANT 중 하나로 분류하세요. PRIMARY는 정책 "
            "본문만으로 고객이 요구한 정확한 결과를 직접 결정하는 후보입니다. "
            "SUPPORTING은 같은 업무의 선행 확인, 넓은 일반 규칙 또는 관련 절차지만 "
            "요구한 결과 자체를 결정하지 못하는 후보입니다. IRRELEVANT는 대상, "
            "행위, 수명주기 또는 요청 결과가 다릅니다. 단어와 카테고리가 겹치는 "
            "것만으로 PRIMARY를 선택하지 마세요. 정책에 명시되지 않은 보상, 금액, "
            "계산법, 기한, 기능, 제3자 권한을 대신 답할 수 있다고 판단하지 마세요. "
            "필수 고객 조건이 아직 확인되지 않은 것만으로 PRIMARY를 제외하지는 "
            "마세요. 정확한 PRIMARY가 하나일 때만 그 ID를 반환하고, 없거나 둘 "
            "이상이면 NONE을 반환하세요. 모든 후보를 정확히 한 번 평가하고 JSON "
            "객체 외에는 출력하지 마세요.\n"
            f"고객 질문: {state.query}\n"
            "확인된 고객 조건: "
            f"{json.dumps(state.customer_conditions, ensure_ascii=False, sort_keys=True)}\n"
            f"후보 정책: {json.dumps(candidate_payload, ensure_ascii=False)}\n"
            '출력 스키마: {"requested_outcome":"고객이 요구한 결과",'
            '"assessments":[{"policy_id":"후보 ID",'
            '"relationship":"PRIMARY|SUPPORTING|IRRELEVANT",'
            '"confidence":0.0,"reason_code":"짧은 코드"}],'
            '"primary_policy_id":"후보 ID 또는 NONE","confidence":0.0}'
        )
        request_payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 3407,
            "max_tokens": min(420, 80 + 42 * len(eligible)),
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        try:
            self.call_count += 1
            response_payload = await self._completion(request_payload)
            content = response_payload["choices"][0]["message"]["content"]
            decision = json.loads(content)
        except Exception as exc:
            result = self._needs_review(
                "simulation_semantic_selector_unavailable"
            )
            result.selector_metadata = {
                "error": type(exc).__name__,
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "llm_called": True,
            }
            return result

        latency_ms = (time.perf_counter() - started) * 1000
        by_id = {
            candidate.node.id: candidate for candidate in eligible
        }
        raw_assessments = decision.get("assessments", [])
        if not isinstance(raw_assessments, list):
            raw_assessments = []
        parsed: dict[str, dict[str, Any]] = {}
        duplicate_ids: set[str] = set()
        unknown_ids: set[str] = set()
        for item in raw_assessments:
            if not isinstance(item, dict):
                continue
            policy_id = str(item.get("policy_id", ""))
            if policy_id not in by_id:
                if policy_id:
                    unknown_ids.add(policy_id)
                continue
            if policy_id in parsed:
                duplicate_ids.add(policy_id)
                continue
            relationship = str(
                item.get("relationship", "IRRELEVANT")
            ).upper()
            if relationship not in {
                "PRIMARY",
                "SUPPORTING",
                "IRRELEVANT",
            }:
                relationship = "IRRELEVANT"
            try:
                confidence = min(
                    1.0,
                    max(0.0, float(item.get("confidence", 0))),
                )
            except (TypeError, ValueError):
                confidence = 0.0
            parsed[policy_id] = {
                "relationship": relationship,
                "confidence": confidence,
                "reason_code": str(
                    item.get("reason_code", "unspecified")
                )[:80],
            }

        declared_primary = str(
            decision.get("primary_policy_id", "NONE")
        )
        primary_ids = sorted(
            policy_id
            for policy_id, item in parsed.items()
            if item["relationship"] == "PRIMARY"
        )
        missing_assessment_ids = sorted(set(by_id) - set(parsed))
        try:
            overall_confidence = min(
                1.0,
                max(0.0, float(decision.get("confidence", 0))),
            )
        except (TypeError, ValueError):
            overall_confidence = 0.0
        metadata = {
            "llm_called": True,
            "latency_ms": round(latency_ms, 3),
            "requested_outcome": str(
                decision.get("requested_outcome", "")
            )[:240],
            "declared_primary_policy_id": declared_primary,
            "primary_policy_ids": primary_ids,
            "raw_confidence": overall_confidence,
            "candidate_ids": list(by_id),
            "missing_assessment_ids": missing_assessment_ids,
            "duplicate_assessment_ids": sorted(duplicate_ids),
            "unknown_assessment_ids": sorted(unknown_ids),
            "raw_assessments": [
                {"policy_id": policy_id, **item}
                for policy_id, item in parsed.items()
            ],
            "prompt_candidate_count": len(by_id),
            "usage": response_payload.get("usage", {}),
        }
        structurally_valid = (
            not missing_assessment_ids
            and not duplicate_ids
            and not unknown_ids
            and len(primary_ids) == 1
            and declared_primary == primary_ids[0]
            and overall_confidence >= self.confidence_threshold
            and (
                parsed[primary_ids[0]]["confidence"]
                >= self.confidence_threshold
            )
        )
        if not structurally_valid:
            reason = (
                "simulation_semantic_selector_no_primary"
                if not primary_ids and declared_primary == "NONE"
                else "simulation_semantic_selector_invalid_consensus"
            )
            result = self._needs_review(reason)
            result.selector_metadata = metadata
            return result

        policy_id = primary_ids[0]
        hard_reasons, missing = hard_rule_results[policy_id]
        if hard_reasons:
            result = self._needs_review(
                "simulation_semantic_selector_hard_rule_rejected"
            )
            result.reason_codes.extend(hard_reasons)
            result.selector_metadata = metadata
            return result
        label: PolicyRouteLabel = (
            "NEEDS_CONDITION" if missing else "APPLICABLE"
        )
        assessments = [
            PolicyAssessment(
                node_id=candidate_id,
                label=(
                    label
                    if candidate_id == policy_id
                    else "IRRELEVANT"
                ),
                score=float(item["confidence"]),
                reason_codes=[str(item["reason_code"])],
                required_checks=(
                    list(missing)
                    if candidate_id == policy_id
                    else []
                ),
            )
            for candidate_id, item in parsed.items()
        ]
        metadata["selected_policy_id"] = policy_id
        return PolicyRoutingResult(
            decision="evidence_only" if missing else "generate",
            confidence=overall_confidence,
            reason_codes=[
                (
                    "missing_required_conditions"
                    if missing
                    else "synthetic_staging_simulation_only"
                )
            ],
            required_checks=missing,
            assessments=assessments,
            accepted_node_ids=[policy_id],
            model=(
                f"simulation-llm-semantic-selector:{self.model}"
            ),
            revision=self.revision,
            threshold_version="simulation-llm-semantic-selector-v1",
            enforce_eligible=True,
            selector_metadata=metadata,
        )


class SimulationLLMPolicyRelevanceRouter(PolicyRouter):
    """LLM labels each candidate's relevance; deterministic code routes it."""

    revision = "v3-pair-relevance-safe"
    enforce_eligible = True

    def __init__(
        self,
        config: RouterConfig,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 3.0,
        confidence_threshold: float = 0.8,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model
        self.model_id = (
            f"simulation-llm-pair-relevance:{model}"
        )
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.confidence_threshold = confidence_threshold
        self._client = client
        self.call_count = 0

    @property
    def headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.api_key}"}
            if self.api_key
            else {}
        )

    async def _completion(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._client is not None:
            response = await self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=self.headers,
            )
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                headers=self.headers,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                )
        response.raise_for_status()
        return response.json()

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        selected = list(
            candidates[: self.config.policy_top_k]
        )
        if not selected:
            return self._needs_review(
                "simulation_pair_selector_no_candidates"
            )
        if any(
            candidate.node.metadata.get(
                "synthetic_evaluation_only"
            )
            is not True
            for candidate in selected
        ):
            return self._needs_review(
                "simulation_pair_selector_rejects_non_synthetic_policy"
            )

        hard_rule_results: dict[
            str, tuple[list[str], list[str]]
        ] = {
            candidate.node.id: _policy_hard_rule_reasons(
                candidate,
                state,
            )
            for candidate in selected
        }
        eligible = [
            candidate
            for candidate in selected
            if not hard_rule_results[candidate.node.id][0]
        ]
        if not eligible:
            return self._hard_rejected_result(
                selected,
                hard_rule_results,
            )

        candidate_payload = [
            {
                "policy_id": candidate.node.id,
                "title": candidate.node.title,
                "policy_text": candidate.node.text,
                "required_conditions": _required_conditions(
                    candidate
                ),
                "applicability_scope": (
                    candidate.node.metadata.get(
                        "applicability_scope",
                        {},
                    )
                ),
                "exclusion_scope": (
                    candidate.node.metadata.get(
                        "exclusion_scope",
                        [],
                    )
                ),
            }
            for candidate in eligible
        ]
        prompt = (
            "당신은 합성 고객센터 정책의 pair relevance judge입니다. "
            "고객에게 답변하지 마세요. 각 후보를 서로 독립적으로 보고 고객 질문을 "
            "직접 다루면 RELEVANT, 같은 업무이거나 단어만 겹치지만 직접 적용되지 "
            "않으면 IRRELEVANT로 판정하세요. 필수 조건이 아직 확인되지 않았다는 "
            "이유만으로 IRRELEVANT로 만들지 마세요. 적용 조건 충족 여부와 최종 "
            "generate/evidence_only 판정은 시스템 코드가 수행합니다. 모든 후보 ID를 "
            "정확히 한 번 포함하고 JSON 객체 외에는 출력하지 마세요.\n"
            f"고객 질문: {state.query}\n"
            "확인된 고객 조건: "
            f"{json.dumps(state.customer_conditions, ensure_ascii=False, sort_keys=True)}\n"
            f"후보 정책: {json.dumps(candidate_payload, ensure_ascii=False)}\n"
            '출력 스키마: {"assessments":[{"policy_id":"후보 ID",'
            '"label":"RELEVANT|IRRELEVANT","confidence":0.0,'
            '"reason_code":"짧은 코드"}]}'
        )
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0,
            "seed": 3407,
            "max_tokens": min(
                320,
                40 + 34 * len(eligible),
            ),
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {
                "enable_thinking": False
            },
        }
        started = time.perf_counter()
        try:
            self.call_count += 1
            response_payload = await self._completion(
                request_payload
            )
            content = response_payload["choices"][0][
                "message"
            ]["content"]
            decision = json.loads(content)
        except Exception as exc:
            result = self._needs_review(
                "simulation_pair_selector_unavailable"
            )
            result.selector_metadata = {
                "error": type(exc).__name__,
                "latency_ms": round(
                    (
                        time.perf_counter() - started
                    )
                    * 1000,
                    3,
                ),
                "llm_called": True,
            }
            return result

        latency_ms = (
            time.perf_counter() - started
        ) * 1000
        by_id = {
            candidate.node.id: candidate
            for candidate in selected
        }
        raw_assessments = decision.get(
            "assessments",
            [],
        )
        if not isinstance(raw_assessments, list):
            raw_assessments = []
        parsed: dict[str, dict[str, Any]] = {}
        duplicate_ids: set[str] = set()
        unknown_ids: set[str] = set()
        for item in raw_assessments:
            if not isinstance(item, dict):
                continue
            policy_id = str(item.get("policy_id", ""))
            if policy_id not in by_id:
                if policy_id:
                    unknown_ids.add(policy_id)
                continue
            if policy_id in parsed:
                duplicate_ids.add(policy_id)
                continue
            try:
                confidence = min(
                    1.0,
                    max(
                        0.0,
                        float(
                            item.get("confidence", 0)
                        ),
                    ),
                )
            except (TypeError, ValueError):
                confidence = 0.0
            parsed[policy_id] = {
                "label": str(
                    item.get(
                        "label",
                        "IRRELEVANT",
                    )
                ).upper(),
                "confidence": confidence,
                "reason_code": str(
                    item.get(
                        "reason_code",
                        "unspecified",
                    )
                )[:80],
            }

        assessments: list[PolicyAssessment] = []
        relevant_ids: list[str] = []
        for candidate in selected:
            policy_id = candidate.node.id
            hard_reasons, missing = hard_rule_results[
                policy_id
            ]
            item = parsed.get(policy_id)
            score = (
                float(item["confidence"])
                if item is not None
                else 0.0
            )
            reasons = list(hard_reasons)
            if item is None:
                reasons.append(
                    "simulation_pair_selector_missing_assessment"
                )
                label: PolicyRouteLabel = "IRRELEVANT"
            elif (
                item["label"] != "RELEVANT"
                or score < self.confidence_threshold
            ):
                label = "IRRELEVANT"
                reasons.append(
                    (
                        "simulation_pair_selector_low_confidence"
                        if item["label"] == "RELEVANT"
                        else "simulation_pair_selector_irrelevant"
                    )
                )
            elif hard_reasons:
                label = "IRRELEVANT"
            elif missing:
                label = "NEEDS_CONDITION"
                relevant_ids.append(policy_id)
            else:
                label = "APPLICABLE"
                relevant_ids.append(policy_id)
            assessments.append(
                PolicyAssessment(
                    node_id=policy_id,
                    label=label,
                    score=round(score, 4),
                    reason_codes=reasons,
                    required_checks=list(missing),
                )
            )

        chosen_id, resolution_reason = (
            _resolve_single_relevant_policy(
                relevant_ids,
                by_id,
            )
        )
        metadata = {
            "llm_called": True,
            "latency_ms": round(latency_ms, 3),
            "candidate_ids": list(by_id),
            "eligible_candidate_ids": [
                item.node.id for item in eligible
            ],
            "relevant_policy_ids": relevant_ids,
            "selected_policy_id": chosen_id,
            "resolution_reason": resolution_reason,
            "missing_assessment_ids": sorted(
                set(by_id) - set(parsed)
            ),
            "duplicate_assessment_ids": sorted(
                duplicate_ids
            ),
            "unknown_assessment_ids": sorted(
                unknown_ids
            ),
            "raw_assessments": [
                {
                    "policy_id": policy_id,
                    **item,
                }
                for policy_id, item in parsed.items()
            ],
            "prompt_candidate_count": len(eligible),
            "usage": response_payload.get(
                "usage",
                {},
            ),
        }
        if chosen_id is None:
            result = self._needs_review(
                resolution_reason
            )
            result.assessments = assessments
            result.selector_metadata = metadata
            return result

        chosen_assessment = next(
            item
            for item in assessments
            if item.node_id == chosen_id
        )
        chosen_candidate = by_id[chosen_id]
        missing = hard_rule_results[chosen_id][1]
        return PolicyRoutingResult(
            decision=(
                "evidence_only"
                if missing
                else "generate"
            ),
            confidence=chosen_assessment.score,
            reason_codes=[
                (
                    "missing_required_conditions"
                    if missing
                    else "synthetic_staging_simulation_only"
                )
            ],
            required_checks=list(missing),
            assessments=assessments,
            accepted_node_ids=[
                chosen_candidate.node.id
            ],
            model=self.model_id,
            revision=self.revision,
            threshold_version=(
                "simulation-llm-pair-relevance-v1"
            ),
            enforce_eligible=True,
            selector_metadata=metadata,
        )

    def _hard_rejected_result(
        self,
        selected: Sequence[SearchCandidate],
        hard_rule_results: dict[
            str, tuple[list[str], list[str]]
        ],
    ) -> PolicyRoutingResult:
        result = self._needs_review(
            "simulation_pair_selector_hard_rule_rejected"
        )
        result.assessments = [
            PolicyAssessment(
                node_id=candidate.node.id,
                label="IRRELEVANT",
                score=0,
                reason_codes=list(
                    hard_rule_results[
                        candidate.node.id
                    ][0]
                ),
                required_checks=list(
                    hard_rule_results[
                        candidate.node.id
                    ][1]
                ),
            )
            for candidate in selected
        ]
        result.selector_metadata = {
            "llm_called": False,
            "candidate_ids": [
                candidate.node.id
                for candidate in selected
            ],
            "hard_rule_short_circuit": True,
        }
        return result

    def _needs_review(
        self,
        reason: str,
    ) -> PolicyRoutingResult:
        return PolicyRoutingResult(
            decision="needs_review",
            confidence=0,
            reason_codes=[
                reason,
                "synthetic_staging_simulation_only",
            ],
            model=self.model_id,
            revision=self.revision,
            threshold_version=(
                "simulation-llm-pair-relevance-v1"
            ),
            enforce_eligible=True,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def _resolve_single_relevant_policy(
    relevant_ids: Sequence[str],
    by_id: dict[str, SearchCandidate],
) -> tuple[str | None, str]:
    unique = list(dict.fromkeys(relevant_ids))
    if not unique:
        return None, "simulation_pair_selector_no_answer"
    if len(unique) == 1:
        return unique[0], "single_relevant_policy"

    groups = {
        str(
            by_id[policy_id].node.metadata.get(
                "conflict_group",
                "",
            )
        )
        for policy_id in unique
    }
    if len(groups) == 1 and "" not in groups:
        ranked = sorted(
            (
                int(
                    by_id[policy_id].node.metadata.get(
                        "precedence",
                        0,
                    )
                ),
                policy_id,
            )
            for policy_id in unique
        )
        if (
            len(ranked) == 1
            or ranked[-1][0] > ranked[-2][0]
        ):
            return (
                ranked[-1][1],
                "conflict_group_precedence",
            )
    return None, "simulation_pair_selector_ambiguous"


def _explicit_conflicts(
    candidates: Sequence[SearchCandidate],
    assessments: Sequence[PolicyAssessment],
) -> list[str]:
    relevant = {item.node_id for item in assessments if item.label != "IRRELEVANT"}
    groups: dict[str, set[str]] = {}
    for candidate in candidates:
        if candidate.node.id not in relevant:
            continue
        group = candidate.node.metadata.get("conflict_group")
        value = candidate.node.metadata.get("policy_value")
        if group and value is not None:
            groups.setdefault(str(group), set()).add(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return [f"conflict_group:{group}" for group, values in groups.items() if len(values) > 1]


class RemotePolicyRouter(PolicyRouter):
    def __init__(self, urls: Sequence[str], timeout_seconds: float = 1.0) -> None:
        self.urls = tuple(url.rstrip("/") for url in urls if url.strip())
        if not self.urls:
            raise ValueError("at least one router worker URL is required")
        self._client = httpx.AsyncClient(timeout=timeout_seconds)
        self._lock = asyncio.Lock()
        self._next = 0
        self.model_id = "remote-policy-router"
        self.revision = "unknown"
        self.enforce_eligible = False

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        async with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self.urls)
        payload = {
            "state": state.model_dump(mode="json"),
            "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
        }
        errors: list[str] = []
        for offset in range(len(self.urls)):
            url = self.urls[(start + offset) % len(self.urls)]
            try:
                response = await self._client.post(f"{url}/v1/route/policies", json=payload)
                response.raise_for_status()
                result = PolicyRoutingResult.model_validate(response.json())
                self.model_id = result.model
                self.revision = result.revision
                self.enforce_eligible = result.enforce_eligible
                return result
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{url}:{type(exc).__name__}")
        raise RuntimeError(f"all router workers failed ({', '.join(errors)})")

    async def route_query(
        self,
        text: str,
        tenant_id: str,
        knowledge_version: str | None = None,
        mode: str | None = None,
    ) -> QueryRoutingResult:
        async with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self.urls)
        errors: list[str] = []
        for offset in range(len(self.urls)):
            url = self.urls[(start + offset) % len(self.urls)]
            try:
                response = await self._client.post(
                    f"{url}/v1/route/query",
                    json={
                        "text": text,
                        "tenant_id": tenant_id,
                        "knowledge_version": knowledge_version,
                        "mode": mode,
                    },
                )
                response.raise_for_status()
                return QueryRoutingResult.model_validate(response.json())
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{url}:{type(exc).__name__}")
        raise RuntimeError(f"all query router workers failed ({', '.join(errors)})")

    async def health(self) -> dict[str, Any]:
        workers = []
        for url in self.urls:
            try:
                response = await self._client.get(f"{url}/health")
                response.raise_for_status()
                workers.append({"url": url, "healthy": True, **response.json()})
            except (httpx.HTTPError, ValueError) as exc:
                workers.append({"url": url, "healthy": False, "error": type(exc).__name__})
        return {"status": "ok" if any(item["healthy"] for item in workers) else "unavailable", "workers": workers}

    async def close(self) -> None:
        await self._client.aclose()


class OnnxPolicyRouter(PolicyRouter):
    def __init__(
        self,
        model_path: str | Path,
        manifest: RouterManifest,
        config: RouterConfig | None = None,
    ) -> None:
        try:
            import onnxruntime
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install the 'router' extra to load the ONNX policy router") from exc
        self.config = config or RouterConfig()
        self.manifest = manifest
        self.model_id = manifest.model
        self.revision = manifest.revision
        self.enforce_eligible = manifest.enforce_eligible
        self._tokenizer = AutoTokenizer.from_pretrained(
            manifest.base_model,
            revision=manifest.base_revision,
            trust_remote_code=False,
        )
        session_options = onnxruntime.SessionOptions()
        session_options.intra_op_num_threads = int(
            os.getenv("ROUTER_ONNX_INTRA_OP_THREADS", "4")
        )
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self._session = onnxruntime.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

    async def route(
        self,
        state: ConversationState,
        candidates: Sequence[SearchCandidate],
    ) -> PolicyRoutingResult:
        return await asyncio.to_thread(self._route_sync, state, list(candidates))

    async def route_batch(
        self,
        requests: Sequence[tuple[ConversationState, Sequence[SearchCandidate]]],
    ) -> list[PolicyRoutingResult]:
        normalized = [(state, list(candidates)) for state, candidates in requests]
        return await asyncio.to_thread(self._route_batch_sync, normalized)

    def _route_sync(
        self,
        state: ConversationState,
        candidates: list[SearchCandidate],
    ) -> PolicyRoutingResult:
        return self._route_batch_sync([(state, candidates)])[0]

    def _route_batch_sync(
        self,
        requests: list[tuple[ConversationState, list[SearchCandidate]]],
    ) -> list[PolicyRoutingResult]:
        import numpy as np

        groups = [candidates[: self.config.policy_top_k] for _, candidates in requests]
        queries: list[str] = []
        documents: list[str] = []
        for (state, _), selected in zip(requests, groups, strict=True):
            if self.manifest.input_contract == "policy-scope-direct-v1":
                router_query = format_policy_scope_router_query(
                    state.query,
                    state.customer_conditions,
                )
            else:
                router_query = format_policy_router_query(
                    state.query,
                    state.intent,
                    state.entities,
                    state.customer_conditions,
                )
            queries.extend([router_query] * len(selected))
            documents.extend(format_policy_router_document(candidate) for candidate in selected)
        if not documents:
            return [self._empty_result() for _ in requests]
        encoded = self._tokenizer(
            queries,
            documents,
            padding=(
                "max_length"
                if self.manifest.input_sequence_length
                else True
            ),
            truncation="longest_first",
            max_length=(
                self.manifest.input_sequence_length
                or self.config.max_pair_tokens
            ),
            return_tensors="np",
        )
        input_names = {item.name for item in self._session.get_inputs()}
        feed = {key: value for key, value in encoded.items() if key in input_names}
        logits = self._session.run(None, feed)[0]
        primary_relevance = "PRIMARY" in self.manifest.label_map
        primary_ranking_scores = None
        if (
            primary_relevance
            and self.manifest.classifier_head == "softmax"
        ):
            primary_index = self.manifest.label_map["PRIMARY"]
            not_primary_index = self.manifest.label_map["NOT_PRIMARY"]
            primary_ranking_scores = (
                logits[:, primary_index]
                - logits[:, not_primary_index]
            )
        if self.manifest.classifier_head == "scalar_sigmoid":
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise ValueError(
                    "scalar_sigmoid ONNX output must have shape [batch, 1]"
                )
            primary_ranking_scores = (
                logits[:, 0] if primary_relevance else None
            )
            clipped = np.clip(logits, -60.0, 60.0)
            probabilities = 1.0 / (1.0 + np.exp(-clipped))
        else:
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = (
                np.exp(logits)
                / np.exp(logits).sum(axis=1, keepdims=True)
            )
        applicable_index = self.manifest.label_map.get(
            "PRIMARY",
            self.manifest.label_map.get(
                "RELEVANT",
                self.manifest.label_map.get(
                    "APPLICABLE",
                    0,
                ),
            ),
        )
        if self.manifest.isotonic_x and len(self.manifest.isotonic_x) == len(self.manifest.isotonic_y):
            probabilities[:, applicable_index] = np.interp(
                probabilities[:, applicable_index],
                np.asarray(self.manifest.isotonic_x),
                np.asarray(self.manifest.isotonic_y),
            )
        results: list[PolicyRoutingResult] = []
        offset = 0
        for (state, _), selected in zip(requests, groups, strict=True):
            if not selected:
                results.append(self._empty_result())
                continue
            end = offset + len(selected)
            results.append(
                self._build_result(
                    state,
                    selected,
                    probabilities[offset:end],
                    (
                        primary_ranking_scores[offset:end]
                        if primary_ranking_scores is not None
                        else None
                    ),
                )
            )
            offset = end
        return results

    def _empty_result(self) -> PolicyRoutingResult:
        return PolicyRoutingResult(
            decision="needs_review",
            confidence=0,
            reason_codes=["no_applicable_policy"],
            model=self.model_id,
            revision=self.revision,
            threshold_version=self.manifest.threshold_version,
            enforce_eligible=self.enforce_eligible,
        )

    def _build_result(
        self,
        state: ConversationState,
        selected: list[SearchCandidate],
        probabilities: Any,
        primary_ranking_scores: Any | None = None,
    ) -> PolicyRoutingResult:
        if not selected:
            return PolicyRoutingResult(
                decision="needs_review",
                confidence=0,
                reason_codes=["no_applicable_policy"],
                model=self.model_id,
                revision=self.revision,
                threshold_version=self.manifest.threshold_version,
                enforce_eligible=self.enforce_eligible,
            )
        inverse_labels = {index: label for label, index in self.manifest.label_map.items()}
        allow_threshold, needs_threshold = self.manifest.thresholds(state.tenant_id)
        primary_relevance = (
            "PRIMARY"
            in self.manifest.label_map
        )
        binary_relevance = (
            primary_relevance
            or "RELEVANT"
            in self.manifest.label_map
        )
        assessments: list[PolicyAssessment] = []
        for candidate, row in zip(selected, probabilities, strict=True):
            hard_reasons, missing = _policy_hard_rule_reasons(candidate, state)
            checks: list[str] = list(missing)
            if binary_relevance:
                relevant_index = (
                    self.manifest.label_map[
                        "PRIMARY"
                    ]
                    if primary_relevance
                    else self.manifest.label_map[
                        "RELEVANT"
                    ]
                )
                score = float(row[relevant_index])
                if hard_reasons or score < allow_threshold:
                    label: PolicyRouteLabel = "IRRELEVANT"
                elif missing:
                    label = "NEEDS_CONDITION"
                else:
                    label = "APPLICABLE"
            else:
                index = int(row.argmax())
                raw_label = inverse_labels.get(index, "IRRELEVANT")
                label = (
                    raw_label
                    if raw_label
                    in {"APPLICABLE", "NEEDS_CONDITION", "IRRELEVANT"}
                    else "IRRELEVANT"
                )
                score = float(row[index])
                if hard_reasons:
                    label = "IRRELEVANT"
                elif missing and label != "IRRELEVANT":
                    label = "NEEDS_CONDITION"
                elif label == "APPLICABLE" and score < allow_threshold:
                    label = (
                        "NEEDS_CONDITION"
                        if score >= needs_threshold
                        else "IRRELEVANT"
                    )
            reasons = list(hard_reasons)
            if label == "IRRELEVANT" and not reasons:
                reasons.append(
                    (
                        "encoder_not_primary"
                        if primary_relevance
                        else "encoder_irrelevant"
                    )
                )
            assessments.append(
                PolicyAssessment(
                    node_id=candidate.node.id,
                    label=label,
                    score=round(score, 4),
                    reason_codes=reasons,
                    required_checks=checks,
                )
            )
        conflicts = _explicit_conflicts(selected, assessments)
        applicable = [item for item in assessments if item.label == "APPLICABLE"]
        conditional = [item for item in assessments if item.label == "NEEDS_CONDITION"]
        selector_metadata: dict[str, Any] = {}
        if (
            primary_relevance
            and len(applicable) + len(conditional)
            > 1
        ):
            eligible_assessments = {
                item.node_id: item
                for item in [*applicable, *conditional]
            }
            ranking_scores = {
                candidate.node.id: (
                    float(primary_ranking_scores[index])
                    if primary_ranking_scores is not None
                    else eligible_assessments[candidate.node.id].score
                )
                for index, candidate in enumerate(selected)
                if candidate.node.id in eligible_assessments
            }
            selection = select_primary_with_contract(
                [
                    {
                        "policy_id": candidate.node.id,
                        "ranking_score": ranking_scores[candidate.node.id],
                        "policy_required_conditions": _required_conditions(
                            candidate
                        ),
                        "policy_metadata": candidate.node.metadata,
                    }
                    for candidate in selected
                    if candidate.node.id in eligible_assessments
                ],
                query=state.query,
                customer_conditions=state.customer_conditions,
                score_key="ranking_score",
                maximum_focus_override_gap=float(
                    os.getenv(
                        "PRIMARY_ROUTER_FOCUS_MAX_LOGIT_GAP",
                        (
                            "1.25"
                            if primary_ranking_scores is not None
                            else "0.25"
                        ),
                    )
                ),
            )
            selector_metadata = selection.model_dump(mode="json")
            chosen = eligible_assessments.get(
                selection.selected_id or ""
            )
            focus_resolved = selection.reason_code in {
                "policy_focus_confirmed",
                "policy_focus_override",
            }
            ranked = sorted(
                [*applicable, *conditional],
                key=lambda item: (
                    -ranking_scores[item.node_id],
                    item.node_id,
                ),
            )
            margin = (
                ranking_scores[ranked[0].node_id]
                - ranking_scores[ranked[1].node_id]
            )
            minimum_margin = float(
                os.getenv(
                    (
                        "PRIMARY_ROUTER_MIN_LOGIT_MARGIN"
                        if primary_ranking_scores is not None
                        else "PRIMARY_ROUTER_MIN_MARGIN"
                    ),
                    "0.05",
                )
            )
            if chosen is not None and (
                focus_resolved or margin >= minimum_margin
            ):
                applicable = (
                    [chosen]
                    if chosen.label == "APPLICABLE"
                    else []
                )
                conditional = (
                    [chosen]
                    if chosen.label
                    == "NEEDS_CONDITION"
                    else []
                )
            else:
                conflicts = [
                    (
                        "primary_score_margin_below_threshold"
                        if chosen is not None
                        else selection.reason_code
                    )
                ]
        if conflicts:
            decision: RoutingDecision = "needs_review"
            reasons = ["policy_conflict", *conflicts]
            accepted: list[str] = []
        elif applicable:
            decision = "generate"
            reasons = []
            accepted = [item.node_id for item in applicable]
        elif conditional:
            decision = "evidence_only"
            reasons = ["missing_required_conditions"]
            accepted = [item.node_id for item in conditional]
        else:
            decision = "needs_review"
            reasons = ["no_applicable_policy"]
            accepted = []
        return PolicyRoutingResult(
            decision=decision,
            confidence=max((item.score for item in applicable or conditional), default=0),
            reason_codes=reasons,
            required_checks=list(
                dict.fromkeys(check for item in conditional for check in item.required_checks)
            ),
            assessments=assessments,
            accepted_node_ids=accepted,
            model=self.model_id,
            revision=self.revision,
            threshold_version=self.manifest.threshold_version,
            enforce_eligible=self.enforce_eligible,
            selector_metadata=selector_metadata,
        )


class OnnxQueryRouter:
    def __init__(self, model_path: str | Path, manifest: QueryRouterManifest) -> None:
        try:
            import onnxruntime
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install the 'router' extra to load the ONNX query router") from exc
        self.manifest = manifest
        self._tokenizer = AutoTokenizer.from_pretrained(
            manifest.base_model,
            revision=manifest.base_revision,
            trust_remote_code=False,
        )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = int(
            os.getenv("QUERY_ROUTER_ONNX_INTRA_OP_THREADS", "2")
        )
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self._session = onnxruntime.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    async def route(self, text: str, tenant_id: str) -> QueryRoutingResult:
        return await asyncio.to_thread(self._route_sync, text)

    def _route_sync(self, text: str) -> QueryRoutingResult:
        import numpy as np

        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=256,
            return_tensors="np",
        )
        input_names = {item.name for item in self._session.get_inputs()}
        logits = self._session.run(
            None, {key: value for key, value in encoded.items() if key in input_names}
        )[0][0]
        probabilities = 1 / (1 + np.exp(-logits))
        inverse = {index: label for label, index in self.manifest.label_map.items()}
        candidates = {
            inverse[index]: round(float(score), 4)
            for index, score in enumerate(probabilities)
            if index in inverse
            and inverse[index] != "unknown"
            and score
            >= self.manifest.thresholds.get(
                inverse[index], self.manifest.threshold
            )
        }
        unknown_index = self.manifest.label_map.get("unknown")
        unknown_probability = (
            float(probabilities[unknown_index])
            if unknown_index is not None
            else max(0.0, 1 - float(probabilities.max(initial=0)))
        )
        unknown_threshold = self.manifest.thresholds.get(
            "unknown", self.manifest.threshold
        )
        if unknown_probability >= unknown_threshold:
            return QueryRoutingResult(
                unknown_score=round(unknown_probability, 4),
                model=self.manifest.model,
                revision=self.manifest.revision,
                decision_source="encoder",
                threshold_version=self.manifest.threshold_version,
                reason_codes=["explicit_unknown"],
            )
        if not candidates:
            return QueryRoutingResult(
                unknown_score=round(unknown_probability, 4),
                model=self.manifest.model,
                revision=self.manifest.revision,
                decision_source="encoder",
                threshold_version=self.manifest.threshold_version,
                reason_codes=["below_all_intent_thresholds"],
            )
        primary = max(candidates, key=candidates.get)  # type: ignore[arg-type]
        return QueryRoutingResult(
            primary_intent=primary,
            intent_candidates=dict(sorted(candidates.items(), key=lambda item: (-item[1], item[0]))),
            unknown_score=round(max(0.0, 1 - max(candidates.values())), 4),
            model=self.manifest.model,
            revision=self.manifest.revision,
            decision_source="encoder",
            threshold_version=self.manifest.threshold_version,
        )


def load_router_manifest(path: str | Path | None) -> RouterManifest | None:
    if not path:
        return None
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None
    return RouterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def load_query_router_manifest(path: str | Path | None) -> QueryRouterManifest | None:
    if not path:
        return None
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None
    return QueryRouterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def build_policy_router(config: RouterConfig) -> PolicyRouter:
    if os.getenv("RAG_POLICY_SIMULATION_MODE", "off").lower() == "staging":
        selector = os.getenv(
            "SIMULATION_POLICY_SELECTOR",
            "rule",
        ).lower()
        if selector == "remote":
            urls = [
                url
                for url in os.getenv("ROUTER_SERVICE_URLS", "").split(",")
                if url.strip()
            ]
            if len(urls) < 2:
                raise ValueError(
                    "remote simulation selector requires at least two "
                    "ROUTER_SERVICE_URLS"
                )
            return RemotePolicyRouter(
                urls,
                timeout_seconds=float(
                    os.getenv("ROUTER_TIMEOUT_SECONDS", "1.0")
                ),
            )
        if selector == "llm":
            base_url = os.getenv("VLLM_BASE_URL")
            model = os.getenv("VLLM_MODEL")
            if not base_url or not model:
                raise ValueError(
                    "LLM simulation selector requires VLLM_BASE_URL and VLLM_MODEL"
                )
            return SimulationLLMPolicyRouter(
                config,
                base_url=base_url,
                model=model,
                api_key=os.getenv("VLLM_API_KEY"),
                timeout_seconds=float(
                    os.getenv(
                        "SIMULATION_SELECTOR_TIMEOUT_SECONDS",
                        "3.0",
                    )
                ),
                confidence_threshold=float(
                    os.getenv(
                        "SIMULATION_SELECTOR_CONFIDENCE_THRESHOLD",
                        "0.8",
                    )
                ),
            )
        if selector != "rule":
            raise ValueError(
                "SIMULATION_POLICY_SELECTOR must be rule, remote, or llm"
            )
        return StagingSimulationPolicyRouter(config)
    urls = [url for url in os.getenv("ROUTER_SERVICE_URLS", "").split(",") if url.strip()]
    if urls:
        return RemotePolicyRouter(urls, timeout_seconds=float(os.getenv("ROUTER_TIMEOUT_SECONDS", "1.0")))
    manifest = load_router_manifest(os.getenv("ROUTER_MANIFEST_PATH"))
    return RulePolicyRouter(config, manifest)
