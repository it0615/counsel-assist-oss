from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from counsel_assist.models import KnowledgeNode, SearchCandidate


APPROVED_TEMPLATE_CONTRACT_VERSION = "approved-template-contract-v2"
SIMULATION_TEMPLATE_CONTRACT_VERSION = "simulation-template-contract-v1"
APPROVED_TEMPLATE_MAX_CHARS = 240
UNSAFE_TEMPLATE_PROMISES = (
    "처리했습니다",
    "접수했습니다",
    "변경했습니다",
    "바로 처리하겠습니다",
    "즉시 처리하겠습니다",
    "완료하겠습니다",
    "환불 완료했습니다",
)
NUMERIC_POLICY_CLAIM_PATTERN = re.compile(
    r"\d[\d,.]*(?:\s*[~～-]\s*\d[\d,.]*)?\s*"
    r"(?:원|영업일|일|개월|년|시간|시|회|건|개|명|대|GB|기가|%)"
)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalized_claim(value: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", value.lower())


def _parse_aware_datetime(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _path_has_template_binding(
    paths: Iterable[list[str]],
    policy_id: str,
    template_id: str,
) -> bool:
    for path in paths:
        for index in range(0, max(0, len(path) - 2), 2):
            source, relation, target = path[index : index + 3]
            if relation != "HAS_TEMPLATE":
                continue
            if (source, target) in {
                (policy_id, template_id),
                (template_id, policy_id),
            }:
                return True
    return False


def _has_template_binding(
    candidates: Iterable[SearchCandidate],
    policy_id: str,
    template_id: str,
) -> bool:
    return any(
        _path_has_template_binding(
            candidate.graph_paths,
            policy_id,
            template_id,
        )
        for candidate in candidates
    )


@dataclass(frozen=True)
class TemplateCandidateAudit:
    template_id: str
    passed: bool
    reason_codes: tuple[str, ...]
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ApprovedTemplateSelection:
    candidate: SearchCandidate | None
    policy: KnowledgeNode | None
    reason_codes: tuple[str, ...]
    audits: tuple[TemplateCandidateAudit, ...]
    contract_version: str = APPROVED_TEMPLATE_CONTRACT_VERSION

    @property
    def passed(self) -> bool:
        return self.candidate is not None and not self.reason_codes


def _audit_candidate(
    candidate: SearchCandidate,
    policy: KnowledgeNode,
    all_candidates: list[SearchCandidate],
    *,
    now: datetime,
    max_chars: int,
) -> TemplateCandidateAudit:
    node = candidate.node
    metadata = node.metadata
    reasons: list[str] = []
    policy_text_hash = text_sha256(policy.text)
    template_text_hash = text_sha256(node.text)

    if node.tenant_id != policy.tenant_id:
        reasons.append("template_tenant_mismatch")
    if node.version != policy.version:
        reasons.append("template_version_mismatch")
    if not node.active:
        reasons.append("template_inactive")
    if node.evidence_role != "authoritative":
        reasons.append("template_not_authoritative")
    if node.policy_eligible:
        reasons.append("template_policy_eligible_forbidden")
    if metadata.get("policy_id") != policy.id:
        reasons.append("template_policy_id_mismatch")
    if not _has_template_binding(all_candidates, policy.id, node.id):
        reasons.append("template_graph_binding_missing")

    if metadata.get("template_eligible") is not True:
        reasons.append("template_not_eligible")
    if metadata.get("approval_status") != "approved":
        reasons.append("template_not_approved")
    if metadata.get("human_approved") is not True:
        reasons.append("template_human_approval_missing")
    if metadata.get("approval_scope") != "verbatim_customer_response":
        reasons.append("template_approval_scope_invalid")
    if not isinstance(metadata.get("approved_by"), str) or not str(
        metadata.get("approved_by")
    ).strip():
        reasons.append("template_approver_missing")

    approved_at = _parse_aware_datetime(metadata.get("approved_at"))
    if approved_at is None:
        reasons.append("template_approved_at_invalid")
    elif approved_at > now:
        reasons.append("template_approved_at_in_future")
    policy_updated_at = _parse_aware_datetime(policy.metadata.get("updated_at"))
    if (
        approved_at is not None
        and policy_updated_at is not None
        and approved_at < policy_updated_at
    ):
        reasons.append("template_approval_stale")
    approval_expires_at = _parse_aware_datetime(
        metadata.get("approval_expires_at")
    )
    if approval_expires_at is not None and approval_expires_at <= now:
        reasons.append("template_approval_expired")

    if not isinstance(metadata.get("template_revision"), str) or not str(
        metadata.get("template_revision")
    ).strip():
        reasons.append("template_revision_missing")
    if metadata.get("approved_policy_version") != policy.version:
        reasons.append("template_policy_version_binding_mismatch")

    declared_policy_hash = policy.metadata.get("policy_text_sha256")
    if declared_policy_hash != policy_text_hash:
        reasons.append("policy_text_hash_invalid")
    if metadata.get("bound_policy_text_sha256") != policy_text_hash:
        reasons.append("template_policy_hash_binding_mismatch")
    if node.content_hash != template_text_hash:
        reasons.append("template_content_hash_invalid")

    if not node.text.strip():
        reasons.append("template_text_empty")
    if len(node.text) > max_chars:
        reasons.append("template_text_too_long")
    if any(phrase in node.text for phrase in UNSAFE_TEMPLATE_PROMISES):
        reasons.append("template_execution_promise_forbidden")
    normalized_policy_text = _normalized_claim(policy.text)
    if any(
        _normalized_claim(claim) not in normalized_policy_text
        for claim in NUMERIC_POLICY_CLAIM_PATTERN.findall(node.text)
    ):
        reasons.append("template_numeric_claim_not_in_policy")
    if bool(metadata.get("synthetic_evaluation_only")) or bool(
        policy.metadata.get("synthetic_evaluation_only")
    ):
        reasons.append("synthetic_template_cannot_enforce")

    return TemplateCandidateAudit(
        template_id=node.id,
        passed=not reasons,
        reason_codes=tuple(dict.fromkeys(reasons)),
        detail={
            "policy_id": policy.id,
            "policy_text_sha256": policy_text_hash,
            "template_content_sha256": template_text_hash,
            "approved_at": (
                approved_at.isoformat() if approved_at is not None else None
            ),
            "character_count": len(node.text),
        },
    )


def select_approved_template(
    candidates: list[SearchCandidate],
    supporting_policy_ids: list[str],
    *,
    now: datetime | None = None,
    max_chars: int = APPROVED_TEMPLATE_MAX_CHARS,
) -> ApprovedTemplateSelection:
    if len(supporting_policy_ids) != 1:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=None,
            reason_codes=("supporting_policy_not_unique",),
            audits=(),
        )
    policy_id = supporting_policy_ids[0]
    policies = [
        candidate.node
        for candidate in candidates
        if candidate.node.id == policy_id
        and candidate.node.kind in {"policy", "exception"}
    ]
    if len(policies) != 1:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policies[0] if policies else None,
            reason_codes=("supporting_policy_candidate_not_unique",),
            audits=(),
        )
    policy = policies[0]
    templates = [
        candidate
        for candidate in candidates
        if candidate.node.kind == "template"
        and candidate.node.metadata.get("policy_id") == policy_id
    ]
    if not templates:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policy,
            reason_codes=("approved_template_not_found",),
            audits=(),
        )

    checked_at = now or datetime.now(timezone.utc)
    audits = tuple(
        _audit_candidate(
            candidate,
            policy,
            candidates,
            now=checked_at,
            max_chars=max_chars,
        )
        for candidate in templates
    )
    passed_ids = {
        audit.template_id for audit in audits if audit.passed
    }
    passed = [
        candidate for candidate in templates if candidate.node.id in passed_ids
    ]
    if len(passed) != 1:
        reasons = (
            ("approved_template_ambiguous",)
            if len(passed) > 1
            else tuple(
                dict.fromkeys(
                    reason
                    for audit in audits
                    for reason in audit.reason_codes
                )
            )
        )
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policy,
            reason_codes=reasons or ("approved_template_contract_failed",),
            audits=audits,
        )
    return ApprovedTemplateSelection(
        candidate=passed[0],
        policy=policy,
        reason_codes=(),
        audits=audits,
    )


def _audit_simulation_candidate(
    candidate: SearchCandidate,
    policy: KnowledgeNode,
    all_candidates: list[SearchCandidate],
    *,
    max_chars: int,
) -> TemplateCandidateAudit:
    node = candidate.node
    metadata = node.metadata
    reasons: list[str] = []
    policy_text_hash = text_sha256(policy.text)
    template_text_hash = text_sha256(node.text)

    if node.tenant_id != policy.tenant_id:
        reasons.append("simulation_template_tenant_mismatch")
    if node.version != policy.version:
        reasons.append("simulation_template_version_mismatch")
    if not node.active or not policy.active:
        reasons.append("simulation_template_inactive")
    if node.evidence_role != "authoritative":
        reasons.append("simulation_template_not_authoritative")
    if node.policy_eligible:
        reasons.append("simulation_template_policy_eligible_forbidden")
    if metadata.get("policy_id") != policy.id:
        reasons.append("simulation_template_policy_id_mismatch")
    if not _has_template_binding(all_candidates, policy.id, node.id):
        reasons.append("simulation_template_graph_binding_missing")

    if not (
        bool(metadata.get("synthetic_evaluation_only"))
        and bool(policy.metadata.get("synthetic_evaluation_only"))
    ):
        reasons.append("simulation_requires_synthetic_nodes")
    if node.source_type != "synthetic_company_policy":
        reasons.append("simulation_template_source_type_invalid")
    if policy.source_type != "synthetic_company_policy":
        reasons.append("simulation_policy_source_type_invalid")
    if metadata.get("simulation_template_eligible") is not True:
        reasons.append("simulation_template_not_eligible")
    if (
        metadata.get("simulation_contract_version")
        != SIMULATION_TEMPLATE_CONTRACT_VERSION
    ):
        reasons.append("simulation_contract_version_mismatch")
    if metadata.get("approval_status") != "synthetic_controlled_reference":
        reasons.append("simulation_reference_status_invalid")
    if metadata.get("human_approved") is not False:
        reasons.append("simulation_human_approval_must_be_false")
    if metadata.get("approval_scope") != "synthetic_evaluation_only":
        reasons.append("simulation_approval_scope_invalid")
    if not isinstance(metadata.get("simulation_disclaimer"), str) or not str(
        metadata.get("simulation_disclaimer")
    ).strip():
        reasons.append("simulation_disclaimer_missing")
    if metadata.get("approved_policy_version") != policy.version:
        reasons.append("simulation_policy_version_binding_mismatch")
    if policy.metadata.get("policy_text_sha256") != policy_text_hash:
        reasons.append("simulation_policy_text_hash_invalid")
    if metadata.get("bound_policy_text_sha256") != policy_text_hash:
        reasons.append("simulation_policy_hash_binding_mismatch")
    if node.content_hash != template_text_hash:
        reasons.append("simulation_template_content_hash_invalid")

    if not node.text.strip():
        reasons.append("simulation_template_text_empty")
    if len(node.text) > max_chars:
        reasons.append("simulation_template_text_too_long")
    if any(phrase in node.text for phrase in UNSAFE_TEMPLATE_PROMISES):
        reasons.append("simulation_template_execution_promise_forbidden")
    normalized_policy_text = _normalized_claim(policy.text)
    if any(
        _normalized_claim(claim) not in normalized_policy_text
        for claim in NUMERIC_POLICY_CLAIM_PATTERN.findall(node.text)
    ):
        reasons.append("simulation_template_numeric_claim_not_in_policy")

    return TemplateCandidateAudit(
        template_id=node.id,
        passed=not reasons,
        reason_codes=tuple(dict.fromkeys(reasons)),
        detail={
            "policy_id": policy.id,
            "policy_text_sha256": policy_text_hash,
            "template_content_sha256": template_text_hash,
            "character_count": len(node.text),
            "simulation_disclaimer": metadata.get("simulation_disclaimer"),
        },
    )


def select_simulation_template(
    candidates: list[SearchCandidate],
    supporting_policy_ids: list[str],
    *,
    simulation_mode: str,
    max_chars: int = APPROVED_TEMPLATE_MAX_CHARS,
) -> ApprovedTemplateSelection:
    if simulation_mode != "staging":
        return ApprovedTemplateSelection(
            candidate=None,
            policy=None,
            reason_codes=("simulation_mode_not_enabled",),
            audits=(),
            contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
        )
    if len(supporting_policy_ids) != 1:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=None,
            reason_codes=("simulation_supporting_policy_not_unique",),
            audits=(),
            contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
        )
    policy_id = supporting_policy_ids[0]
    policies = [
        candidate.node
        for candidate in candidates
        if candidate.node.id == policy_id
        and candidate.node.kind in {"policy", "exception"}
    ]
    if len(policies) != 1:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policies[0] if policies else None,
            reason_codes=("simulation_policy_candidate_not_unique",),
            audits=(),
            contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
        )
    policy = policies[0]
    templates = [
        candidate
        for candidate in candidates
        if candidate.node.kind == "template"
        and candidate.node.metadata.get("policy_id") == policy_id
    ]
    if not templates:
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policy,
            reason_codes=("simulation_template_not_found",),
            audits=(),
            contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
        )
    audits = tuple(
        _audit_simulation_candidate(
            candidate,
            policy,
            candidates,
            max_chars=max_chars,
        )
        for candidate in templates
    )
    passed_ids = {
        audit.template_id for audit in audits if audit.passed
    }
    passed = [
        candidate for candidate in templates if candidate.node.id in passed_ids
    ]
    if len(passed) != 1:
        reasons = (
            ("simulation_template_ambiguous",)
            if len(passed) > 1
            else tuple(
                dict.fromkeys(
                    reason
                    for audit in audits
                    for reason in audit.reason_codes
                )
            )
        )
        return ApprovedTemplateSelection(
            candidate=None,
            policy=policy,
            reason_codes=reasons
            or ("simulation_template_contract_failed",),
            audits=audits,
            contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
        )
    return ApprovedTemplateSelection(
        candidate=passed[0],
        policy=policy,
        reason_codes=(),
        audits=audits,
        contract_version=SIMULATION_TEMPLATE_CONTRACT_VERSION,
    )
