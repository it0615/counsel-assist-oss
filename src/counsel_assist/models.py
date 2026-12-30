from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from counsel_assist.rag.telco_context import TOPIC_TERMS, TelcoContext
from counsel_assist.rag.telco_reading import TelcoTurnReading


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


NodeKind = Literal[
    "company",
    "product",
    "contract",
    "customer_condition",
    "intent",
    "symptom",
    "policy",
    "exception",
    "check",
    "action",
    "escalation",
    "template",
    "prohibited_phrase",
    "document",
    "chunk",
    "domain",
    "category",
    "conversation",
    "exchange",
    "case",
    "workflow_stage",
    "entity",
    "alias",
    "knowledge_concept",
]

EvidenceRole = Literal["bootstrap", "authoritative"]
EvidenceStatus = Literal["bootstrap_only", "authoritative", "synthetic_demo"]
RetrievalStrategy = Literal["lexical", "vector", "graph", "hybrid"]
RoutingDecision = Literal["generate", "evidence_only", "needs_review"]
RouterMode = Literal["off", "shadow", "enforce"]
PolicyRouteLabel = Literal["APPLICABLE", "NEEDS_CONDITION", "IRRELEVANT"]


class KnowledgeNode(BaseModel):
    id: str
    tenant_id: str
    version: str
    kind: NodeKind
    title: str
    text: str = ""
    dense_text: str = ""
    bm25_text: str = ""
    intent: str = "unknown"
    entities: list[str] = Field(default_factory=list)
    effective_from: date | None = None
    effective_to: date | None = None
    authority: float = Field(default=0.5, ge=0, le=1)
    source_type: str = "company_policy"
    evidence_role: EvidenceRole = "authoritative"
    policy_eligible: bool = True
    dataset_id: str | None = None
    dataset_version: str | None = None
    source_record_id: str | None = None
    content_hash: str | None = None
    retrieval_document_hash: str | None = None
    embedding_model: str | None = None
    embedding_revision: str | None = None
    embedding_dimension: int | None = None
    embedding: list[float] | None = Field(default=None, exclude=True)
    source_uri: str = ""
    source_location: str = ""
    active: bool = True
    retrieval_eligible: bool = True
    execution_mode: Literal["advisory", "manual", "manual_confirmed", "automatic"] = "advisory"
    required_system: str | None = None
    permission: str | None = None
    preconditions: dict[str, str | bool | int | float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeEdge(BaseModel):
    source_id: str
    relation: str
    target_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationTurn(BaseModel):
    channel: Literal["customer", "agent"]
    text: str
    final: bool = True
    at: datetime = Field(default_factory=utc_now)


class ConversationState(BaseModel):
    session_id: str
    tenant_id: str
    intent: str = "unknown"
    intent_candidates: dict[str, float] = Field(default_factory=dict)
    entities: list[str] = Field(default_factory=list)
    customer_conditions: dict[str, str | bool | int | float] = Field(default_factory=dict)
    query_router_model: str = "keyword-multilabel-router"
    query_router_revision: str = "v1"
    query_router_source: Literal["encoder", "keyword_fallback"] = "keyword_fallback"
    query_router_threshold_version: str = "keyword-v1"
    query_router_reason_codes: list[str] = Field(default_factory=list)
    query_router_shadow_disagreement: bool = False
    entity_matches: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[ConversationTurn] = Field(default_factory=list)
    telco_context: TelcoContext | None = Field(default=None, exclude=True)
    telco_reading: TelcoTurnReading | None = Field(default=None, exclude=True)
    reading_metrics: dict[str, str | int | float] = Field(default_factory=dict, exclude=True)

    @property
    def query(self) -> str:
        customer_turns = [turn.text for turn in self.turns if turn.channel == "customer"]
        if self.telco_context is not None and customer_turns:
            topic = TOPIC_TERMS.get(self.intent)
            return f"{topic} {customer_turns[-1]}" if topic else customer_turns[-1]
        return " ".join(customer_turns[-3:])


class SearchCandidate(BaseModel):
    node: KnowledgeNode
    retrieval_profile: str = "policy-hybrid-v1"
    vector_score: float = 0
    lexical_score: float = 0
    graph_score: float = 0
    vector_rank: int | None = None
    lexical_rank: int | None = None
    intent_score: float = 0
    entity_score: float = 0
    freshness_score: float = 0
    authority_score: float = 0
    initial_score: float = 0
    rerank_score: float = 0
    graph_paths: list[list[str]] = Field(default_factory=list)
    canonical_intents: list[str] = Field(default_factory=list)
    canonical_entities: list[str] = Field(default_factory=list)
    reranker_applied: bool = False
    reranker_skip_reason: str | None = None
    retrieval_channels: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None
    routing_label: PolicyRouteLabel | None = None
    routing_score: float = 0
    routing_reason_codes: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    node_id: str
    title: str
    source_uri: str
    source_location: str
    version: str
    excerpt: str
    source_type: str = ""
    evidence_role: EvidenceRole = "authoritative"
    synthetic_evaluation_only: bool = False


class Recommendation(BaseModel):
    recommendation_id: str
    revision: int = 1
    status: Literal["draft", "final", "needs_review", "retracted"]
    say: str
    next_actions: list[str]
    citations: list[Citation]
    confidence: float = Field(ge=0, le=1)
    risk_flags: list[str] = Field(default_factory=list)
    retrieval_trace_id: str
    knowledge_version: str
    evidence_status: EvidenceStatus
    routing_decision: RoutingDecision = "needs_review"
    routing_confidence: float = Field(default=0, ge=0, le=1)
    routing_reason_codes: list[str] = Field(default_factory=list)
    required_checks: list[str] = Field(default_factory=list)
    router_model: str = "disabled"
    router_revision: str = "none"
    router_mode: RouterMode = "off"
    generation_source: Literal[
        "approved_template",
        "simulation_template",
        "llm",
        "evidence_only",
        "safe_fallback",
    ] = "safe_fallback"
    supporting_policy_ids: list[str] = Field(default_factory=list)
    template_id: str | None = None
    template_revision: str | None = None
    template_content_hash: str | None = None
    template_contract_version: str | None = None
    simulation_mode: Literal["off", "staging"] = "off"
    simulation_disclaimer: str | None = None
    demo_watermark: bool = False
    llm_called: bool = False
    expires_at: datetime


class TraceEvent(BaseModel):
    stage: str
    duration_ms: float
    detail: dict[str, Any] = Field(default_factory=dict)


class RetrievalTrace(BaseModel):
    id: str
    session_id: str
    query: str
    intent: str
    knowledge_version: str
    strategy: RetrievalStrategy = "hybrid"
    retrieval_profile: str = "policy-hybrid-v1"
    embedding_model: str | None = None
    embedding_revision: str | None = None
    reranker_model: str | None = None
    reranker_revision: str | None = None
    router_model: str | None = None
    router_revision: str | None = None
    router_mode: RouterMode = "off"
    simulation_mode: Literal["off", "staging"] = "off"
    query_intent_candidates: dict[str, float] = Field(default_factory=dict)
    query_router_model: str | None = None
    query_router_revision: str | None = None
    query_router_source: str | None = None
    query_router_threshold_version: str | None = None
    query_router_reason_codes: list[str] = Field(default_factory=list)
    query_router_shadow_disagreement: bool = False
    query_entity_matches: list[dict[str, Any]] = Field(default_factory=list)
    claim_citation_links: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    events: list[TraceEvent] = Field(default_factory=list)
    final_candidate_ids: list[str] = Field(default_factory=list)


class SessionCreate(BaseModel):
    tenant_id: str = "demo-telco"
    knowledge_version: str = "v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionView(BaseModel):
    id: str
    tenant_id: str
    knowledge_version: str
    created_at: datetime


class UtteranceIn(BaseModel):
    channel: Literal["customer", "agent"]
    text: str = Field(min_length=1, max_length=4000)
    final: bool = True


class FeedbackIn(BaseModel):
    recommendation_id: str = Field(min_length=1, max_length=128)
    outcome: Literal["used", "edited", "ignored", "wrong"]
    edited_text: str | None = Field(default=None, max_length=4000)
    reason: str | None = Field(default=None, max_length=500)


class PilotFeedbackReviewIn(BaseModel):
    status: Literal["triaged", "resolved"]
    resolution_code: Literal[
        "policy_update",
        "retrieval_update",
        "routing_update",
        "wording_update",
        "training_candidate",
        "duplicate",
        "not_actionable",
        "no_change",
    ]
    note: str = Field(min_length=3, max_length=1000)


class PilotPolicyApprovalIn(BaseModel):
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reason: str = Field(min_length=3, max_length=500)


class PilotPolicyActivationIn(BaseModel):
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PilotRetentionIn(BaseModel):
    reason: str = Field(default="scheduled_30_day_retention", min_length=3, max_length=200)


class KnowledgeVersionIn(BaseModel):
    tenant_id: str
    version: str
    nodes: list[KnowledgeNode]
    edges: list[KnowledgeEdge]


class ReplayCase(BaseModel):
    query: str
    expected_node_ids: list[str] = Field(default_factory=list)
    expected_routing_decision: RoutingDecision | None = None
    expected_intents: list[str] = Field(default_factory=list)
    expected_entities: list[str] = Field(default_factory=list)
    expected_citation_ids: list[str] = Field(default_factory=list)
    expected_required_checks: list[str] = Field(default_factory=list)


class ReplayRequest(BaseModel):
    tenant_id: str = "demo-telco"
    knowledge_version: str = "v1"
    strategies: list[RetrievalStrategy] = Field(default_factory=lambda: ["hybrid"])
    retrieval_profile: Literal[
        "policy-hybrid-v1",
        "case-vector-first-v2",
        "case-bm25-calibrated-v3",
    ] | None = None
    router_mode: RouterMode | None = None
    query_router_mode: Literal["keyword", "shadow", "encoder"] | None = None
    cases: list[ReplayCase]


class KnowledgeVersionStats(BaseModel):
    tenant_id: str
    version: str
    status: Literal["staged", "published", "missing"]
    node_count: int = 0
    edge_count: int = 0
    vector_count: int = 0
    searchable_node_count: int = 0
    source_type_counts: dict[str, int] = Field(default_factory=dict)
    quarantine_count: int = 0
    retrieval_profile: str = "policy-hybrid-v1"
    projection: dict[str, Any] = Field(default_factory=dict)
    evaluation: dict[str, Any] = Field(default_factory=dict)
