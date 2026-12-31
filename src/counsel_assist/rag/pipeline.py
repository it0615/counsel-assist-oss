from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

from counsel_assist.config import (
    CASE_BM25_CALIBRATED_PROFILE,
    CASE_VECTOR_FIRST_PROFILE,
    GRAPH_RELATIONS,
    RagConfig,
    RouterConfig,
    rag_config_for_profile,
)
from counsel_assist.rag.fusion import channel_fusion_score
from counsel_assist.models import (
    Citation,
    ConversationState,
    KnowledgeNode,
    Recommendation,
    RouterMode,
    RetrievalStrategy,
    RetrievalTrace,
    SearchCandidate,
    TraceEvent,
)
from counsel_assist.rag.cache import InMemoryRetrievalCache, RetrievalCache, stable_hash
from counsel_assist.rag.llm import GenerationContractError, RecommendationGenerator
from counsel_assist.rag.models import (
    DeterministicEmbeddingModel,
    DeterministicReranker,
    EmbeddingModel,
    MicroBatchEmbeddingWorker,
    RerankerModel,
)
from counsel_assist.rag.policy_support import (
    PolicySupportPolicy,
    PolicySupportRequest,
    PolicySupportVerificationResult,
    PolicySupportVerifier,
    UnavailablePolicySupportVerifier,
)
from counsel_assist.rag.store import KnowledgeStore, is_effective
from counsel_assist.rag.trace import TraceRegistry
from counsel_assist.rag.telco_context import context_guidance, requires_context_repair
from counsel_assist.rag.telco_focus import requests_contact_change, requests_other_provider
from counsel_assist.rag.telco_reading import TelcoTurnReading, restore_turn_reading
from counsel_assist.rag.state import state_for_reading
from counsel_assist.rag.telco_reply import (
    ReplyPlan, approved_template_fits, build_reply_plans, combine_requests, grounded_customer_report,
    prior_topic_question,
)
from counsel_assist.rag.routing import PolicyRouter, PolicyRoutingResult, RulePolicyRouter
from counsel_assist.rag.template_contract import (
    select_approved_template,
    select_simulation_template,
)


NUMBER_PATTERN = re.compile(
    r"\d[\d,.]*(?:\s*[~～-]\s*\d[\d,.]*)?\s*(?:원|영업일|일|개월|년|시간|시|GB|기가|%)"
)
NEGATION_TERMS = ("아닙", "않", "없", "불가", "적용되지", "보장되지", "제외")
QUERY_FACT_CUES = ("말씀", "결제", "지났", "수령", "수리", "출고", "요청", "구매")
EXECUTION_PROMISES = (
    "처리했습니다",
    "접수했습니다",
    "변경했습니다",
    "바로 처리하겠습니다",
    "즉시 처리하겠습니다",
    "완료하겠습니다",
)
SAFE_NONANSWER_PATTERNS = (
    re.compile(r"정책.*확인.*필요"),
    re.compile(r"적용.*조건.*확인.*필요"),
    re.compile(r"담당.*부서.*확인"),
    re.compile(r"근거.*부족"),
    re.compile(r"안전하게.*안내.*어렵"),
)
AUTHORITATIVE_KINDS = {"policy", "chunk", "exception"}
ACTION_KINDS = {"action", "check", "escalation"}
RANKABLE_KINDS = {
    "case",
    "exchange",
    "knowledge_concept",
    "policy",
    "exception",
    "check",
    "action",
    "escalation",
    "template",
    "prohibited_phrase",
    "chunk",
}
CASE_RETRIEVAL_PROFILES = {CASE_VECTOR_FIRST_PROFILE, CASE_BM25_CALIBRATED_PROFILE}
RETRIEVAL_CACHE_SCHEMA_REVISION = "candidate-pool-v2"
SYNTHETIC_DEMO_DISCLAIMER = (
    "합성 정책 기반 데모입니다. 실제 고객 안내 또는 운영 근거로 사용할 수 없습니다."
)


@dataclass
class PrefetchSnapshot:
    query_hash: str
    intent: str
    intent_candidates: dict[str, float]
    entities: tuple[str, ...]
    retrieval_profile: str
    candidates: list[SearchCandidate]


@dataclass
class RoutingPrefetchSnapshot:
    query_hash: str
    query_fingerprint: str
    intent_candidates: dict[str, float]
    entities: tuple[str, ...]
    result: PolicyRoutingResult


def routing_query_fingerprint(value: str) -> str:
    """Ignore presentation drift but keep semantically relevant numbers."""

    normalized = unicodedata.normalize("NFKC", value).lower()
    tokens = re.findall(
        r"\d+(?:[.,]\d+)*|[a-z]+|[가-힣]+",
        normalized,
    )
    canonical = "\x1f".join(tokens)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class GroundingValidator:
    @staticmethod
    def _normalized(value: str) -> str:
        return re.sub(r"[^0-9a-z가-힣]", "", value.lower())

    @staticmethod
    def _sentence_for(text: str, claim: str) -> str:
        return next((sentence for sentence in re.split(r"[.!?。]\s*", text) if claim in sentence), "")

    @staticmethod
    def _clauses(text: str) -> list[str]:
        return [
            clause.strip()
            for clause in re.split(r"(?<=[.!?。])\s+|\n+", text)
            if clause.strip()
        ]

    @classmethod
    def _is_safe_nonanswer(cls, clause: str) -> bool:
        return (
            not NUMBER_PATTERN.search(clause)
            and any(pattern.search(clause) for pattern in SAFE_NONANSWER_PATTERNS)
        )

    @classmethod
    def _is_directly_supported(
        cls,
        clause: str,
        sources: list[str],
    ) -> bool:
        normalized_clause = cls._normalized(clause)
        if not normalized_clause:
            return True
        for source in sources:
            normalized_source = cls._normalized(source)
            if normalized_clause in normalized_source:
                return True
            if not normalized_source:
                continue
            length_ratio = min(
                len(normalized_clause),
                len(normalized_source),
            ) / max(len(normalized_clause), len(normalized_source))
            if length_ratio >= 0.85 and SequenceMatcher(
                None,
                normalized_clause,
                normalized_source,
                autojunk=False,
            ).ratio() >= 0.94:
                return True
        return False

    def _unsupported_policy_clauses(
        self,
        say: str,
        context: list[SearchCandidate],
        state: ConversationState,
    ) -> list[str]:
        policy_sources = [
            candidate.node.text
            for candidate in context
            if candidate.node.kind in AUTHORITATIVE_KINDS
            and candidate.node.text
        ]
        customer_sources = [state.query]
        flags: list[str] = []
        for clause in self._clauses(say):
            if (
                self._is_directly_supported(clause, policy_sources)
                or self._is_directly_supported(clause, customer_sources)
                or self._is_safe_nonanswer(clause)
            ):
                continue
            normalized_clause = self._normalized(clause)
            if len(normalized_clause) < 6:
                continue
            flags.append(f"unsupported_policy_clause:{clause[:120]}")
        return flags

    def validate(
        self,
        generated: dict[str, object],
        context: list[SearchCandidate],
        state: ConversationState,
        *,
        enforce_policy_clause_grounding: bool = False,
    ) -> list[str]:
        evidence = " ".join(candidate.node.text for candidate in context)
        say = str(generated.get("say", ""))
        flags: list[str] = []
        # Only an exact, server-rendered summary can carry derived numbers.
        # An extra sentence or even a changed unit takes the regular grounding path.
        customer_summary = grounded_customer_report(state, say)
        for claim in NUMBER_PATTERN.findall(say):
            if customer_summary:
                continue
            normalized_claim = self._normalized(claim)
            if normalized_claim in self._normalized(evidence):
                continue
            sentence = self._sentence_for(say, claim)
            negated = any(term in sentence for term in NEGATION_TERMS)
            if normalized_claim in self._normalized(state.query) and (
                negated or any(cue in sentence for cue in QUERY_FACT_CUES)
            ):
                continue
            reason = (
                "customer_numeric_asserted_without_policy"
                if normalized_claim in self._normalized(state.query)
                else "ungrounded_numeric_claim"
            )
            flags.append(f"{reason}:{claim}")
        prohibited = [
            candidate.node.text
            for candidate in context
            if candidate.node.kind == "prohibited_phrase" and candidate.node.text
        ]
        for phrase in prohibited:
            sentence = self._sentence_for(say, phrase)
            if phrase in say and not any(term in sentence for term in NEGATION_TERMS):
                flags.append(f"prohibited_phrase:{phrase}")
        promises = [phrase for phrase in EXECUTION_PROMISES if phrase in say]
        action_execution_allowed = any(
            candidate.node.kind == "action"
            and candidate.node.execution_mode in {"automatic", "manual_confirmed"}
            and all(
                state.customer_conditions.get(key) == value
                for key, value in candidate.node.preconditions.items()
            )
            for candidate in context
        )
        if promises and not action_execution_allowed:
            flags.extend(f"unverified_execution_promise:{phrase}" for phrase in promises)
        if enforce_policy_clause_grounding:
            flags.extend(
                flag
                for flag in self._unsupported_policy_clauses(
                    say,
                    context,
                    state,
                )
                if flag not in flags
            )
        return flags

    def link_visible_claims(
        self,
        say: str,
        citation_nodes: list[KnowledgeNode],
        state: ConversationState,
    ) -> tuple[list[dict[str, object]], list[str]]:
        links: list[dict[str, object]] = []
        flags: list[str] = []
        customer_summary = grounded_customer_report(state, say)
        for claim in NUMBER_PATTERN.findall(say):
            if customer_summary:
                links.append({
                    "claim": claim,
                    "claim_type": "numeric",
                    "source": "customer_report",
                    "node_id": None,
                })
                continue
            normalized_claim = self._normalized(claim)
            supporting = next(
                (
                    node
                    for node in citation_nodes
                    if normalized_claim in self._normalized(node.text)
                ),
                None,
            )
            if supporting:
                links.append(
                    {
                        "claim": claim,
                        "claim_type": "numeric",
                        "source": "citation",
                        "node_id": supporting.id,
                    }
                )
                continue
            sentence = self._sentence_for(say, claim)
            customer_fact = normalized_claim in self._normalized(state.query) and (
                any(term in sentence for term in NEGATION_TERMS)
                or any(cue in sentence for cue in QUERY_FACT_CUES)
            )
            if customer_fact:
                links.append(
                    {
                        "claim": claim,
                        "claim_type": "numeric",
                        "source": "customer_query",
                        "node_id": None,
                    }
                )
            else:
                flags.append(f"claim_missing_visible_citation:{claim}")

        known_entities = sorted(
            {
                entity
                for entity in [
                    *state.entities,
                    *(
                        entity
                        for node in citation_nodes
                        for entity in node.entities
                    ),
                ]
                if len(self._normalized(entity)) >= 2
            },
            key=lambda value: -len(self._normalized(value)),
        )
        normalized_say = self._normalized(say)
        seen_entities: set[str] = set()
        for entity in known_entities:
            normalized_entity = self._normalized(entity)
            if (
                normalized_entity not in normalized_say
                or normalized_entity in seen_entities
            ):
                continue
            seen_entities.add(normalized_entity)
            supporting = next(
                (
                    node
                    for node in citation_nodes
                    if normalized_entity
                    in self._normalized(
                        f"{node.title} {node.text} {' '.join(node.entities)}"
                    )
                ),
                None,
            )
            if supporting:
                links.append(
                    {
                        "claim": entity,
                        "claim_type": "entity",
                        "source": "citation",
                        "node_id": supporting.id,
                    }
                )
            elif normalized_entity in self._normalized(state.query):
                links.append(
                    {
                        "claim": entity,
                        "claim_type": "entity",
                        "source": "customer_query",
                        "node_id": None,
                    }
                )
            else:
                flags.append(f"entity_missing_visible_citation:{entity}")
        return links, flags


class CustomGraphRAG:
    def __init__(
        self,
        store: KnowledgeStore,
        generator: RecommendationGenerator,
        traces: TraceRegistry,
        config: RagConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
        reranker: RerankerModel | None = None,
        cache: RetrievalCache | None = None,
        policy_router: PolicyRouter | None = None,
        router_config: RouterConfig | None = None,
        policy_support_verifier: PolicySupportVerifier | None = None,
        policy_support_mode: str | None = None,
        generation_mode: str | None = None,
        policy_simulation_mode: str | None = None,
    ) -> None:
        self.store = store
        self.generator = generator
        self.traces = traces
        self.config = config or RagConfig()
        self.embedding_model = embedding_model or DeterministicEmbeddingModel()
        self.embedding_worker = MicroBatchEmbeddingWorker(self.embedding_model)
        self.reranker = reranker or DeterministicReranker()
        self.cache = cache or InMemoryRetrievalCache()
        self.router_config = router_config or RouterConfig()
        self.policy_router = policy_router or RulePolicyRouter(self.router_config)
        self.policy_support_verifier = (
            policy_support_verifier
            or UnavailablePolicySupportVerifier()
        )
        self.policy_support_mode = (
            policy_support_mode
            or os.getenv("RAG_POLICY_SUPPORT_MODE", "off")
        ).lower()
        if self.policy_support_mode not in {
            "off",
            "shadow",
            "enforce",
        }:
            raise ValueError(
                "RAG_POLICY_SUPPORT_MODE must be off, shadow, or enforce"
            )
        self.generation_mode = (
            generation_mode
            or os.getenv(
                "RAG_GENERATION_MODE",
                "approved_template_first",
            )
        ).lower()
        if self.generation_mode not in {"llm", "approved_template_first"}:
            raise ValueError(
                f"invalid RAG_GENERATION_MODE: {self.generation_mode}"
            )
        self.policy_simulation_mode = (
            os.getenv("RAG_POLICY_SIMULATION_MODE", "off").lower()
            if policy_simulation_mode is None
            else policy_simulation_mode.lower()
        )
        if self.policy_simulation_mode not in {"off", "staging"}:
            raise ValueError(
                "RAG_POLICY_SIMULATION_MODE must be off or staging"
            )
        if (
            self.policy_simulation_mode == "staging"
            and self.generation_mode != "approved_template_first"
        ):
            raise ValueError(
                "staging simulation requires approved_template_first"
            )
        self.simulation_session_profile = (
            self._load_simulation_session_profile()
        )
        self.citation_guard_mode = os.getenv(
            "CITATION_GUARD_MODE", "enforce"
        ).lower()
        if self.citation_guard_mode not in {"off", "shadow", "enforce"}:
            raise ValueError(
                f"invalid CITATION_GUARD_MODE: {self.citation_guard_mode}"
            )
        self.claim_guard_mode = os.getenv(
            "RAG_CLAIM_GUARD_MODE", "shadow"
        ).lower()
        if self.claim_guard_mode not in {"off", "shadow", "enforce"}:
            raise ValueError(
                f"invalid RAG_CLAIM_GUARD_MODE: {self.claim_guard_mode}"
            )
        self.case_prefetch_mode = os.getenv(
            "RAG_CASE_PREFETCH_MODE",
            "full_retrieval",
        ).lower()
        if self.case_prefetch_mode not in {
            "full_retrieval",
            "lexical_refresh",
        }:
            raise ValueError(
                f"invalid RAG_CASE_PREFETCH_MODE: {self.case_prefetch_mode}"
            )
        self.validator = GroundingValidator()
        self._prefetches: dict[tuple[str, str, str], PrefetchSnapshot] = {}
        self._routing_prefetches: dict[
            tuple[str, str, str], RoutingPrefetchSnapshot
        ] = {}
        self._embedding_inflight: dict[str, asyncio.Task[list[float]]] = {}
        self._embedding_inflight_lock = asyncio.Lock()

    def _load_simulation_session_profile(self) -> dict[str, object] | None:
        profile_value = os.getenv("RAG_POLICY_SIMULATION_PROFILE_PATH")
        expected_sha = os.getenv("RAG_POLICY_SIMULATION_PROFILE_SHA256")
        if not profile_value and not expected_sha:
            return None
        if not profile_value or not expected_sha:
            raise ValueError(
                "staging simulation profile path and SHA256 are both required"
            )
        if self.policy_simulation_mode != "staging":
            raise ValueError("simulation profile is only valid in staging mode")
        supplied_path = Path(profile_value)
        if supplied_path.is_symlink():
            raise ValueError("simulation profile must be a regular file")
        profile_path = supplied_path.resolve()
        if not profile_path.is_file():
            raise ValueError("simulation profile must be a regular file")
        payload = profile_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_sha.lower():
            raise ValueError("simulation profile SHA256 mismatch")
        profile = json.loads(payload)
        if not isinstance(profile, dict):
            raise ValueError("simulation profile must be a JSON object")
        schema_version = profile.get("schema_version")
        if schema_version not in {
            "synthetic-staging-execution-profile-v1",
            "synthetic-staging-execution-profile-v2",
            "synthetic-staging-execution-profile-v3",
        }:
            raise ValueError("unsupported simulation profile schema")
        required = {
            "generation_mode": "approved_template_first",
            "router_mode": "shadow",
            "policy_support_mode": "shadow",
            "synthetic_evaluation_only": True,
            "publish_allowed": False,
            "enforce_allowed": False,
        }
        for key, expected in required.items():
            if profile.get(key) != expected:
                raise ValueError(f"invalid simulation profile field: {key}")
        if schema_version in {
            "synthetic-staging-execution-profile-v2",
            "synthetic-staging-execution-profile-v3",
        }:
            if profile.get("partial_prefetch_mode") != "exact":
                raise ValueError("staging v2 requires exact partial prefetch")
            lead_seconds = profile.get("partial_prefetch_lead_seconds")
            if not isinstance(lead_seconds, int) or lead_seconds < 1:
                raise ValueError("staging v2 requires a positive prefetch lead")
        if not all(
            isinstance(profile.get(key), str) and profile[key]
            for key in ("profile_id", "tenant_id", "knowledge_version")
        ):
            raise ValueError("simulation profile identifiers are required")
        if self.generation_mode != profile["generation_mode"]:
            raise ValueError("simulation profile generation mode mismatch")
        if self.router_config.mode != profile["router_mode"]:
            raise ValueError("simulation profile router mode mismatch")
        if self.policy_support_mode != profile["policy_support_mode"]:
            raise ValueError("simulation profile policy-support mode mismatch")
        return profile

    def _config_for_profile(self, retrieval_profile: str | None) -> RagConfig:
        if retrieval_profile is None or retrieval_profile == self.config.retrieval_profile:
            return self.config
        return rag_config_for_profile(retrieval_profile)

    async def _simulation_version_allowed(
        self,
        tenant_id: str,
        version: str,
    ) -> bool:
        if (
            self.policy_simulation_mode != "staging"
            or not version.startswith("onmaru-policy-synthetic-")
        ):
            return False
        total, marked = await self.store.synthetic_evaluation_counts(
            tenant_id,
            version,
        )
        return total > 0 and marked == total

    async def is_session_version_allowed(
        self,
        tenant_id: str,
        version: str,
    ) -> bool:
        """Allow unpublished data only through the bound staging profile."""

        if await self.store.is_published(tenant_id, version):
            return True
        profile = self.simulation_session_profile
        if profile is None:
            return False
        if (
            tenant_id != profile["tenant_id"]
            or version != profile["knowledge_version"]
        ):
            return False
        return await self._simulation_version_allowed(tenant_id, version)

    async def is_synthetic_evaluation_version(
        self,
        tenant_id: str,
        version: str,
    ) -> bool:
        _, marked = await self.store.synthetic_evaluation_counts(
            tenant_id,
            version,
        )
        return marked > 0

    async def interpret_customer_turn(
        self, state: ConversationState, text: str,
    ) -> TelcoTurnReading | None:
        state.reading_metrics = {}
        if self.generation_mode != "llm" or state.tenant_id != "demo-telco":
            return None
        started = time.perf_counter()
        details = state.reading_metrics
        try:
            active, text = state_for_reading(state, text)
            result = await self.generator.interpret_customer_turn(active, text)
        except Exception as exc:
            details["error"] = type(exc).__name__
            if isinstance(exc, GenerationContractError):
                details["json_contract_error"] = exc.reason
            return None
        finally:
            details["duration_ms"] = (time.perf_counter() - started) * 1000
        if not isinstance(result, dict):
            details["result"] = "unavailable"
            return None
        meta = result.get("_generation_meta")
        if isinstance(meta, dict):
            for key in (
                "prompt_revision", "generation_attempts", "json_recovery", "json_retry_reason",
                "prompt_tokens", "completion_tokens", "total_tokens", "model_calls", "refinement",
            ):
                if isinstance(meta.get(key), (str, int)):
                    details[key] = meta[key]
        reading = restore_turn_reading(
            {key: value for key, value in result.items() if key != "_generation_meta"},
            text,
        )
        details["result"] = "accepted" if reading else "invalid"
        return reading

    async def route_query_state(
        self,
        state: ConversationState,
        knowledge_version: str | None = None,
        mode: str | None = None,
    ) -> bool:
        try:
            result = await self.policy_router.route_query(
                state.query,
                state.tenant_id,
                knowledge_version,
                mode,
            )
        except Exception:
            return False
        if state.telco_context is None:
            if result.intent_candidates:
                state.intent = result.primary_intent
                state.intent_candidates = result.intent_candidates
            if result.entities:
                state.entities = sorted(set(state.entities) | set(result.entities))
        state.query_router_model = result.model
        state.query_router_revision = result.revision
        state.query_router_source = result.decision_source  # type: ignore[assignment]
        state.query_router_threshold_version = result.threshold_version
        state.query_router_reason_codes = result.reason_codes
        state.query_router_shadow_disagreement = result.shadow_disagreement
        state.entity_matches = [
            match.model_dump(mode="json") for match in result.entity_matches
        ]
        return True

    async def prefetch(
        self,
        state: ConversationState,
        version: str,
        *,
        require_published: bool = True,
    ) -> None:
        published = await self.store.is_published(state.tenant_id, version)
        simulation_active = await self._simulation_version_allowed(
            state.tenant_id,
            version,
        )
        if not state.query.strip() or (
            require_published and not published and not simulation_active
        ):
            return
        trace = RetrievalTrace(
            id=str(uuid.uuid4()),
            session_id=state.session_id,
            query=state.query,
            intent=state.intent,
            knowledge_version=version,
            strategy="hybrid",
            retrieval_profile=self.config.retrieval_profile,
            embedding_model=self.embedding_model.model_id,
            embedding_revision=self.embedding_model.revision,
            reranker_model=self.reranker.model_id,
            reranker_revision=self.reranker.revision,
            router_model=self.policy_router.model_id,
            router_revision=self.policy_router.revision,
            router_mode=self.router_config.mode,
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
            query_intent_candidates=state.intent_candidates,
            query_router_model=state.query_router_model,
            query_router_revision=state.query_router_revision,
            query_router_source=state.query_router_source,
            query_router_threshold_version=state.query_router_threshold_version,
            query_router_reason_codes=state.query_router_reason_codes,
            query_router_shadow_disagreement=(
                state.query_router_shadow_disagreement
            ),
            query_entity_matches=state.entity_matches,
        )
        candidates = await self._retrieve(
            state,
            version,
            trace,
            "hybrid",
            self.config,
            allow_prefetch=False,
        )
        prefetch_candidate_limit = max(
            self.config.graph_seed_top_k,
            self.config.lexical_top_k,
            self.config.vector_top_k,
        )
        self._prefetches[(state.session_id, version, self.config.retrieval_profile)] = PrefetchSnapshot(
            query_hash=stable_hash(state.query),
            intent=state.intent,
            intent_candidates=state.intent_candidates,
            entities=tuple(state.entities),
            retrieval_profile=self.config.retrieval_profile,
            candidates=[
                candidate.model_copy(deep=True)
                for candidate in candidates[:prefetch_candidate_limit]
            ],
        )
        if self.router_config.mode != "off":
            intents = self._intent_candidates(state)
            hard_gated = self._hard_gate_context(
                [candidate for candidate in candidates if self._is_authoritative(candidate)],
                state,
                version,
                intents,
                allow_unknown_intent=simulation_active,
            )
            policy_candidates = [
                candidate
                for candidate in hard_gated
                if candidate.node.kind in AUTHORITATIVE_KINDS
            ][: self.router_config.policy_top_k]
            try:
                routing = await self.policy_router.route(state, policy_candidates)
            except Exception:
                routing = PolicyRoutingResult(
                    decision="needs_review",
                    confidence=0,
                    reason_codes=["router_unavailable"],
                    model=self.policy_router.model_id,
                    revision=self.policy_router.revision,
                    enforce_eligible=False,
                )
            self._routing_prefetches[
                (state.session_id, version, self.config.retrieval_profile)
            ] = RoutingPrefetchSnapshot(
                query_hash=stable_hash(state.query),
                query_fingerprint=routing_query_fingerprint(
                    state.query
                ),
                intent_candidates=state.intent_candidates,
                entities=tuple(state.entities),
                result=routing,
            )

    async def recommend(
        self,
        state: ConversationState,
        version: str,
        strategy: RetrievalStrategy = "hybrid",
        require_published: bool = True,
        retrieval_profile: str | None = None,
        router_mode: RouterMode | None = None,
    ) -> Recommendation:
        published = await self.store.is_published(state.tenant_id, version)
        simulation_active = await self._simulation_version_allowed(
            state.tenant_id,
            version,
        )
        if require_published and not published and not simulation_active:
            raise ValueError(f"knowledge version is not published: {version}")
        config = self._config_for_profile(retrieval_profile)
        trace = RetrievalTrace(
            id=str(uuid.uuid4()),
            session_id=state.session_id,
            query=state.query,
            intent=state.intent,
            knowledge_version=version,
            strategy=strategy,
            retrieval_profile=config.retrieval_profile,
            embedding_model=self.embedding_model.model_id,
            embedding_revision=self.embedding_model.revision,
            reranker_model=self.reranker.model_id,
            reranker_revision=self.reranker.revision,
            router_model=self.policy_router.model_id,
            router_revision=self.policy_router.revision,
            router_mode=router_mode or self.router_config.mode,
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
            query_intent_candidates=state.intent_candidates,
            query_router_model=state.query_router_model,
            query_router_revision=state.query_router_revision,
            query_router_source=state.query_router_source,
            query_router_threshold_version=state.query_router_threshold_version,
            query_router_reason_codes=state.query_router_reason_codes,
            query_router_shadow_disagreement=(
                state.query_router_shadow_disagreement
            ),
            query_entity_matches=state.entity_matches,
        )
        if state.reading_metrics:
            detail = state.reading_metrics.copy()
            elapsed = float(detail.pop("duration_ms"))
            trace.events.append(TraceEvent(stage="turn_reading", duration_ms=elapsed, detail=detail))
        candidates = await self._retrieve(state, version, trace, strategy, config)
        trace.final_candidate_ids = [candidate.node.id for candidate in candidates[: config.final_top_k]]
        authoritative = [candidate for candidate in candidates if self._is_authoritative(candidate)]
        intent_candidates = self._intent_candidates(state)
        hard_gated = self._hard_gate_context(
            authoritative,
            state,
            version,
            intent_candidates,
            allow_unknown_intent=simulation_active,
        )
        authoritative_context = self._pack_context(
            hard_gated,
            intent_candidates,
            config,
            allow_unknown_intent=simulation_active,
        )
        policy_candidates = [
            candidate for candidate in hard_gated if candidate.node.kind in AUTHORITATIVE_KINDS
        ][: self.router_config.policy_top_k]

        requested_mode = router_mode or self.router_config.mode
        effective_mode: RouterMode = requested_mode
        router_error: str | None = None
        if requested_mode == "off":
            routing = PolicyRoutingResult(
                decision="generate" if policy_candidates else "needs_review",
                confidence=max((candidate.rerank_score for candidate in policy_candidates), default=0),
                reason_codes=[] if policy_candidates else ["no_applicable_policy"],
                accepted_node_ids=[candidate.node.id for candidate in policy_candidates],
                model="disabled",
                revision="none",
                enforce_eligible=False,
            )
        else:
            started = time.perf_counter()
            prefetched = self._routing_prefetches.pop(
                (state.session_id, version, config.retrieval_profile),
                None,
            )
            prefetch_reused = bool(
                prefetched
                and (
                    prefetched.query_hash == stable_hash(state.query)
                    or prefetched.query_fingerprint
                    == routing_query_fingerprint(state.query)
                )
                and prefetched.intent_candidates == state.intent_candidates
                and prefetched.entities == tuple(state.entities)
            )
            if prefetch_reused and prefetched:
                routing = prefetched.result.model_copy(deep=True)
            else:
                try:
                    routing = await self.policy_router.route(state, policy_candidates)
                except Exception as exc:
                    router_error = type(exc).__name__
                    routing = PolicyRoutingResult(
                        decision="needs_review",
                        confidence=0,
                        reason_codes=["router_unavailable"],
                        model=self.policy_router.model_id,
                        revision=self.policy_router.revision,
                        enforce_eligible=False,
                    )
            router_duration = (time.perf_counter() - started) * 1000
            if requested_mode == "enforce" and not routing.enforce_eligible:
                effective_mode = "shadow"
                routing.reason_codes.append("enforce_blocked_uncalibrated_router")
        trace.router_model = routing.model
        trace.router_revision = routing.revision
        trace.router_mode = effective_mode
        trace.events.append(
            TraceEvent(
                stage="policy_routing",
                duration_ms=locals().get("router_duration", 0),
                detail={
                    "requested_mode": requested_mode,
                    "effective_mode": effective_mode,
                    "decision": routing.decision,
                    "confidence": routing.confidence,
                    "reason_codes": routing.reason_codes,
                    "required_checks": routing.required_checks,
                    "accepted_node_ids": routing.accepted_node_ids,
                    "threshold_version": routing.threshold_version,
                    "enforce_eligible": routing.enforce_eligible,
                    "router_error": router_error,
                    "prefetch_reused": locals().get("prefetch_reused", False),
                    "prefetch_reuse_type": (
                        (
                            "exact"
                            if prefetched
                            and prefetched.query_hash
                            == stable_hash(state.query)
                            else "presentation_normalized"
                        )
                        if locals().get("prefetch_reused", False)
                        else "none"
                    ),
                    "llm_call_allowed": bool(policy_candidates)
                    and (effective_mode != "enforce" or routing.decision == "generate"),
                    "assessments": [item.model_dump(mode="json") for item in routing.assessments],
                    "selector_metadata": routing.selector_metadata,
                },
            )
        )

        if not authoritative_context or not policy_candidates:
            clarify = state.telco_reading is not None and state.intent == "unknown"
            if clarify and requests_other_provider(state.query):
                question = "다른 통신사의 지원 조건은 해당 통신사의 공식 안내에서 확인해 주세요."
            elif clarify and requests_contact_change(state.query):
                question = "연락처 변경은 해당 서비스의 공식 절차와 변경 권한을 담당 부서에 확인하겠습니다."
            else:
                question = "어떤 상품이나 서비스의 어떤 항목을 말씀하시나요?"
            return self._needs_review(
                trace,
                version,
                routing,
                effective_mode,
                ["bootstrap_only", "no_authoritative_policy"],
                simulation_active=simulation_active,
                say=(
                    question if clarify else "정책 확인 필요"
                ),
            )
        consultation = state.telco_context
        if (
            consultation is not None
            and consultation.needs_service_review(state.intent)
            and all(
                candidate.node.entities
                and all("모바일" in entity or "휴대폰" in entity for entity in candidate.node.entities)
                for candidate in policy_candidates
            )
        ):
            scope_plans = build_reply_plans(state, hard_gated, scope_unconfirmed=True)
            scope_plan = scope_plans[0] if scope_plans else None
            return self._needs_review(
                trace,
                version,
                routing,
                effective_mode,
                ["policy_service_scope_unconfirmed"],
                simulation_active=simulation_active,
                say=scope_plan.say if scope_plan else "해당 상품과 적용되는 조건을 확인하겠습니다.",
                next_actions=list(scope_plan.next_actions) if scope_plan else ["해당 상품의 정책과 고객이 요청한 조회 항목을 확인한다."],
            )
        if (
            effective_mode == "enforce" or simulation_active
        ) and routing.decision == "needs_review":
            return self._needs_review(
                trace,
                version,
                routing,
                effective_mode,
                routing.reason_codes,
                simulation_active=simulation_active,
            )
        reply_evidence = hard_gated
        if effective_mode == "enforce" or simulation_active:
            accepted = set(routing.accepted_node_ids)
            hydration_started = time.perf_counter()
            hydration_paths = await self.store.expand(
                state.tenant_id,
                version,
                sorted(accepted),
                {
                    "HAS_TEMPLATE",
                    "REQUIRES_CHECK",
                    "SUGGESTS",
                    "ESCALATES_TO",
                },
                1,
            )
            hydrated_nodes = await self.store.get_nodes(
                state.tenant_id,
                version,
                list(hydration_paths),
            )
            existing_ids = {
                candidate.node.id for candidate in hard_gated
            }
            accepted_score = max(
                (
                    candidate.rerank_score
                    for candidate in hard_gated
                    if candidate.node.id in accepted
                ),
                default=routing.confidence,
            )
            hydrated_candidates = [
                SearchCandidate(
                    node=node,
                    initial_score=accepted_score,
                    rerank_score=accepted_score,
                    graph_paths=hydration_paths.get(node.id, []),
                    retrieval_channels=["routed_graph"],
                    retrieval_profile=config.retrieval_profile,
                )
                for node in hydrated_nodes
                if node.id not in existing_ids
                and node.active
                and is_effective(node, date.today())
                and self._is_authoritative(
                    SearchCandidate(node=node)
                )
            ]
            hard_gated.extend(hydrated_candidates)
            trace.events.append(
                TraceEvent(
                    stage="routed_context_hydration",
                    duration_ms=(
                        time.perf_counter() - hydration_started
                    )
                    * 1000,
                    detail={
                        "accepted_policy_ids": sorted(accepted),
                        "hydrated_node_ids": [
                            candidate.node.id
                            for candidate in hydrated_candidates
                        ],
                        "relations": [
                            "ESCALATES_TO",
                            "HAS_TEMPLATE",
                            "REQUIRES_CHECK",
                            "SUGGESTS",
                        ],
                        "max_hops": 1,
                    },
                )
            )
            routed_context_pool = [
                candidate
                for candidate in hard_gated
                if candidate.node.id in accepted
                or candidate.node.kind in ACTION_KINDS
                or (
                    candidate.node.kind == "template"
                    and candidate.node.metadata.get("policy_id") in accepted
                )
            ]
            reply_evidence = routed_context_pool
            authoritative_context = self._pack_routed_context(
                routed_context_pool,
                accepted,
                config,
            )
        if (
            effective_mode == "enforce" or simulation_active
        ) and routing.decision == "evidence_only":
            return self._evidence_only(
                trace,
                version,
                authoritative_context,
                routing,
                effective_mode,
                simulation_active=simulation_active,
            )

        supporting_policy_ids = self._supporting_policy_ids(
            routing,
            effective_mode,
            simulation_active=simulation_active,
        )
        template_selection = select_approved_template(
            hard_gated,
            supporting_policy_ids,
        )
        approved_template = template_selection.candidate
        simulation_selection = select_simulation_template(
            hard_gated,
            supporting_policy_ids,
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
        )
        simulation_template = (
            simulation_selection.candidate
            if approved_template is None
            else None
        )
        selected_template = approved_template or simulation_template
        selected_template_contract = (
            template_selection
            if approved_template is not None
            else simulation_selection
        )
        actions = [
            candidate.node.text or candidate.node.title
            for candidate in authoritative_context
            if candidate.node.kind in ACTION_KINDS
        ][:3]
        reply_plans = build_reply_plans(state, reply_evidence)
        if (
            reply_plans and self.generation_mode == "llm"
            and effective_mode != "enforce" and not simulation_active
            and self.policy_support_mode == "off"
        ):
            previous = prior_topic_question(state)
            if previous is not None:
                nodes = await self.store.list_nodes(
                    state.tenant_id, version, kinds=AUTHORITATIVE_KINDS | ACTION_KINDS,
                )
                secondary = self._hard_gate_context(
                    [SearchCandidate(node=node) for node in nodes if node.intent == previous.intent],
                    previous, version, {previous.intent},
                )
                reply_plans, support = combine_requests(reply_plans, previous, secondary)
                if support:
                    authoritative_context = [*authoritative_context, *support]
                    trace.events.append(TraceEvent(
                        stage="secondary_request", duration_ms=0,
                        detail={"intent": previous.intent, "evidence": [c.node.id for c in support]},
                    ))
        reply_plan: ReplyPlan | None = reply_plans[0] if reply_plans else None
        guidance = None
        question = ""
        if reply_plan is not None:
            actions = list(reply_plan.next_actions)
        elif consultation is not None and consultation.topic == state.intent:
            question = next((turn.text for turn in reversed(state.turns) if turn.channel == "customer"), "")
            policy = " ".join(
                candidate.node.text
                for candidate in authoritative_context
                if candidate.node.kind in AUTHORITATIVE_KINDS and candidate.node.intent == consultation.topic
            )
            guidance = context_guidance(consultation, question, policy, actions)
            actions = guidance.actions

        legacy_template_mismatch = bool(
            self.generation_mode == "approved_template_first"
            and selected_template
            and consultation is not None
            and guidance is not None
            and guidance.repair is not None
            and requires_context_repair(consultation, question, selected_template.node.text)
        )
        template_mismatch = legacy_template_mismatch or bool(
            self.generation_mode == "approved_template_first"
            and selected_template is not None
            and reply_plan is not None
            and not approved_template_fits(state, selected_template.node, reply_plan)
        )
        if self.generation_mode == "approved_template_first" and (not selected_template or template_mismatch):
            template_failure_reasons = list(template_selection.reason_codes)
            if template_mismatch:
                template_failure_reasons.append("session_context_template_mismatch")
            if simulation_active:
                template_failure_reasons.extend(
                    simulation_selection.reason_codes
                )
            template_routing = routing.model_copy(
                update={
                    "decision": "evidence_only",
                    "reason_codes": list(
                        dict.fromkeys(
                            [
                                *routing.reason_codes,
                                "approved_template_unavailable",
                                *template_failure_reasons,
                            ]
                        )
                    ),
                    "required_checks": list(
                        dict.fromkeys(
                            [
                                *routing.required_checks,
                                "승인 답변 템플릿 확인",
                            ]
                        )
                    ),
                }
            )
            return self._evidence_only(
                trace,
                version,
                authoritative_context,
                template_routing,
                effective_mode,
                risk_flags=list(
                    dict.fromkeys(
                        [
                            "approved_template_unavailable",
                            *template_failure_reasons,
                        ]
                    )
                ),
                generation_reason="approved_template_unavailable",
                say="승인된 안내 문구를 확인해야 합니다.",
                next_actions=[
                    "승인 답변 템플릿 확인",
                    *(actions if reply_plan is not None or (
                        guidance is not None and guidance.repair is not None
                    ) else []),
                ],
                simulation_active=simulation_active,
            )

        started = time.perf_counter()
        contextual_repair = False
        if selected_template and self.generation_mode == "approved_template_first":
            generated = {"say": selected_template.node.text}
            generation_error = None
            generation_meta = {}
            generation_source = (
                "approved_template"
                if approved_template is not None
                else "simulation_template"
            )
            llm_called = False
        elif reply_plans:
            reply_plan, generation_meta, generation_error, llm_called = await self._choose_reply_plan(
                state, reply_plans,
            )
            generated = {"say": reply_plan.say}
            actions = list(reply_plan.next_actions)
            generation_source = "evidence_only"
        else:
            try:
                generated = await self.generator.generate(
                    state,
                    authoritative_context,
                )
            except Exception as exc:
                generated = {
                    "say": "추천 생성 서비스가 지연되고 있습니다. 정책 원문을 확인해 주세요."
                }
                generation_error = type(exc).__name__
                generation_meta = {}
                if isinstance(exc, GenerationContractError):
                    generated = {"say": "답변 형식을 확인하기 어렵습니다. 정책 원문을 확인해 주세요."}
                    generation_meta["json_contract_error"] = exc.reason
                generation_source = "safe_fallback"
            else:
                generation_error = None
                raw_generation_meta = generated.pop("_generation_meta", {})
                generation_meta = (
                    raw_generation_meta
                    if isinstance(raw_generation_meta, dict)
                    else {}
                )
                generation_source = "llm"
            llm_called = True
            if consultation is not None and guidance is not None and guidance.repair is not None and (
                generation_error or requires_context_repair(consultation, question, str(generated.get("say", "")))
            ):
                generated = {"say": guidance.repair}
                generation_source = "evidence_only"
                contextual_repair = True
        trace.events.append(
            TraceEvent(
                stage="generation",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail={
                    "generator_error": generation_error,
                    "session_context_repair": contextual_repair,
                    "authoritative_context_only": True,
                    "generation_source": generation_source,
                    "llm_called": llm_called,
                    "supporting_policy_ids": supporting_policy_ids,
                    "template_id": (
                        selected_template.node.id
                        if selected_template
                        and generation_source
                        in {"approved_template", "simulation_template"}
                        else None
                    ),
                    "template_revision": (
                        selected_template.node.metadata.get("template_revision")
                        if selected_template
                        and generation_source
                        in {"approved_template", "simulation_template"}
                        else None
                    ),
                    "template_content_hash": (
                        selected_template.node.content_hash
                        if selected_template
                        and generation_source
                        in {"approved_template", "simulation_template"}
                        else None
                    ),
                    "template_contract_version": (
                        selected_template_contract.contract_version
                        if generation_source
                        in {"approved_template", "simulation_template"}
                        else None
                    ),
                    "simulation_mode": (
                        "staging" if simulation_active else "off"
                    ),
                    "template_contract_audits": [
                        {
                            "template_id": audit.template_id,
                            "passed": audit.passed,
                            "reason_codes": list(audit.reason_codes),
                            "detail": audit.detail,
                        }
                        for audit in selected_template_contract.audits
                    ],
                    **generation_meta,
                },
            )
        )
        original_say = str(generated.get("say", ""))
        policy_support_result: PolicySupportVerificationResult | None = None
        effective_policy_support_mode = self.policy_support_mode
        policy_support_error: str | None = None
        if (
            self.policy_support_mode != "off"
            and (
                generation_source == "llm"
                or contextual_repair
                or (generation_source == "evidence_only" and reply_plan is not None)
            )
            and original_say.strip()
        ):
            support_started = time.perf_counter()
            accepted_policy_ids = set(routing.accepted_node_ids)
            support_candidates = [
                candidate
                for candidate in authoritative_context
                if candidate.node.kind in {"policy", "exception"}
                and (
                    not accepted_policy_ids
                    or candidate.node.id in accepted_policy_ids
                )
            ][: self.router_config.policy_top_k]
            if not support_candidates:
                policy_support_result = (
                    PolicySupportVerificationResult(
                        decision="unavailable",
                        reason_codes=[
                            "no_policy_support_candidates",
                        ],
                        model="disabled",
                        revision="none",
                        cascade_version="none",
                        hard_guard_version="none",
                    )
                )
            else:
                try:
                    policy_support_result = (
                        await self.policy_support_verifier.verify(
                            PolicySupportRequest(
                                tenant_id=state.tenant_id,
                                knowledge_version=version,
                                query=state.query,
                                answer=original_say,
                                customer_conditions=(
                                    state.customer_conditions
                                ),
                                policies=[
                                    PolicySupportPolicy(
                                        policy_id=candidate.node.id,
                                        title=candidate.node.title,
                                        text=candidate.node.text,
                                        required_conditions=(
                                            candidate.node.metadata.get(
                                                "required_conditions",
                                                {},
                                            )
                                            if isinstance(
                                                candidate.node.metadata.get(
                                                    "required_conditions",
                                                    {},
                                                ),
                                                dict,
                                            )
                                            else {}
                                        ),
                                    )
                                    for candidate in support_candidates
                                ],
                            )
                        )
                    )
                except Exception as exc:
                    policy_support_error = type(exc).__name__
                    policy_support_result = (
                        PolicySupportVerificationResult(
                            decision="unavailable",
                            reason_codes=[
                                "policy_support_verifier_error",
                            ],
                            model="unavailable",
                            revision="none",
                            cascade_version="none",
                            hard_guard_version="none",
                        )
                    )
            if (
                self.policy_support_mode == "enforce"
                and policy_support_result.enforce_eligible is not True
            ):
                effective_policy_support_mode = "shadow"
                policy_support_result.reason_codes.append(
                    "enforce_blocked_unpromoted_policy_support"
                )
            trace.events.append(
                TraceEvent(
                    stage="policy_support_verification",
                    duration_ms=(
                        time.perf_counter() - support_started
                    )
                    * 1000,
                    detail={
                        "requested_mode": self.policy_support_mode,
                        "effective_mode": (
                            effective_policy_support_mode
                        ),
                        "decision": policy_support_result.decision,
                        "reason_codes": (
                            policy_support_result.reason_codes
                        ),
                        "model": policy_support_result.model,
                        "revision": policy_support_result.revision,
                        "cascade_version": (
                            policy_support_result.cascade_version
                        ),
                        "hard_guard_version": (
                            policy_support_result.hard_guard_version
                        ),
                        "shadow_eligible": (
                            policy_support_result.shadow_eligible
                        ),
                        "enforce_eligible": (
                            policy_support_result.enforce_eligible
                        ),
                        "worker_id": policy_support_result.worker_id,
                        "error": policy_support_error,
                        "claims": [
                            claim.model_dump(mode="json")
                            for claim in policy_support_result.claims
                        ],
                    },
                )
            )
        flags = self.validator.validate(
            generated,
            authoritative_context,
            state,
        )
        if (
            policy_support_result is not None
            and effective_policy_support_mode == "enforce"
            and policy_support_result.decision != "allow"
        ):
            flags.append(
                "policy_support_verifier:"
                f"{policy_support_result.decision}"
            )
        claim_guard_flags: list[str] = []
        if (
            self.claim_guard_mode != "off"
            and ((generation_source == "evidence_only" and reply_plan is not None) or contextual_repair or (
                generation_source == "llm" and bool(generation_meta.get("prompt_revision"))
            ))
        ):
            strict_flags = self.validator.validate(
                generated,
                authoritative_context,
                state,
                enforce_policy_clause_grounding=True,
            )
            claim_guard_flags = [
                flag for flag in strict_flags if flag not in flags
            ]
            if self.claim_guard_mode == "enforce":
                flags.extend(claim_guard_flags)
        evidence_nodes = self._citation_nodes(original_say, authoritative_context)
        claim_links, visible_citation_flags = self.validator.link_visible_claims(
            original_say,
            evidence_nodes[:3],
            state,
        )
        enforced_visible_flags = (
            visible_citation_flags
            if self.citation_guard_mode == "enforce"
            else []
        )
        for visible_flag in enforced_visible_flags:
            claim = visible_flag.split(":", 1)[-1]
            if not any(flag.endswith(f":{claim}") for flag in flags):
                flags.append(visible_flag)
        policy_scores = [
            min(1.0, candidate.rerank_score + (0.1 if candidate.node.intent == state.intent else 0.0))
            for candidate in authoritative_context
            if candidate.node.kind in AUTHORITATIVE_KINDS
        ]
        confidence = min(1.0, max(policy_scores, default=0.0))
        status = "final"
        if confidence < config.confidence_threshold or flags or (reply_plan is not None and reply_plan.needs_review):
            status = "needs_review"
        if flags:
            generated = {
                "say": "확인된 근거만으로는 안전하게 안내하기 어렵습니다. 정책 담당 부서에 확인 후 안내드리겠습니다."
            }
        citations = [
            Citation(
                node_id=node.id,
                title=node.title,
                source_uri=node.source_uri,
                source_location=node.source_location,
                version=node.version,
                excerpt=node.text[:220],
                source_type=node.source_type,
                evidence_role=node.evidence_role,
                synthetic_evaluation_only=bool(
                    node.metadata.get("synthetic_evaluation_only")
                ),
            )
            for node in evidence_nodes[:3]
        ]
        trace.events.append(
            TraceEvent(
                stage="grounding",
                duration_ms=0,
                detail={
                    "flags": flags,
                    "confidence": confidence,
                    "citation_count": len(citations),
                    "claim_citation_links": claim_links,
                    "citation_guard_mode": self.citation_guard_mode,
                    "citation_guard_shadow_flags": (
                        visible_citation_flags
                        if self.citation_guard_mode == "shadow"
                        else []
                    ),
                    "claim_guard_mode": self.claim_guard_mode,
                    "claim_guard_shadow_flags": (
                        claim_guard_flags
                        if self.claim_guard_mode == "shadow"
                        else []
                    ),
                    "policy_support_mode": self.policy_support_mode,
                    "policy_support_effective_mode": (
                        effective_policy_support_mode
                    ),
                    "policy_support_shadow_decision": (
                        policy_support_result.decision
                        if policy_support_result is not None
                        and effective_policy_support_mode == "shadow"
                        else None
                    ),
                },
            )
        )
        trace.claim_citation_links = claim_links
        self.traces.put(trace)
        output_say = str(generated.get("say", "정책 원문을 확인해 주세요."))
        # The bounded, validated plan is already complete. Truncating it here
        # can remove the condition or the warning that makes an action safe.
        if reply_plan is None and generation_source not in {
            "approved_template",
            "simulation_template",
        }:
            output_say = self._limit_output(output_say, 80)
        return Recommendation(
            recommendation_id=str(uuid.uuid4()),
            status=status,
            say=output_say,
            next_actions=actions or ["정책 원문 확인"],
            citations=citations,
            confidence=round(confidence, 4),
            risk_flags=flags,
            retrieval_trace_id=trace.id,
            knowledge_version=version,
            evidence_status=(
                "synthetic_demo"
                if simulation_active
                else "authoritative"
            ),
            routing_decision=(
                "needs_review"
                if flags or (reply_plan is not None and reply_plan.needs_review)
                else routing.decision
            ),
            routing_confidence=round(routing.confidence, 4),
            routing_reason_codes=list(dict.fromkeys([*routing.reason_codes, *flags])),
            required_checks=routing.required_checks,
            router_model=routing.model,
            router_revision=routing.revision,
            router_mode=effective_mode,
            generation_source=generation_source,
            supporting_policy_ids=supporting_policy_ids,
            template_id=(
                selected_template.node.id
                if selected_template
                and generation_source
                in {"approved_template", "simulation_template"}
                else None
            ),
            template_revision=(
                str(selected_template.node.metadata.get("template_revision"))
                if selected_template
                and generation_source
                in {"approved_template", "simulation_template"}
                else None
            ),
            template_content_hash=(
                selected_template.node.content_hash
                if selected_template
                and generation_source
                in {"approved_template", "simulation_template"}
                else None
            ),
            template_contract_version=(
                selected_template_contract.contract_version
                if generation_source
                in {"approved_template", "simulation_template"}
                else None
            ),
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
            simulation_disclaimer=(
                str(
                    selected_template.node.metadata.get(
                        "simulation_disclaimer",
                        SYNTHETIC_DEMO_DISCLAIMER,
                    )
                )
                if simulation_active and selected_template
                else (
                    SYNTHETIC_DEMO_DISCLAIMER
                    if simulation_active
                    else None
                )
            ),
            demo_watermark=simulation_active,
            llm_called=llm_called,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )

    @staticmethod
    def _intent_candidates(state: ConversationState) -> set[str]:
        intents = {
            intent
            for intent, score in state.intent_candidates.items()
            if intent != "unknown" and score >= 0.2
        }
        if state.intent != "unknown":
            intents.add(state.intent)
        return intents

    @staticmethod
    def _candidate_intent_score(
        node_intent: str,
        state: ConversationState,
    ) -> float:
        if node_intent == state.intent and node_intent != "unknown":
            return 1.0
        if node_intent == "unknown":
            return 0.25
        score = float(state.intent_candidates.get(node_intent, 0.0))
        return score if score >= 0.2 else 0.0

    def _hard_gate_context(
        self,
        candidates: list[SearchCandidate],
        state: ConversationState,
        version: str,
        intents: set[str],
        *,
        allow_unknown_intent: bool = False,
    ) -> list[SearchCandidate]:
        accepted: list[SearchCandidate] = []
        for candidate in candidates:
            node = candidate.node
            reason: str | None = None
            if node.tenant_id != state.tenant_id:
                reason = "router_tenant_mismatch"
            elif node.version != version:
                reason = "router_version_mismatch"
            elif not is_effective(node, date.today()):
                reason = "router_policy_inactive"
            elif node.evidence_role != "authoritative" or (
                node.kind in AUTHORITATIVE_KINDS and not node.policy_eligible
            ):
                reason = "router_not_authoritative"
            elif intents and node.intent not in {*intents, "unknown"}:
                reason = "router_intent_mismatch"
            elif (
                not intents
                and node.intent != "unknown"
                and not allow_unknown_intent
            ):
                reason = "router_unknown_intent"
            required_conditions = node.metadata.get("required_conditions", {})
            if reason is None and isinstance(required_conditions, dict):
                mismatched = [
                    key
                    for key, value in required_conditions.items()
                    if key in state.customer_conditions and state.customer_conditions[key] != value
                ]
                if mismatched:
                    reason = f"router_condition_mismatch:{','.join(sorted(mismatched))}"
            if reason:
                candidate.rejection_reason = reason
                continue
            accepted.append(candidate)
        return accepted

    @staticmethod
    def _supporting_policy_ids(
        routing: PolicyRoutingResult,
        mode: RouterMode,
        *,
        simulation_active: bool = False,
    ) -> list[str]:
        if (
            (mode != "enforce" and not simulation_active)
            or routing.decision != "generate"
            or len(routing.accepted_node_ids) != 1
        ):
            return []
        accepted_id = routing.accepted_node_ids[0]
        applicable = {
            assessment.node_id
            for assessment in routing.assessments
            if assessment.label == "APPLICABLE"
        }
        if routing.assessments and accepted_id not in applicable:
            return []
        return [accepted_id]

    async def _choose_reply_plan(
        self,
        state: ConversationState,
        plans: tuple[ReplyPlan, ...],
    ) -> tuple[ReplyPlan, dict[str, object], str | None, bool]:
        default = plans[0]
        if len(plans) == 1:
            return default, {"reply_plan_id": default.id, "reply_plan_fallback": False}, None, False

        options = {plan.id: plan for plan in plans}
        try:
            selection = await self.generator.select_reply_plan(
                state, {plan.id: plan.purpose for plan in plans},
            )
            if selection is None:
                return default, {"reply_plan_id": default.id, "reply_plan_fallback": False}, None, False
            if not isinstance(selection, dict) or set(selection) - {"plan_id", "_generation_meta"}:
                raise GenerationContractError("invalid_reply_plan")
            plan_id = selection.get("plan_id")
            if not isinstance(plan_id, str) or plan_id not in options:
                raise GenerationContractError("invalid_reply_plan")
            meta = selection.get("_generation_meta")
            metadata = {
                key: meta[key]
                for key in (
                    "prompt_tokens", "completion_tokens", "total_tokens", "finish_reason",
                    "prompt_revision", "generation_attempts", "json_recovery", "json_retry_reason",
                )
                if isinstance(meta, dict) and key in meta
            }
        except Exception as exc:
            detail = {"reply_plan_id": default.id, "reply_plan_fallback": True}
            if isinstance(exc, GenerationContractError):
                detail["json_contract_error"] = exc.reason
            return default, detail, type(exc).__name__, True
        return options[plan_id], {
            **metadata, "reply_plan_id": plan_id, "reply_plan_fallback": False,
        }, None, True

    def _needs_review(
        self,
        trace: RetrievalTrace,
        version: str,
        routing: PolicyRoutingResult,
        mode: RouterMode,
        risk_flags: list[str],
        *,
        simulation_active: bool = False,
        say: str = "정책 확인 필요",
        next_actions: list[str] | None = None,
    ) -> Recommendation:
        trace.events.append(
            TraceEvent(
                stage="generation",
                duration_ms=0,
                detail={
                    "skipped": True,
                    "reason": (
                        "no_authoritative_policy"
                        if "no_authoritative_policy" in risk_flags
                        else "routing_needs_review"
                    ),
                },
            )
        )
        trace.events.append(
            TraceEvent(
                stage="grounding",
                duration_ms=0,
                detail={"flags": risk_flags, "confidence": 0.0, "citation_count": 0},
            )
        )
        self.traces.put(trace)
        return Recommendation(
            recommendation_id=str(uuid.uuid4()),
            status="needs_review",
            say=say,
            next_actions=next_actions or ["회사 정책 문서 또는 담당 부서 확인"],
            citations=[],
            confidence=0,
            risk_flags=list(dict.fromkeys(risk_flags)),
            retrieval_trace_id=trace.id,
            knowledge_version=version,
            evidence_status=(
                "synthetic_demo"
                if simulation_active
                else "bootstrap_only"
            ),
            routing_decision="needs_review",
            routing_confidence=round(routing.confidence, 4),
            routing_reason_codes=routing.reason_codes,
            required_checks=routing.required_checks,
            router_model=routing.model,
            router_revision=routing.revision,
            router_mode=mode,
            generation_source="safe_fallback",
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
            simulation_disclaimer=(
                SYNTHETIC_DEMO_DISCLAIMER
                if simulation_active
                else None
            ),
            demo_watermark=simulation_active,
            llm_called=False,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )

    def _evidence_only(
        self,
        trace: RetrievalTrace,
        version: str,
        context: list[SearchCandidate],
        routing: PolicyRoutingResult,
        mode: RouterMode,
        *,
        risk_flags: list[str] | None = None,
        generation_reason: str = "routing_evidence_only",
        say: str = "정책 적용을 위해 필수 확인이 필요합니다.",
        next_actions: list[str] | None = None,
        simulation_active: bool = False,
    ) -> Recommendation:
        risk_flags = risk_flags or ["missing_required_conditions"]
        accepted = set(routing.accepted_node_ids)
        nodes = [
            candidate.node
            for candidate in context
            if candidate.node.kind in AUTHORITATIVE_KINDS and candidate.node.id in accepted
        ][:3]
        citations = [
            Citation(
                node_id=node.id,
                title=node.title,
                source_uri=node.source_uri,
                source_location=node.source_location,
                version=node.version,
                excerpt=node.text[:220],
                source_type=node.source_type,
                evidence_role=node.evidence_role,
                synthetic_evaluation_only=bool(
                    node.metadata.get("synthetic_evaluation_only")
                ),
            )
            for node in nodes
        ]
        trace.events.append(
            TraceEvent(
                stage="generation",
                duration_ms=0,
                detail={
                    "skipped": True,
                    "reason": generation_reason,
                    "generation_source": "evidence_only",
                    "llm_called": False,
                    "supporting_policy_ids": list(accepted),
                },
            )
        )
        trace.events.append(
            TraceEvent(
                stage="grounding",
                duration_ms=0,
                detail={"flags": risk_flags, "citation_count": len(citations)},
            )
        )
        self.traces.put(trace)
        return Recommendation(
            recommendation_id=str(uuid.uuid4()),
            status="needs_review",
            say=say,
            next_actions=next_actions
            or routing.required_checks
            or ["정책 적용 조건 확인"],
            citations=citations,
            confidence=round(routing.confidence, 4),
            risk_flags=risk_flags,
            retrieval_trace_id=trace.id,
            knowledge_version=version,
            evidence_status=(
                "synthetic_demo"
                if simulation_active
                else "authoritative"
            ),
            routing_decision="evidence_only",
            routing_confidence=round(routing.confidence, 4),
            routing_reason_codes=routing.reason_codes,
            required_checks=routing.required_checks,
            router_model=routing.model,
            router_revision=routing.revision,
            router_mode=mode,
            generation_source="evidence_only",
            supporting_policy_ids=list(accepted),
            simulation_mode=(
                "staging" if simulation_active else "off"
            ),
            simulation_disclaimer=(
                SYNTHETIC_DEMO_DISCLAIMER
                if simulation_active
                else None
            ),
            demo_watermark=simulation_active,
            llm_called=False,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )

    async def _query_embedding(self, state: ConversationState, version: str) -> tuple[list[float], bool]:
        normalized = " ".join(state.query.split()).lower()
        cache_key = stable_hash(normalized)
        namespace = f"embedding:{self.embedding_model.revision}"
        cached = await self.cache.get_json(namespace, cache_key)
        if isinstance(cached, list) and len(cached) == self.embedding_model.dimension:
            return [float(value) for value in cached], True
        async with self._embedding_inflight_lock:
            task = self._embedding_inflight.get(cache_key)
            shared_inflight = task is not None
            if task is None:
                task = asyncio.create_task(
                    self._compute_and_cache_embedding(namespace, cache_key, normalized)
                )
                self._embedding_inflight[cache_key] = task
        try:
            embedding = await asyncio.shield(task)
        finally:
            if task.done():
                async with self._embedding_inflight_lock:
                    if self._embedding_inflight.get(cache_key) is task:
                        self._embedding_inflight.pop(cache_key, None)
        return embedding, shared_inflight

    async def _compute_and_cache_embedding(
        self,
        namespace: str,
        cache_key: str,
        normalized: str,
    ) -> list[float]:
        embedding = await self.embedding_worker.embed_query(normalized)
        await self.cache.set_json(namespace, cache_key, embedding, ttl_seconds=7 * 24 * 3600)
        return embedding

    async def _retrieve(
        self,
        state: ConversationState,
        version: str,
        trace: RetrievalTrace,
        strategy: RetrievalStrategy,
        config: RagConfig,
        allow_prefetch: bool = True,
    ) -> list[SearchCandidate]:
        if allow_prefetch and strategy == "hybrid":
            snapshot = self._prefetches.pop(
                (state.session_id, version, config.retrieval_profile),
                None,
            )
            if (
                snapshot
                and snapshot.intent == state.intent
                and snapshot.intent_candidates == state.intent_candidates
                and snapshot.entities == tuple(state.entities)
            ):
                candidates = [candidate.model_copy(deep=True) for candidate in snapshot.candidates]
                exact = snapshot.query_hash == stable_hash(state.query)
                started = time.perf_counter()
                trace.events.append(
                    TraceEvent(
                        stage="prefetch_reuse",
                        duration_ms=(time.perf_counter() - started) * 1000,
                        detail={
                            "cache_hit": True,
                            "exact_query": exact,
                            "intent_entity_match": True,
                            "intent_candidates_match": True,
                            "candidate_count": len(candidates),
                            "candidate_ids": [
                                candidate.node.id
                                for candidate in candidates[
                                    : config.graph_seed_top_k
                                ]
                            ],
                            "reranked": 0,
                            "action": "reuse" if exact else "full_retrieval",
                            "safety_reason": (
                                None
                                if exact
                                else "final_query_hash_changed"
                            ),
                        },
                    )
                )
                if exact:
                    return candidates
        retrieval_namespace = (
            f"retrieval:{state.tenant_id}:{version}:{config.retrieval_profile}:{strategy}"
        )
        retrieval_key = stable_hash(
            "|".join(
                [
                    " ".join(state.query.split()).lower(),
                    state.intent,
                    ",".join(state.entities),
                    self.embedding_model.revision,
                    self.reranker.revision,
                    config.retrieval_profile,
                    RETRIEVAL_CACHE_SCHEMA_REVISION,
                ]
            )
        )
        cached_candidates = await self.cache.get_json(retrieval_namespace, retrieval_key)
        if isinstance(cached_candidates, list):
            candidates = [SearchCandidate.model_validate(item) for item in cached_candidates]
            trace.events.append(
                TraceEvent(
                    stage="retrieval_cache",
                    duration_ms=0,
                    detail={"cache_hit": True, "candidate_count": len(candidates)},
                )
            )
            return candidates
        trace.events.append(
            TraceEvent(
                stage="retrieval_cache",
                duration_ms=0,
                detail={"cache_hit": False, "candidate_count": 0},
            )
        )
        started = time.perf_counter()
        query_embedding: list[float] | None = None
        embedding_cache_hit = False
        needs_vector = strategy in {"vector", "hybrid"}
        if needs_vector:
            query_embedding, embedding_cache_hit = await self._query_embedding(state, version)

        lexical_task = (
            self.store.lexical_search(state.tenant_id, version, state.query, config.lexical_top_k)
            if strategy in {"lexical", "hybrid", "graph"}
            else self._empty_search()
        )
        vector_task = (
            self.store.vector_search(
                state.tenant_id,
                version,
                state.query,
                config.vector_top_k,
                query_embedding=query_embedding,
            )
            if strategy in {"vector", "hybrid"}
            else self._empty_search()
        )
        lexical, vector = await asyncio.gather(lexical_task, vector_task)
        trace.events.append(
            TraceEvent(
                stage="base_search",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail={
                    "strategy": strategy,
                    "lexical_hits": len(lexical),
                    "vector_hits": len(vector),
                    "embedding_cache_hit": embedding_cache_hit,
                    "embedding_dimension": len(query_embedding or []),
                },
            )
        )
        merged: dict[str, SearchCandidate] = {}
        lexical_max = max((score for _, score in lexical), default=1.0)
        vector_max = max((score for _, score in vector), default=1.0)
        for rank, (node, score) in enumerate(lexical, start=1):
            candidate = merged.setdefault(
                node.id,
                SearchCandidate(node=node, retrieval_profile=config.retrieval_profile),
            )
            candidate.lexical_score = score / lexical_max
            candidate.lexical_rank = rank
            candidate.retrieval_channels.append("lexical")
        for rank, (node, score) in enumerate(vector, start=1):
            candidate = merged.setdefault(
                node.id,
                SearchCandidate(node=node, retrieval_profile=config.retrieval_profile),
            )
            candidate.vector_score = score / vector_max
            candidate.vector_rank = rank
            candidate.retrieval_channels.append("vector")
        today = date.today()
        weights = config.weights
        entity_set = set(state.entities)
        for candidate in merged.values():
            node = candidate.node
            candidate.intent_score = self._candidate_intent_score(
                node.intent,
                state,
            )
            candidate.entity_score = (
                len(entity_set & set(node.entities)) / max(1, len(entity_set)) if entity_set else 0.5
            )
            candidate.freshness_score = 1.0 if is_effective(node, today) else 0.0
            candidate.authority_score = node.authority
            candidate.initial_score = (
                channel_fusion_score(candidate, config)
                + weights.intent * candidate.intent_score
                + weights.entity * candidate.entity_score
                + weights.freshness * candidate.freshness_score
                + weights.authority * candidate.authority_score
            )
        seeds = sorted(merged.values(), key=lambda item: (-item.initial_score, item.node.id))[
            : config.graph_seed_top_k
        ]

        started = time.perf_counter()
        paths: dict[str, list[list[str]]] = {}
        expanded_nodes = []
        materialized_candidate_graph = False
        if strategy in {"graph", "hybrid"} and seeds:
            if config.retrieval_profile in CASE_RETRIEVAL_PROFILES:
                materialized_candidate_graph = True
                paths = self._materialized_case_paths(merged, seeds)
            else:
                relations = set(GRAPH_RELATIONS.get(state.intent, GRAPH_RELATIONS["unknown"]))
                relations.update(GRAPH_RELATIONS["kshopping"])
                paths = await self.store.expand(
                    state.tenant_id,
                    version,
                    [candidate.node.id for candidate in seeds],
                    relations,
                    config.max_graph_hops,
                )
                expanded_nodes = await self.store.get_nodes(state.tenant_id, version, list(paths))
                for node in expanded_nodes:
                    if node.id not in merged:
                        candidate = SearchCandidate(
                            node=node,
                            retrieval_profile=config.retrieval_profile,
                        )
                        candidate.intent_score = (
                            self._candidate_intent_score(
                                node.intent,
                                state,
                            )
                        )
                        candidate.entity_score = (
                            len(entity_set & set(node.entities)) / max(1, len(entity_set)) if entity_set else 0.5
                        )
                        candidate.freshness_score = 1.0 if is_effective(node, today) else 0.0
                        candidate.authority_score = node.authority
                        candidate.initial_score = (
                            weights.intent * candidate.intent_score
                            + weights.entity * candidate.entity_score
                            + weights.freshness * candidate.freshness_score
                            + weights.authority * candidate.authority_score
                        )
                        merged[node.id] = candidate
                graph_nodes = {node.id: node for node in expanded_nodes}
                for candidate in merged.values():
                    path_node_ids = {
                        value
                        for path in paths.get(candidate.node.id, [])
                        for value in path
                        if value in graph_nodes
                    }
                    candidate.canonical_intents = sorted(
                        {
                            str(graph_nodes[node_id].metadata.get("canonical") or graph_nodes[node_id].title)
                            for node_id in path_node_ids
                            if node_id in graph_nodes and graph_nodes[node_id].kind == "intent"
                        }
                    )
                    candidate.canonical_entities = sorted(
                        {
                            str(graph_nodes[node_id].metadata.get("canonical") or graph_nodes[node_id].title)
                            for node_id in path_node_ids
                            if node_id in graph_nodes and graph_nodes[node_id].kind == "entity"
                        }
                    )
            for node_id, node_paths in paths.items():
                if node_id not in merged:
                    continue
                merged[node_id].graph_paths.extend(node_paths)
                if "graph" not in merged[node_id].retrieval_channels:
                    merged[node_id].retrieval_channels.append("graph")
        trace.events.append(
            TraceEvent(
                stage="graph_expand",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail={
                    "enabled": strategy in {"graph", "hybrid"},
                    "seed_count": len(seeds),
                    "expanded_count": len(expanded_nodes),
                    "expanded_case_count": sum(node.kind == "case" for node in expanded_nodes),
                    "materialized_candidate_graph": materialized_candidate_graph,
                    "canonical_intents": sorted(
                        {
                            term
                            for candidate in merged.values()
                            if candidate.graph_paths
                            for term in candidate.canonical_intents
                        }
                    ),
                    "canonical_entities": sorted(
                        {
                            term
                            for candidate in merged.values()
                            if candidate.graph_paths
                            for term in candidate.canonical_entities
                        }
                    ),
                    "paths": {key: value[:3] for key, value in paths.items()},
                },
            )
        )

        accepted: list[SearchCandidate] = []
        rejected: list[SearchCandidate] = []
        for candidate in merged.values():
            if candidate.node.kind not in RANKABLE_KINDS:
                candidate.rejection_reason = "graph_metadata_only"
                rejected.append(candidate)
                continue
            if not is_effective(candidate.node, today):
                candidate.rejection_reason = "inactive_or_outside_effective_period"
                rejected.append(candidate)
                continue
            required_conditions = candidate.node.metadata.get("required_conditions", {})
            if isinstance(required_conditions, dict) and any(
                key in state.customer_conditions and state.customer_conditions[key] != value
                for key, value in required_conditions.items()
            ):
                candidate.rejection_reason = "customer_condition_mismatch"
                rejected.append(candidate)
                continue
            if config.retrieval_profile in CASE_RETRIEVAL_PROFILES:
                candidate.graph_score = weights.graph if candidate.graph_paths else 0.0
                candidate.initial_score = min(1.0, candidate.initial_score + candidate.graph_score)
                candidate.rerank_score = candidate.initial_score
            else:
                candidate.graph_score = min(0.12, 0.04 * len(candidate.graph_paths))
                candidate.rerank_score = min(1.0, candidate.initial_score + candidate.graph_score)
            accepted.append(candidate)

        accepted.sort(key=lambda item: (-item.rerank_score, item.node.id))
        rerank_input = self._rerank_pool(
            accepted,
            self._intent_candidates(state),
            config,
        )[: config.reranker_top_k]
        started = time.perf_counter()
        if rerank_input:
            model_scores = await self.reranker.score(
                state.query,
                [f"{candidate.node.title}\n{candidate.node.text}" for candidate in rerank_input],
            )
            for candidate, model_score in zip(rerank_input, model_scores, strict=True):
                candidate.reranker_applied = True
                candidate.reranker_skip_reason = None
                if config.retrieval_profile in CASE_RETRIEVAL_PROFILES:
                    candidate.rerank_score = min(
                        1.0,
                        candidate.initial_score * 0.65 + model_score * 0.35,
                    )
                else:
                    graph_bonus = min(0.08, 0.02 * len(candidate.graph_paths))
                    candidate.rerank_score = min(
                        1.0,
                        candidate.initial_score * 0.65 + model_score * 0.35 + graph_bonus,
                    )
        reranked_ids = {candidate.node.id for candidate in rerank_input}
        if config.rerank_bootstrap:
            skip_reason = "not_in_bootstrap_rerank_top_k"
        elif config.rerank_authoritative:
            skip_reason = "not_authoritative_policy_candidate"
        else:
            skip_reason = "reranker_disabled_by_profile"
        for candidate in accepted:
            if candidate.node.id not in reranked_ids:
                candidate.reranker_skip_reason = skip_reason
        accepted.sort(key=lambda item: (-item.rerank_score, item.node.id))
        trace.events.append(
            TraceEvent(
                stage="filter_and_rerank",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail={
                    "accepted": len(accepted),
                    "reranked": len(rerank_input),
                    "rerank_skipped_reason": (
                        None
                        if rerank_input
                        else (
                            "reranker_disabled_by_profile"
                            if not config.rerank_authoritative and not config.rerank_bootstrap
                            else (
                                "no_bootstrap_case_candidates"
                                if config.rerank_bootstrap
                                else "no_authoritative_policy_candidates"
                            )
                        )
                    ),
                    "retrieval_profile": config.retrieval_profile,
                    "fusion_mode": config.fusion_mode,
                    "rrf_k": config.rrf_k if config.fusion_mode == "rrf" else None,
                    "rejected": [
                        {"id": item.node.id, "reason": item.rejection_reason} for item in rejected
                    ],
                    "scores": [
                        {
                            "id": item.node.id,
                            "channels": item.retrieval_channels,
                            "vector": round(item.vector_score, 4),
                            "lexical": round(item.lexical_score, 4),
                            "graph": round(item.graph_score, 4),
                            "vector_rank": item.vector_rank,
                            "lexical_rank": item.lexical_rank,
                            "intent": round(item.intent_score, 4),
                            "entity": round(item.entity_score, 4),
                            "freshness": round(item.freshness_score, 4),
                            "authority": round(item.authority_score, 4),
                            "initial": round(item.initial_score, 4),
                            "rerank": round(item.rerank_score, 4),
                            "reranker_applied": item.reranker_applied,
                            "reranker_skip_reason": item.reranker_skip_reason,
                            "canonical_intents": item.canonical_intents,
                            "canonical_entities": item.canonical_entities,
                            "evidence_role": item.node.evidence_role,
                            "policy_eligible": item.node.policy_eligible,
                        }
                        for item in accepted[:20]
                    ],
                },
            )
        )
        await self.cache.set_json(
            retrieval_namespace,
            retrieval_key,
            [
                candidate.model_dump(mode="json")
                for candidate in accepted[
                    : max(
                        config.graph_seed_top_k,
                        config.lexical_top_k,
                        config.vector_top_k,
                    )
                ]
            ],
            ttl_seconds=600,
        )
        return accepted

    async def _refresh_case_prefetch(
        self,
        prefetched: list[SearchCandidate],
        state: ConversationState,
        version: str,
        config: RagConfig,
    ) -> tuple[list[SearchCandidate], dict[str, object]]:
        """Refresh final-turn lexical evidence while reusing partial-turn vector candidates.

        Case-memory profiles deliberately keep the online cross-encoder disabled.  When
        the causal intent/entity signature is stable, a final BM25 lookup is enough to
        account for newly completed words without paying for another query embedding
        and vector-index lookup.
        """
        started = time.perf_counter()
        lexical = await self.store.lexical_search(
            state.tenant_id,
            version,
            state.query,
            config.lexical_top_k,
        )
        merged = {
            candidate.node.id: candidate.model_copy(deep=True)
            for candidate in prefetched
        }
        for candidate in merged.values():
            candidate.lexical_score = 0.0
            candidate.lexical_rank = None
            candidate.graph_score = 0.0
            candidate.graph_paths = []
            candidate.retrieval_channels = [
                channel
                for channel in candidate.retrieval_channels
                if channel not in {"lexical", "graph"}
            ]

        lexical_max = max((score for _, score in lexical), default=1.0)
        for rank, (node, score) in enumerate(lexical, start=1):
            if node.kind not in RANKABLE_KINDS or not is_effective(node, date.today()):
                continue
            candidate = merged.setdefault(
                node.id,
                SearchCandidate(
                    node=node,
                    retrieval_profile=config.retrieval_profile,
                ),
            )
            candidate.lexical_score = score / lexical_max
            candidate.lexical_rank = rank
            if "lexical" not in candidate.retrieval_channels:
                candidate.retrieval_channels.append("lexical")

        entity_set = set(state.entities)
        for candidate in merged.values():
            node = candidate.node
            candidate.intent_score = self._candidate_intent_score(
                node.intent,
                state,
            )
            candidate.entity_score = (
                len(entity_set & set(node.entities)) / max(1, len(entity_set))
                if entity_set
                else 0.5
            )
            candidate.freshness_score = 1.0
            candidate.authority_score = node.authority
            candidate.initial_score = (
                channel_fusion_score(candidate, config)
                + config.weights.intent * candidate.intent_score
                + config.weights.entity * candidate.entity_score
                + config.weights.freshness * candidate.freshness_score
                + config.weights.authority * candidate.authority_score
            )
            candidate.rerank_score = candidate.initial_score

        seeds = sorted(
            merged.values(),
            key=lambda item: (-item.initial_score, item.node.id),
        )[: config.graph_seed_top_k]
        paths = self._materialized_case_paths(merged, seeds)
        for candidate in merged.values():
            candidate.graph_paths = paths.get(candidate.node.id, [])
            candidate.graph_score = (
                config.weights.graph if candidate.graph_paths else 0.0
            )
            candidate.initial_score = min(
                1.0,
                candidate.initial_score + candidate.graph_score,
            )
            candidate.rerank_score = candidate.initial_score
            if candidate.graph_paths and "graph" not in candidate.retrieval_channels:
                candidate.retrieval_channels.append("graph")

        candidates = sorted(
            merged.values(),
            key=lambda item: (-item.rerank_score, item.node.id),
        )
        prefetched_ids = {candidate.node.id for candidate in prefetched}
        lexical_ids = {node.id for node, _ in lexical}
        return candidates, {
            "refresh_ms": (time.perf_counter() - started) * 1000,
            "lexical_hits": len(lexical),
            "prefetched_vector_candidates": len(prefetched),
            "new_lexical_candidates": len(lexical_ids - prefetched_ids),
            "embedding_recomputed": False,
            "vector_search_recomputed": False,
        }

    @staticmethod
    async def _empty_search():
        return []

    @staticmethod
    def _materialized_case_paths(
        candidates: dict[str, SearchCandidate],
        seeds: list[SearchCandidate],
    ) -> dict[str, list[list[str]]]:
        seed_terms: dict[tuple[str, str], list[str]] = {}
        for seed in seeds:
            for kind, metadata_key in (
                ("intent", "canonical_intents"),
                ("entity", "canonical_entities"),
            ):
                values = seed.node.metadata.get(metadata_key, [])
                if not isinstance(values, list):
                    continue
                for value in values:
                    seed_terms.setdefault((kind, str(value)), []).append(seed.node.id)

        paths: dict[str, list[list[str]]] = {}
        for candidate in candidates.values():
            candidate.canonical_intents = sorted(
                str(value)
                for value in candidate.node.metadata.get("canonical_intents", [])
            )
            candidate.canonical_entities = sorted(
                str(value)
                for value in candidate.node.metadata.get("canonical_entities", [])
            )
            for kind, relation, values in (
                ("intent", "EXPRESSES", candidate.canonical_intents),
                ("entity", "MENTIONS", candidate.canonical_entities),
            ):
                for value in values:
                    connected_seeds = [
                        seed_id
                        for seed_id in seed_terms.get((kind, value), [])
                        if seed_id != candidate.node.id
                    ]
                    if not connected_seeds:
                        continue
                    paths.setdefault(candidate.node.id, []).append(
                        [
                            candidate.node.id,
                            relation,
                            f"canonical:{kind}:{value}",
                            relation,
                            connected_seeds[0],
                        ]
                    )
        return paths

    @staticmethod
    def _is_authoritative(candidate: SearchCandidate) -> bool:
        node = candidate.node
        return node.evidence_role == "authoritative" and (
            node.policy_eligible
            or node.kind in ACTION_KINDS
            or node.kind == "prohibited_phrase"
            or (
                node.kind == "template"
                and node.metadata.get("template_eligible") is True
            )
        )

    @staticmethod
    def _citation_nodes(
        say: str, candidates: list[SearchCandidate]
    ) -> list[KnowledgeNode]:
        """Prioritize evidence that visibly supports generated numeric claims."""
        policies = [
            candidate.node
            for candidate in candidates
            if candidate.node.kind in AUTHORITATIVE_KINDS
            and candidate.node.policy_eligible
        ]
        claims = [
            GroundingValidator._normalized(claim)
            for claim in NUMBER_PATTERN.findall(say)
        ]
        supporting: list[KnowledgeNode] = []
        remaining: list[KnowledgeNode] = []
        for node in policies:
            evidence = GroundingValidator._normalized(node.text)
            if claims and any(claim in evidence for claim in claims):
                supporting.append(node)
            else:
                remaining.append(node)
        return [*supporting, *remaining]

    def _rerank_pool(
        self,
        candidates: list[SearchCandidate],
        intents: set[str],
        config: RagConfig,
    ) -> list[SearchCandidate]:
        if config.rerank_bootstrap:
            return [
                candidate
                for candidate in candidates
                if candidate.node.evidence_role == "bootstrap" and candidate.node.kind == "case"
            ]
        if not config.rerank_authoritative:
            return []
        authoritative = [
            candidate
            for candidate in candidates
            if self._is_authoritative(candidate) and candidate.node.kind in AUTHORITATIVE_KINDS
        ]
        allowed_intents = {*intents, "unknown"} if intents else {"unknown"}
        intent_candidates = [
            candidate
            for candidate in authoritative
            if candidate.node.intent in allowed_intents
        ]
        return intent_candidates

    def _pack_context(
        self,
        candidates: list[SearchCandidate],
        intents: set[str],
        config: RagConfig,
        *,
        allow_unknown_intent: bool = False,
    ) -> list[SearchCandidate]:
        selected: list[SearchCandidate] = []
        estimated_tokens = 0
        ids_seen: set[str] = set()
        if not allow_unknown_intent or intents:
            candidates = [
                candidate
                for candidate in candidates
                if candidate.node.intent in {*intents, "unknown"}
            ]
        ordered = sorted(
            candidates,
            key=lambda candidate: (candidate.intent_score, candidate.rerank_score),
            reverse=True,
        )
        for candidate in ordered:
            if candidate.node.id in ids_seen:
                continue
            node_tokens = max(1, len(candidate.node.text) // 3)
            if estimated_tokens + node_tokens > config.max_context_tokens:
                continue
            selected.append(candidate)
            ids_seen.add(candidate.node.id)
            estimated_tokens += node_tokens
            if len(selected) >= config.final_top_k:
                break
        return selected

    @staticmethod
    def _pack_routed_context(
        candidates: list[SearchCandidate],
        accepted_policy_ids: set[str],
        config: RagConfig,
    ) -> list[SearchCandidate]:
        """Keep the selected evidence policy ahead of operational graph nodes.

        Retrieval context is packed before policy routing. A policy selected from
        the router's wider top-k pool can therefore sit outside the initial
        ``final_top_k`` context. Repacking from the hard-gated pool makes the
        selected policy available to grounding and visible citations without
        widening the LLM context.
        """

        ordered = sorted(
            candidates,
            key=lambda candidate: (
                candidate.node.id in accepted_policy_ids,
                candidate.node.kind in AUTHORITATIVE_KINDS,
                candidate.rerank_score,
                candidate.intent_score,
            ),
            reverse=True,
        )
        selected: list[SearchCandidate] = []
        ids_seen: set[str] = set()
        estimated_tokens = 0
        for candidate in ordered:
            if candidate.node.id in ids_seen:
                continue
            node_tokens = max(1, len(candidate.node.text) // 3)
            if estimated_tokens + node_tokens > config.max_context_tokens:
                continue
            selected.append(candidate)
            ids_seen.add(candidate.node.id)
            estimated_tokens += node_tokens
            if len(selected) >= config.final_top_k:
                break
        return selected

    @staticmethod
    def _limit_output(text: str, max_tokens: int) -> str:
        # Korean text has no reliable whitespace token boundary; this is a conservative
        # application-level cap. vLLM applies the exact tokenizer cap as well.
        return text[: max_tokens * 3].strip()
