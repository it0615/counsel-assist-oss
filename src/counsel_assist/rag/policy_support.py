from __future__ import annotations

import asyncio
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx
from pydantic import BaseModel, Field

import counsel_assist.knowledge.policy_support_encoder as guard_module
from counsel_assist.knowledge.policy_support_encoder import (
    POLICY_SUPPORT_CASCADE_VERSION,
    POLICY_SUPPORT_HARD_GUARD_VERSION,
    canonical_conditions,
    condition_text,
    file_sha256,
    normalize_text,
    policy_support_cascade_decision,
    policy_support_hard_guard,
    serialize_policy_support_input,
)


PolicySupportDecision = Literal[
    "allow",
    "abstain",
    "block",
    "unavailable",
]


class PolicySupportPolicy(BaseModel):
    policy_id: str
    title: str
    text: str = Field(min_length=1, max_length=12_000)
    required_conditions: dict[str, Any] = Field(default_factory=dict)


class PolicySupportRequest(BaseModel):
    tenant_id: str
    knowledge_version: str
    query: str = Field(min_length=1, max_length=4_000)
    answer: str = Field(min_length=1, max_length=4_000)
    customer_conditions: dict[str, Any] = Field(default_factory=dict)
    policies: list[PolicySupportPolicy] = Field(min_length=1, max_length=8)


class PolicySupportPairAssessment(BaseModel):
    claim_index: int = Field(ge=0)
    claim: str
    policy_id: str
    support_probability: float = Field(ge=0, le=1)
    decision: Literal["allow", "abstain", "block"]
    reason_codes: list[str] = Field(default_factory=list)


class PolicySupportClaimAssessment(BaseModel):
    claim_index: int = Field(ge=0)
    claim: str
    decision: Literal["allow", "abstain", "block"]
    best_policy_id: str | None = None
    best_support_probability: float = Field(default=0, ge=0, le=1)
    pair_assessments: list[PolicySupportPairAssessment] = Field(
        default_factory=list
    )


class PolicySupportVerificationResult(BaseModel):
    decision: PolicySupportDecision
    reason_codes: list[str] = Field(default_factory=list)
    claims: list[PolicySupportClaimAssessment] = Field(default_factory=list)
    model: str
    revision: str
    cascade_version: str
    hard_guard_version: str
    shadow_eligible: bool = False
    enforce_eligible: bool = False
    worker_id: str | None = None
    inference_ms: float | None = Field(default=None, ge=0)
    batch_request_count: int | None = Field(default=None, ge=1)
    batch_pair_count: int | None = Field(default=None, ge=1)
    encoder_pair_count: int | None = Field(default=None, ge=0)
    deterministic_pair_count: int | None = Field(default=None, ge=0)
    queue_wait_ms: float | None = Field(default=None, ge=0)


def split_atomic_claims(answer: str) -> list[str]:
    return list(
        dict.fromkeys(
            claim.strip()
            for claim in re.split(
                r"(?<=[.!?。])\s+|\n+",
                answer,
            )
            if claim.strip()
        )
    )


def aggregate_pair_assessments(
    assessments: Sequence[PolicySupportPairAssessment],
) -> PolicySupportClaimAssessment:
    if not assessments:
        raise ValueError("claim requires at least one policy assessment")
    claims = {item.claim for item in assessments}
    indices = {item.claim_index for item in assessments}
    if len(claims) != 1 or len(indices) != 1:
        raise ValueError("pair assessments must belong to one claim")
    allowed = [item for item in assessments if item.decision == "allow"]
    abstained = [
        item for item in assessments if item.decision == "abstain"
    ]
    if allowed:
        decision: Literal["allow", "abstain", "block"] = "allow"
        best_pool = allowed
    elif abstained:
        decision = "abstain"
        best_pool = abstained
    else:
        decision = "block"
        best_pool = list(assessments)
    best = max(
        best_pool,
        key=lambda item: (
            item.support_probability,
            item.policy_id,
        ),
    )
    return PolicySupportClaimAssessment(
        claim_index=best.claim_index,
        claim=best.claim,
        decision=decision,
        best_policy_id=best.policy_id,
        best_support_probability=best.support_probability,
        pair_assessments=list(assessments),
    )


def aggregate_claim_assessments(
    claims: Sequence[PolicySupportClaimAssessment],
) -> PolicySupportDecision:
    if not claims:
        return "unavailable"
    if any(item.decision == "block" for item in claims):
        return "block"
    if any(item.decision == "abstain" for item in claims):
        return "abstain"
    return "allow"


def deterministic_policy_support_pair(
    *,
    query: str,
    claim_index: int,
    claim: str,
    policy: PolicySupportPolicy,
) -> PolicySupportPairAssessment | None:
    hard_reasons = policy_support_hard_guard(
        query=query,
        answer=claim,
        policy_text=policy.text,
        required_conditions=policy.required_conditions,
    )
    if hard_reasons:
        return PolicySupportPairAssessment(
            claim_index=claim_index,
            claim=claim,
            policy_id=policy.policy_id,
            support_probability=0.0,
            decision="block",
            reason_codes=[
                f"hard_guard:{reason}" for reason in hard_reasons
            ],
        )
    normalized_claim = re.sub(
        r"[^0-9a-z가-힣]",
        "",
        claim.lower(),
    )
    normalized_policy = re.sub(
        r"[^0-9a-z가-힣]",
        "",
        policy.text.lower(),
    )
    if normalized_claim and normalized_claim in normalized_policy:
        return PolicySupportPairAssessment(
            claim_index=claim_index,
            claim=claim,
            policy_id=policy.policy_id,
            support_probability=1.0,
            decision="allow",
            reason_codes=["exact_policy_clause"],
        )
    return None


def deterministic_policy_support_request(
    request: PolicySupportRequest,
    *,
    model: str,
    revision: str,
    shadow_eligible: bool,
    enforce_eligible: bool,
) -> PolicySupportVerificationResult | None:
    started = time.perf_counter()
    claim_assessments: list[PolicySupportClaimAssessment] = []
    pair_count = 0
    for claim_index, claim in enumerate(
        split_atomic_claims(request.answer)
    ):
        pair_assessments: list[PolicySupportPairAssessment] = []
        unresolved = False
        for policy in request.policies:
            pair_count += 1
            assessment = deterministic_policy_support_pair(
                query=request.query,
                claim_index=claim_index,
                claim=claim,
                policy=policy,
            )
            if assessment is None:
                unresolved = True
                continue
            pair_assessments.append(assessment)
        if any(
            item.decision == "allow" for item in pair_assessments
        ):
            claim_assessments.append(
                aggregate_pair_assessments(pair_assessments)
            )
            continue
        if unresolved or not pair_assessments:
            return None
        claim_assessments.append(
            aggregate_pair_assessments(pair_assessments)
        )
    if not claim_assessments:
        return None
    decision = aggregate_claim_assessments(claim_assessments)
    return PolicySupportVerificationResult(
        decision=decision,
        reason_codes=(
            [] if decision == "allow" else [f"atomic_claim_{decision}"]
        ),
        claims=claim_assessments,
        model=model,
        revision=revision,
        cascade_version=POLICY_SUPPORT_CASCADE_VERSION,
        hard_guard_version=POLICY_SUPPORT_HARD_GUARD_VERSION,
        shadow_eligible=shadow_eligible,
        enforce_eligible=enforce_eligible,
        inference_ms=(time.perf_counter() - started) * 1000,
        batch_request_count=1,
        batch_pair_count=pair_count,
        encoder_pair_count=0,
        deterministic_pair_count=pair_count,
        queue_wait_ms=0,
    )


class PolicySupportVerifier(ABC):
    model_id = "policy-support-unavailable"
    revision = "none"
    shadow_eligible = False
    enforce_eligible = False

    @abstractmethod
    async def verify(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult: ...

    async def verify_batch(
        self,
        requests: Sequence[PolicySupportRequest],
    ) -> list[PolicySupportVerificationResult]:
        return list(
            await asyncio.gather(
                *(self.verify(request) for request in requests)
            )
        )

    def verify_deterministic(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult | None:
        del request
        return None

    async def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.shadow_eligible else "unavailable",
            "model": self.model_id,
            "revision": self.revision,
            "shadow_eligible": self.shadow_eligible,
            "enforce_eligible": self.enforce_eligible,
        }


class UnavailablePolicySupportVerifier(PolicySupportVerifier):
    async def verify(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult:
        del request
        return PolicySupportVerificationResult(
            decision="unavailable",
            reason_codes=["policy_support_verifier_unavailable"],
            model=self.model_id,
            revision=self.revision,
            cascade_version=POLICY_SUPPORT_CASCADE_VERSION,
            hard_guard_version=POLICY_SUPPORT_HARD_GUARD_VERSION,
        )


def serialize_policy_first_support_input(
    *,
    policy_title: str,
    policy_text: str,
    required_conditions: dict[str, Any],
    observed_conditions: dict[str, Any],
    claim: str,
) -> tuple[str, str]:
    premise = (
        f"정책 제목: {normalize_text(policy_title)}\n"
        f"정책 원문: {normalize_text(policy_text)}\n"
        "필수 조건: "
        f"{condition_text(canonical_conditions(required_conditions))}\n"
        "확인된 조건: "
        f"{condition_text(canonical_conditions(observed_conditions))}"
    )
    hypothesis = normalize_text(claim)
    if not hypothesis:
        raise ValueError("atomic claim is empty")
    return premise, hypothesis


def serialize_runtime_policy_support_input(
    *,
    serialization: str,
    query: str,
    claim: str,
    policy: PolicySupportPolicy,
    observed_conditions: dict[str, Any],
) -> tuple[str, str]:
    if serialization == "policy_premise_to_atomic_claim_hypothesis":
        return serialize_policy_first_support_input(
            policy_title=policy.title,
            policy_text=policy.text,
            required_conditions=policy.required_conditions,
            observed_conditions=observed_conditions,
            claim=claim,
        )
    if serialization == "query_answer_to_policy_candidate":
        return serialize_policy_support_input(
            query=query,
            answer=claim,
            policy_title=policy.title,
            policy_text=policy.text,
            required_conditions=policy.required_conditions,
            observed_conditions=observed_conditions,
        )
    raise ValueError(f"unsupported policy support serialization: {serialization}")


class OnnxPolicySupportVerifier(PolicySupportVerifier):
    def __init__(
        self,
        *,
        onnx_model_path: str | Path,
        tokenizer_path: str | Path,
        model_manifest_path: str | Path,
        cascade_report_path: str | Path,
        bundle_manifest_path: str | Path,
        threads: int = 4,
    ) -> None:
        try:
            import onnxruntime
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional runtime
            raise RuntimeError(
                "install the router extra for policy support verification"
            ) from exc
        if threads < 1:
            raise ValueError("policy support threads must be positive")
        self.onnx_model_path = Path(onnx_model_path)
        self.model_manifest_path = Path(model_manifest_path)
        self.cascade_report_path = Path(cascade_report_path)
        self.bundle_manifest_path = Path(bundle_manifest_path)
        self.model_manifest = json.loads(
            self.model_manifest_path.read_text(encoding="utf-8")
        )
        self.cascade = json.loads(
            self.cascade_report_path.read_text(encoding="utf-8")
        )
        self.bundle = json.loads(
            self.bundle_manifest_path.read_text(encoding="utf-8")
        )
        self._validate_bundle()
        self.model_id = str(self.bundle["candidate_id"])
        self.revision = str(
            self.bundle["model"]["weights_sha256"]
        )
        self.shadow_eligible = (
            self.bundle.get("shadow_eligible") is True
        )
        self.enforce_eligible = (
            self.bundle.get("enforce_eligible") is True
        )
        self.allow_threshold = float(
            self.bundle["cascade"]["allow_threshold"]
        )
        self.block_threshold = float(
            self.bundle["cascade"]["block_threshold"]
        )
        self.serialization = str(
            self.bundle.get("runtime", {}).get(
                "serialization",
                "query_answer_to_policy_candidate",
            )
        )
        if self.serialization not in {
            "policy_premise_to_atomic_claim_hypothesis",
            "query_answer_to_policy_candidate",
        }:
            raise ValueError("unsupported policy support runtime serialization")
        self.max_length = int(
            self.model_manifest.get("hyperparameters", {}).get(
                "max_length",
                256,
            )
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=False,
            fix_mistral_regex=True,
        )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = (
            onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        )
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.session = onnxruntime.InferenceSession(
            str(self.onnx_model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {
            item.name for item in self.session.get_inputs()
        }

    def _validate_bundle(self) -> None:
        if self.bundle.get("schema_version") != (
            "policy-support-shadow-bundle-manifest-v1"
        ):
            raise ValueError("unexpected policy support bundle schema")
        if self.bundle.get("shadow_eligible") is not True:
            raise ValueError("policy support bundle is not shadow eligible")
        if self.bundle.get("promotion_eligible") is not False:
            raise ValueError("policy support bundle cannot be promoted")
        if (
            self.bundle["model"]["manifest_sha256"]
            != file_sha256(self.model_manifest_path)
        ):
            raise ValueError("policy support model manifest SHA mismatch")
        if (
            self.bundle["cascade"]["report_sha256"]
            != file_sha256(self.cascade_report_path)
        ):
            raise ValueError("policy support cascade report SHA mismatch")
        if (
            self.bundle["runtime"]["onnx_sha256"]
            != file_sha256(self.onnx_model_path)
        ):
            raise ValueError("policy support ONNX SHA mismatch")
        if (
            self.bundle["cascade"]["hard_guard_source_sha256"]
            != file_sha256(Path(str(guard_module.__file__)))
        ):
            raise ValueError("policy support hard guard SHA mismatch")
        if self.cascade.get("cascade_version") != (
            POLICY_SUPPORT_CASCADE_VERSION
        ):
            raise ValueError("policy support cascade version mismatch")
        if self.cascade.get("hard_guard_version") != (
            POLICY_SUPPORT_HARD_GUARD_VERSION
        ):
            raise ValueError("policy support hard guard version mismatch")

    async def verify(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult:
        return (await self.verify_batch([request]))[0]

    def verify_deterministic(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult | None:
        return deterministic_policy_support_request(
            request,
            model=self.model_id,
            revision=self.revision,
            shadow_eligible=self.shadow_eligible,
            enforce_eligible=self.enforce_eligible,
        )

    async def verify_batch(
        self,
        requests: Sequence[PolicySupportRequest],
    ) -> list[PolicySupportVerificationResult]:
        if not requests:
            return []
        return await asyncio.to_thread(self._verify_sync, list(requests))

    def _verify_sync(
        self,
        requests: list[PolicySupportRequest],
    ) -> list[PolicySupportVerificationResult]:
        import numpy as np

        started = time.perf_counter()
        pair_inventory: list[
            tuple[int, int, str, PolicySupportPolicy, str, str]
        ] = []
        claim_inventory: list[list[str]] = []
        for request_index, request in enumerate(requests):
            claims = split_atomic_claims(request.answer)
            claim_inventory.append(claims)
            for claim_index, claim in enumerate(claims):
                for policy in request.policies:
                    query_text, candidate_text = (
                        serialize_runtime_policy_support_input(
                            serialization=self.serialization,
                            query=request.query,
                            claim=claim,
                            policy=policy,
                            observed_conditions=(
                                request.customer_conditions
                            ),
                        )
                    )
                    pair_inventory.append(
                        (
                            request_index,
                            claim_index,
                            claim,
                            policy,
                            query_text,
                            candidate_text,
                        )
                    )
        if not pair_inventory:
            return [
                PolicySupportVerificationResult(
                    decision="unavailable",
                    reason_codes=["empty_atomic_claims"],
                    model=self.model_id,
                    revision=self.revision,
                    cascade_version=POLICY_SUPPORT_CASCADE_VERSION,
                    hard_guard_version=POLICY_SUPPORT_HARD_GUARD_VERSION,
                    shadow_eligible=self.shadow_eligible,
                    enforce_eligible=self.enforce_eligible,
                )
                for _ in requests
            ]
        grouped: dict[
            tuple[int, int],
            list[PolicySupportPairAssessment],
        ] = {}
        encoder_inventory: list[
            tuple[int, int, str, PolicySupportPolicy, str, str]
        ] = []
        for inventory in pair_inventory:
            (
                request_index,
                claim_index,
                claim,
                policy,
                _,
                _,
            ) = inventory
            deterministic = deterministic_policy_support_pair(
                query=requests[request_index].query,
                claim_index=claim_index,
                claim=claim,
                policy=policy,
            )
            if deterministic is not None:
                grouped.setdefault(
                    (request_index, claim_index),
                    [],
                ).append(deterministic)
                continue
            encoder_inventory.append(inventory)

        if encoder_inventory:
            encoded = self.tokenizer(
                [item[4] for item in encoder_inventory],
                [item[5] for item in encoder_inventory],
                padding=True,
                truncation="longest_first",
                max_length=self.max_length,
                return_tensors="np",
            )
            logits = self.session.run(
                None,
                {
                    key: np.asarray(value, dtype=np.int64)
                    for key, value in encoded.items()
                    if key in self.input_names
                },
            )[0]
            shifted = logits.astype(np.float64)
            shifted -= shifted.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
        else:
            probabilities = np.empty((0, 2), dtype=np.float64)
        for inventory, probability in zip(
            encoder_inventory,
            probabilities[:, 1].tolist(),
            strict=True,
        ):
            (
                request_index,
                claim_index,
                claim,
                policy,
                _,
                _,
            ) = inventory
            decision = policy_support_cascade_decision(
                query=requests[request_index].query,
                answer=claim,
                policy_text=policy.text,
                required_conditions=policy.required_conditions,
                support_probability=float(probability),
                allow_threshold=self.allow_threshold,
                block_threshold=self.block_threshold,
            )
            grouped.setdefault((request_index, claim_index), []).append(
                PolicySupportPairAssessment(
                    claim_index=claim_index,
                    claim=claim,
                    policy_id=policy.policy_id,
                    support_probability=float(probability),
                    decision=decision.decision,
                    reason_codes=decision.reason_codes,
                )
            )
        results: list[PolicySupportVerificationResult] = []
        for request_index, _ in enumerate(requests):
            claims = [
                aggregate_pair_assessments(
                    grouped[(request_index, claim_index)]
                )
                for claim_index in range(
                    len(claim_inventory[request_index])
                )
            ]
            overall = aggregate_claim_assessments(claims)
            results.append(
                PolicySupportVerificationResult(
                    decision=overall,
                    reason_codes=(
                        []
                        if overall == "allow"
                        else [f"atomic_claim_{overall}"]
                    ),
                    claims=claims,
                    model=self.model_id,
                    revision=self.revision,
                    cascade_version=POLICY_SUPPORT_CASCADE_VERSION,
                    hard_guard_version=POLICY_SUPPORT_HARD_GUARD_VERSION,
                    shadow_eligible=self.shadow_eligible,
                    enforce_eligible=self.enforce_eligible,
                )
            )
        inference_ms = (time.perf_counter() - started) * 1000
        return [
            result.model_copy(
                update={
                    "inference_ms": inference_ms,
                    "batch_request_count": len(requests),
                    "batch_pair_count": len(pair_inventory),
                    "encoder_pair_count": len(encoder_inventory),
                    "deterministic_pair_count": (
                        len(pair_inventory) - len(encoder_inventory)
                    ),
                }
            )
            for result in results
        ]

    async def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_id,
            "revision": self.revision,
            "cascade_version": POLICY_SUPPORT_CASCADE_VERSION,
            "hard_guard_version": POLICY_SUPPORT_HARD_GUARD_VERSION,
            "shadow_eligible": self.shadow_eligible,
            "enforce_eligible": self.enforce_eligible,
            "runtime": "onnx_fp32_cpu",
        }


class RemotePolicySupportVerifier(PolicySupportVerifier):
    def __init__(
        self,
        urls: Sequence[str],
        *,
        timeout_seconds: float = 0.25,
        failure_cooldown_seconds: float = 5.0,
    ) -> None:
        self.urls = tuple(
            url.rstrip("/") for url in urls if url.strip()
        )
        if not self.urls:
            raise ValueError("policy support worker URLs are required")
        if failure_cooldown_seconds <= 0:
            raise ValueError("failure cooldown must be positive")
        self._client = httpx.AsyncClient(timeout=timeout_seconds)
        self._lock = asyncio.Lock()
        self._next = 0
        self._failure_cooldown_seconds = failure_cooldown_seconds
        self._unhealthy_until: dict[str, float] = {}
        self.model_id = "remote-policy-support-verifier"
        self.revision = "unknown"
        self.shadow_eligible = True
        self.enforce_eligible = False

    async def verify(
        self,
        request: PolicySupportRequest,
    ) -> PolicySupportVerificationResult:
        async with self._lock:
            now = time.monotonic()
            candidates = [
                url
                for url in self.urls
                if self._unhealthy_until.get(url, 0.0) <= now
            ]
            if not candidates:
                candidates = list(self.urls)
            start = self._next % len(candidates)
            self._next = (self._next + 1) % len(candidates)
            available = candidates[start:] + candidates[:start]
        errors: list[str] = []
        for url in available:
            try:
                response = await self._client.post(
                    f"{url}/v1/verify/policy-support",
                    json=request.model_dump(mode="json"),
                )
                response.raise_for_status()
                result = PolicySupportVerificationResult.model_validate(
                    response.json()
                )
                self.model_id = result.model
                self.revision = result.revision
                self.shadow_eligible = result.shadow_eligible
                self.enforce_eligible = result.enforce_eligible
                self._unhealthy_until.pop(url, None)
                return result
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{url}:{type(exc).__name__}")
                self._unhealthy_until[url] = (
                    time.monotonic() + self._failure_cooldown_seconds
                )
        return PolicySupportVerificationResult(
            decision="unavailable",
            reason_codes=[
                "all_policy_support_workers_failed",
                *errors,
            ],
            model=self.model_id,
            revision=self.revision,
            cascade_version=POLICY_SUPPORT_CASCADE_VERSION,
            hard_guard_version=POLICY_SUPPORT_HARD_GUARD_VERSION,
            shadow_eligible=self.shadow_eligible,
            enforce_eligible=False,
        )

    async def health(self) -> dict[str, Any]:
        workers: list[dict[str, Any]] = []
        for url in self.urls:
            try:
                response = await self._client.get(f"{url}/health")
                response.raise_for_status()
                payload = response.json()
                healthy = (
                    payload.get("policy_support", {}).get("status")
                    == "ok"
                )
                workers.append(
                    {
                        "url": url,
                        "healthy": healthy,
                        "policy_support": payload.get(
                            "policy_support",
                            {},
                        ),
                    }
                )
                if healthy:
                    self._unhealthy_until.pop(url, None)
                else:
                    self._unhealthy_until[url] = (
                        time.monotonic()
                        + self._failure_cooldown_seconds
                    )
            except (httpx.HTTPError, ValueError) as exc:
                self._unhealthy_until[url] = (
                    time.monotonic() + self._failure_cooldown_seconds
                )
                workers.append(
                    {
                        "url": url,
                        "healthy": False,
                        "error": type(exc).__name__,
                    }
                )
        return {
            "status": (
                "ok"
                if any(item["healthy"] for item in workers)
                else "unavailable"
            ),
            "workers": workers,
        }

    async def close(self) -> None:
        await self._client.aclose()


def build_local_policy_support_verifier() -> PolicySupportVerifier:
    paths = {
        "onnx_model_path": os.getenv("POLICY_SUPPORT_ONNX_MODEL_PATH"),
        "tokenizer_path": os.getenv("POLICY_SUPPORT_TOKENIZER_PATH"),
        "model_manifest_path": os.getenv(
            "POLICY_SUPPORT_MODEL_MANIFEST_PATH"
        ),
        "cascade_report_path": os.getenv(
            "POLICY_SUPPORT_CASCADE_REPORT_PATH"
        ),
        "bundle_manifest_path": os.getenv(
            "POLICY_SUPPORT_BUNDLE_MANIFEST_PATH"
        ),
    }
    if not all(paths.values()):
        return UnavailablePolicySupportVerifier()
    return OnnxPolicySupportVerifier(
        **{key: str(value) for key, value in paths.items()},
        threads=int(os.getenv("POLICY_SUPPORT_ONNX_THREADS", "4")),
    )


def build_remote_policy_support_verifier() -> PolicySupportVerifier:
    urls = [
        value.strip()
        for value in os.getenv(
            "POLICY_SUPPORT_SERVICE_URLS",
            "",
        ).split(",")
        if value.strip()
    ]
    if not urls:
        return UnavailablePolicySupportVerifier()
    return RemotePolicySupportVerifier(
        urls,
        timeout_seconds=float(
            os.getenv("POLICY_SUPPORT_TIMEOUT_SECONDS", "0.25")
        ),
    )
