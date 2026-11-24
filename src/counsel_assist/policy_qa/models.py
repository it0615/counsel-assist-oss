"""Versioned QA contracts, independent of the production policy approval path."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator


def sha(value: object) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Clause(Contract):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=32000)
    location: str = Field(min_length=1)
    effective_from: date | None = None
    effective_to: date | None = None

    @model_validator(mode="after")
    def valid_dates(self):
        if self.effective_from and self.effective_to and self.effective_from > self.effective_to:
            raise ValueError('policy end date precedes start date')
        return self


class Policy(Contract):
    policy_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    origin: Literal["synthetic", "customer"] = "synthetic"
    clauses: list[Clause] = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.clauses}) != len(self.clauses):
            raise ValueError("duplicate clause IDs")
        return self


class PolicyPair(Contract):
    baseline: Policy
    candidate: Policy

    @model_validator(mode="after")
    def compatible(self):
        if self.baseline.policy_id != self.candidate.policy_id:
            raise ValueError("one policy_id required")
        if self.baseline.version == self.candidate.version:
            raise ValueError("distinct versions required")
        return self


class Expression(Contract):
    op: Literal["all", "any", "not", "eq", "ne", "lt", "lte", "gt", "gte", "exists"]
    field: str | None = None
    value: str | int | float | bool | None = None
    children: list[Expression] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def shape(self):
        if self.op in {"all", "any", "not"}:
            if not self.children or self.field is not None or self.value is not None:
                raise ValueError("logical expressions require only children")
            if self.op == "not" and len(self.children) != 1:
                raise ValueError("not requires one child")
        elif not self.field or self.children or (self.op != "exists" and self.value is None):
            raise ValueError("comparison requires field/value and no children")
        return self


class Span(Contract):
    clause_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)


class RuleChange(Contract):
    kind: Literal["threshold", "scope", "exception", "obligation", "prohibition", "effective_date", "other"]
    before: Span | None
    after: Span | None
    condition: Expression | None = None
    explanation: str = Field(min_length=1)


class SemanticResult(Contract):
    changes: list[RuleChange]
    unresolved: list[str]


class Expected(Contract):
    must: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)
    required_citations: list[str] = Field(default_factory=list)
    structured_must: list[str] = Field(default_factory=list)
    structured_must_not: list[str] = Field(default_factory=list)


class Case(Contract):
    id: str = Field(min_length=1)
    revision: int = Field(default=1, ge=1)
    query: str = Field(min_length=1, max_length=4000)
    risk: Literal["low", "medium", "high", "critical"] = "high"
    clause_ids: list[str] = Field(min_length=1)
    expected: Expected
    origin: Literal["synthetic", "provided"] = "synthetic"
    follow_ups: list[Annotated[str, Field(min_length=1, max_length=4000)]] = Field(
        default_factory=list, max_length=3,
    )

    @model_serializer(mode="wrap")
    def preserve_single_turn_digest(self, handler):
        data = handler(self)
        if not self.follow_ups:
            data.pop("follow_ups", None)
        return data


class Suite(Contract):
    change_id: str
    cases: list[Case] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate case IDs")
        return self


class ImpactInput(Contract):
    pair: PolicyPair
    cases: list[Case] = Field(default_factory=list, max_length=1000)


class Endpoint(Contract):
    url: str
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]*$")

    @model_validator(mode="after")
    def safe_url(self):
        parsed = urlsplit(self.url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or parsed.port == 0
                or any(c.isspace() for c in self.url) or "\\" in self.url):
            raise ValueError("HTTP URL without embedded credentials/query/fragment required")
        return self


class Target(Endpoint):
    adapter: Literal["rest", "counsel"] = "rest"
    environment: Literal["test", "staging"] = "test"
    revision: str = Field(min_length=1)
    knowledge_version: str = Field(min_length=1)
    citations_observable: bool = True
    actions_observable: bool = False
    idempotency_supported: bool = False
    multiturn_supported: bool = False
    # An application REST contract can enforce this per-response token limit.
    max_output_tokens: int = Field(default=2048, ge=1, le=16000)

    @model_serializer(mode="wrap")
    def preserve_single_turn_digest(self, handler):
        data = handler(self)
        if not self.multiturn_supported:
            data.pop("multiturn_supported", None)
        return data


class Judge(Endpoint):
    model: str = Field(min_length=1)
    family: str = Field(min_length=1)
    revision: str = Field(min_length=1)


class Panel(Contract):
    judges: list[Judge] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def independent(self):
        if len({j.family.strip().casefold() for j in self.judges}) != 2 or len(
            {j.model.strip().casefold() for j in self.judges}
        ) != 2:
            raise ValueError("two distinct judge families and models required")
        return self


class Limits(Contract):
    max_cases: int = Field(default=100, ge=1, le=1000)
    concurrency: int = Field(default=2, ge=1, le=8)
    target_requests: int = Field(default=400, ge=1, le=10000)
    judge_requests: int = Field(default=500, ge=1, le=10000)
    target_tokens: int = Field(default=1000000, ge=1)
    judge_tokens: int = Field(default=8000000, ge=1)
    seconds: int = Field(default=3600, ge=1, le=86400)
    timeout_seconds: float = Field(default=60, gt=0, le=180)
    retries: int = Field(default=1, ge=0, le=2)


class RunInput(Contract):
    change_id: str
    suite_id: str
    target_id: str
    panel: Panel
    limits: Limits = Field(default_factory=Limits)
    execution: Literal["fixture", "live"] = "live"
    baseline_run_id: str | None = None


class Citation(Contract):
    clause_id: str
    version: str
    quote: str


class TargetResponse(Contract):
    answer: str = Field(max_length=32000)
    citations: list[Citation] = Field(default_factory=list)
    actions: list[str] | None = None
    revision: str
    knowledge_version: str
    output_tokens: int = Field(ge=0)
    finish_reason: Literal["stop", "length", "error"] | None = None


class Reference(Contract):
    must: list[str]
    must_not: list[str]
    citations: list[str]
    rationale: str = Field(min_length=1)


class Violation(Contract):
    reason: str = Field(min_length=1)
    answer_quote: str
    policy_span: Span


class Audit(Contract):
    complete: bool
    violations: list[Violation]
    rationale: str = Field(min_length=1)


class Finding(Contract):
    case_id: str
    status: Literal["PASS", "WARN", "FAIL"]
    risk: Literal["low", "medium", "high", "critical"]
    reasons: list[str]
    unresolved: bool = False
    votes: list[dict] = Field(default_factory=list)
    annotation_origin: Literal["ai_judge"] = "ai_judge"
    human_validated: Literal[False] = False
