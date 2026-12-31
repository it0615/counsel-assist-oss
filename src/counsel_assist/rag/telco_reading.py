"""Typed reading of one customer utterance for the supported telecom workflows."""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


GOALS = {
    "billing": {
        "account": "고객 개인의 청구 내역이나 금액을 조회하는 요청",
        "explain": "청구서의 항목 뜻이나 본인이 읽는 방법을 설명해 달라는 요청",
        "compare_account": "두 청구 기간의 실제 개인 내역을 조회해 비교하는 요청",
        "compare_self": "고객이 직접 두 청구서를 비교하는 방법을 묻는 일반 안내",
        "plan_change": "실제 요금제 변경 시점과 청구 적용 기간을 대조하는 요청",
        "usage": "사용량, 한도 또는 요율처럼 청구 항목 조회와 별도 확인이 필요한 문의",
        "access": "본인 확인 및 개인정보 열람 권한 문의",
        "difference": "고객이 직접 알려준 두 금액의 차이 계산",
    },
    "cancel": {
        "lookup": "해지 전에 약정 종료일, 반환금이나 면제를 조회하는 요청",
        "compare": "현재와 다른 날짜 또는 약정 만료 전후의 조건을 비교하는 요청",
        "explain": "개인 조회 없이 일반 약정, 해지 조건이나 항목의 차이를 묻는 요청",
        "proceed": "조건 안내 이후 동의, 등록, 해지 접수 또는 결과를 묻는 요청",
        "schedule": "서로 다른 일정과 용도의 정리 요청",
    },
    "outage": {
        "next": "현재 증상을 해결할 첫 단계, 남은 단말 조치 또는 이관을 묻는 요청",
        "details": "증상 확인에 필요한 위치, 시간대, 단말 등 어떤 정보를 전달할지 묻는 요청",
        "status": "실제로 공지된 지역 장애, 접수나 이관 여부를 확인해 달라는 요청",
        "recurrence": "증상이 돌아오거나 조치 후에도 이어질 때 어디에 문의할지 묻는 요청",
        "settings": "네트워크 설정 점검 방법이나 초기화의 영향을 묻는 요청",
        "recap": "앞서 보고된 조치의 대상과 단계에 대한 문의",
    },
    "unknown": {
        "clarify": "세 범주 밖의 주제 또는 현재 무엇을 원하는지 확인이 필요한 발화"
    },
}

# Short wire identifiers are independent of the topic vocabulary. The
# canonical names remain unchanged in stored session events.
PURPOSES = {
    "B0": "billing.account",
    "B1": "billing.compare_account",
    "B2": "billing.difference",
    "B3": "billing.explain",
    "B4": "billing.compare_self",
    "B5": "billing.plan_change",
    "B6": "billing.usage",
    "B7": "billing.access",
    "C0": "cancel.lookup",
    "C1": "cancel.explain",
    "C2": "cancel.compare",
    "C3": "cancel.proceed",
    "C4": "cancel.schedule",
    "D0": "outage.next",
    "D1": "outage.status",
    "D2": "outage.details",
    "D3": "outage.recap",
    "D4": "outage.settings",
    "D5": "outage.recurrence",
    "X0": "unknown.clarify",
}


# Legacy model responses from deployments using earlier prompts.
TURN_LABELS = {
    "요금": ("billing", "account"),
    "청구비교": ("billing", "compare_account"),
    "차액계산": ("billing", "difference"),
    "본인확인": ("billing", "access"),
    "요금설명": ("billing", "explain"),
    "자가비교": ("billing", "compare_self"),
    "요금변경": ("billing", "plan_change"),
    "사용량": ("billing", "usage"),
    "해지": ("cancel", "lookup"),
    "해지절차": ("cancel", "proceed"),
    "해지비교": ("cancel", "compare"),
    "일정정리": ("cancel", "schedule"),
    "약정설명": ("cancel", "explain"),
    "장애": ("outage", "next"),
    "장애상태": ("outage", "status"),
    "증상기록": ("outage", "details"),
    "재발": ("outage", "recurrence"),
    "설정설명": ("outage", "settings"),
    "조치기록": ("outage", "recap"),
    "대상확인": ("unknown", "clarify"),
}

_REPORT_CUE = {
    "restart": re.compile(r"재\s*부팅|재시작|다시\s*시작|전원|껐|꺼|끄|켰"),
    "network_settings": re.compile(
        r"(?:네트워크|통신|설정).{0,24}(?:점검|확인|재설정|초기화|리셋)"
    ),
}
_HYPOTHETICAL = re.compile(
    r"만약|가정|했더라면|했다면|여부|(?:하면|한다면|하겠|할까요|하기로|할\s*예정)|[?？]"
)
_NEGATED = re.compile(
    r"(?<![가-힣])(?:안|못)\s*(?:했|켜|껐|꺼|하)|"
    r"(?:하|켜|끄|끈|껐)(?:지|진)(?:는|도)?\s*않|(?:적|일)(?:은|이)?\s*없|"
    r"(?:미실시|하지\s*못)"
)
_FACTUAL = re.compile(
    r"했|하였|해\s*(?:봤|보았|서)|봤|켰|올렸|껐|내렸|껐다.{0,20}켜|마쳤|끝냈|완료"
)
_ROUTER = re.compile(r"공유기|라우터|모뎀|셋톱박스")
_RETRACTED = re.compile(r"착각|잘못\s*(?:말|기억|전달)|했다고\s*(?:치|가정)")
_CLAUSE_END = re.compile(r"[,.;!?。]")


def _normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


class OperationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    device: Literal["self", "other", "all"]
    step: Literal["restart", "network_settings"]
    completed: bool
    quote: str = Field(min_length=4, max_length=200)

    def grounded_in(self, utterance: str) -> bool:
        quote = _normal(self.quote)
        source = _normal(utterance)
        start = source.find(quote)
        if not quote or start < 0 or _HYPOTHETICAL.search(quote):
            return False
        # Check the enclosing clause so a partial quote cannot remove its actor or tense.
        left = _CLAUSE_END.split(source[:start])[-1]
        right = _CLAUSE_END.split(source[start + len(quote) :], maxsplit=1)[0]
        clause = left + quote + right
        if _HYPOTHETICAL.search(clause) or _RETRACTED.search(clause):
            return False
        if not _REPORT_CUE[self.step].search(quote) or _ROUTER.search(clause):
            return False
        negated = _NEGATED.search(quote) is not None
        return (
            (not negated and _FACTUAL.search(quote) is not None)
            if self.completed
            else negated
        )


class TelcoTurnReading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    topic: Literal["billing", "cancel", "outage", "unknown"]
    goal: str = Field(min_length=1, max_length=40)
    reports: list[OperationReport] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def valid_goal(self) -> TelcoTurnReading:
        if self.goal not in GOALS[self.topic]:
            raise ValueError("goal is not available for the selected topic")
        return self

    def checked(self, utterance: str) -> TelcoTurnReading:
        reports = [report for report in self.reports if report.grounded_in(utterance)]
        return self.model_copy(update={"reports": reports})


def restore_turn_reading(payload: object, text: str) -> TelcoTurnReading | None:
    """Read records from both the current and the older event formats."""
    try:
        return TelcoTurnReading.model_validate(payload).checked(text)
    except ValidationError:
        return None


def decode_turn_reading(payload: object, text: str) -> TelcoTurnReading | None:
    """Map a short, closed-set model label to the canonical event representation."""
    if isinstance(payload, dict) and payload.keys() == {"goal"}:
        label = payload["goal"]
        if not isinstance(label, str):
            return None
        if label in PURPOSES:
            topic, goal = PURPOSES[label].split(".", 1)
            return TelcoTurnReading(topic=topic, goal=goal)
        if label not in TURN_LABELS:
            return None
        topic, goal = TURN_LABELS[label]
        return TelcoTurnReading(topic=topic, goal=goal)
    return restore_turn_reading(payload, text)
