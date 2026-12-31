"""Reported progress for the current contact. No transcript grants account access."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel, Field


Channel = Literal["customer", "agent"]
Step = Literal[
    "identity", "contract", "refund", "waiver", "disclosure", "consent", "notice"
]
TERMS = ("contract", "refund", "waiver")
_CONDITIONS = (*TERMS, "disclosure", "consent")
ContractPart = Literal["expiry", "remaining"]


class StepReport(BaseModel):
    channel: Channel
    completed: bool


class ServiceProgress(BaseModel):
    """Latest observation per step, independent of the bounded dialogue window."""

    reports: dict[Step, StepReport] = Field(default_factory=dict)
    disclosed: set[Step] = Field(default_factory=set)
    contract_parts: set[ContractPart] = Field(default_factory=set)
    disclosed_contract_parts: set[ContractPart] = Field(default_factory=set)
    previous_identity_reported: bool = False
    external_identity_reported: bool = False
    closed: bool = False
    account: Literal["self", "other"] | None = None
    account_changed: bool = False
    cancellation_paused: bool = False

    def done(self, step: Step) -> bool:
        report = self.reports.get(step)
        return report is not None and report.completed

    @property
    def lookup_complete(self) -> bool:
        return all(self.done(step) for step in TERMS)

    @property
    def has_conditions(self) -> bool:
        return any(self.done(step) for step in _CONDITIONS)

    def invalidate_terms(self, *, same_contract: bool) -> None:
        if not same_contract:
            self.cancellation_paused = False
            self.contract_parts.clear()
            self.disclosed_contract_parts.clear()
        else:
            # The expiry belongs to the contract. The time remaining depends on
            # the date at which the customer is considering a cancellation.
            if self.contract_parts == {"remaining"}:
                self.reports.pop("contract", None)
            if self.disclosed_contract_parts == {"remaining"}:
                self.disclosed.discard("contract")
            self.contract_parts.discard("remaining")
            self.disclosed_contract_parts.discard("remaining")
        for step in _CONDITIONS:
            if not same_contract or step != "contract":
                self.reports.pop(step, None)
                self.disclosed.discard(step)

    def record(
        self, step: Step, completed: bool, channel: Channel,
        *, parts: set[ContractPart] | None = None,
    ) -> None:
        if step == "contract":
            if completed and parts:
                self.contract_parts.update(parts)
            elif not completed:
                self.contract_parts.clear()
                self.disclosed_contract_parts.clear()
        # A change to a prerequisite invalidates later stages, including earlier consent.
        if step in TERMS and self.done(step) != completed:
            self.disclosed.discard(step)
            self.reports.pop("disclosure", None)
            self.reports.pop("consent", None)
        if step == "disclosure" and not completed:
            self.reports.pop("consent", None)
        self.reports[step] = StepReport(channel=channel, completed=completed)

    def disclose(
        self, fields: list[Step], completed: bool, channel: Channel,
        *, parts: set[ContractPart] | None = None,
    ) -> None:
        if "contract" in fields:
            if completed:
                self.disclosed_contract_parts.update(parts or self.contract_parts)
            else:
                self.disclosed_contract_parts.difference_update(parts or self.disclosed_contract_parts)
        if completed:
            self.disclosed.update(fields)
        else:
            self.disclosed.difference_update(fields)
        self.record(
            "disclosure",
            self.lookup_complete and self.disclosed.issuperset(TERMS),
            channel,
        )


_NEW_CONTACT = re.compile(
    r"(?:(?:지금|이제|이번에는|이어서)\s*)?"
    r"(?:(?:다음|새|새로운|다른|두\s*번째|신규)\s*(?:고객|손님|상담자|통화|전화)"
    r".{0,14}?(?:입니다|이에요|예요|바뀌었|넘어왔|받았|연결했|연결됐|시작했|들어왔|전화했|상담을\s*시작)"
    r"|(?:고객|명의자|상담\s*대상)(?:이|가|을|를)?\s*(?:바뀌었|변경됐|교체됐))"
)
_CLOSED = re.compile(
    r"(?:통화|상담|전화)(?:는|가|를|도)?\s*(?:끝났|끝냈|종료했|종료됐|마쳤)"
)
_OTHER = re.compile(
    r"(?:이전|지난|저번|다른|별도|앞선|직전|어제)\s*(?:통화|전화|상담|고객|매장|채널|회선)"
    r"|(?:오늘\s*)?(?:아침|오전|어제|지난주|지난번|예전)에?.{0,14}(?:센터|상담사|상담원|연락|전화|통화)"
    r"|(?:앱|홈페이지|웹사이트|매장|대리점|지점|ARS|다른\s*상담사|다른\s*채널)"
    r"(?:\s*(?:상담|채팅|문의|창구))?(?:에서|으로|에서는|에선|으로는)"
    r"|(?:지난번|저번|어제|지난달|작년|예전).{0,14}(?:매장|방문|통화|상담|인증|확인)"
    r"|(?:가족|부모님|어머니|아버지|자녀|친구|대리인|타인|다른\s*사람)(?:의)?\s*(?:명의|본인|인증|계정)"
)
_ACCOUNT = re.compile(
    r"(?:(?P<self>제|내|저의|본인)|(?P<other>다른|타인|가족|배우자|남편|아내|부모님|어머니|아버지|"
    r"자녀|동생|언니|오빠|누나|형|친구|남의))(?:의)?\s*(?:번호|회선|명의|계정)"
    r"|(?P<own_home>저희|우리|제|내)\s*집\s*(?:것|걸|건|계약|회선)"
    r"|(?P<other_home>부모님|어머니|아버지|가족|친구)(?:의)?\s*댁\s*(?:것|걸|건|계약|회선)"
)
_IDENTITY = re.compile(
    r"(?:본인|신원|명의자)(?:의)?\s*(?:확인|인증|검증)|실명\s*인증|"
    r"(?:이번\s*(?:통화|상담)(?:에서(?:는)?)?|전화로|이\s*상담에서)\s*(?:아직\s*)?인증"
)
_IDENTITY_PENDING = re.compile(
    r"(?:본인\s*(?:확인|인증)|인증번호).{0,16}(?:시간(?:이|은)?\s*없|"
    r"확인받은\s*적(?:이|은)?\s*없|인증한\s*적(?:이|은)?\s*없)"
)
_TERM_FIELDS = {
    "contract": re.compile(
        r"약정(?:\s*(?:내역|정보|상세|기간|만료일|종료일))?|계약\s*(?:기간|종료일)|남은\s*기간"
    ),
    "refund": re.compile(
        r"(?:할인\s*)?반환금|위약금|해지\s*(?:비용|금액|수수료)|"
        r"(?:해지|끊).{0,12}?(?:낼|내는|부담할)\s*(?:금액|비용|돈)"
        r"|(?:약정|계약).{0,10}(?:돈|금액|비용)|(?:낼|내는|부담할)\s*(?:금액|비용|돈)"
    ),
    "waiver": re.compile(r"면제\s*(?:여부|조건|대상|가능성|적용)|면제"),
}
_CONTRACT_DETAILS: dict[ContractPart, re.Pattern[str]] = {
    "expiry": re.compile(r"만료일|종료일|끝나는\s*날|약정.{0,16}(?:끝나|만료|종료)"),
    "remaining": re.compile(r"(?:남은|남아\s*있는|잔여)\s*(?:약정\s*)?기간|약정.{0,8}얼마나\s*남"),
}
_ALL_TERMS = re.compile(
    r"해지\s*(?:조건|상세|내역|정보|약정\s*조건)|해지에?\s*필요한\s*항목"
)
_NOTICE = re.compile(
    r"공지(?:사항)?|(?:장애|지역)\s*안내"
    r"|(?:지역|일대)(?:의)?\s*(?:망\s*)?(?:장애|이상)(?:\s*(?:여부|공지(?:사항)?|안내))?"
)
_AREA_RESULT = re.compile(
    r"(?:지역|일대)(?:에(?:서)?|쪽)?(?:은|는|도)?\s*(?:망\s*)?(?:장애|이상|문제)(?:이|가|은|는)?\s*"
    r"없(?:었)?다고\s*(?:하셨|했|안내\s*받았|들었|전해\s*들었|확인됐)"
)
_NOTICE_RESULT = re.compile(
    r"^(?:에(?:서)?|상)?(?:는|가|도|은|이)?\s*"
    # A location or product may qualify the subject of a negative result.
    # Keep the subject mandatory with a qualifier so that missing access,
    # evidence or a failed search never counts as a completed check.
    r"(?:(?:이상|문제|장애|특이\s*사항|올라온\s*(?:것|게|건)|"
    r"[^,.!?]{0,36}?(?:안내|게시물|공지사항|공고))(?:이|가|은|는)?\s*)?"
    r"(?:없(?:었)?(?:고요?|네요|어요|습니다|는데|더라고요|음)|(?:올라왔|게시됐)(?:어요|습니다|네요|고|는데))"
    r"(?=$|[\s,.!])"
)
_NOTICE_CHECK = re.compile(
    r"^(?:를|는|도|까지|을|은|만)?\s*(?:(?:직접|이미|방금|다시|먼저|다)\s*)*"
    r"(?=확인|조회|점검|검토|찾아|살펴|열어|봤|보았|완료|마쳤|끝냈)"
)
_JOINT_CHECK = re.compile(
    r"^(?:확인|조회|점검)\s*(?:이랑|랑|과|와|및|,)\s*"
    r"(?:(?:단말|휴대폰|기기)\s*)?(?:재부팅|재시작|(?:네트워크\s*)?설정\s*(?:초기화|점검|확인))"
    r"(?:을|를|까지|도)?\s*(?:(?:같이|모두|다|이미)\s*)?(?:했|마쳤|끝냈|완료했)"
)
_READOUT = re.compile(
    r"안내|설명|고지|전달|읽어\s*(?:드렸|줬)|말씀|알려\s*(?:드렸|줬)"
    r"|(?:액수|금액|결과|내용|조건|여부)(?:은|는|을|를|도)?\s*(?:아직\s*)?(?:못\s*)?들었"
)
_LOOKUP_VERB = re.compile(r"조회|확인|검토|점검|알아|찾아|살펴|열어|봤|보았")
_LINKED_IDENTITY = re.compile(r"^(?:했(?:고|으며)|하고|한\s*뒤|한\s*다음|한\s*후)\s*")
_RESULT_REFERENCE = re.compile(r"^(?:그\s*)?(?:액수|금액|결과|내용|여부)(?:은|는|도|까지|을|를)?")
_QUERY_AND_READOUT = re.compile(
    r"(?:조회|확인|검토)\s*(?:하고|하여|해서|해)\s*(?:(?:해지\s*)?조건(?:을|은|도)?\s*)?"
    r"(?:(?:고객|손님|상담자)(?:에게|님께|께|한테)?\s*)?(?:(?:전부|다|모두)\s*)?$"
)
_CONFIRMED_READOUT = re.compile(
    r"(?:안내|설명|전달|고지)(?:를|을)?\s*받(?:고|아서|은\s*후)\s*"
    r"(?:(?:그\s*)?(?:금액|액수|내용|조건|결과|여부)(?:은|는|이|가|도|을|를)?\s*)?"
    r"(?:직접\s*)?확인(?:했|하였|해\s*봤)"
)
_CONSENT = re.compile(
    r"(?:해지|접수|진행|처리).{0,10}(?:동의|승낙|허락)|(?:진행|처리|해지)해\s*달라는\s*(?:답|요청|말)"
)
_CONSENT_PENDING = re.compile(
    r"(?:동의|승낙|허락)(?:을|를|은|는|도)?\s*(?:아직\s*)?(?:안|못|없|전)"
    r"|(?:아직|일단|좀|더)\s*(?:생각|고민|상의를?\s*해\s*보|결정하지)"
)
_NEGATIVE = re.compile(
    r"미완료|미확인|미실시|(?:확인|조회|인증)\s*전|실패|보류|철회|취소|아직\s*(?:이|요|전|안|못|미|진행\s*전)"
    r"|(?:안|못)\s*(?:했|됐|해|받|봤|열|끝|마치|하|보|드렸|들었|들으|전달|확인|조회)"
    r"|(?:확인|조회|검토|안내|설명)(?:을|를|은|는|도)?\s*(?:아직\s*)?(?:못|안)\s*(?:했|하셨|하였|했습니다)"
    r"|(?:안내|설명|고지|전달)\s*전(?:이|입|인|$)|(?:아직|한번도).{0,10}(?:한|본)\s*적(?:이|도)?\s*없"
    r"|(?:하|해|되|받|보|열|알려|끝내|마치)(?:지|진)(?:는|도)?\s*(?:않|못)"
    r"|(?:안내|설명|고지|전달|말씀)(?:을|은|도)?\s*(?:받지|듣지|해\s*주지)\s*(?:못|않)"
    r"|(?:한|받은|본)\s*(?:적|일)(?:이|은|도)?\s*없|(?:한|된|끝난)\s*게\s*아니"
    r"|아직.{0,6}(?:모르|몰라|없어|없습)|(?:안내|설명|말씀).{0,5}(?:못\s*(?:드렸|들었)|전입니다)"
)
_FINISHED = re.compile(
    r"완료(?:됐|되었|하였|했|입니다|예요|이에요|고요|된\s*상태|$)|끝(?:냈|났|난\s*상태)|마쳤|마무리했"
    r"|(?:확인|조회|인증|검토|점검|안내|설명|고지|전달|동의|승낙|허락)(?:을|를|은|는|도|까지)?\s*"
    r"(?:다\s*|이미\s*|전부\s*|모두\s*)?(?:했|하였|하셨|해\s*봤|해\s*보았|됐|되었|받았|"
    r"해\s*(?:드렸|줬|주셨)|하고\s*나서|드렸|들었)"
    r"|(?:열어|살펴|알아|찾아|들여다|확인해)\s*(?:봤|보았)|(?:다|이미|전부|모두)\s*봤"
    r"|(?:읽어|알려|말씀)\s*(?:드렸|줬|주셨|해\s*주셨)|마치셨"
    r"|(?:안내|설명|말씀|금액|내용|결과)(?:을|은|는|도)?\s*(?:다\s*)?들었"
)
_HYPOTHETICAL = re.compile(
    r"만약|가정|예시|상정|(?:했|됐|났|냈|받았|마쳤)(?:다면|으면|는지|을까|나요|습니까|죠|대요\?)"
    r"|(?:다고|라고).{0,16}(?:치고|치면|하면|가정|말하면|안내하면|써도|알리면|전하면)|(?:할|될)\s*예정"
    r"|(?:하면|했다면|됐다면)|(?:어느|어떤|몇\s*번째).{0,12}(?:상담|통화|고객)"
)
_REQUESTED = re.compile(r"(?:해|하|봐|확인해|조회해)\s*달라(?:는|고)")
_UNCERTAIN = re.compile(
    r"모르|불확실|헷갈|확실하지|확인되지|확인이\s*안\s*되|"
    r"(?:인|건|하는|했는|됐는|끝났는)지.{0,10}(?:알|묻|보고|싶|확인)"
)
_RETRACTION = re.compile(
    r"착각|잘못\s*(?:말|전달|기억)|사실이\s*아니|(?:했다는|됐다는)\s*말.{0,8}정정"
)
_QUOTED = re.compile(r"""["'“‘「『][^"'”’」』\n]+["'”’」』]""")
_REPORTED_QUESTION = re.compile(
    r"(?:묻|물으시|물어보(?:시)?|(?:문의|질문|궁금해)\s*하(?:시)?)"
    r"(?:는데|지만)(?:\s*,\s*|\s+)"
)
_SUBCLAUSES = re.compile(
    r"(?<=[.!?。！？\n])\s*|[;]\s*"
    r"|(?<=했|됐|냈|났|봤|쳤|았|었|셨|렸|줬)(?:고요?|지만|는데(?:요)?|으며|으나|어요|습니다)(?:\s*,\s*|\s+)"
    r"|\s+(?=이제\s|다만\s|하지만\s|그런데\s|반면\s|아니요|정정할)"
)
_IDENTITY_LINK = re.compile(
    r"^(?:(?:을|를|은|는|이|가|도|까지|절차|과정|단계|처리|다|모두|완전히|이미|방금|아까|지금|"
    r"이제|아직|미리|정상적으로|성공적으로|직접|문제없이|완료|확인|인증|에|\s))*"
)


def contact_start(text: str) -> int | None:
    """Return the boundary in a narrated handover, excluding quotes and hypotheticals."""
    masked = _QUOTED.sub(lambda match: " " * len(match.group()), text)
    start = None
    for match in _NEW_CONTACT.finditer(masked):
        end = re.search(r"[.!?。！？\n]", masked[match.end() :])
        segment = (
            masked[match.start() : match.end() + end.start()]
            if end
            else masked[match.start() :]
        )
        if not _HYPOTHETICAL.search(segment) and not re.search(
            r"다면|(?:었|했)으면", segment
        ):
            start = match.start()
    return start


def report_clauses(text: str) -> list[str]:
    normalized = _QUOTED.sub("", unicodedata.normalize("NFKC", text))
    # An embedded question can be conditional while the following report is factual.
    normalized = _REPORTED_QUESTION.sub("?\n", normalized)
    return [
        clause.strip() for clause in _SUBCLAUSES.split(normalized) if clause.strip()
    ]


def account_scopes(clause: str) -> Iterator[Literal["self", "other"]]:
    for match in _ACCOUNT.finditer(clause):
        yield "self" if match.lastgroup in {"self", "own_home"} else "other"


def _outcome(fragment: str) -> bool | None:
    if _HYPOTHETICAL.search(fragment) or _RETRACTION.search(fragment):
        return None
    if _NEGATIVE.search(fragment):
        return False
    if _UNCERTAIN.search(fragment):
        return None
    match = _FINISHED.search(fragment)
    if not match:
        return None
    # An interrogative ending can refer to the alleged completion itself. A
    # separate question following a factual connective leaves the report intact.
    if fragment.endswith(("?", "？")) and not re.search(
        r"(?:고|는데|지만|더니|어서|니까|죠,|습니다,|어요,)\s*\S",
        fragment[match.end() :],
    ):
        return None
    return True


def _notice_outcome(clause: str) -> bool | None:
    """A reported local incident check says nothing about live network status."""
    if clause.endswith("?") or _RETRACTION.search(clause) or _UNCERTAIN.search(clause):
        return None
    if re.search(r"다면|라면|(?:셨|었|았|봤|쳤)(?:으면|는지|나요|습니까)|없으면", clause):
        return None
    if re.search(r"(?:했다|하셨다|들었다|받았다|됐다는|했다는)\s*(?:는\s*)?(?:건|게|것은|말이?)\s*아니", clause):
        return False
    if _AREA_RESULT.search(clause):
        return True
    notice = _NOTICE.search(clause)
    if not notice:
        return None
    tail = clause[notice.end():].strip().rstrip(".!")
    # Bind the predicate to the notice. A missing record or a failed attempt
    # to access the notice is not a report of an empty list.
    if _NOTICE_RESULT.match(tail):
        return True
    if _NEGATIVE.search(tail) or re.search(r"확인할\s*수\s*없", tail):
        return False
    check = _NOTICE_CHECK.match(tail)
    if not check or re.search(r"요청|예정|부탁|한다고|한\s*건\s*아니", tail):
        return None
    predicate = tail[check.end():]
    if _JOINT_CHECK.match(predicate):
        return True
    if not _FINISHED.match(predicate) and not re.match(
        r"(?:확인|조회|점검|검토)(?:을|를|은|는|도|까지)?\s*(?:완료|마쳤|끝냈)", predicate
    ):
        return None
    return _outcome(predicate)


def _lookup_outcome(conditions: str, explained: bool | None) -> bool | None:
    """Use the lookup predicate independently of a later readout."""
    if _QUERY_AND_READOUT.search(conditions) and explained is not None:
        return True
    if not _LOOKUP_VERB.search(conditions):
        return None
    if re.search(r"(?:조회|확인)(?:를|는|도)?\s*마쳤다는\s*(?:얘기|말)을?\s*들었", conditions):
        return True
    # Whether the customer qualifies is the object of the check.
    conditions = re.sub(r"(?:대상|적용|가능)인지(?:도|는|를)?", "여부", conditions)
    return _outcome(conditions)


def condition_fields(text: str, topic: str) -> list[Step]:
    fields = [step for step, pattern in _TERM_FIELDS.items() if pattern.search(text)]
    if _ALL_TERMS.search(text) and not fields:
        return list(TERMS)
    if (
        not fields
        and topic == "cancel"
        and re.search(
            r"(?:^|[\s,])조건\s*(?:을|를|은|는|도|까지)?\s*(?:다|모두|전부|이미|완료|끝|마쳤|조회|확인)",
            text,
        )
    ):
        return list(TERMS)
    return fields


def observe_clause(
    work: ServiceProgress, clause: str, topic: str, channel: Channel,
    *, preceding_fields: list[Step] | None = None,
) -> None:
    """Apply only the facts reported for this clause's contact and scope."""
    identity = _IDENTITY.search(clause)
    if identity and _UNCERTAIN.search(clause):
        # A retraction of certainty supersedes a previously reported success.
        work.reports.pop("identity", None)
        return
    if _HYPOTHETICAL.search(clause):
        return
    if _REQUESTED.search(clause) and not _CONSENT.search(clause):
        return
    if _CLOSED.search(clause) and not _OTHER.search(clause):
        work.closed = True
    if _IDENTITY_PENDING.search(clause) and not _OTHER.search(clause):
        work.record("identity", False, channel)
        return

    if identity:
        segment = clause[identity.start() :]
        if re.search(r"(?:됐|끝났|했|마쳤)(?:다고|다는\s*말을?)\s*들었", segment):
            # A second-hand report can refer to a different caller or channel.
            work.reports.pop("identity", None)
            return
        tail = clause[identity.end() :]
        predicate = tail[_IDENTITY_LINK.match(tail).end() :]
        linked = _LINKED_IDENTITY.match(predicate)
        if linked and condition_fields(predicate[linked.end():], topic):
            # Coordinated checks share one past-tense verb. An intention or a
            # question about the next check cannot attest to verification.
            remainder = predicate[linked.end():]
            if _outcome(remainder) is True:
                if _OTHER.search(clause):
                    work.external_identity_reported = True
                else:
                    work.record("identity", True, channel)
                observe_clause(work, remainder, topic, channel)
            return
        if _OTHER.search(clause) and re.match(
            r"하고\s*(?:(?:통화|전화|상담)(?:를|는|도)?\s*)?(?:끊었|마쳤|끝냈|종료했)", predicate
        ):
            work.external_identity_reported = True
            return
        if predicate and not re.match(
            r"했|하였|하셨|해|받|됐|되|끝|마치|마쳤|마무리|못|안|하지|미|실패|전|예요|이에요|입니다|고요|[.!?]",
            predicate,
        ):
            return
        if _OTHER.search(clause):
            if _outcome(segment) is True:
                work.external_identity_reported = True
            return
        result = _outcome(segment)
        if result is not None:
            work.record("identity", result, channel)
        elif _RETRACTION.search(clause):
            work.reports.pop("identity", None)
        return

    if topic == "outage" and (
        not _OTHER.search(clause) or re.search(r"(?:앱|홈페이지|웹사이트)(?:에서|에서는|에선)", clause)
    ):
        result = _notice_outcome(clause)
        if result is not None:
            work.record("notice", result, channel)

    if topic != "cancel" and not (
        _ALL_TERMS.search(clause)
        or any(p.search(clause) for p in _TERM_FIELDS.values())
    ):
        return
    if _CONSENT_PENDING.search(clause):
        work.record("consent", False, channel)
    if re.search(r"(?:다른|이전|직전|앞선|지난)\s*(?:고객|회선|계정|상품)", clause):
        return
    readout = _READOUT.search(clause)
    conditions = clause[: readout.start()] if readout else clause
    fields = condition_fields(conditions, topic)
    parts = {part for part, pattern in _CONTRACT_DETAILS.items() if pattern.search(conditions)}
    if not fields and topic == "cancel" and _LOOKUP_VERB.search(conditions) and preceding_fields:
        fields = preceding_fields
    explained = _outcome(clause[readout.start() :]) if readout else None
    if readout and "contract" in fields and "refund" not in fields and re.search(
        r"(?:및|과|와|이랑|랑|,)\s*(?:금액|액수)", conditions
    ):
        fields.append("refund")
    confirmed_readout = bool(
        readout and _CONFIRMED_READOUT.search(clause) and _outcome(clause) is True
    )
    if confirmed_readout:
        explained = True
    if readout and not fields and _RESULT_REFERENCE.match(clause):
        # A bare reference to a price identifies the refund, not the other terms.
        if re.match(r"^(?:그\s*)?(?:액수|금액)", clause):
            fields = ["refund"]
        elif clause.startswith("여부"):
            fields = ["waiver"]
    if fields:
        result = True if confirmed_readout else _lookup_outcome(conditions, explained)
        if result is not None:
            for step in fields:
                work.record(step, result, channel, parts=parts)
        elif _RETRACTION.search(conditions):
            work.invalidate_terms(same_contract=False)
    if explained is not None and (fields or work.lookup_complete or work.has_conditions):
        overview = re.search(
            r"(?:조건|내역|항목)(?:을|은|도)?\s*(?:고객(?:에게|님께|께|한테)?)?\s*$",
            conditions,
        )
        if overview and work.lookup_complete:
            coverage = list(TERMS)
        else:
            coverage = fields or preceding_fields or [step for step in TERMS if work.done(step)]
        work.disclose(coverage, explained, channel, parts=parts)
    if _CONSENT.search(clause):
        result = _outcome(clause)
        if result is None and re.search(
            r"(?:답|요청|말)(?:을|도|은)?\s*(?:다시\s*)?받았", clause
        ):
            result = True
        if result is False or (
            result and work.lookup_complete and work.done("disclosure")
        ):
            work.record("consent", result, channel)
