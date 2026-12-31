"""Customer-reported telecom facts and evidence-based next steps for one session."""
from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from .outage_progress import OutageProgress, device_check_only, update_outage_progress
from .reported_facts import BILL_ITEM, MonthDay, ReportedFacts
from .service_progress import (
    Channel, ServiceProgress, Step, account_scopes, condition_fields, observe_clause, report_clauses,
)
from .telco_focus import BRIEF_REQUEST, parallel_topics, select_topic, topic_evidence_clauses
from .telco_reading import TelcoTurnReading


TOPIC_TERMS = {"billing": "요금 청구", "cancel": "약정 해지", "outage": "통신 장애"}
_HISTORY_LIMIT = 6
_HISTORY_EXCERPT_CHARS = 480
_MONTH = r"(?:지난\s*달|저번\s*달|전월|이번\s*달|(?<![가-힣])이\s*달|당월|[1-9]월|1[0-2]월)"
_BILL_REFERENCE = (
    r"(?:(?:거|것|분)\s*)?(?:예요|이에요|이요|입니다|이고요|인데요)(?=$|[\s,.!?])"
)
_BILL = re.compile(
    rf"(?<!\d)({_MONTH})(?:의)?\s*(?:고지서|청구(?:서|액|\s*내역|분)?|요금|{_BILL_REFERENCE}|분(?:만|이요)?)"
)
_PLAN_DATE = re.compile(
    rf"(?<!\d)({_MONTH}(?:\s*(?:초|중순|말|마지막\s*날))?)\s*(?:에|부터)?\s*(?:요금제를\s*)?(?:바꿨|바꾼|변경)"
)
_SCHEDULE_DATE = r"(?:(?:다음|이번)\s*(?:달|주)|오늘|내일|모레)"
_DATE_BEFORE_EVENT = re.compile(rf"({_SCHEDULE_DATE})\s*(?:에|로)?\s*(?:이사|해지)")
_DATE_AFTER_EVENT = re.compile(
    rf"(?:이사|해지)\s*(?:(?:예정\s*)?(?:날짜|일정|일)\s*)?(?:은|는|이|가)\s*"
    rf"[^.!?\n]{{0,32}}?({_SCHEDULE_DATE})\s*(?:이에요|예요|입니다|이요|이구요|이고요|이다)"
)
_DATE_CHANGE = re.compile(
    rf"(?:이사|해지)\s*(?:희망|예정)?\s*(?:일|날짜|일정|시점)\s*(?:을|를|은|는|이|가)?\s*"
    rf"({_SCHEDULE_DATE})\s*(?:로|으로|에|부터)"
)
_SCOPE = re.compile(
    r"((?:(?:집|가정|가게|사무실|매장|사업장|작업실|자취방|본가|기숙사|상가|회사|유선)(?:에서|에|의)?\s*)?"
    r"(?<!모바일 )인터넷|(?:작은방|큰방|거실|안방|침실|방|집|매장)?\s*(?:TV|티비|텔레비전)|"
    r"(?:유선|일반|집|매장|사무실|가게|사업장)\s*전화|휴대폰|휴대\s*전화|스마트폰|모바일\s*(?:회선|인터넷)|이동전화"
    r"|태블릿(?:\s*PC)?|아이패드|스마트\s*워치|데이터\s*전용\s*회선)",
    re.IGNORECASE,
)
_ROOM = r"(?:작은방|큰방|거실|안방|침실|방)"
_ROOM_SELECTION = re.compile(
    rf"(?P<room>{_ROOM})(?:에\s*(?:있는|설치된)|의)?\s*(?:것|거|쪽|한\s*대|TV)?만\s*(?:해지|끊|정리|빼)",
    re.IGNORECASE,
)
_KEEP_SERVICE = re.compile(
    r"(?:그대로|계속|유지|남겨|살려|두고|그냥\s*쓰|해지하지\s*않|끊지\s*않)"
)
_SIMULTANEOUS = re.compile(r"같이|동시에|함께|둘\s*다|둘\s*모두|양쪽|때마다|(?:랑|과|와|및)\s+")
_WIRELESS = re.compile(r"와이파이|무선\s*인터넷|wi[\s-]?fi", re.IGNORECASE)
_LOCATION = re.compile(
    r"(?<![가-힣])(?:(?:서울|대전|부산|대구|광주|인천|울산|세종)\s+)?"
    r"[가-힣]{1,8}(?:동|구|역|(?:시|군|읍|면)(?=에서|으?로|쪽))"
    r"(?=$|[\s,.!?]|에서는|에서|의|으?로|쪽|예요|이에요|입니다|이라고|인데|이었|이구요|이고|이요|가\s|이\s)"
)
_LOCATION_SKIP = {"이동", "작동", "설정 초기화구", "동", "구", "같은 동", "지역", "구역", "당시", "다시", "잠시", "혹시", "전역", "이역", "사용시"}
_SITE = re.compile(
    r"(?<![가-힣])(도서관|독서실|학교|연구실|아파트|지하철역|정류장|주차장|터미널|마트|사무실|공장|건물|캠핑장|매장|병원|회사|지하상가|카페|식당|공원|기숙사|상가|가게)"
    r"\s*(지하\s*)?([1-9]\d?\s*층|입구|안쪽|정문|앞|내부|근처|주변)?"
)
_WORKING_SITE = re.compile(
    r"^\s*(?:에서(?:는)?|에선|은|는|이|가|도)?\s*(?:잘\s*|정상적으로\s*)?"
    r"(?:됐|돼요|되[는었고]|됩니다|정상|멀쩡|괜찮|문제가\s*없)"
)
_BILL_SEEN = re.compile(
    r"(?:읽어|알려|말씀해|설명해|안내해)\s*(?:줬|주셨|드렸)|"
    r"(?:확인|조회)(?:은|는|도|을|를)?\s*(?:이미\s*)?(?:끝났|마쳤|했|해\s*주셨)"
)
_LOOKUP = re.compile(
    r"(?:조회|확인)(?:\s*(?:만|까지|까지만)|해\s*보고)|(?:해지|신청|접수).{0,10}(?:보류|하지\s*마|안\s*해|아니|전에는)"
    r"|(?:동의|결정).{0,9}전에는|(?:회선|번호).{0,10}그대로"
    r"|(?:접수|해지|신청)(?:는|를|을)?\s*하지\s*말|(?:조건|금액|비용)만\s*(?:알려|보|확인)"
    r"|동의.{0,8}(?:철회|취소)|(?:접수|해지|진행).{0,8}(?:중단|보류|취소)"
    r"|(?:접수|신청|해지)(?:를|는|은)?\s*하지(?:는)?\s*마"
    r"|(?:위약금|반환금|면제\s*(?:여부|조건)|약정\s*(?:기간|종료일))만\s*(?:확인|조회|봐|알려)"
)
_NEW_LINE = re.compile(
    r"(?:다른|별도|추가|새|두\s*번째|다음)\s*(?:회선|번호|계약|상품|휴대폰|인터넷)"
    r"|(?:회선|번호|계약)(?:을|를|은|는)?\s*바꿔서"
)
_PAUSE = re.compile(
    r"(?:해지|접수|신청|진행|요청|절차).{0,16}(?:철회|거둘|거두|중단|멈춰|그만|잠시\s*미루|취소해)"
    r"|(?:해지|신청)(?:는|를|을|은)?\s*(?:일단\s*|잠시\s*|오늘은\s*)?보류(?:할|하겠|해\s*주)"
)
_PROCEED = re.compile(
    r"(?:해지|접수|등록)(?:할\s*게요|해\s*주세요|를?\s*(?:신청|접수|진행)해\s*주세요)"
    r"|(?:신청|접수|진행)(?:을|를)?\s*(?:해\s*주세요|부탁드려요|하겠습니다)"
)
_CHANGE_REFERENCE = re.compile(r"(?:그날|그\s*때|당시|그\s*시점|변경일|변경한\s*날).{0,24}(?:해지|끊)")
_RESOLVE = re.compile(
    r"다시\s*(?:돼요|됩니다|되네요|됐어요)|"
    r"(?:잘|다시|정상적으로)\s*들(?:려요|립니다|리네요|려서)|"
    r"(?:연결(?:이|은)?\s*|정상으로\s*)(?:돌아왔|돌아와요|회복됐)|이번\s*통화는\s*됐"
)
_ONGOING = re.compile(
    r"(?:계속|여전히|지금도|똑같이|또).{0,24}(?:끊|먹통|안\s*(?:돼|되|잡|열)|그대로|장애)|"
    r"(?:데이터|연결|통화|문자|인터넷).{0,18}(?:끊겨요|끊깁니다|먹통(?:이에요|입니다)|안\s*(?:돼요|됩니다|잡혀요|열려요))"
)
_FUTURE = re.compile(
    r"(?:다시|또).{0,20}(?:생기|끊기|발생하|안\s*되|안\s*보내지)(?:면|는\s*경우)|(?:만약|재발)"
)
_COMPARISON = re.compile(r"(?:다른|옆|동료|친구|가족|동생).{0,9}(?:폰|전화|단말)")
_STATUS_QUESTION = re.compile(
    r"(?:접수|이관).{0,16}(?:상태인지|대기\s*중|됐는지|된\s*건지|받은\s*상태)"
)
_STATUS_CLAIM = re.compile(
    r"(?:장애\s*확인\s*결과|이관|접수).{0,16}(?:아직\s*(?:안|나오지|되진)|대기\s*중입니다|완료됐|완료되었습니다)"
)
_DONE_CLAIM = re.compile(
    r"(?:초기화|네트워크 설정(?:\s*점검|\s*확인)?).{0,17}(?:하셨으므로|하셨습니다|완료하셨|마치셨)"
)
_BILLING_POLICY = "본인 확인 후 청구서의 기본료, 사용료, 할인 내역을 순서대로 확인"
_CANCEL_POLICY = "남은 약정 기간과 할인 반환금을 조회한 뒤"
_OUTAGE_POLICY = "단말 재부팅, 네트워크 설정을 순서대로 확인하고 해결되지 않으면 장애 전담 부서로 이관"


def _last_asserted(pattern: re.Pattern[str], text: str) -> str | None:
    for match in reversed(list(pattern.finditer(text))):
        if not re.match(
            r"\s*(?:가|이|은|는)?\s*(?:아니라|아니고|아닙니다|말고)",
            text[match.end() :],
        ):
            return match[1] if pattern.groups else match[0]
    return None


def _normalize_month(value: str) -> str:
    compact = value.replace(" ", "")
    return {
        "전월": "지난달",
        "저번달": "지난달",
        "당월": "이번 달",
        "이번달": "이번 달",
        "이달": "이번 달",
    }.get(compact, value)


def _service(text: str) -> str | None:
    """Use the requested product, retaining an installation or room qualifier."""
    value = _last_asserted(_SCOPE, text)
    if not value:
        return None
    if value == "인터넷" and re.search(r"폰|모바일|휴대\s*전화|테더링|단말|5G|LTE", text):
        return "휴대폰"
    product = re.sub(r"\s+", "", value).upper()
    if product in {"휴대폰", "휴대전화", "스마트폰", "모바일회선", "모바일인터넷", "이동전화"}:
        return "휴대폰"
    if product in {"태블릿", "태블릿PC", "아이패드"}:
        return "태블릿 회선"
    if product == "스마트워치":
        return "스마트워치 회선"
    if product == "데이터전용회선":
        return "데이터 전용 회선"
    if product.endswith("인터넷"):
        qualifier = re.sub(r"(?:에서|에|의)$", "", product.removesuffix("인터넷"))
        return f"{qualifier} 인터넷".strip()
    if product.endswith("전화"):
        return f"{product.removesuffix('전화')} 전화"
    qualifier = re.sub(r"(?:TV|티비|텔레비전)$", "", product)
    return f"{qualifier} TV".strip()


def _cancellation_service(clause: str, previous: str | None) -> str | None:
    """A product being retained is not a new target for the cancellation quote."""
    product = _service(clause)
    if _KEEP_SERVICE.search(clause) and not re.search(r"(?:만|을|를)\s*(?:해지|끊|빼|정리)", clause):
        return None
    room = _ROOM_SELECTION.search(clause)
    if room and (product or previous or "").endswith("TV"):
        return f"{room['room']} TV"
    return product


def _affected_services(text: str) -> str | None:
    """Keep simultaneous symptoms together without treating Wi-Fi as a billed plan."""
    if not _SIMULTANEOUS.search(text) or re.search(r"테더링|휴대폰|스마트폰|모바일|단말|[45]G|LTE", text):
        return None
    products = [
        product for match in _SCOPE.finditer(text)
        if (product := _service(match.group())) and product != "휴대폰"
    ]
    if _WIRELESS.search(text):
        products.append("와이파이")
    targets = list(dict.fromkeys(products))
    if len(targets) == 2:
        return ", ".join(targets)
    return None


def _scheduled_date(text: str) -> str | None:
    for clause in reversed(re.split(r"[.!?\n]+", text)):
        date = (
            _last_asserted(_DATE_CHANGE, clause)
            or _last_asserted(_DATE_AFTER_EVENT, clause)
            or _last_asserted(_DATE_BEFORE_EVENT, clause)
        )
        if date:
            return date
    return None


class TelcoContext(BaseModel):
    topic: str = "unknown"
    previous_topic: str = "unknown"
    # Last substantive request, independent of partial ASR and formatting turns.
    request_goal: str | None = None
    request_text: str = ""
    topic_history: dict[str, list[str]] = Field(default_factory=dict)
    scope: dict[str, str] = Field(default_factory=dict)
    billing_period: str | None = None
    billing_item: str | None = None
    billing_seen: set[str] = Field(default_factory=set)
    plan_change_date: str | None = None
    cancel_date: str | None = None
    hypothetical_quote: MonthDay | None = None
    lookup_only: bool = False
    outage_location: str | None = None
    outage_site: str | None = None
    outage_resolved: bool | None = None
    outage: OutageProgress = Field(default_factory=OutageProgress)
    work: ServiceProgress = Field(default_factory=ServiceProgress)
    reported: ReportedFacts = Field(default_factory=ReportedFacts)

    def service(self, topic: str) -> str | None:
        value = self.scope.get(topic)
        if topic in {"billing", "outage"} and value and ", " in value:
            products = value.split(", ")
            if len(products) == 2 and all(
                _service(product) == product or (topic == "outage" and product == "와이파이")
                for product in products
            ):
                return value
        return value if value and _service(value) == value else None

    def needs_service_review(self, topic: str) -> bool:
        return self.service(topic) not in {None, "휴대폰"}

    @property
    def site(self) -> str | None:
        if self.outage_site and _SITE.fullmatch(self.outage_site):
            return self.outage_site
        return None

    @property
    def billed_item(self) -> str | None:
        if self.billing_item and BILL_ITEM.fullmatch(self.billing_item):
            return self.billing_item
        return None

    def remaining_billing_items(self) -> list[str]:
        return [item for item in ("기본료", "사용료", "할인") if item not in self.billing_seen]

    def prompt_facts(self) -> dict[str, object]:
        facts: dict[str, object] = {
            "현재 문의": TOPIC_TERMS.get(self.topic, "확인 필요")
        }
        if self.topic == "billing" and "identity" in self.work.reports:
            facts["이번 상담의 본인 확인 진술"] = (
                "완료 보고, 유효 기록 확인 필요" if self.work.done("identity") else "미완료 보고"
            )
        if self.topic in self.scope:
            facts["고객이 지칭한 서비스"] = self.scope[self.topic]
        if self.topic == "billing":
            if self.billing_period:
                facts["조회 요청 청구서"] = self.billing_period
            if self.plan_change_date:
                facts["고객이 말한 요금제 변경 시점"] = self.plan_change_date
        if self.topic == "cancel":
            labels = {
                "contract": "약정 기간", "refund": "반환금", "waiver": "면제 조건",
                "disclosure": "조건 안내", "consent": "별도 동의",
            }
            reported = [label for step, label in labels.items() if self.work.done(step)]
            if reported:
                facts["고객이 보고한 해지 관련 단계"] = reported
            if self.cancel_date:
                facts["고객이 말한 이사 또는 해지 시점"] = self.cancel_date
            if self.reported.cancellation_date:
                facts["고객이 말한 해지 희망일"] = str(self.reported.cancellation_date)
            if self.hypothetical_quote:
                facts["상품 변경일 기준으로 요청한 조건 비교"] = str(self.hypothetical_quote)
            if self.lookup_only:
                facts["요청 범위"] = "조건 조회만, 해지 처리 동의 없음"
        if self.topic == "outage":
            if self.work.done("notice"):
                facts["공지"] = "지역 공지 확인 보고"
            if self.outage_location:
                facts["고객이 정정 또는 제공한 지역"] = self.outage_location
            if self.outage_resolved is not None:
                facts["고객이 말한 증상"] = (
                    "연결 회복" if self.outage_resolved else "증상 지속"
                )
            facts["고객이 보고한 단말 조치"] = self.outage.facts()
        return facts


def _location(text: str) -> str | None:
    for match in reversed(list(_LOCATION.finditer(text))):
        if match[0] not in _LOCATION_SKIP and not _WORKING_SITE.match(text[match.end():]) and not re.match(
            r"(?:가|이|은|는)?\s*(?:아니라|아니고)", text[match.end():]
        ):
            return match[0]
    return None


def update_work(context: TelcoContext, text: str, topic: str, channel: Channel) -> None:
    """Bind each report to the service, requested date and region at that point."""
    active = topic
    preceding_fields: list[Step] = []
    context.work.account_changed = False
    for clause in report_clauses(text):
        mentioned = select_topic(clause, active, context.previous_topic)
        if mentioned != "unknown":
            active = mentioned
        for account in account_scopes(clause):
            if account != context.work.account and (
                context.work.account is not None or account == "other"
            ):
                # Account-specific facts cannot follow a change of account holder.
                context.work.account_changed = context.work.account is not None
                context.work.reports.pop("identity", None)
                context.work.external_identity_reported = False
                context.work.invalidate_terms(same_contract=False)
                context.reported = ReportedFacts()
                context.billing_period = context.plan_change_date = context.cancel_date = None
                context.hypothetical_quote = None
                context.billing_item = None
                context.billing_seen.clear()
                context.scope.clear()
                preceding_fields = []
            context.work.account = account
        if active == "billing" and _BILL_SEEN.search(clause) and not re.search(
            r"못|안\s*했|않|않았|했다면|해\s*주셨나요|할까요|인가요", clause
        ):
            context.billing_seen.update(re.findall(r"기본료|사용료|할인", clause))
        if active == "cancel":
            prior_service = context.service("cancel")
            service = _cancellation_service(clause, prior_service)
            new_line = _NEW_LINE.search(clause)
            if not new_line and service == "인터넷" and prior_service and prior_service.endswith("인터넷"):
                service = prior_service
            if new_line or (service and service != prior_service):
                context.work.invalidate_terms(same_contract=False)
                context.lookup_only = False
                context.cancel_date = None
                context.hypothetical_quote = None
                context.reported.cancellation_date = context.reported.contract_end = None
                context.scope.pop("cancel", None)
                preceding_fields = []
                if service:
                    context.scope["cancel"] = service
            # Establish the scope before applying the reports in the same clause.
            # A new date changes the quote, never the contract's expiry.
            previous_date = context.reported.cancellation_date
            if channel == "customer":
                context.reported.observe(clause, "cancel")
            quote_day = context.reported.quote_day(clause)
            if quote_day is not None:
                context.reported.cancellation_date = quote_day
            date = _scheduled_date(clause)
            if context.reported.cancellation_date != previous_date:
                context.hypothetical_quote = None
                context.work.invalidate_terms(same_contract=True)
                context.cancel_date = None
            elif date and date != context.cancel_date:
                context.hypothetical_quote = None
                context.work.invalidate_terms(same_contract=True)
                context.cancel_date = date
                context.reported.cancellation_date = None
            if _PAUSE.search(clause) and not re.search(r"(?:조회|확인)(?:만|까지만)|(?:금액|조건)만", text):
                context.work.cancellation_paused = True
                context.lookup_only = True
                context.work.reports.pop("consent", None)
            elif _PROCEED.search(clause) and not clause.endswith("?") and not re.search(
                r"라고|라는|달라고|가정|만약|예시|다른\s*고객|취소|철회|아니|말고", clause
            ):
                context.work.cancellation_paused = False
                context.lookup_only = False
                if channel == "customer" and context.work.done("disclosure"):
                    context.work.record("consent", True, channel)
            if _LOOKUP.search(clause):
                context.lookup_only = True
                context.work.reports.pop("consent", None)
        if active == "outage" and (not device_check_only(clause) or _ONGOING.search(clause)):
            location = _location(clause)
            if location and location != context.outage_location:
                context.work.reports.pop("notice", None)
                context.outage_location = location
                context.outage_site = None
            for match in _SITE.finditer(clause):
                if _WORKING_SITE.match(clause[match.end():]):
                    continue
                place = " ".join(part.strip() for part in match.groups() if part)
                if context.outage_site and context.outage_site.startswith(place):
                    continue
                if context.outage_site and place != context.outage_site:
                    context.work.reports.pop("notice", None)
                context.outage_site = place
        observe_clause(context.work, clause, active, channel, preceding_fields=preceding_fields)
        if active == "cancel" and not context.work.done("contract"):
            context.reported.contract_end = None
        preceding_fields = condition_fields(clause, active) if active == "cancel" else []


def update_context(
    previous: TelcoContext,
    text: str,
    topic: str,
    reading: TelcoTurnReading | None = None,
) -> TelcoContext:
    context = previous.model_copy(deep=True)
    context.work.closed = False
    update_work(context, text, topic if topic != "unknown" else previous.topic, "customer")
    if topic == "unknown":
        return context
    if topic != previous.topic and previous.topic != "unknown":
        context.previous_topic = previous.topic
    pending = [name for name in parallel_topics(text) if name != topic]
    if pending:
        context.previous_topic = pending[0]
        for name in pending:
            # Preserve the other request for a later explicit return to it.
            other = context.topic_history.setdefault(name, [])
            other.append(text.strip()[-_HISTORY_EXCERPT_CHARS:])
            del other[:-_HISTORY_LIMIT]
    context.topic = topic
    history = context.topic_history.setdefault(topic, [])
    history.append(text.strip()[-_HISTORY_EXCERPT_CHARS:])
    del history[:-_HISTORY_LIMIT]
    clauses = topic_evidence_clauses(text)
    mixed = any(mentioned not in {topic, "unknown"} for mentioned, _ in clauses)
    current_text = (
        " ".join(clause for mentioned, clause in clauses if mentioned == topic)
        if mixed
        else text
    )
    service = _service(current_text)
    if topic == "outage":
        previous_incident = context.service("outage")
        service = _affected_services(current_text) or service
        if (
            previous_incident and ", " in previous_incident and not service
            and re.search(r"둘\s*(?:다|모두)|두\s*(?:가지|서비스)|양쪽|함께|동시에|또\s*그러면", current_text)
        ):
            service = previous_incident
    if topic == "outage" and service is None and re.search(r"모바일\s*(?:데이터|망)|휴대폰|스마트폰|제\s*폰|단말|5G|LTE", current_text):
        service = "휴대폰"
    if topic == "outage" and service is None and re.search(r"공유기|모뎀|집\s*와이파이|유선\s*연결", current_text):
        service = "집 인터넷" if "집" in current_text else "인터넷"
    if (
        topic == "outage" and service == "인터넷"
        and previous.service(topic) == "휴대폰" and not re.search(r"공유기|모뎀|유선|가정|회선", current_text)
    ):
        service = "휴대폰"
    if service == "인터넷" and topic in {"billing", "outage"}:
        prior_service = context.service(topic)
        if prior_service and prior_service.endswith("인터넷"):
            service = prior_service
    if (
        not service and topic == "billing" and previous.topic == "cancel"
        and re.search(r"거기|그\s*(?:상품|회선|계약|인터넷)|그쪽|같은\s*(?:상품|회선)", current_text)
    ):
        service = context.service("cancel")
    if service and topic in {"billing", "outage"}:
        if topic == "billing":
            previous_service = context.service("billing")
            products = list(_SCOPE.finditer(current_text))
            if len(products) == 2 and re.fullmatch(
                r"\s*(?:과|와|이랑|랑|및|,)\s*", current_text[products[0].end():products[1].start()]
            ):
                first = _service(products[0].group())
                if first and first != service:
                    service = f"{first}, {service}"
            if previous_service not in {None, service}:
                context.reported.last_month_won = None
                context.reported.this_month_won = None
                context.reported.last_month_item = None
                context.reported.this_month_item = None
                context.billing_period = context.plan_change_date = context.billing_item = None
                context.reported.plan_change_day = None
                context.billing_seen.clear()
        context.scope[topic] = service
    if topic == "billing":
        context.reported.observe(text, topic)
        context.reported.observe_plan_change(text)
        period = _last_asserted(_BILL, text)
        plan_date = _last_asserted(_PLAN_DATE, text)
        if period:
            if context.billing_period != _normalize_month(period):
                context.billing_seen.clear()
            context.billing_period = _normalize_month(period)
        if plan_date:
            context.plan_change_date = _normalize_month(plan_date)
            context.reported.plan_change_day = None
        items = {" ".join(item.split()) for item in BILL_ITEM.findall(current_text)}
        if re.search(r"로밍", current_text) and "요금" in current_text:
            items.discard("로밍")
            items.add("로밍 요금")
        if items:
            context.billing_item = next(iter(items)) if len(items) == 1 else None
        elif re.search(r"일할\s*계산|요금제.{0,15}(?:변경|바뀌|바꿨|적용)", current_text):
            context.billing_item = None
    if topic == "cancel":
        if (
            _CHANGE_REFERENCE.search(current_text) and context.reported.plan_change_day
            and context.service("cancel") and context.service("billing") == context.service("cancel")
            and not context.reported.cancellation_date and not context.cancel_date
            and not _NEW_LINE.search(current_text)
            and not _PROCEED.search(current_text)
        ):
            if context.hypothetical_quote != context.reported.plan_change_day:
                context.work.invalidate_terms(same_contract=True)
            context.hypothetical_quote = context.reported.plan_change_day
            context.lookup_only = True
        prior = previous.topic_history.get("cancel", [])
        answering_expiry = (
            previous.topic == "cancel" and bool(prior)
            and context.service("cancel") == previous.service("cancel")
            and context.work.account == previous.work.account
            and re.search(r"(?:약정|계약).{0,12}(?:언제|종료|만료|끝나)", prior[-1]) is not None
        )
        if context.work.done("contract") or answering_expiry:
            context.reported.observe_expiry(text, answering_expiry=answering_expiry)
            if context.reported.contract_end and not context.work.done("contract"):
                context.work.record("contract", True, "customer", parts={"expiry"})
    outage_text = current_text if topic == "outage" else ""
    if previous.topic == "outage" and topic != "outage":
        # A short report can precede the next request in the same utterance.
        # Unnamed clauses belong to the most recently named topic.
        active = previous.topic
        incident = []
        for mentioned, clause in clauses:
            if mentioned != "unknown":
                active = mentioned
            if active == "outage":
                incident.append(clause)
        outage_text = " ".join(incident)
    if outage_text or (topic == "outage" and reading and reading.reports):
        resolution = _outage_resolution(outage_text)
        if resolution is not None:
            context.outage_resolved = resolution
        context.outage = update_outage_progress(
            context.outage,
            outage_text or text,
            reading.reports if reading else (),
        )
    return context


def current_topic(text: str, previous: TelcoContext) -> str:
    topic = select_topic(text, previous.topic, previous.previous_topic)
    if topic != "unknown":
        return topic
    if previous.topic != "unknown" and BRIEF_REQUEST.search(text):
        return previous.topic
    if previous.topic == "billing" and _last_asserted(_BILL, text):
        return "billing"
    if previous.topic == "billing" and (
        _last_asserted(_PLAN_DATE, text) or re.search(r"본인\s*확인|인증\s*(?:여부|기록|정보|절차)", text)
    ):
        return "billing"
    if previous.topic == "cancel" and (
        _service(text) or _scheduled_date(text) or re.search(r"(?:이사|새)\s*(?:갈\s*)?주소|이전\s*설치", text)
    ):
        return "cancel"
    return topic


def _outage_resolution(text: str) -> bool | None:
    for clause in reversed(re.split(r"(?<=[.!?\n])\s*", text)):
        if _FUTURE.search(clause) or _COMPARISON.search(clause):
            continue
        statements = [
            (match.start(), resolved)
            for pattern, resolved in ((_RESOLVE, True), (_ONGOING, False))
            for match in pattern.finditer(clause)
        ]
        if statements:
            return max(statements)[1]
    return None


@dataclass(frozen=True)
class ContextGuidance:
    actions: list[str]
    repair: str | None = None


def context_guidance(
    context: TelcoContext, question: str, policy: str, actions: list[str]
) -> ContextGuidance:
    if (
        context.topic == "billing"
        and _BILLING_POLICY in policy
        and context.billing_period not in {None, "이번 달"}
        and any("당월" in action for action in actions)
    ):
        period = context.billing_period
        adapted = [
            f"{period} 청구 내역 조회 가능 여부를 확인한다."
            if "당월" in action
            else action
            for action in actions
        ]
        return ContextGuidance(
            adapted, f"{period} 청구 내역을 확인할 수 있는지 먼저 확인하겠습니다."
        )
    if (
        context.topic == "cancel"
        and _CANCEL_POLICY in policy
        and context.lookup_only
        and any("고객 동의 후" in action for action in actions)
    ):
        adapted = [
            "위약금과 면제 조건은 조회만 진행하고 고객 동의 전에는 해지하지 않는다."
            if "고객 동의 후" in action
            else action
            for action in actions
        ]
        return ContextGuidance(
            adapted,
            "조건만 조회하겠습니다. 해지 절차는 고객님이 동의하신 뒤 진행합니다.",
        )
    if context.topic != "outage" or _OUTAGE_POLICY not in policy:
        return ContextGuidance(actions)
    return _outage_guidance(context, question, actions)


def _outage_guidance(
    context: TelcoContext, question: str, actions: list[str]
) -> ContextGuidance:
    restart = context.outage.all_done("restart")
    settings = context.outage.all_done("network_settings")
    status_question = bool(_STATUS_QUESTION.search(question))
    future = bool(_FUTURE.search(question))
    if not (
        restart
        or settings
        or context.outage_location
        or context.outage_resolved
        or status_question
        or context.outage.multiple_devices
    ):
        return ContextGuidance(actions)

    location = context.outage_location
    region_action = (
        f"{location}의 공지된 지역 장애 여부를 확인한다."
        if location
        else "고객 위치의 지역 장애 여부를 확인한다."
    )
    if context.outage_resolved:
        return ContextGuidance(
            [
                f"같은 증상이 다시 발생하면 {region_action}",
                "지역 장애 여부와 단말 및 네트워크 상태를 확인한 뒤, 해결되지 않으면 장애 전담 부서로 이관한다.",
            ],
            "현재 연결이 돌아온 상태로 이해했습니다. 같은 증상이 다시 생기면 지역 장애와 단말 상태를 확인하고, 기본 점검 뒤에도 지속되면 장애 전담 부서로 이관합니다.",
        )

    adapted = [region_action]
    device = "아직 조치하지 않은 기기의 " if context.outage.multiple_devices else ""
    if not restart:
        adapted.append(f"{device}단말 재부팅 여부를 확인한다.")
    if not settings:
        adapted.append(f"{device}네트워크 설정을 확인한다.")
    adapted.append("기본 점검 후에도 해결되지 않으면 장애 전담 부서로 이관한다.")
    region_say = (
        f"{location}에 공지된 지역 장애가 있는지 확인하겠습니다."
        if location
        else "해당 지역에 공지된 장애가 있는지 확인하겠습니다."
    )
    if status_question:
        return ContextGuidance(
            adapted,
            "장애 접수·이관 상태는 확인이 필요합니다. 기본 점검 후에도 연결되지 않으면 장애 전담 부서로 이관합니다.",
        )
    if restart and settings:
        return ContextGuidance(
            adapted,
            f"{region_say} 두 점검을 마친 뒤에도 장애가 계속되면 장애 전담 부서로 이관합니다.",
        )
    if restart:
        return ContextGuidance(
            adapted, f"{region_say} {device}네트워크 설정을 다음으로 확인하겠습니다."
        )
    if settings:
        return ContextGuidance(
            adapted, f"{region_say} {device}재부팅 여부를 확인하겠습니다."
        )
    if context.outage.multiple_devices and not future:
        return ContextGuidance(
            adapted,
            f"{region_say} 두 기기의 재부팅과 설정 점검 여부는 각각 확인하겠습니다.",
        )
    return ContextGuidance(adapted)


def requires_context_repair(context: TelcoContext, question: str, say: str) -> bool:
    if context.topic == "billing":
        return context.billing_period not in {None, "이번 달"} and bool(
            re.search(r"당월|이번\s*달", say)
        )
    if context.topic == "cancel":
        return (
            context.lookup_only
            and (
                "동의" in question
                or bool(re.search(r"접수|하지\s*마|않|보류", question))
            )
            and not ("동의" in say or bool(re.search(r"조회만|조건\s*확인만", say)))
        )
    if context.topic != "outage":
        return False
    if bool(_STATUS_CLAIM.search(say)) or bool(_STATUS_QUESTION.search(question)):
        return True
    if not context.outage.all_done("network_settings") and _DONE_CLAIM.search(say):
        return True
    if context.outage_resolved and not ("다시" in say or "재발" in say):
        return True
    if context.outage.all_done("restart") and context.outage.all_done(
        "network_settings"
    ):
        return "이관" not in say or bool(
            re.search(r"순서대로\s*점검|재부팅.{0,12}(?:안내|하세요)", say)
        )
    if context.outage.all_done("restart"):
        return "설정" not in say or bool(
            re.search(r"재부팅.{0,12}(?:안내|하세요)", say)
        )
    return False
