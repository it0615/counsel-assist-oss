"""Explicit customer reports for a single contact, independent of account data."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


_MAX_WON = 999_999_999
_PERIOD = re.compile(
    r"(?P<last_month_won>지난\s*달|저번\s*달|전월)|(?P<this_month_won>이번\s*달|당월)"
)
_ROLE = re.compile(
    r"(?P<callback_date>콜\s*백|재\s*(?:통화|전화|연락)|다시\s*통화|(?:다시\s*)?(?:전화|연락))|"
    r"(?P<cancellation_date>해지(?!\s*(?:조건|신청|접수|문의|위약금|비용)))"
)
_PARTICLE = r"(?:은|는|이(?![만천백십])|가|의|에(?:는)?|엔|도|을|를)?\s*"
BILL_ITEM = re.compile(
    r"기본료|사용료|(?:가족|결합|약정|제휴|복지|요금제|선택약정|단말기)\s*할인|할인"
    r"|(?:로밍|국제\s*전화|부가\s*서비스)(?:\s*요금)?|테더링|콘텐츠\s*이용료|소액\s*결제"
    r"|(?:공유기|모뎀|셋톱박스|단말기|장비)?\s*임대료|할부금"
)
_BILL_LINK = re.compile(
    rf"\s*{_PARTICLE}(?:(?:(?P<item>{BILL_ITEM.pattern})|"
    rf"(?P<total>요금|통신비|청구(?:서|액|\s*금액)?|고지서|금액|총액))\s*{_PARTICLE})?"
)
_DATE_LINK = re.compile(
    rf"\s*(?:(?:을|를|다시)\s*)?(?:(?:받을|받는|(?:해\s*)?주실|할|하는|하려는|하고\s*싶은|희망|예정)\s*)?"
    rf"(?:(?:날짜|날|일정|일자|일)\s*)?{_PARTICLE}"
)
_PROPOSED = re.compile(
    r"^\s*(?:한다면|하게\s*되면|한다면요|할\s*경우|하더라도|하면)?\s*"
    r"(?P<date>(?:\d{1,2}\s*월|(?:이번|다음)\s*달)\s*\d{1,2}\s*일)"
    r"\s*(?:쯤|경|정도|전후)?\s*(?:으로|로|을|를)?\s*(?:생각|희망|고려|계획|예정|염두)"
)
_KOREAN_DIGITS = str.maketrans("일이삼사오육칠팔구", "123456789")
_WON = re.compile(
    r"(?P<amount>[0-9만천백십일이삼사오육칠팔구][0-9,만천백십일이삼사오육칠팔구 ]{0,24})원"
)
_SPOKEN_WON = re.compile(
    r"(?P<amount>[0-9일이삼사오육칠팔구]+\s*만(?:\s*[0-9일이삼사오육칠팔구]+\s*천)?)"
    r"(?=\s*(?:이\s*)?(?:아니라|아니고|말고|대신|이네요|이래요|이에요|입니다|나왔|찍혔|으로|$))"
)
_DIGITS = re.compile(r"0|[1-9][0-9]{0,8}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}")
_DATE = re.compile(
    r"(?<![\d.,+-])(?:(?:(?P<month>[0-9]{1,2})\s*월|(?P<relative>같은|그|지난|이번|다음)\s*달)\s*)?"
    r"(?P<day>[0-9]{1,2})\s*일"
)
_CHANGE_DAY = re.compile(
    rf"{_DATE.pattern}\s*(?:에|부터)?\s*"
    r"(?:(?:인터넷|TV|휴대폰|모바일|통신)\s*)?(?:요금제|상품|플랜)(?:을|를|이|가|은|는)?\s*"
    r"(?:바꿨|바꾼|변경했|변경한|변경됐|달라졌|낮췄|올렸|전환했)", re.IGNORECASE,
)
_BEFORE_ROLE = re.compile(rf"{_DATE.pattern}\s*(?:에(?:는)?|로|은|는|이|가)?\s*$")
_QUOTE_DAY = re.compile(
    rf"{_DATE.pattern}\s*(?:에|로|부터)?\s*"
    r"(?:(?:해지|끊)(?:할\s*때|하는|하는\s*날|는\s*걸로|을\s*때|하면|으면|기로|할\s*경우)"
    r"|기준(?:으로|의|일)?\s*(?:해지|할인\s*반환금|위약금|면제))"
)
_EXPIRY = re.compile(
    r"(?:약정|계약)(?:\s*(?:만료일|종료일|끝나는\s*날))?\s*(?:은|는|이|가)?\s*"
    rf"{_DATE.pattern}(?:에|로|이|가)?\s*(?:끝나|만료|종료|입니다|이에요|예요|로\s*확인)"
)
_EXPIRY_FOLLOWUP = re.compile(
    r"(?:약정|계약)(?:\s*(?:만료일|종료일|끝나는\s*날))\s*(?:은|는|을|를|도|까지)?\s*"
    r"(?:확인|조회|알아봤|찾아봤)(?:했|해\s*봤|하였)?(?:어요|습니다|고요)?\s*[,.]\s*"
    rf"{_DATE.pattern}\s*(?:이네요|입니다|이에요|예요|이래요|로\s*나와요)"
)
_EXPIRY_ANSWER = re.compile(
    r"(?:확인|조회|찾아|살펴)(?:해\s*보니(?:까)?|했더니|해\s*봤는데|했는데|한\s*결과)\s*"
    rf"{_DATE.pattern}\s*(?:에|로)?\s*(?:끝나(?:네요|요|더라고요)|종료(?:돼요|됩니다)|만료(?:돼요|됩니다))"
)

_QUOTED = re.compile(r"""["'“‘「『][^"'”’」』\n]*(?:["'”’」』]|$)""")
_SENTENCE = re.compile(r"(?<!\d)\.|\.(?!\d)|[!;。\n]|(?<=\?)")
_EXAMPLE = re.compile(r"예시|예를\s*들|가령|가정|만약|상상")
_UNCERTAIN = re.compile(
    r"아마|대략|추정|예상|정도|쯤|같(?:아|습|은)|모르|일\s*수도|"
    r"(?:이|라|하|으|시)면|다면|인지|인가요|까요|맞(?:나요|죠)|^\s*(?:이에요|입니다|이죠)?\s*\?"
)
_RETRACT = re.compile(
    r"아니|아닙|말고|취소|철회|무효|미정|틀렸|착각|잘못|정하지\s*않|빼\s*주|지워\s*주"
)
_REPLACE = re.compile(r"\s*(?:이|가|은|는)?\s*(?:아니라|아니고|아닌|말고|대신|에서)\s*")
_DETACHED = re.compile(
    r"\s*(?:이래요|이에요|이었어요|이라고요|입니다|예요|요|이?\s*맞(?:아요|습니다)|"
    r"으?로\s*(?:요|정정할게요|정정합니다|바꿀게요|변경할게요))?\s*"
)
_AMBIGUOUS = re.compile(
    r"^\s*(?:이나|이|가|은|는|도)?\s*(?:안\s*나|더|추가|차이|보다|미만|이상|이하|넘|"
    r"부터|까지|사이|또는|혹은|[~–-])"
)
_JOINED = re.compile(r"(?:과|와|랑|및|또는|하고)\s*$")
_PAST_EVENT = re.compile(
    r"이미|지난번|했(?:어|습|고|죠)|됐(?:어|습|고|죠)|받았|왔어요|완료"
)
_CALL_REQUEST = re.compile(
    r"^\s*(?:주|해\s*주|부탁|받(?:을|고)|원|할|드릴|드리|하겠|예정)"
)


class MonthDay(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    month: Annotated[int, Field(ge=1, le=12)] | Literal["지난달", "이번 달", "다음 달"] | None
    day: int = Field(ge=1, le=31)

    @model_validator(mode="after")
    def valid_day(self) -> MonthDay:
        # The customer supplied no year. A leap year admits every possible month/day.
        if isinstance(self.month, int):
            date(2000, self.month, self.day)
        return self

    def __str__(self) -> str:
        if self.month is None:
            return f"{self.day}일"
        month = f"{self.month}월" if isinstance(self.month, int) else self.month
        return f"{month} {self.day}일"


def _won(raw: str) -> int | None:
    if re.search(r"\d\s+\d", raw):
        return None
    remainder = raw.replace(" ", "").translate(_KOREAN_DIGITS)
    total = 0
    limit = _MAX_WON + 1
    for unit, scale in (("만", 10_000), ("천", 1_000), ("백", 100), ("십", 10)):
        if unit not in remainder:
            continue
        prefix, remainder = remainder.split(unit, 1)
        count = _won(prefix) if prefix else 1
        if count is None:
            return None
        part = count * scale
        if not 0 < part < limit:
            return None
        total += part
        limit = scale
    if not remainder:
        return total
    if not _DIGITS.fullmatch(remainder):
        return None
    rest = int(remainder.replace(",", ""))
    return total + rest if rest < limit else None


def _reports(
    sentence: str, billing: bool
) -> Iterator[tuple[str, re.Match[str] | None, str | None]]:
    """Bind a value only to an adjacent period or event within this sentence."""
    scope = _PERIOD if billing else _ROLE
    link = _BILL_LINK if billing else _DATE_LINK
    value = _WON if billing else _DATE
    roles = list(scope.finditer(sentence))
    if _RETRACT.search(sentence) and not _UNCERTAIN.search(sentence):
        noun = "금액" if billing else "날짜"
        pair = re.search(rf"두\s*{noun}|{noun}.{{0,4}}(?:둘\s*다|모두|전부)", sentence)
        if len(roles) == 2:
            pair = _JOINED.search(sentence[roles[0].end() : roles[1].start()])
        if pair:
            for field in scope.groupindex:
                yield field, None, None
            return
    before = sentence[: roles[0].start()] if roles else ""
    item = None
    for index, role in enumerate(roles):
        end = roles[index + 1].start() if index + 1 < len(roles) else len(sentence)
        after = sentence[role.end() : end]
        prefix_match = link.match(after)
        if billing and (prefix_match["item"] or prefix_match["total"]):
            item = prefix_match["item"]
        tail = after[prefix_match.end() :]
        match = value.match(tail)
        if billing and not match:
            match = _SPOKEN_WON.match(tail)
        suffix = tail[match.end() :] if match else tail
        if role.lastgroup == "cancellation_date" and not match:
            proposal = _PROPOSED.match(tail)
            if proposal:
                match = value.match(proposal["date"])
                suffix = tail[proposal.end() :]
        if not match and not billing:
            match = _BEFORE_ROLE.search(before)
            if match and re.search(r"[년월달]\s*$", before[: match.start()]):
                match = None
            if role[0] in {"전화", "연락"} and not _CALL_REQUEST.match(suffix):
                match = None
        prefix, before = before, "" if match else suffix
        if not billing and index + 1 < len(roles):
            # In "해지는 5월 1일이고 4월 29일에 연락", the last date belongs to 연락.
            following = _BEFORE_ROLE.search(suffix)
            if following:
                before = following[0]
                suffix = suffix[: following.start()]
        if not role.lastgroup or _JOINED.search(prefix):
            continue
        correction = _REPLACE.match(suffix) if match else None
        if billing and index + 1 < len(roles) and suffix.strip() == "에서":
            # A change from one period to another gives two amounts, not a
            # correction to the first amount.
            correction = None
        if correction:
            tail = suffix[correction.end() :]
            match = value.match(tail)
            if billing and not match:
                match = _SPOKEN_WON.match(tail)
            suffix = tail[match.end() :] if match else tail
        if _UNCERTAIN.search(prefix) or _UNCERTAIN.search(suffix):
            continue
        if _RETRACT.search(suffix):
            yield role.lastgroup, None, None
            continue
        if correction and "에서" not in correction[0]:
            # An explicit withdrawal stands even if the replacement is invalid.
            yield role.lastgroup, None, None
        if not match or _AMBIGUOUS.match(suffix) or value.search(suffix):
            continue
        if billing and re.search(r"나올\s*(?:거|예정)|청구될", suffix):
            continue
        if not billing and _PAST_EVENT.search(suffix):
            continue
        yield role.lastgroup, match, item


class ReportedFacts(BaseModel):
    """Only the latest explicit value per period or event survives a turn."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    last_month_won: int | None = Field(default=None, ge=0, le=_MAX_WON)
    this_month_won: int | None = Field(default=None, ge=0, le=_MAX_WON)
    last_month_item: str | None = None
    this_month_item: str | None = None
    callback_date: MonthDay | None = None
    cancellation_date: MonthDay | None = None
    contract_end: MonthDay | None = None
    plan_change_day: MonthDay | None = None

    def observe_plan_change(self, text: str) -> None:
        """A past product change can be a reference date for a later question."""
        message = _QUOTED.sub("…", unicodedata.normalize("NFKC", text))
        for sentence in _SENTENCE.split(message):
            match = _CHANGE_DAY.search(sentence)
            if not match or _EXAMPLE.search(sentence) or _UNCERTAIN.search(sentence):
                continue
            if _RETRACT.search(sentence):
                self.plan_change_day = None
            elif match["month"] or match["relative"] in {"지난", "이번"}:
                self.plan_change_day = self._day(match)

    def observe_expiry(self, text: str, *, answering_expiry: bool = False) -> None:
        """Retain only a reported end date, independent of a requested quote date."""
        message = _QUOTED.sub("…", unicodedata.normalize("NFKC", text))
        if re.search(r"(?:약정|계약).{0,32}(?:아니|틀렸|착각|잘못|취소|철회|미정)", message):
            self.contract_end = None
            return
        match = _EXPIRY.search(message) or _EXPIRY_FOLLOWUP.search(message)
        if match is None and answering_expiry:
            # A separate comparison question may name other dates. Only use
            # the factual answer to the pending expiry question as evidence.
            answer = _SENTENCE.split(message, maxsplit=1)[0]
            if len(list(_DATE.finditer(answer))) == 1 and not _RETRACT.search(answer):
                match = _EXPIRY_ANSWER.search(answer)
        if not match or _EXAMPLE.search(message):
            return
        if _RETRACT.search(message):
            self.contract_end = None
        elif (
            match["month"] and not _UNCERTAIN.search(message[:match.end()])
            and not message[match.end():].lstrip().startswith("?")
        ):
            self.contract_end = self._day(match)

    def compare_to_expiry(self, text: str) -> str | None:
        """Compare calendar positions only. Prices and waiver decisions need evidence."""
        end = self.contract_end
        if not end or not isinstance(end.month, int) or not re.search(r"비교|차이|다른", text):
            return None
        message = _QUOTED.sub("…", unicodedata.normalize("NFKC", text))
        if _EXAMPLE.search(message) or _RETRACT.search(message):
            return None
        mention = _EXPIRY.search(message) or _EXPIRY_FOLLOWUP.search(message)
        if mention:
            message = message[mention.end():]
        dates = list(_DATE.finditer(message))
        if len(dates) != 2 or not re.search(r"해지|끊|위약금|반환금", message):
            return None
        choices = []
        for entry in dates:
            if entry["relative"] or entry["month"] and int(entry["month"]) != end.month:
                return None
            try:
                choices.append(MonthDay(month=end.month, day=int(entry["day"])))
            except ValidationError:
                return None
        if choices[0] == choices[1]:
            return None

        def position(value: MonthDay) -> str:
            if value.day == end.day:
                return "만료 당일"
            return "만료 전" if value.day < end.day else "만료 후"

        first, second = choices
        return (
            f"말씀하신 약정 종료일이 {end}이라면 {first}은 {position(first)}이고 "
            f"{second}은 {position(second)}입니다. "
        )

    def quote_day(self, text: str) -> MonthDay | None:
        """A date for estimating a quote can be hypothetical or a correction."""
        message = _QUOTED.sub("…", unicodedata.normalize("NFKC", text))
        if _EXAMPLE.search(message) or len(list(_DATE.finditer(message))) != 1:
            return None
        if re.search(r"(?:오늘|내일|모레|지금).{0,32}(?:차이|비교|같은|다른)", message):
            return None
        match = _QUOTE_DAY.search(message)
        if match is None or not match["month"]:
            return None
        if re.search(r"(?:아니라|아니고|말고|취소|철회)", message[match.end():]):
            return None
        return self._day(match)

    def observe(self, text: str, topic: str) -> None:
        """Consume one final customer turn, keeping the two topics independent."""
        if topic not in {"billing", "cancel"}:
            return
        billing = topic == "billing"
        message = _QUOTED.sub("…", unicodedata.normalize("NFKC", text))
        pending = None
        for sentence in _SENTENCE.split(message):
            sentence = sentence.strip()
            if not sentence:
                continue
            if _EXAMPLE.search(sentence):
                pending = None
                continue
            if billing and len(list(_PERIOD.finditer(sentence))) == 2:
                # Only an explicit pair of amounts permits arithmetic phrased
                # as a question. Keep the result attributed to those inputs.
                sentence = re.sub(
                    r"원\s*나왔으면\s*(?=얼마나\s*(?:올랐|오른|줄었|줄어|더|덜)|차액|차이)",
                    "원. ", sentence,
                )
            reports = list(_reports(sentence, billing))
            if pending and not reports:
                bare = (_WON if billing else _DATE).match(sentence)
                if bare and _DETACHED.fullmatch(sentence[bare.end() :]):
                    reports.append((pending, bare, None))
            # A detached value is scoped only by an immediate, single withdrawal.
            pending = (
                reports[0][0] if len(reports) == 1 and reports[0][1] is None else None
            )
            for field, match, item in reports:
                if match is None:
                    setattr(self, field, None)
                    if billing:
                        setattr(self, field.replace("_won", "_item"), None)
                elif billing:
                    amount = _won(match["amount"])
                    if amount is not None:
                        setattr(self, field, amount)
                        setattr(self, field.replace("_won", "_item"), item)
                else:
                    day = self._day(match)
                    if day is not None:
                        setattr(self, field, day)

    def _day(self, match: re.Match[str]) -> MonthDay | None:
        month = int(match["month"]) if match["month"] else None
        if match["relative"] in {"그", "같은"}:
            months = {
                event.month
                for event in (self.callback_date, self.cancellation_date)
                if event and event.month is not None
            }
            if len(months) != 1:
                return None
            month = months.pop()
        elif match["relative"] == "지난":
            month = "지난달"
        elif match["relative"]:
            month = f"{match['relative']} 달"
        try:
            return MonthDay(month=month, day=int(match["day"]))
        except ValidationError:
            return None

    def difference(self) -> str | None:
        last, current = self.last_month_won, self.this_month_won
        if last is None or current is None or self.last_month_item != self.this_month_item:
            return None
        item = self.last_month_item
        if item and not BILL_ITEM.fullmatch(item):
            return None
        subject = f"{item} 항목 금액" if item else "청구액"
        amounts = (
            f"고객님이 말씀하신 {subject}은 지난달 {last:,}원, 이번 달 {current:,}원으로 "
        )
        if current == last:
            return amounts + "두 달의 차이는 0원입니다."
        direction = "많" if current > last else "적"
        return amounts + f"이번 달이 {abs(current - last):,}원 더 {direction}습니다."

    def schedule(self) -> str | None:
        if (
            self.callback_date is None
            or self.cancellation_date is None
            or self.cancellation_date.month is None
        ):
            return None
        return (
            f"고객님이 말씀하신 재통화 희망일은 {self.callback_date}이고 "
            f"해지 희망일은 {self.cancellation_date}입니다."
        )
