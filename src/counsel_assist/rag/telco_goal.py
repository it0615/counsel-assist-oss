"""Resolve a specific request against the model's topic and the current session."""
from __future__ import annotations

import re

from .reported_facts import ReportedFacts
from .telco_context import TelcoContext, _outage_resolution
from .telco_focus import _OUTAGE_HYPOTHESIS, asks_about_access

_DATA_USAGE = re.compile(
    r"데이터.{0,8}(?:사용량|이용량|한도|용량|소진|초과|잔여량|다\s*써)"
    r"|데이터.{0,16}(?:얼마나\s*남|남은\s*양|잔량)|(?:사용량|한도)\s*(?:초과|소진)"
)
_PLAN_CHANGE = re.compile(
    r"요금제.{0,14}(?:변경|바뀌|바뀐|바꾼|바꿨|전후|내렸|올렸|낮췄|적용|부터|까지)"
    r"|(?:변경|바뀐|바꾼).{0,12}요금제"
    r"|상품.{0,12}(?:변경|바꿨|낮췄|올렸|바뀌).{0,32}(?:반영|적용|청구|계산)"
)
_BILLING_COMPARISON = re.compile(
    r"비교|차이|대조|두\s*(?:달|기간|청구서|명세서|고지서|장)|(?:지난\s*달|전월|\d{1,2}월)\s*(?:대비|보다|과|랑|하고)"
    r"|(?:지난\s*달|전월).{0,12}(?:같은|달라|다른|늘|줄|높|더|많|적)"
    r"|(?:어느\s*쪽|어떤\s*항목).{0,12}(?:올랐|늘었|달라졌)"
    r"|(?:평소|보통)\s*(?:와|랑|하고|과|에\s*비해)\s*(?:같|다르|달라|비교|차이)"
)
_SELF_SERVICE = re.compile(
    r"(?:직접|스스로|제가|혼자|보통|일반적으로).{0,28}(?:보는|읽는|비교|찾는|확인할|확인하는)"
    r"|(?:개인|실제|제|개별)\s*(?:내역|금액).{0,16}(?:조회하지\s*않|없이|말고|됐어요|필요\s*없)"
    r"|조회\s*(?:없이|말고|안\s*할|하지\s*말|하지\s*않|필요\s*없|는\s*할\s*필요\s*없)"
    r"|(?:청구서|명세서).{0,18}(?:직접|제가|스스로).{0,20}(?:찾|보|읽|확인)"
    r"|(?:고지서|청구서|명세서).{0,36}(?:나란히|직접|놓고).{0,28}(?:맞춰|대조|비교|보)"
)
_BILL_GUIDANCE = re.compile(
    r"(?:찾는|읽는|보는)\s*(?:법|방법)|(?:문자|고지서|명세서|청구서).{0,15}(?:직접|스스로|만\s*보고)"
    r"|(?:기본료|사용료|할인).{0,16}(?:무슨\s*뜻|무엇|어떤\s*차이|다른\s*건가|차이가\s*뭐)"
    r"|(?:기본료|사용료|할인|이용료|일할\s*계산).{0,24}(?:무슨\s*뜻|뭔지|어떤\s*뜻|뭐가\s*다른|뜻일까요)"
)
_UNAVAILABLE_STATEMENT = re.compile(
    r"(?:청구서|명세서|고지서|원문|문자|청구\s*내역|이용\s*내역).{0,16}"
    r"(?:못\s*(?:보|읽|열)|(?:볼|읽을|열\s*어\s*볼|확인할)\s*수(?:가|도)?\s*없|안\s*보|보이지\s*않)"
)
_DELEGATED_LOOKUP = re.compile(
    r"(?:조회|확인|살펴)(?:해\s*주|해\s*주시|하고|한\s*후|한\s*뒤|한\s*다음|해서|해\s*보고)"
    r"|(?:내역|금액|청구액|사용료|기본료|할인)(?:을|를|은|는|도)?\s*(?:읽어|알려|봐)\s*주"
)
_CANCEL_EXPLANATION = re.compile(
    r"(?:약정|반환금|위약금|면제|할부금|계약\s*기간).{0,30}"
    r"(?:뜻|의미|정의|뭐냐|뭔지|무엇인지|뭘\s*돌려|어떤\s*건지|어떤\s*거|어떤\s*말|무슨\s*말)"
    r"(?!\s*(?:은|이|는|가)?\s*아니)"
    r"|약정\s*기간.{0,15}계약\s*기간.{0,12}(?:같|차이|다른|달라)"
    r"|(?:금액|내역|조회|실제\s*비용).{0,10}(?:빼고|없이|말고|제외).{0,26}(?:뜻|설명|의미)"
)
_CANCEL_COMPARISON = re.compile(
    r"(?:해지|약정|종료일|만료).{0,48}(?:비교|차이|전후|날짜별)|"
    r"(?:비교|차이|전후|날짜별).{0,18}(?:해지|종료일|만료)"
    r"|(?:약정|만료|종료).{0,16}(?:전|때|남았).{0,20}(?:후|뒤|다음|끝난)"
    r"|(?:\d{1,2}일.{0,16}){2}.{0,12}(?:비교|차이|다른)"
    r"|(?:오늘|내일|모레|지금).{0,28}(?:\d{1,2}일|다음\s*달|다음\s*주).{0,24}(?:비교|차이|다른|같은)"
    r"|(?:해지|끊).{0,22}(?:지금|오늘)(?:과|이랑|하고).{0,10}(?:같|다른|달라)"
)
_CANCEL_STATUS = re.compile(
    r"(?:신청|해지|접수|등록).{0,12}(?:접수|등록|처리|완료)?\s*"
    r"(?:됐는지|되었는지|된\s*건지|들어갔는지|됐나요|됐어요\?|된\s*상태|진행\s*상황)"
    r"|(?:접수|등록)\s*(?:여부|상태)(?:를|는|가)?\s*(?:알|확인|조회|어떻게|궁금)"
)
_STATUS_LOOKUP = re.compile(
    r"(?:접수|이관).{0,18}(?:상태|번호|대기\s*중|됐|되었|된\s*건|진행)|"
    r"(?:처리|진행)\s*상태|(?:신고|접수|등록|문의).{0,30}(?:처리|진행|결과|어디까지)"
    r"|(?:기사(?:님)?|담당자).{0,12}배정(?:됐|되었|된|여부|상태)"
)
_OUTAGE_RECORD = re.compile(r"(?:무엇|뭘|어떤|어떻게|따로|별도|구분).{0,18}(?:기록|적|메모|남겨)")
_OUTAGE_LOCATION_REQUEST = re.compile(
    r"(?:위치|장소|시간대|구\s*정도|동\s*이름|주소).{0,14}(?:드리면|알려|말씀|말하면|필요|있어야|어디까지)"
)
DIFFERENCE_REQUEST = re.compile(
    r"차액(?!\s*(?:은|이|도)?\s*(?:알겠|됐|말했|들었|확인했|나중))"
    r"|차이(?:가|는|를)?\s*(?:얼마|어떻|계산|구해|알려|만|나[요죠])"
    r"|얼마나\s*(?:더|덜|올랐|오른|내렸|줄었)|계산|뺀\s*값"
)
_SETTINGS_EFFECT = re.compile(
    r"(?:초기화|재설정|설정).{0,60}(?:지워|삭제|사라|영향|없어지|없애|초기화되나요|비밀번호|뭐가\s*달라)"
)
_NOTICE_QUESTION = re.compile(
    r"(?:공지|장애)(?:가|는|이|도|로|에|에는)?\s*(?:있나요|있어요|났나요|난\s*건가요|올라온\s*게\s*있|게시됐|접수됐|조회\s*가능)"
    r"|(?:공지|장애)(?:가|는|이)?\s*(?:올라왔나요|먼저\s*확인)"
    r"|(?:공지|장애)부터\s*확인"
)


def asks_for_exemption_evidence(question: str) -> bool:
    """A request for an authority or supporting evidence needs a policy check."""
    return bool(
        re.search(r"면제|반환금|위약금", question)
        and re.search(r"누구|원문|근거|증빙|사유.{0,16}(?:부서|담당)", question)
    )


def resolve_goal(
    context: TelcoContext, question: str, goal: str | None
) -> str | None:
    """Prefer an explicit purpose over a broad label. Never infer completion here."""
    if context.topic == "billing":
        if DIFFERENCE_REQUEST.search(question) and (goal == "difference" or context.reported.difference()):
            return "difference"
        if goal == "difference":
            goal = "account"
        if (
            context.billed_item and context.billed_item.endswith("할인")
            and re.search(r"무조건|일괄|공통\s*(?:규정|기준)|한도|상한|정액", question)
        ):
            return "explain"
        if _DATA_USAGE.search(question) and "사용료" not in question:
            return "usage"
        if _PLAN_CHANGE.search(question) or (
            context.plan_change_date and re.search(r"바꾸|바꾼|바꿨|바꿔|바뀌|변경|적용일", question)
        ):
            return "plan_change"
        if (_SELF_SERVICE.search(question) or _BILL_GUIDANCE.search(question)) and not asks_about_access(question):
            return "compare_self" if _BILLING_COMPARISON.search(question) else "explain"
        if (
            context.billed_item and _UNAVAILABLE_STATEMENT.search(question)
            and _DELEGATED_LOOKUP.search(question)
        ):
            return "account"
        if goal == "access" and re.search(
            r"청구서|청구\s*내역|기본료|사용료|할인|적용|부과|찍혔|표시|뭘\s*조회|사용량\s*때문", question
        ):
            goal = "account"
        if re.search(
            r"(?:이전|지난\s*달|전월).{0,12}(?:됐|빼|제외|보류|그만).{0,24}(?:이번\s*달|당월)",
            question,
        ):
            return "account"
        if goal in {"account", None}:
            # Two time references can describe a single entitlement. Confirm
            # comparable amounts in this utterance rather than old account data.
            if context.reported.difference():
                supplied = ReportedFacts()
                supplied.observe(question, "billing")
                if supplied.difference():
                    return "compare_account"
            previous = context.topic_history.get("billing", [])[-3:-1]
            if _BILLING_COMPARISON.search(question) or (
                "차액" in question and context.work.closed
            ) or (
                re.search(r"달라졌|어떻게\s*다른|둘\s*다|차이가", question)
                and any(_BILLING_COMPARISON.search(turn) for turn in previous)
            ):
                return "compare_account"
    elif context.topic == "cancel":
        if _CANCEL_STATUS.search(question):
            return "proceed"
        if _CANCEL_EXPLANATION.search(question) or (
            "할부" in question and re.search(r"다른|달라|차이|같은|같나요|같은지|구분", question)
        ):
            return "explain"
        if context.work.cancellation_paused:
            return "proceed"
        if goal == "explain" and asks_for_exemption_evidence(question):
            return "lookup"
        if _CANCEL_COMPARISON.search(question):
            return "compare"
    elif context.topic == "outage":
        if _OUTAGE_HYPOTHESIS.search(question):
            return "next"
        if _STATUS_LOOKUP.search(question) or _NOTICE_QUESTION.search(question):
            return "status"
        if goal in {"next", "status", None} and (
            _OUTAGE_RECORD.search(question) or _OUTAGE_LOCATION_REQUEST.search(question)
        ):
            return "details"
        if _SETTINGS_EFFECT.search(question):
            return "settings"
        if re.search(r"(?:어느|어떤).{0,8}(?:폰|단말|기기).{0,8}(?:이었|였|인가|인지)", question):
            return "recap"
        # A hypothetical failure after troubleshooting does not imply recovery.
        if goal in {"next", "recurrence", None}:
            if context.outage_resolved is True:
                return "recurrence"
            # A past failure stays on record. Only a current symptom report
            # can contradict a request to plan for a future incident.
            if goal == "recurrence" and _outage_resolution(question) is False:
                return "next"
    return goal
