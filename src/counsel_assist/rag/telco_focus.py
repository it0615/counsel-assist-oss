"""Identify the current topic of a Korean telecom support request."""

from __future__ import annotations

import re
import unicodedata

# Split topic changes even when an STT transcript does not include punctuation.
_CLAUSE_BOUNDARY = re.compile(
    r"[\n.!?。！？,;]+|(?<=말고)\s+|(?<=아니고)\s+|(?<=아니라)\s+|"
    r"\s+(?=(?:그러면|그런데|그럼|하지만|다만|다른\s*질문|우선|먼저|지금은|이제)\s)"
)
_DEFERRED_CLAUSE_END = re.compile(
    r"((?:나중에|이따가?|다음에|내일)\s*(?:확인|조회)?하고(?:요)?|"
    r"보류하고|미루고|미뤄\s*두고|잠(?:깐|시)\s*두고요?)\s+"
)
_DEFERRED = re.compile(
    r"나중에|이따(?:가)?|다음에\s*(?:하|확인|보|조회)|내일\s*(?:확인|조회|보)|"
    r"잠(?:시|깐)\s*(?:두|미뤄|미루)|보류|미뤄|미루|그만\s*(?:보|봐)|"
    r"(?:얘기|이야기|문의|때문|뜻)(?:는|은)?\s*아니|(?:는|은)\s*아니(?:고|라)|"
    r"하지\s*마|말고\s*$|됐으니|(?:은|는)\s*뒤로|(?:은|는)\s*제가\s*(?:볼|확인할)"
)
_CANCELLATION_SCOPE = re.compile(
    r"(?:동의|허락).{0,12}(?:접수|처리|진행)|(?:해지|회선).{0,12}(?:동의|허락)|"
    r"(?:접수하지|끊지)\s*(?:말고|말아)"
)
_RESUME = re.compile(
    r"돌아가|(?:다시|돌아가).{0,15}(?:처음|원래|아까|이전)|"
    r"(?:처음|원래|아까|이전).{0,20}(?:다시|돌아)|(?:미뤄\s*둔|보류한|남은)\s*(?:문의|질문|건|문제)"
)
_PRIORITY_PREFIX = re.compile(r"(?:^|\s)(?:지금은|우선|먼저|일단|이번엔?|이제)\s")
_PRIORITY_SUFFIX = re.compile(
    r"^\s*(?:[가-힣]+\s+){0,2}(?:건|것|쪽|비용|내역|금액|문제|여부|조건)?\s*"
    r"(?:만|부터)(?=\s|$|요|이라|으로)"
)
_REQUEST = re.compile(
    r"궁금|문의|싶(?:어|습)|부탁|주세요|주실|주나요|알려|"
    r"어떻|어디|뭘|뭐|맞(?:아요|죠)|(?:나요|가요|까요)\s*$|있(?:어요|을까요)"
)
BRIEF_REQUEST = re.compile(r"(?:한|1)\s*(?:문장|줄)|짧게\s*(?:말씀|문구|응대|안내|정리)")
_FOLLOWUP_ACCESS = re.compile(
    r"(?:본인\s*(?:확인|인증)|인증\s*(?:정보|기록)|권한|계정).{0,30}(?:읽|열람|확인|안내|조회|보여|볼\s*수)"
    r"(?!\s*(?:하지\s*(?:말|않)|안\s*할|없이|말고))"
    r"|(?:금액|내역|청구액|사용료).{0,12}(?:읽|공개|알려|보여).{0,10}(?:돼|되|괜찮|있)"
)
_OUTSIDE_PROVIDER = re.compile(
    r"(?:타사|다른\s*(?:회사|통신사)|상대\s*(?:회사|통신사)|저쪽|그쪽).{0,50}"
    r"(?:지원|혜택|대납|보조금|대신\s*(?:내|지불|부담))"
)
_CONTACT_CHANGE = re.compile(
    r"(?:연락처|수신\s*번호|회신\s*번호|문자\s*받을\s*번호).{0,25}(?:변경|바꾸|바꿀|바꿔|수정)"
)
_PARALLEL_REQUEST = re.compile(r"둘\s*다|두\s*(?:가지|건)(?:을|를)?\s*(?:모두|문의|질문|물어|물으)|각각")
_OUTAGE_HYPOTHESIS = re.compile(
    r"(?:문제|장애)인지.{0,25}데이터\s*(?:사용량|한도)\s*때문인지|"
    r"데이터\s*(?:사용량|한도)\s*때문인지.{0,25}(?:문제|장애)인지"
)
_REFERENCE = re.compile(
    r"(?:^|\s)(?:그(?:건|거|걸|때|렇|쪽|날짜|\s*(?:다음|내용|부분|항목|금액|두|세|자리|단계))|"
    r"아까|말씀하신|말씀하셨|다음(?:은|엔|\s*단계)|순서|절차|조회(?:만|해서|까지)|"
    r"본인\s*확인|어디부터|어디(?:에|서).{0,8}(?:찍히|표시|나오)|"
    r"뭘\s*먼저|하면\s*되|바로\s*되|어떤\s*항목)"
)
_UNSPECIFIED_OPERATION = re.compile(
    r"(?<![가-힣])(?:이|그|저)(?:거|걸|건|것|\s*(?:부분|내용|항목|건|요청))"
    r".{0,24}(?:바꾸|바꿀|바꿔|변경|수정|교체|취소|처리|진행|신청|등록|해제|조회)"
)
_CONTEXT_TERMS = {
    "billing": re.compile(
        r"(?:해외|여행).{0,15}(?:썼|쓴)|빠져나갔|더\s*나왔|늘었|명세|사용량|차액"
    ),
    "cancel": re.compile(r"종료일|끝나는\s*날|면제|동의|접수하지|끊지\s*말"),
    "outage": re.compile(
        r"위치|지역|동네|시간대|망\s*공지|증상|그대로|안\s*잡히|다시\s*돼|연결.{0,8}돌아|"
        r"(?:폰|전원|단말).{0,12}(?:다시\s*켜|껐다|켰다)"
    ),
}
_TOPIC_TERMS = {
    "billing": (
        re.compile(
            r"청구|고지서|명세서|자동\s*이체|통신비|기본료|사용료|"
            r"(?:휴대폰|인터넷|추가)\s*요금|요금\s*(?:원인|내역|차이)|"
            r"(?:이번|지난)\s*달.{0,8}(?:더|많이)\s*나왔|데이터\s*(?:사용량|한도)"
        ),
        re.compile(r"할인|요금|로밍|결제|납부"),
    ),
    "cancel": (
        re.compile(
            r"해지(?!가위)|위약금|할인\s*반환금|반환금|약정|"
            r"(?:회선|인터넷)(?:을|를|은|는|이|가)?\s*(?:없애|없앨|끊(?:으면|을|으려)|정리)"
        ),
        re.compile(r"종료일|회선을?\s*끊|요금.{0,8}토해|(?:계약|약정)\s*기간"),
    ),
    "outage": (
        re.compile(
            r"장애(?!인|물|등급)|먹통|재부팅|네트워크\s*설정|서비스\s*없음|통신\s*문제|"
            r"(?:통화|전화|휴대폰|폰|와이파이|인터넷|데이터|문자|수신|발신).{0,12}"
            r"(?:끊[기긴겼겨깁]|먹통|느[리려립]|(?:안|못)\s*(?:되|된|돼|됩|잡|들|받|열|돌아)|"
            r"전송\s*실패|늦[어었]|한참\s*(?:뒤|후)|떨어졌|끊어졌|접속\s*불가)"
        ),
        re.compile(r"초기화|연결(?:은|이|도|에)?\s*(?:오류|문제|실패|안\s*(?:돼|되))|이관|전담\s*부서|전파|통화\s*품질|(?:기사(?:님)?|담당자).{0,12}배정"),
    ),
}


def parallel_topics(text: str) -> tuple[str, ...]:
    """Retain the order of independently requested tasks, even within one clause."""
    if not _PARALLEL_REQUEST.search(text):
        return ()
    mentions = [
        (match.start(), -len(match.group()), topic)
        for topic, patterns in _TOPIC_TERMS.items()
        for match in patterns[0].finditer(text)
    ]
    for topic, patterns in _TOPIC_TERMS.items():
        if not any(name == topic for _, _, name in mentions):
            for match in patterns[1].finditer(text):
                if not any(start <= match.start() < start - size for start, size, _ in mentions):
                    mentions.append((match.start(), -len(match.group()), topic))
    return tuple(dict.fromkeys(topic for _, _, topic in sorted(mentions)))


def prioritizes_topic(text: str, topic: str) -> bool:
    if _RESUME.search(text) or _DEFERRED.search(text) or _PARALLEL_REQUEST.search(text):
        return True
    return any(
        _explicit_topic(clause) == (topic, True)
        for clause in _CLAUSE_BOUNDARY.split(text)
    )


def requests_other_provider(text: str) -> bool:
    """Only cover the represented company's policy when a different provider is mentioned."""
    return bool(_OUTSIDE_PROVIDER.search(text))


def requests_contact_change(text: str) -> bool:
    return bool(_CONTACT_CHANGE.search(text))


def asks_about_access(text: str) -> bool:
    return bool(_FOLLOWUP_ACCESS.search(text))


def needs_subject(text: str, candidate: str) -> bool:
    """A broad model label cannot identify a missing subject or the origin of a payment."""
    if candidate == "unknown":
        if _UNSPECIFIED_OPERATION.search(text):
            return True
        return bool(re.search(
            r"(?:어떤|어느|무엇|뭘|뭔지|무슨|어디).{0,12}"
            r"(?:바꾸|변경|처리|신청|조회|취소|고치|요청|원하|대상|서비스|항목|문제)"
            r".{0,16}(?:안\s*알려|말하지\s*않|모르|불분명|못\s*들)"
            r"|(?:뭐라고|무엇을|어떻게).{0,12}(?:되물|여쭤|다시\s*물)",
            text,
        ))
    if candidate == "billing" and re.search(r"자동\s*이체|출금|자동\s*결제", text):
        return not re.search(
            r"요금|통신|청구|고지서|명세서|회선|휴대폰|전화|인터넷|기본료|사용료|할인|결합|결제처",
            text,
        )
    return False


def has_incident_subject(text: str) -> bool:
    """A model can recognize an incident even when the symptom is paraphrased."""
    return bool(re.search(
        r"단말|통화|문자|전화|폰|인터넷|데이터|와이파이|통신|지역|위치|연결|전원|신호|끊[겨긴기]|접속|수신|발신",
        text,
    ))


def topic_evidence_clauses(text: str) -> list[tuple[str, str]]:
    """Keep punctuation and mention-level scope when a turn contains several topics."""
    message = _DEFERRED_CLAUSE_END.sub(r"\1\n", unicodedata.normalize("NFKC", text))
    ends = [boundary.end() for boundary in _CLAUSE_BOUNDARY.finditer(message)]
    clauses = [
        message[start:end].strip()
        for start, end in zip([0, *ends], [*ends, len(message)], strict=True)
    ]
    return [
        (_explicit_topic(clause.lower())[0], clause) for clause in clauses if clause
    ]


def select_topic(text: str, active: str = "unknown", previous: str = "unknown") -> str:
    """Select from the latest customer message and two prior topic labels."""
    message = _DEFERRED_CLAUSE_END.sub(
        r"\1\n", unicodedata.normalize("NFKC", text).lower()
    )
    parallel = parallel_topics(message)
    if len(parallel) > 1 and not _DEFERRED.search(message):
        return parallel[0]
    best_topic = "unknown"
    best_rank = 0
    local_topic = "unknown"
    contextual_topic = "unknown"
    paused_topics: set[str] = set()
    for clause in _CLAUSE_BOUNDARY.split(message):
        clause = clause.strip()
        topic, priority = _explicit_topic(clause)
        request = _REQUEST.search(clause) is not None
        resume = _RESUME.search(clause) is not None
        context = active if local_topic == "unknown" else local_topic
        if context == "outage" and topic == "unknown" and re.search(r"데이터\s*(?:만|부터)", clause):
            topic, priority = "outage", True
        if (
            context == "outage"
            and topic == "billing"
            and _OUTAGE_HYPOTHESIS.search(clause)
        ):
            topic = "outage"

        if (
            context == "cancel"
            and topic == "unknown"
            and _CANCELLATION_SCOPE.search(clause)
        ):
            contextual_topic = "cancel"
            continue
        if _DEFERRED.search(clause) and not resume:
            paused_topics.add(context if topic == "unknown" else topic)
            continue
        if resume and topic == "unknown" and previous in _TOPIC_TERMS:
            topic, priority = previous, True

        if topic != "unknown":
            local_topic = topic
            paused_topics.discard(topic)
        elif (
            context in _CONTEXT_TERMS
            and context not in paused_topics
            and (_REFERENCE.search(clause) or _CONTEXT_TERMS[context].search(clause))
        ):
            contextual_topic = context
            if local_topic != "unknown" and request:
                topic = local_topic
        elif request:
            contextual_topic = "unknown"

        if topic != "unknown":
            rank = 3 if priority else 2 if request else 1
            if rank >= best_rank:
                best_topic, best_rank = topic, rank

    return best_topic if best_rank else contextual_topic


def _explicit_topic(clause: str) -> tuple[str, bool]:
    matches = []
    parallel = _PARALLEL_REQUEST.search(clause) is not None
    for topic, patterns in _TOPIC_TERMS.items():
        for strength, pattern in zip((2, 1), patterns):
            for match in pattern.finditer(clause):
                exclusive = _PRIORITY_SUFFIX.match(clause[match.end() :]) is not None
                order = -match.start() if parallel else match.start()
                matches.append((exclusive, strength, order, topic))
    if not matches:
        return "unknown", False
    exclusive, _, _, topic = max(matches)
    return topic, exclusive or _PRIORITY_PREFIX.search(clause) is not None
