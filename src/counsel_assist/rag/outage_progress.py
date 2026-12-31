from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from counsel_assist.rag.telco_reading import OperationReport

Device = Literal["self", "other", "all"]
Slot = Literal["self", "other"]
Role = Literal["self", "other", "work", "test", "personal"]

_STEP_LABELS = {"restart": "재부팅", "network_settings": "네트워크 설정 점검"}
_DEVICE_LABELS = {"self": "본인 단말", "other": "다른 단말"}
_ROLE_LABELS = {"work": "업무용 단말", "test": "테스트 단말", "personal": "개인용 단말"}
_PHONE = r"(?:스마트폰|휴대\s*전화|휴대폰|핸드폰|전화기|단말기?|기기|폰)"
_DEVICE_PAIR = rf"(?:두|2)\s*(?:대|{_PHONE})"
_SELF_PHONE = rf"(?:제|내|고객(?:님)?(?:의)?|본인(?:의)?)\s*{_PHONE}"
_OTHER_PHONE = (
    r"(?:동생|언니|누나|오빠|형|부모님|엄마|아빠|친구|가족|배우자|아내|남편|동료|상대방|딸|아들|자녀|직원|기사님|지인)"
    rf"(?:의|[이가은는]\s*(?:자기|자신의?|본인(?:의)?))?\s*{_PHONE}|다른\s*{_PHONE}"
)
_NOMINAL_LINK = r"(?:이랑|랑|과|와|및)"
_BARE_COLLECTIVE = r"(?:둘\s*(?:다(?!른|시)|모두)|양쪽\s*다)"
_SCOPES = re.compile(
    rf"(?P<all>{_DEVICE_PAIR}\s*(?:모두|다(?!른|시))|한\s*대도|누구도|아무도)"
    rf"|(?P<collective>{_BARE_COLLECTIVE})"
    rf"|(?P<self>{_SELF_PHONE})"
    rf"|(?P<other>{_OTHER_PHONE})"
    rf"|(?P<work>(?:업무|회사)\s*(?:용\s*)?{_PHONE}|(?:업무|회사)용(?=[은는이가도만]))"
    rf"|(?P<test>(?:테스트|시험)\s*(?:용\s*)?{_PHONE}|(?:테스트|시험)용(?=[은는이가도만]))"
    rf"|(?P<personal>개인\s*(?:용\s*)?{_PHONE}|개인용(?=[은는이가도만]))"
    r"|(?P<actor>저(?:는|도|만)|제가|제\s*(?:건|것은|것도|것만))"
)
_MULTIPLE = re.compile(
    rf"{_DEVICE_PAIR}|{_PHONE}\s*(?:두|2)\s*(?:개|대)|서로\s*다른\s*{_PHONE}"
)
_SERVICE = r"(?:(?:데이터|통화(?:\s*소리)?|소리|음성|문자|연결|인터넷)(?:은|는|이|가|도)?\s*)?"
_WORKING = r"(?:잘\s*)?(?:되(?:네요|고|는데|는\s*중)|된대요|됩니다|돼(?:요|서)|됐어요|멀쩡|괜찮|정상|문제(?:가)?\s*없)"
_COMPARISON_DEVICE_WORKS = re.compile(
    rf"^\s*(?:으로|로|에서)?(?:은|는|이|가|도|만)?\s*(?:옆에서\s*)?{_SERVICE}(?:(?:원래|계속|평소에도)\s*)?{_WORKING}"
)
_RECOVERY = re.compile(
    rf"(?:다시|이제|지금은|잘)\s*{_SERVICE}{_WORKING}"
    rf"|{_SERVICE}(?:다시|잘|정상적으로)\s*들(?:려요|립니다|리네요|려서|렸어요)"
    rf"|{_SERVICE}(?:다시|이제|지금은)\s*(?:나가요|전송돼요|보내져요|연결돼요|잡혀요)"
    r"|돌아왔|회복됐|복구됐|정상화됐|괜찮아졌|해결됐|통화(?:는|가|도)?\s*됐어요"
)
_ONGOING = re.compile(r"안\s*(?:돼|되|잡|열|왔|들)|끊겨|끊겼|끊깁|끊기고|먹통|그대로|똑같|불안정|서비스\s*없음")
_OBSERVED_SYMPTOM = re.compile(r"했|됐|왔|겼|었|았|여전히|계속|그대로|똑같|먹통|안\s*(?:되고|돼요|됩니다|잡혀요)")
_STEP_MODIFIER = (
    r"(?:이미|방금|아까|전에|아직|전혀|재차|다시|또|다|모두|전부|직접|고객(?:님)?(?:이|은|도)"
    r"|(?:한|몇|여러)\s*번(?:\s*더)?)"
)
_PARTICLE = r"(?:을|를|은|는|이|가|도|까지|만|부터)"
_PARTICLES = rf"(?:{_PARTICLE}\s*)*"
_DISPLAY = r"(?:화면|액정|디스플레이)"
_DISPLAY_ONLY = re.compile(rf"{_DISPLAY}\s*만\s*(?:잠깐\s*)?$")
_NON_DEVICE = re.compile(
    rf"(?:공유기|모뎀|라우터|셋톱박스|{_DISPLAY}|앱|어플|"
    rf"와이파이|데이터|블루투스|비행기\s*모드){_PARTICLE}?"
    rf"(?:\s*(?:전원{_PARTICLE}?|{_STEP_MODIFIER}|부터|먼저|제가|안|못|잠깐|완전히))*\s*$"
)
_POWER_TARGET = re.compile(
    rf"(?:전원|{_PHONE}){_PARTICLES}(?:\s*(?:{_STEP_MODIFIER}|안|못|완전히))*\s*$"
)
_POWER_OFF = r"(?:껐다(?:가)?|끄고|꺼서|내렸다(?:가)?|내리고|내려서|종료했(?:다(?:가)?|고)|종료하고)"
_POWER_DELAY = r"(?:(?:잠시|잠깐|\d+\s*(?:초|분))\s*(?:후|뒤(?:에)?|있다(?:가)?)?\s*)?"
_ACTION = re.compile(
    r"(?P<unrelated_reset>(?:공장|단말기?|기기|휴대폰|폰|비밀\s*번호|계정|암호|전체|모든\s*설정)"
    r"(?:을|를|은|는|도)?\s*초기화)"
    r"|(?P<restart>재\s*(?:부팅|시작)|다시\s*시작)"
    r"|(?P<still_on>(?:전원|휴대폰|폰|단말)(?:은|는|이|가|도)?\s*.{0,12}?(?:계속|줄곧|내내)\s*켜\s*둔\s*상태)"
    rf"|(?P<power_cycle>{_POWER_OFF}\s*{_POWER_DELAY}(?:(?:다시|새로)\s*)?(?:켰|켜|켠|올렸|올려|올린))"
    r"|(?P<power_restart>다시\s*(?:켰|켜|올렸|올려))"
    r"|(?P<power_off>껐|끄|끈|꺼진|내렸|내리|내린)"
    r"|(?P<network_settings>(?:(?:네트워크|통신|모바일(?:\s*데이터)?)\s*)?설정(?:\s*(?:항목|상태))?"
    rf"{_PARTICLE}?\s*(?:{_STEP_MODIFIER}\s*)*"
    r"(?P<setting_negation>(?:안|못)\s*)?(?:초기화|확인|점검|검사|(?:살펴\s*)?(?:봤|보았|봐))|초기화"
    r"|(?:네트워크|통신)\s*설정(?:은|는|도)?\s*(?=아직(?:이에요|이요|입니다|요)))"
    r"|(?P<untried_settings>(?:네트워크|통신)\s*설정(?:은|는|도|을)?\s*(?:아직\s*)?(?:손대|건드려|살펴)\s*본\s*적(?:이|도)?\s*없)"
)
_CLAUSE = re.compile(r"[^.!?…\n]+[.!?…]?")
_NETWORK_RESET = re.compile(r"(?:네트워크|통신)\s*(?:설정\s*)?(?:초기화|재설정|리셋)")
_UNPRESSED = re.compile(
    r"(?:확인\s*|실행\s*)?버튼(?:은|는|도|을|를)?\s*(?:아직\s*)?"
    r"(?:(?:안|못)\s*눌렀|누르지\s*(?:않았|못했))"
)
_NEGATIVE_PREFIX = re.compile(r"(?<!\w)(?:안|못)\s*$")
_RESTART_ONLY = re.compile(r"^\s*(?:만|뿐)")
_FOLLOWUP_OBSERVATION = re.compile(
    r"^\s*하고\s*(?:다시\s*)?(?:연결|접속|시도|사용|통화|실행|테스트)"
    r"(?:했|하였|해\s*봤|해\s*보았|해\s*보니|해\s*도)"
)
_AFTER_ATTEMPT = re.compile(r"^\s*(?:하고\s*나서|후|뒤|이후)(?:에|로|는|부터)?\s+")
_DEVICE_REQUEST = re.compile(
    r"^\s*(?:은|는|을|를|도|만|부터)?\s*(?:먼저\s*|우선\s*)?"
    r"(?:(?:봐|보아|알려|도와|살펴봐|(?:확인|점검|진단|안내)?해)\s*주|"
    r"(?:확인|점검|진단|안내)(?:을|를)?\s*부탁|부탁)"
)
_CORRECTION = re.compile(r"정정|착각|잘못\s*(?:말|전달|기억)|아니요|실은|사실은")
_REASSIGN = re.compile(
    rf"(?:재\s*부팅(?:을|은|는|도)?\s*한|{_POWER_OFF}\s*(?:다시\s*)?켠|다시\s*켠|"
    r"(?:네트워크\s*)?설정(?:을|은|는|도)?\s*(?:확인|점검|초기화)한)"
    rf"\s*(?:건|게|것은|쪽은|단말은)\s*(?P<device>{_SELF_PHONE}|{_OTHER_PHONE})"
    r"(?:이었어요|였어요|이었습니다|였네요|입니다|이에요|예요)"
)
_ASSUMPTION = re.compile(r"(?<!\w)(?:만약(?:에)?|가령)\b")
_ASSUMED_OUTCOME = re.compile(
    r"(?:다|라)면(?=\s|$)|(?:다|라)고\s*(?:가정|상정|전제)(?=\s|[하한할했함해]|$)"
)

# Treat conjunctions as reported only when they share a factual predicate.
_LINK = re.compile(
    rf"\s*(?:(?P<nominal>{_NOMINAL_LINK}|도|,)"
    rf"|{_PARTICLES}(?:(?P<sequence>하고(?:\s*나서|도))|하고|하며))\s*,?\s*"
)
_MODIFIERS = rf"(?:[\s,]|{_BARE_COLLECTIVE}|{_STEP_MODIFIER})*"
_PREFIX = rf"\s*{_PARTICLES}{_MODIFIERS}"
_SCOPE_AFTER_STEP = re.compile(_PREFIX)
_RETRACTED = re.compile(
    rf"^{_PREFIX}(?:"
    r"(?:(?:한|해\s*본)\s*(?:건|게|것(?:은|이|도)?)\s*)?"
    r"(?:아니(?:라|고|에요|었어요)|아닙니다)"
    r"|했(?:다고|다는|던)\s*(?:(?:말)?한\s*)?(?:말(?:은|이|을)?|건|게|것(?:이|은)?)?\s*"
    r"(?:제가\s*)?(?:착각(?:이었|했)|잘못\s*(?:말|전달|기억)|틀렸))"
)
_DID = r"(?:했었|하였|했)"
_TRIED = r"해\s*(?:보았|봤)(?:었)?"
_PAST = (
    rf"(?:{_DID}|{_TRIED}|(?:하|해\s*보)(?:기(?:는|도)|긴)\s*{_DID}"
    rf"|마쳤|끝냈|완료\s*{_DID})"
)
_NEGATED = (
    rf"(?:완료\s*)?(?:(?:안|못)\s*(?:{_DID}|{_TRIED})"
    rf"|(?:하|해\s*보)(?:지(?:도|는)?|진)\s*(?:않았|못\s*{_DID})"
    r"|(?:한|해\s*본)\s*적(?:이|도|은)?\s*없(?:었|는\s*(?:걸|것)로)?)"
)
# A past stem can be factual before a concessive or causal ending. Conditional
# and interrogative endings do not establish that the operation was performed.
_FACTUAL_LINK = (
    r"(?:는데(?:도)?|던데(?:도)?|고(?:도|서|요)?|더니|지만|으나|으며|음에도"
    r"|건만|으니(?:까)?|어서|기에|길래|습니다만)"
)
_DECLARATIVE = r"(?:습니다|어요|어|다네요|다|죠|네요|음|대요|다고요|거든요|더라고요)"
_PREDICATE = re.compile(
    rf"^{_PREFIX}(?:(?:(?P<negative>{_NEGATED})|{_PAST})"
    rf"(?:(?P<link>{_FACTUAL_LINK})(?:요)?|{_DECLARATIVE})?"
    r"|(?P<observed>(?:하|해\s*보(?:고\s*나)?)니(?:까)?))"
    r"(?=\s|[,!?…]|$)"
)
_COMPLETED_NOMINAL = re.compile(
    rf"^\s*(?:뿐\s*(?:입니다|이에요|이었어요)(?=\s|,|$)"
    rf"|{_PREFIX}(?:한\s*(?:상태|거|것)|완료(?:\s*상태)?)"
    r"(?:(?:고요|입니다|예요|이에요|였어요|이었어요)(?=\s|,|$)|(?=,|$)))"
)


class OutageProgress(BaseModel):
    multiple_devices: bool = False
    reported: dict[str, dict[str, bool]] = Field(default_factory=dict)
    active_device: Slot | None = None
    requested_device: Slot | None = None
    device_roles: dict[Slot, Role] = Field(default_factory=dict)
    recovery: dict[Slot, bool] = Field(default_factory=dict)
    inspected_settings: set[Slot] = Field(default_factory=set)

    def label(self, device: str) -> str:
        """Only expose predefined categories, including after session restoration."""
        role = self.device_roles.get(device)
        return _ROLE_LABELS.get(role, _DEVICE_LABELS.get(device, "단말"))

    def recovered(self, device: str) -> bool:
        return self.recovery.get(device, False)

    def device_result(self, device: str, step: str) -> bool | None:
        """Return the latest customer report for a device and troubleshooting step."""
        collective_result = self.reported.get("all", {}).get(step)
        return self.reported.get(device, {}).get(step, collective_result)

    def all_done(self, step: str) -> bool:
        results = [
            self.device_result(device, step) is True for device in _DEVICE_LABELS
        ]
        return all(results) if self.multiple_devices else any(results)

    def facts(self) -> list[str]:
        facts = []
        for step, label in _STEP_LABELS.items():
            if self.all_done(step):
                scope = "문의한 단말 모두" if self.multiple_devices else "단말"
                facts.append(f"{scope} {label} 완료 보고")
                continue
            results = [self.device_result(device, step) for device in _DEVICE_LABELS]
            if self.multiple_devices and all(result is False for result in results):
                facts.append(f"문의한 단말 모두 {label} 미실시 보고")
                continue
            for device, result in zip(_DEVICE_LABELS, results, strict=True):
                if result is not None:
                    status = "완료" if result else "미실시"
                    facts.append(f"{self.label(device)} {label} {status} 보고")
        return facts


def device_check_only(clause: str) -> bool:
    """A place mentioned during troubleshooting need not be the incident site."""
    return bool((_ACTION.search(clause) or "설정" in clause) and not _ONGOING.search(clause))


def _reported_action(tail: str, question: bool) -> bool | None:
    if not question and _RETRACTED.match(tail):
        return False
    if not question and re.match(r"^\s*(?:은|는|도)?\s*전(?:이에요|입니다|이었어요|이고요)", tail):
        return False
    if re.match(r"^\s*(?:(?:하는|한)\s*건|은|는|도)?\s*아직(?:이|예|입니다|이라|$)", tail) and (
        not question or "이라는데" in tail
    ):
        return False
    if (
        not question
        and _FOLLOWUP_OBSERVATION.match(tail)
        and not _ASSUMED_OUTCOME.search(tail)
    ):
        return True
    predicate = _PREDICATE.match(tail)
    if predicate:
        linked = predicate.group("link") or predicate.group("observed")
        remaining = tail[predicate.end() :].lstrip()
        if linked and _ASSUMED_OUTCOME.search(remaining.partition(",")[0]):
            return None
        if linked or not question or remaining.startswith(","):
            return predicate.group("negative") is None
    if not question and _COMPLETED_NOMINAL.match(tail):
        return True
    if not question and _AFTER_ATTEMPT.match(tail) and _RECOVERY.search(tail) and not _ASSUMED_OUTCOME.search(tail):
        return True
    if (
        re.match(r"^\s*해\s*(?:봐)?도\s*", tail) and _ONGOING.search(tail)
        and not _ASSUMED_OUTCOME.search(tail) and _OBSERVED_SYMPTOM.search(tail)
    ):
        return True
    return None


def _non_device_restart(text: str, action: re.Match[str]) -> bool:
    return (
        action.lastgroup in {"restart", "power_cycle", "power_restart", "power_off"}
        and _NON_DEVICE.search(text[: action.start()]) is not None
    )


def _power_predicate(action: re.Match[str], tail: str) -> str:
    """Use the same tense and polarity checks as for 재부팅하다."""
    if action.group().endswith(("켰", "올렸", "껐", "내렸")):
        return "했" + tail
    if action.group().endswith(("켠", "올린", "끈", "내린", "꺼진")):
        return "한" + tail
    if tail.startswith("는 건"):
        return "하" + tail
    if tail.startswith("기도"):
        return "하" + tail
    if tail.startswith("도") and _ONGOING.search(tail) and _OBSERVED_SYMPTOM.search(tail):
        return "했는데도" + tail[1:]
    if tail.startswith(("고", "며", "지", "진", "니")):
        return "하" + tail
    return "해" + tail


def _store_report(
    progress: OutageProgress, device: Device, step: str, done: bool
) -> None:
    # A negative reset report leaves independently confirmed inspection intact.
    if step == "network_settings":
        slots = _DEVICE_LABELS if device == "all" else (device,)
        if done:
            progress.inspected_settings.update(slots)
        else:
            progress.inspected_settings.difference_update(slots)
    elif step == "settings_reset":
        step = "network_settings"
        if not done and progress.inspected_settings:
            for slot in _DEVICE_LABELS if device == "all" else (device,):
                if slot not in progress.inspected_settings:
                    progress.reported.setdefault(slot, {})[step] = False
            return
    progress.reported.setdefault(device, {})[step] = done
    if device == "all":
        for individual in _DEVICE_LABELS:
            results = progress.reported.get(individual, {})
            results.pop(step, None)
            if not results:
                progress.reported.pop(individual, None)


def _scope_marker(
    progress: OutageProgress, role: str, reserved: set[str]
) -> Device | None:
    if role in ("self", "other"):
        progress.device_roles.setdefault(role, role)
        return role
    if role == "actor":
        return "self"
    if role not in _ROLE_LABELS:
        return "all"
    for slot, existing in progress.device_roles.items():
        if role == existing:
            return slot
    for slot in _DEVICE_LABELS:
        if slot not in progress.device_roles and slot not in reserved:
            progress.device_roles[slot] = role
            return slot
    return None


def _collective_scopes_devices(
    clause: str,
    scope: re.Match[str],
    actions: list[re.Match[str]],
    explicit_multiple: bool,
) -> bool:
    if not actions:
        return explicit_multiple
    action = actions[0]
    if scope.start() < action.start():
        lead = clause[: scope.start()].rpartition(",")[2]
        between = clause[scope.end() : action.start()]
        return (
            explicit_multiple
            or not lead.strip()
            or _SCOPE_AFTER_STEP.fullmatch(between) is not None
        )
    prefix = clause[action.end() : scope.start()]
    return (
        len(actions) == 1
        and "," not in prefix
        and _SCOPE_AFTER_STEP.fullmatch(prefix) is not None
    )


def _device_scopes(
    progress: OutageProgress, clause: str, actions: list[re.Match[str]]
) -> list[tuple[int, int, Device | None]]:
    markers = list(_SCOPES.finditer(clause))
    named = {m.lastgroup for m in markers} & (
        _DEVICE_LABELS.keys() | _ROLE_LABELS.keys()
    )
    explicit_multiple = bool(_MULTIPLE.search(clause)) or len(named) > 1
    scopes = []
    for marker in markers:
        role = marker.lastgroup
        if (
            role in _ROLE_LABELS
            and marker.group().endswith("용")
            and role not in progress.device_roles.values()
        ):
            continue
        if role == "actor" and (
            not progress.multiple_devices and not explicit_multiple and "other" not in named
        ):
            continue
        if role == "collective":
            prior_pair = (
                progress.multiple_devices and not clause[: marker.start()].strip()
            )
            if not _collective_scopes_devices(
                clause, marker, actions, explicit_multiple or prior_pair
            ):
                continue
        if (
            role in named
            and not progress.multiple_devices
            and role not in progress.device_roles.values()
            and _COMPARISON_DEVICE_WORKS.match(clause[marker.end() :])
        ):
            scopes.append((marker.start(), marker.end(), None))
            continue
        device = _scope_marker(progress, role, named)
        if (
            scopes
            and device in _DEVICE_LABELS
            and scopes[-1][2] in _DEVICE_LABELS
            and scopes[-1][2] != device
            and re.fullmatch(
                _NOMINAL_LINK, clause[scopes[-1][1] : marker.start()].strip()
            )
        ):
            device = "all"
        scopes.append((marker.start(), marker.end(), device))
    return scopes


def _correct_device(progress: OutageProgress, clause: str) -> None:
    """Reassign the named step only, leaving unrelated work on both devices alone."""
    match = _REASSIGN.search(clause)
    if not match or clause.endswith("?") or _ASSUMPTION.search(clause):
        return
    device = "self" if re.fullmatch(_SELF_PHONE, match["device"]) else "other"
    previous = "other" if device == "self" else "self"
    step = "network_settings" if "설정" in match[0] else "restart"
    if progress.device_result(previous, step) is True:
        _store_report(progress, previous, step, False)
    _store_report(progress, device, step, True)
    progress.active_device = device


def _record_recovery(
    progress: OutageProgress, device: Device | None, segment: str
) -> None:
    if device is None or _ASSUMED_OUTCOME.search(segment):
        return
    statements = [
        (match.start(), recovered)
        for pattern, recovered in ((_RECOVERY, True), (_ONGOING, False))
        for match in pattern.finditer(segment)
    ]
    if _COMPARISON_DEVICE_WORKS.match(segment):
        statements.append((0, True))
    if statements:
        recovered = max(statements)[1]
        for slot in _DEVICE_LABELS if device == "all" else (device,):
            progress.recovery[slot] = recovered


def _store_observations(
    progress: OutageProgress,
    clause: str,
    scopes: list[tuple[int, int, Device | None]],
    observations: Sequence[OperationReport],
) -> None:
    for report in observations:
        if not report.grounded_in(clause):
            continue
        start = clause.find(report.quote)
        end = start + len(report.quote) if start >= 0 else len(clause)
        if report.step == "restart" and any(
            _non_device_restart(clause, action)
            for action in _ACTION.finditer(clause)
            if action.end() > start and action.start() < end
        ):
            continue
        # A quote can omit the preceding device name. Use the same scope as the
        # local parser so the semantic report cannot also complete another phone.
        device = next(
            (slot for left, _, slot in reversed(scopes) if left < end),
            progress.active_device or report.device,
        )
        if device is None or (device != "self" and not progress.multiple_devices):
            continue
        step = (
            "settings_reset"
            if report.step == "network_settings" and "초기화" in report.quote
            else report.step
        )
        _store_report(progress, device, step, report.completed)


def update_outage_progress(
    previous: OutageProgress,
    text: str,
    observations: Sequence[OperationReport] = (),
) -> OutageProgress:
    progress = previous.model_copy(deep=True)
    mentioned_devices = {
        device for device in _DEVICE_LABELS if device in progress.reported
    }
    if progress.active_device:
        mentioned_devices.add(progress.active_device)

    correcting = False
    for match in _CLAUSE.finditer(text):
        clause = match.group()
        question = clause.endswith("?")
        assumed = _ASSUMPTION.search(clause)
        correcting = correcting or _CORRECTION.search(clause) is not None
        actions = [
            action
            for action in _ACTION.finditer(clause)
            if action.lastgroup != "unrelated_reset"
        ]
        # A bare button refers to the reset only within the same utterance. It
        # cannot retract a separately confirmed inspection or a different action.
        if (
            not question and not assumed and not progress.multiple_devices
            and _NETWORK_RESET.search(text[:match.end()]) and _UNPRESSED.search(clause)
            and not re.search(r"결제|저장|전송|재부팅|공장\s*초기화|비밀번호", clause)
        ):
            _store_report(progress, progress.active_device or "self", "settings_reset", False)
        scopes = _device_scopes(progress, clause, actions)
        # A device named in a report need not be a request to troubleshoot it.
        # Keep the explicitly requested scope until the customer changes it.
        for _, end, slot in scopes:
            if slot is not None and _DEVICE_REQUEST.match(clause[end:]):
                progress.requested_device = None if slot == "all" else slot
        mentioned_devices.update(scope for _, _, scope in scopes if scope is not None)
        if (
            "all" in mentioned_devices
            or len(mentioned_devices) > 1
            or _MULTIPLE.search(clause)
        ):
            progress.multiple_devices = True

        # Local explicit reports and corrections take precedence over semantic proposals.
        _store_observations(progress, clause, scopes, observations)
        if not assumed:
            for index, (_, end, device) in enumerate(scopes):
                if question and index + 1 == len(scopes):
                    continue
                next_start = (
                    scopes[index + 1][0] if index + 1 < len(scopes) else len(clause)
                )
                _record_recovery(progress, device, clause[end:next_start])
            if not scopes and not question:
                current = progress.active_device
                if current is None and not progress.multiple_devices:
                    current = "self"
                _record_recovery(progress, current, clause)

        scope_index = 0
        device: Device | None = progress.active_device
        reports = []
        for index, action in enumerate(actions):
            while scope_index < len(scopes) and scopes[scope_index][0] < action.start():
                device = scopes[scope_index][2]
                scope_index += 1

            tail_end = (
                actions[index + 1].start() if index + 1 < len(actions) else len(clause)
            )
            tail = clause[action.end() : tail_end].rstrip(".!?…\n ")
            if scope_index < len(scopes) and scopes[scope_index][0] < tail_end:
                start, end, next_device = scopes[scope_index]
                prefix = clause[action.end() : start]
                if _SCOPE_AFTER_STEP.fullmatch(prefix) and "," not in prefix:
                    device = next_device
                    scope_index += 1
                    tail = prefix + clause[end:tail_end].rstrip(".!?…\n ")
                else:
                    tail = prefix.rstrip()

            if action.lastgroup in {"power_cycle", "power_restart", "power_off"}:
                tail = _power_predicate(action, tail)
            if action.lastgroup == "still_on":
                tail = "안 했어요" if not question else ""
            if action.lastgroup == "untried_settings":
                tail = "안 했어요" if not question else ""
            if action.lastgroup == "network_settings":
                if action.group().endswith(("봤", "보았")):
                    tail = "했" + tail
                elif action.group().endswith("봐"):
                    tail = "해 봐" + tail
                elif tail.startswith("아직") and not question:
                    tail = "안 했어요"
            step = (
                "network_settings"
                if action.lastgroup in {"network_settings", "untried_settings"}
                else "restart"
            )
            if step == "network_settings" and action.group().endswith("초기화"):
                step = "settings_reset"
            if device is None and not progress.multiple_devices:
                device = "self"
            action_start = actions[index - 1].end() if index else 0
            before_action = clause[action_start : action.start()]
            in_assumption = assumed is not None and assumed.start() < action.start()
            done = None if in_assumption else _reported_action(tail, question)
            lexically_negated = bool(
                action.group("setting_negation")
                or _NEGATIVE_PREFIX.search(before_action)
            )
            if action.lastgroup == "power_restart" and not _POWER_TARGET.search(
                before_action
            ):
                continue
            if _non_device_restart(clause, action):
                # A display toggle only retracts an earlier claim when explicitly corrected.
                if not (
                    done is True
                    and _DISPLAY_ONLY.search(before_action)
                    and (correcting or _COMPLETED_NOMINAL.match(tail))
                ):
                    continue
                done = False
            elif action.lastgroup == "power_off":
                # Turning off a phone alone does not establish that it was restarted.
                if not _POWER_TARGET.search(before_action) or not (
                    done is False or lexically_negated
                ):
                    continue
            reports.append((device, step, tail, done, lexically_negated))

        if actions:
            correcting = False

        # A second actor can share the preceding action without repeating its name.
        if reports and scopes and not assumed:
            start, end, device = scopes[-1]
            earlier_device, step, _, earlier_done, _ = reports[-1]
            if (
                start >= actions[-1].end()
                and earlier_done is not None
                and device != earlier_device
            ):
                tail = clause[end:].rstrip(".!?…\n ")
                done = _reported_action(tail, question)
                if done is not None:
                    reports.append((device, step, tail, done, False))

        # Resolve a shared past predicate from right to left, then apply any corrections in order.
        next_device = None
        next_report = None
        for index in range(len(reports) - 1, -1, -1):
            device, step, tail, done, lexically_negated = reports[index]
            link = _LINK.fullmatch(tail)
            if done is None and link and device == next_device:
                if link.group("nominal"):
                    done = next_report
                elif next_report is True or (
                    next_report is False and link.group("sequence")
                ):
                    done = True
            if done is True and lexically_negated:
                done = False
            reports[index] = device, step, tail, done, lexically_negated
            next_device, next_report = device, done

        for device, step, tail, done, _ in reports:
            if device is not None and done is not None:
                _store_report(progress, device, step, done)
                if (
                    len(reports) == 1
                    and step == "restart"
                    and done
                    and _RESTART_ONLY.match(tail)
                ):
                    _store_report(progress, device, "network_settings", False)

        if scopes:
            device = scopes[-1][2]
        elif reports:
            device = reports[-1][0]
        if device == "self" or device == "other":
            progress.active_device = device
            mentioned_devices.add(device)
        elif device == "all":
            progress.active_device = None

        _correct_device(progress, clause)

    return progress
