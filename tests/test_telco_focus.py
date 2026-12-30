import pytest

from counsel_assist.rag.telco_focus import select_topic


@pytest.mark.parametrize(
    ("message", "active", "previous", "expected"),
    [
        (
            "통신비는 내일 확인하고요. 종로구 데이터 장애만 접수할게요.",
            "billing",
            "cancel",
            "outage",
        ),
        (
            "청구 조회는 나중에 본인 확인하고 할게요. 먼저 해지 비용 알려주세요.",
            "billing",
            "outage",
            "cancel",
        ),
        ("해지 신청은 보류, 위약금 조회만 부탁해요.", "billing", "outage", "cancel"),
        (
            "해지 비용만 볼게요. 요금 확인은 이따 해주세요.",
            "billing",
            "unknown",
            "cancel",
        ),
        (
            "와이파이 끊기는 문제 말고 이번 달 인터넷 요금이 궁금해요.",
            "outage",
            "unknown",
            "billing",
        ),
        (
            "요금이랑 데이터가 문제인데 우선 데이터 먹통부터 봐주세요.",
            "billing",
            "unknown",
            "outage",
        ),
        ("초기화 완료", "unknown", "unknown", "outage"),
        ("지난달 고지서였어요.", "cancel", "billing", "billing"),
        ("자동이체가 평소보다 많이 나갔어요.", "unknown", "unknown", "billing"),
        ("전화가 안 됩니다. 뭘 확인할까요?", "unknown", "unknown", "outage"),
        ("인터넷 끊으면 할인받은 거 토해내야 하나요?", "unknown", "unknown", "cancel"),
        ("네, 그 두 가지 먼저요.", "cancel", "billing", "cancel"),
        ("그다음에는요?", "outage", "billing", "outage"),
        (
            "그 조회는 나중에 하고 다시 처음 건으로 돌아갈게요.",
            "billing",
            "outage",
            "outage",
        ),
        (
            "아까 얘기한 쪽으로 돌아갈게요. 왜 더 나왔는지요.",
            "cancel",
            "billing",
            "billing",
        ),
        ("와이파이 장애 건으로 다시 돌아갈게요.", "billing", "cancel", "outage"),
        (
            "책상에 붙일 물 마시기 알림 문구를 추천해 주세요.",
            "billing",
            "outage",
            "unknown",
        ),
        ("이 문장을 영어로 번역해 주세요.", "outage", "billing", "unknown"),
        ("", "billing", "outage", "unknown"),
    ],
)
def test_select_topic_follows_current_request(message, active, previous, expected):
    assert select_topic(message, active, previous) == expected


@pytest.mark.parametrize(
    ("message", "active", "previous", "expected"),
    [
        (
            "청구서에 어디에 찍히는지가 궁금해요. 변경은 지난달 말이었어요.",
            "billing",
            "cancel",
            "billing",
        ),
        (
            "어디에 찍히는지가 궁금해요. 변경은 지난달 말이었어요.",
            "billing",
            "cancel",
            "billing",
        ),
        (
            "끊지 말고 비교만 해 주세요. 나중에 동의해야 접수되는 거죠?",
            "cancel",
            "outage",
            "cancel",
        ),
        (
            "고지서는 그렇게 봐 주세요. 지난번 해지 비용 얘기요. 그 금액만 알려주세요.",
            "billing",
            "cancel",
            "cancel",
        ),
        (
            "그건 알겠어요. 책상용 물 마시기 문구 추천해 주세요.",
            "billing",
            "outage",
            "unknown",
        ),
        ("요금은 나중에 하고 해지 비용 알려주세요.", "billing", "outage", "cancel"),
        (
            "집에 들어오니 전화에서 한쪽 목소리만 들려요. 통신 문제일까요?",
            "unknown",
            "unknown",
            "outage",
        ),
        ("역에서 나왔는데 데이터 연결이 안 돌아와요.", "unknown", "unknown", "outage"),
    ],
)
def test_select_topic_resolves_the_current_clause(message, active, previous, expected):
    assert select_topic(message, active, previous) == expected


@pytest.mark.parametrize(
    ("message", "active", "expected"),
    [
        (
            "요금 원인과 회선 없앨 때 드는 비용을 둘 다 확인하고 싶어요.",
            "unknown",
            "billing",
        ),
        ("위약금과 고지서 내용을 각각 확인하고 싶어요.", "unknown", "cancel"),
        (
            "이 자리 문제인지 요금제 데이터 한도 때문인지 구분할 수 있나요?",
            "outage",
            "outage",
        ),
        ("이 자리 문제와 별개로 데이터 한도를 조회하고 싶어요.", "outage", "billing"),
        ("해지는 하지 마세요. 이번 달 왜 더 나왔는지 알려주세요.", "cancel", "billing"),
    ],
)
def test_select_topic_distinguishes_parallel_requests_from_diagnostic_context(
    message, active, expected
):
    assert select_topic(message, active) == expected
