"""Regional checks are reported progress, scoped to the current incident."""
import pytest

from counsel_assist.rag.telco_context import TelcoContext, update_work


@pytest.mark.parametrize("text", [
    "공지는 없고 전화는 여전히 끊깁니다.",
    "공지에는 특이 사항이 없네요.",
    "통신사 공지에 저희 아파트 관련 게시물이 없었어요.",
    "공개 공지에 올라온 건 없습니다.",
    "공식 공지에는 도심 지역 안내가 없었고요.",
    "해당 지역 장애 공지를 확인했어요.",
    "해당 지역에 장애가 없다고 안내받았어요.",
    "이 일대는 이상 없다고 하셨고 전화기를 다시 켰어요.",
    "인수인계 메모에 지역 장애 확인과 재부팅까지 마쳤다고 돼 있습니다.",
    "상담 기록에 지역 장애 여부 확인이랑 설정 점검까지 했다고 적혀 있어요.",
    "장애 공지 확인 완료.",
])
def test_incident_checks_keep_the_reporting_channel(text):
    context = TelcoContext()
    update_work(context, text, "outage", "agent")
    assert context.work.done("notice")
    assert context.work.reports["notice"].channel == "agent"
    assert context.outage_resolved is None
    assert not context.work.done("identity")


@pytest.mark.parametrize("text", [
    "공지 확인 기록이 없어요.",
    "공지에는 접속할 수 없었어요.",
    "공지에 올라온 안내를 확인한 적이 없었어요.",
    "공지에서 확인할 수 있는 내용이 없을까요?",
    "공지를 확인할 수 없었습니다.",
    "공지를 확인해 본 적이 없고 재부팅만 했어요.",
    "공지에 이상이 없다면 다음엔 어떻게 하죠?",
    "공지에 이상이 없다고 가정하겠습니다.",
    "공지에 이상 없다고 하셨나요?",
    "공지가 없었는지 모르겠어요.",
    "지역 장애가 없다고 들었다면요?",
    "지역 장애 확인과 재부팅을 하지 않았어요.",
    "인계 메모에는 지역 확인과 재부팅을 했다고 나와요.",
    "지역 장애 확인을 요청했고 고객 안내를 마쳤습니다.",
    "지역 장애 여부 확인은 안 했는데 재부팅은 마쳤어요.",
    "공지 말고 단말 설정을 확인했어요.",
    "공지를 확인하려다가 설정만 확인했어요.",
    "지역은 이상 없다고 들었다는 건 아니에요.",
    "이전 상담에서 공지는 없었습니다.",
    "지역 장애 확인이랑 재부팅까지 했다고 치면요.",
])
def test_requests_unknowns_and_location_collection_do_not_complete_a_check(text):
    context = TelcoContext()
    update_work(context, text, "outage", "customer")
    assert not context.work.done("notice")


def test_notice_correction_and_change_of_region():
    context = TelcoContext()
    update_work(context, "서구에서 장애 공지를 확인했어요.", "outage", "customer")
    assert context.work.done("notice")
    update_work(context, "실은 공지를 확인하지 못했어요.", "outage", "customer")
    assert not context.work.done("notice")
    update_work(context, "장애 공지는 없고 계속 끊겨요.", "outage", "customer")
    assert context.work.done("notice")
    update_work(context, "이제 북구에서 끊깁니다.", "outage", "customer")
    assert not context.work.done("notice")


def test_where_a_device_was_checked_is_not_where_service_failed():
    context = TelcoContext()
    update_work(context, "남구 도서관 2층에서 통화가 끊겨요.", "outage", "customer")
    update_work(context, "공지를 확인했습니다.", "outage", "customer")
    assert context.site == "도서관 2층"
    for text in ("사무실에서 재부팅했어요.", "초기화하면 학교 와이파이도 지워지나요?", "설정을 지우면 카페 연결도 사라지나요?"):
        update_work(context, text, "outage", "customer")
        assert context.site == "도서관 2층" and context.work.done("notice")
    update_work(context, "학교 앞에서도 통화가 끊겨요.", "outage", "customer")
    assert context.site == "학교 앞" and not context.work.done("notice")
