import pytest

from counsel_assist.rag.outage_progress import OutageProgress, update_outage_progress
from counsel_assist.rag.telco_reading import OperationReport


@pytest.mark.parametrize(
    "text",
    [
        "휴대폰을 재시작했는데도 여전히 안 돼요.",
        "전원을 완전히 내렸다가 다시 올렸습니다.",
        "단말을 끄고 10초 뒤에 다시 켜 봤지만 그대로예요.",
        "전원을 껐다가 잠시 후 다시 켰어요.",
        "폰 전원을 꺼서 다시 켰더니 잠깐 괜찮았어요.",
    ],
)
def test_power_cycles_establish_restart_without_a_semantic_report(text):
    progress = update_outage_progress(OutageProgress(), text)

    assert progress.device_result("self", "restart") is True
    assert progress.device_result("self", "network_settings") is None


@pytest.mark.parametrize(
    "text",
    [
        "휴대폰 화면을 껐다 켰어요.",
        "모바일 데이터를 껐다가 다시 켰어요.",
        "비행기 모드를 껐다 켜 봤지만 여전해요.",
        "통신 앱을 재시작했습니다.",
        "공유기 전원을 내렸다가 다시 올렸습니다.",
        "전원을 끄고 나서 다시 켜면 될까요?",
        "전원을 껐다가 다시 켜 봤다고 가정할게요.",
        "전원은 꺼 두었어요.",
    ],
)
def test_unrelated_switches_and_unconfirmed_power_cycles_do_not_count(text):
    progress = update_outage_progress(OutageProgress(), text)

    assert progress.device_result("self", "restart") is None


def test_a_semantic_quote_cannot_turn_a_display_toggle_into_a_power_cycle():
    progress = update_outage_progress(
        OutageProgress(),
        "휴대폰 화면을 껐다 켰어요.",
        [
            OperationReport(
                device="self", step="restart", completed=True, quote="껐다 켰어요"
            )
        ],
    )

    assert progress.device_result("self", "restart") is None


@pytest.mark.parametrize(
    "correction",
    [
        "재부팅한 게 아니라 화면을 잠깐 껐어요.",
        "실제로 전원을 끈 건 아니에요. 화면만 껐다 켰어요.",
        "휴대폰 전원은 안 내렸습니다.",
        "전원을 껐다가 다시 켜지는 않았어요.",
        "재부팅했다고 한 건 착각이었어요.",
        "정정할게요. 화면만 껐다 켰습니다.",
        "아까는 화면만 껐다 켠 거였어요.",
    ],
)
def test_retracting_a_restart_preserves_the_independent_settings_report(correction):
    previous = update_outage_progress(
        OutageProgress(), "재부팅하고 네트워크 설정도 확인했어요."
    )
    corrected = update_outage_progress(previous, correction)

    assert corrected.device_result("self", "restart") is False
    assert corrected.device_result("self", "network_settings") is True
    assert previous.all_done("restart")


def test_an_unrelated_screen_toggle_does_not_erase_a_restart():
    previous = update_outage_progress(OutageProgress(), "전원을 껐다 켰어요.")
    progress = update_outage_progress(previous, "잠깐 화면을 껐다가 다시 켰어요.")

    assert progress.all_done("restart")


def test_retraction_can_be_followed_by_an_actual_attempt_in_the_same_turn():
    progress = update_outage_progress(
        OutageProgress(),
        "아까 재부팅했다는 말은 잘못 전달했어요. 이번에는 전원을 끄고 다시 켰습니다.",
    )

    assert progress.all_done("restart")


def test_a_retracted_settings_inspection_does_not_undo_a_restart():
    previous = update_outage_progress(
        OutageProgress(), "재부팅 및 네트워크 설정 점검을 했어요."
    )
    corrected = update_outage_progress(
        previous, "설정 점검을 했다는 말은 잘못 전달했어요."
    )

    assert corrected.device_result("self", "network_settings") is False
    assert corrected.all_done("restart")


@pytest.mark.parametrize(
    "question",
    [
        "재부팅한 게 아니라고 보면 되나요?",
        "화면만 껐다는 뜻인가요?",
        "만약 전원은 안 내렸다면 어떻게 하나요?",
    ],
)
def test_a_question_cannot_retract_the_previous_report(question):
    previous = update_outage_progress(OutageProgress(), "재부팅했어요.")

    assert update_outage_progress(previous, question).all_done("restart")


@pytest.mark.parametrize(
    ("first", "second", "first_label", "second_label"),
    [
        ("업무용 폰", "테스트 단말", "업무용 단말", "테스트 단말"),
        ("테스트폰", "회사 휴대폰", "테스트 단말", "업무용 단말"),
        ("개인 폰", "업무폰", "개인용 단말", "업무용 단말"),
    ],
)
def test_named_phones_keep_first_mention_order_when_the_order_reverses(
    first, second, first_label, second_label
):
    initial = update_outage_progress(
        OutageProgress(), f"{first}과 {second} 둘 다 데이터가 안 됩니다."
    )
    progress = update_outage_progress(
        OutageProgress.model_validate_json(initial.model_dump_json()),
        f"{second}은 재부팅했고 {first}은 네트워크 설정만 확인했어요.",
    )

    assert progress.multiple_devices
    assert progress.label("self") == first_label
    assert progress.label("other") == second_label
    assert progress.device_result("self", "network_settings") is True
    assert progress.device_result("self", "restart") is None
    assert progress.device_result("other", "restart") is True
    assert progress.device_result("other", "network_settings") is None
    assert any(first_label in item and "점검" in item for item in progress.facts())
    assert any(second_label in item and "재부팅" in item for item in progress.facts())


def test_aliases_and_implicit_continuation_keep_the_same_phone_active():
    initial = update_outage_progress(
        OutageProgress(), "회사폰과 테스트용 휴대폰 모두 재부팅했어요."
    )
    corrected = update_outage_progress(
        initial, "테스트 단말은 사실 화면만 껐다 켠 거였어요."
    )
    continued = update_outage_progress(corrected, "방금 네트워크 설정을 확인했어요.")

    assert initial.all_done("restart")
    assert corrected.device_result("self", "restart") is True
    assert corrected.device_result("other", "restart") is False
    assert continued.device_result("self", "network_settings") is None
    assert continued.device_result("other", "network_settings") is True
    assert "초기화" not in " ".join(continued.facts())


def test_proprietary_names_and_arbitrary_input_never_become_device_labels():
    progress = update_outage_progress(
        OutageProgress(),
        "비공개 회사명 업무폰은 재시작했고 김모 씨의 테스트폰은 안 했어요.",
    )

    assert progress.label("self") == "업무용 단말"
    assert progress.label("other") == "테스트 단말"
    assert "비공개 회사명" not in str(progress.model_dump())
    assert "김모" not in str(progress.facts())
    assert OutageProgress().label("self") == "본인 단말"
    assert OutageProgress().label("other") == "다른 단말"


@pytest.mark.parametrize(
    "comparison",
    [
        "테스트폰은 원래 잘 돼요.",
        "옆 동료 폰은 데이터가 잘 됩니다.",
        "다른 휴대폰은 정상인데 제 폰만 끊겨요.",
        "회사폰은 멀쩡하고 제 휴대폰은 여전히 안 돼요.",
        "테스트폰은 계속 잘 되는데요.",
        "친구 폰은 괜찮아요.",
    ],
)
def test_a_working_comparison_device_does_not_add_a_second_affected_phone(comparison):
    previous = update_outage_progress(OutageProgress(), "제 폰을 재시작했어요.")
    progress = update_outage_progress(previous, comparison)

    assert not progress.multiple_devices
    assert progress.active_device == "self"
    assert progress.all_done("restart")
    assert not progress.recovered("self")


def test_only_the_phone_that_recovered_stops_needing_troubleshooting():
    previous = update_outage_progress(
        OutageProgress(), "업무폰은 재부팅했는데 테스트폰은 아직 안 했어요."
    )
    progress = update_outage_progress(
        previous, "테스트 단말은 계속 끊기고 업무용 폰은 연결이 돌아왔어요."
    )
    relapse = update_outage_progress(progress, "업무폰도 다시 끊겨요.")

    assert progress.recovered("self")
    assert not progress.recovered("other")
    assert progress.device_result("self", "restart") is True
    assert progress.device_result("other", "restart") is False
    assert not relapse.recovered("self")
    assert progress.recovered("self")


def test_collective_recovery_allows_a_later_device_specific_relapse():
    previous = update_outage_progress(
        OutageProgress(), "제 폰과 동생 폰 둘 다 통화가 끊겨요."
    )
    recovered = update_outage_progress(previous, "둘 다 이제 잘 됩니다.")
    progressed = update_outage_progress(recovered, "동생 폰에서만 다시 통화가 끊겨요.")

    assert recovered.recovered("self") and recovered.recovered("other")
    assert progressed.recovered("self")
    assert not progressed.recovered("other")


def test_a_hypothetical_recovery_does_not_close_either_phone():
    previous = update_outage_progress(
        OutageProgress(), "업무폰과 테스트폰 둘 다 데이터가 먹통이에요."
    )
    progress = update_outage_progress(
        previous, "만약 업무폰만 다시 된다면 테스트폰은 어떻게 하면 돼요?"
    )

    assert not progress.recovered("self")
    assert not progress.recovered("other")


@pytest.mark.parametrize(
    ("followup", "done"),
    [("아직 못 했어요", False), ("이따가 해 볼게요", None), ("했어요", True)],
)
def test_only_an_adjacent_factual_predicate_shares_an_omitted_action(followup, done):
    progress = update_outage_progress(
        OutageProgress(), f"회사폰은 재시작했고 테스트폰도 {followup}."
    )

    assert progress.device_result("self", "restart") is True
    assert progress.device_result("other", "restart") is done


def test_a_report_quoted_for_the_active_named_phone_is_not_copied_to_the_other_one():
    previous = update_outage_progress(
        OutageProgress(), "업무폰과 테스트폰 둘 다 통화에 문제가 있어요."
    )
    progress = update_outage_progress(
        previous,
        "테스트폰을 껐다가 다시 켰어요.",
        [
            OperationReport(
                device="self",
                step="restart",
                completed=True,
                quote="껐다가 다시 켰어요",
            )
        ],
    )

    assert progress.device_result("other", "restart") is True
    assert progress.device_result("self", "restart") is None


def test_a_comparison_does_not_borrow_the_status_of_the_active_device():
    previous = update_outage_progress(OutageProgress(), "제 폰은 끊겨요.")
    progress = update_outage_progress(previous, "다른 폰은 데이터가 잘 돼요.")

    assert not progress.recovered("self")
    assert not progress.multiple_devices


def test_not_resetting_settings_does_not_erase_a_completed_inspection():
    previous = update_outage_progress(
        OutageProgress(), "업무폰에서 네트워크 설정 항목을 확인했어요."
    )
    progress = update_outage_progress(previous, "초기화는 하지 않았습니다.")

    assert previous.all_done("network_settings")
    assert progress.all_done("network_settings")
    assert "초기화" not in " ".join(progress.facts())


def test_retracting_a_reset_still_updates_the_step_if_no_inspection_was_reported():
    previous = update_outage_progress(OutageProgress(), "네트워크 설정을 초기화했어요.")
    progress = update_outage_progress(previous, "정정할게요. 초기화한 건 아니에요.")

    assert previous.all_done("network_settings")
    assert progress.device_result("self", "network_settings") is False


def test_collective_reset_denial_preserves_individual_inspection_only():
    previous = update_outage_progress(
        OutageProgress(),
        "제 휴대폰은 네트워크 설정을 점검했고 동생 폰은 아직 못 했어요.",
    )
    progress = update_outage_progress(previous, "두 대 모두 초기화는 안 했습니다.")

    assert progress.device_result("self", "network_settings") is True
    assert progress.device_result("other", "network_settings") is False


def test_recovery_can_precede_a_question_about_the_remaining_device():
    previous = update_outage_progress(
        OutageProgress(), "업무폰과 테스트폰 둘 다 데이터가 끊깁니다."
    )
    progress = update_outage_progress(
        previous, "업무폰은 다시 되는데 테스트폰부터 재부팅할까요?"
    )

    assert progress.recovered("self")
    assert not progress.recovered("other")


def test_two_services_on_one_phone_do_not_undo_another_phones_recovery():
    previous = update_outage_progress(
        OutageProgress(), "제 폰과 가족 폰 둘 다 끊깁니다."
    )
    progress = update_outage_progress(
        previous, "제 폰은 정상으로 돌아왔어요. 가족 폰은 문자랑 통화 둘 다 안 돼요."
    )

    assert progress.recovered("self")
    assert not progress.recovered("other")


@pytest.mark.parametrize(
    "text",
    [
        "스마트폰을 완전히 종료했다가 새로 켰습니다.",
        "전원을 내렸다가 새로 켜도 연결은 그대로예요.",
        "전화기 전원을 끄고 다시 켜기도 했어요.",
        "폰을 껐다 켰는데도 안 되네요.",
    ],
)
def test_reboot_reports_include_restart_paraphrases_and_concessive_endings(text):
    assert update_outage_progress(OutageProgress(), text).all_done("restart")


def test_reassigning_a_completed_action_does_not_reboot_both_devices():
    progress = update_outage_progress(
        OutageProgress(), "제 폰이랑 동료 폰이 다 끊깁니다. 동료 폰만 다시 켰고 저는 재부팅을 안 했어요."
    )
    assert progress.device_result("self", "restart") is False
    assert progress.device_result("other", "restart") is True
    progress = update_outage_progress(progress, "정정할게요. 다시 켠 건 제 휴대폰이었어요.")
    assert progress.device_result("self", "restart") is True
    assert progress.device_result("other", "restart") is not True


def test_a_different_actors_restart_is_not_the_callers_even_with_an_implicit_device():
    progress = update_outage_progress(OutageProgress(), "제 휴대폰으로 통화가 어렵습니다.")
    progress = update_outage_progress(
        progress, "옆에 있는 직원은 자기 폰을 껐다 켰는데 제 건 아직 안 해 봤어요."
    )
    assert progress.device_result("self", "restart") is not True
    assert progress.device_result("other", "restart") is True


def test_shortened_names_follow_the_original_device_binding():
    progress = update_outage_progress(
        OutageProgress(),
        "회사 폰과 개인 폰이 둘 다 안 돼요. 업무용은 껐다 켰고 개인용은 설정만 확인했어요.",
    )
    assert progress.device_result("self", "restart") is True
    assert progress.device_result("other", "network_settings") is True
    progress = update_outage_progress(
        progress, "업무용도 설정을 봤는데 여전히 느립니다."
    )
    assert progress.device_result("self", "network_settings") is True


def test_a_relatives_phone_cannot_complete_or_resolve_the_callers_steps():
    progress = update_outage_progress(
        OutageProgress(),
        "제 폰은 연결이 안 되고 가족이 자기 폰은 껐다 켜 봤는데 거긴 잘 돼요.",
    )
    assert progress.device_result("self", "restart") is not True
    assert not progress.recovered("self")


def test_reported_retraction_in_indirect_speech_overwrites_a_power_cycle():
    progress = update_outage_progress(OutageProgress(), "전원을 껐다 켰어요.")
    progress = update_outage_progress(
        progress, "전화기를 껐다 켰다고 말한 건 제가 잘못 기억한 거예요."
    )
    assert progress.device_result("self", "restart") is False


def test_reporting_unfinished_settings_is_not_a_reset():
    progress = update_outage_progress(
        OutageProgress(), "재부팅은 했고 네트워크 설정은 아직이에요."
    )
    assert progress.device_result("self", "network_settings") is False


@pytest.mark.parametrize(
    "text",
    [
        "휴대전화를 다시 켜 봤는데 서비스가 계속 안 잡혀요.",
        "전원을 다시 켰고 신호가 불안정해요.",
    ],
)
def test_a_reported_new_start_of_the_phone_itself_is_a_restart(text):
    assert update_outage_progress(OutageProgress(), text).all_done("restart")


def test_observed_failure_after_a_step_preserves_the_step():
    state = update_outage_progress(
        OutageProgress(), "설정을 점검하고 다시 연결했지만 여전히 안 돼요."
    )
    assert state.all_done("network_settings")
    assert not update_outage_progress(
        OutageProgress(), "설정을 점검하고 다시 연결할까요?"
    ).all_done("network_settings")


def test_observation_of_a_working_comparison_phone_does_not_add_work():
    progress = update_outage_progress(
        OutageProgress(),
        "제 휴대폰은 연결이 안 돼요. 지인의 폰은 옆에서 잘 되는 중이에요.",
    )
    assert not progress.multiple_devices
    assert not progress.recovered("self")


def test_recovery_after_a_restart_stays_with_its_own_phone():
    progress = update_outage_progress(
        OutageProgress(),
        "업무용 폰은 전원을 끄고 다시 켜니까 잘 돼요. 테스트폰은 여전히 먹통이에요.",
    )

    assert progress.multiple_devices
    assert progress.recovered("self")
    assert not progress.recovered("other")
    assert progress.device_result("self", "restart") is True
    assert progress.device_result("other", "restart") is None


def test_an_unaffected_comparison_phone_does_not_need_a_restart():
    previous = update_outage_progress(OutageProgress(), "업무용 휴대폰은 연결이 안 돼요.")
    progress = update_outage_progress(
        previous, "개인 폰으로는 통화가 되는데 업무용은 다시 켜도 안 잡혀요."
    )
    assert not progress.multiple_devices
    assert progress.label("self") == "업무용 단말"
    assert not progress.recovered("self")


def test_reported_sound_recovery_is_not_a_hypothetical_power_cycle():
    progress = update_outage_progress(
        OutageProgress(), "휴대폰을 껐다 켜고 나서는 소리가 잘 들려요."
    )
    assert progress.all_done("restart") and progress.recovered("self")
    question = update_outage_progress(
        OutageProgress(), "휴대폰을 껐다 켜고 나면 소리가 잘 들릴까요?"
    )
    assert not question.all_done("restart") and not question.recovered("self")


def test_an_unpressed_confirmation_is_not_an_executed_network_reset():
    report = update_outage_progress(
        OutageProgress(), "네트워크 설정 초기화 방법을 보니 사진은 남나요? 확인 버튼은 아직 누르지 않았어요."
    )
    assert report.device_result("self", "network_settings") is False
    unrelated = update_outage_progress(OutageProgress(), "요금 청구서 확인 버튼은 누르지 않았어요.")
    assert unrelated.device_result("self", "network_settings") is None


def test_a_declined_reset_does_not_undo_a_separate_network_inspection():
    report = update_outage_progress(
        OutageProgress(), "네트워크 설정은 확인했어요. 네트워크 재설정 버튼은 아직 안 눌렀어요."
    )
    assert report.device_result("self", "network_settings") is True
