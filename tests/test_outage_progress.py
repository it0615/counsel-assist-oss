import pytest

from counsel_assist.rag.outage_progress import OutageProgress, update_outage_progress


def test_two_devices_with_restart_only_keep_network_step_pending():
    progress = update_outage_progress(
        OutageProgress(), "제 폰이랑 형 폰 둘 다 데이터가 끊겨요."
    )
    restarted = update_outage_progress(
        progress,
        "둘 다 거기서 재부팅했는데 그대로네요. 두 대 다 초기화까지 해야 하나요?",
    )
    corrected = update_outage_progress(
        restarted, "초기화는 아직 누구도 안 했어요. 두 폰 모두 한 건 재부팅뿐입니다."
    )
    one_reset = update_outage_progress(
        corrected,
        "두 대 중 제 폰만 네트워크 설정을 초기화했어요. 형 폰은 재부팅만 한 상태고요.",
    )

    assert progress.multiple_devices
    assert progress.reported == {}
    assert restarted.all_done("restart")
    assert restarted.reported == {"all": {"restart": True}}
    assert corrected.reported["all"]["network_settings"] is False
    assert one_reset.reported["self"]["network_settings"] is True
    assert not one_reset.all_done("network_settings")
    assert corrected.reported.get("self") is None
    assert any(
        "본인 단말" in fact and "네트워크 설정" in fact for fact in one_reset.facts()
    )


@pytest.mark.parametrize(
    "utterance",
    [
        "재부팅하고 네트워크 설정도 초기화했습니다. 아직 데이터가 안 돼요.",
        "폰 재부팅과 설정 확인을 이미 했는데 다음으로 누구에게 연결되나요?",
        "재부팅을 했고 네트워크 설정까지 확인했어요.",
        "폰을 껐다 켰고 네트워크 설정을 점검했는데 그대로였어요.",
        "재부팅과 네트워크 설정 초기화까지 모두 마쳤습니다.",
        "재부팅과 설정 확인, 둘 다 했어요.",
    ],
)
def test_compound_completions_cover_both_steps(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert not progress.multiple_devices
    assert progress.all_done("restart")
    assert progress.all_done("network_settings")
    assert any("네트워크 설정" in fact for fact in progress.facts())
    assert all("초기화" not in fact for fact in progress.facts())


@pytest.mark.parametrize(
    "utterance",
    [
        "재부팅하면 초기화를 할 수 있나요?",
        "재부팅하고 초기화해야 하나요?",
        "설정 확인까지 해볼까 해요.",
        "혹시 네트워크 설정을 초기화했나요?",
        "재부팅만 했으면 다음에 어떻게 하죠?",
        "초기화하지 않았다면 그걸 하면 되나요?",
        "네트워크 설정을 초기화했어요?",
        "공장 초기화는 했어요. 비밀번호도 초기화했는데요.",
    ],
)
def test_questions_and_hypotheticals_do_not_create_a_completion(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert progress.reported == {}
    assert progress.facts() == []


def test_device_specific_correction_overrides_collective_report():
    progress = update_outage_progress(
        OutageProgress(), "두 휴대폰 모두 재부팅과 네트워크 설정 확인까지 마쳤습니다."
    )
    corrected = update_outage_progress(
        progress, "정정할게요. 동생 폰은 설정을 확인하지 않았어요."
    )
    completed = update_outage_progress(corrected, "지금 방금 설정을 확인했어요.")

    assert progress.all_done("network_settings")
    assert not corrected.all_done("network_settings")
    assert corrected.all_done("restart")
    assert corrected.reported["other"]["network_settings"] is False
    assert completed.reported["other"]["network_settings"] is True
    assert completed.all_done("network_settings")


def test_switches_device_without_transferring_the_previous_completion():
    own_phone = update_outage_progress(OutageProgress(), "제 휴대폰을 재부팅했습니다.")
    other_phone = update_outage_progress(
        own_phone, "이번에는 동생 휴대폰을 보고 있어요."
    )
    after_reboot = update_outage_progress(
        other_phone, "여기도 방금 재부팅을 해 봤는데 그대로예요."
    )

    assert own_phone.all_done("restart")
    assert other_phone.multiple_devices
    assert not other_phone.all_done("restart")
    assert after_reboot.all_done("restart")


def test_two_devices_can_report_different_activities_in_one_sentence():
    progress = update_outage_progress(
        OutageProgress(), "제 폰은 재부팅했고 동생 폰은 네트워크 설정만 확인했습니다."
    )

    assert progress.multiple_devices
    assert progress.reported == {
        "self": {"restart": True},
        "other": {"network_settings": True},
    }
    assert not progress.all_done("restart")
    assert not progress.all_done("network_settings")


@pytest.mark.parametrize(
    "observation",
    [
        "전화랑 데이터가 둘 다 안 됩니다.",
        "확인해 보니 수신이랑 발신 둘 다 그래요.",
        "옆에 있는 동료 폰은 잘 되네요. 제 폰의 네트워크 설정부터 볼까요?",
    ],
)
def test_other_services_and_working_comparison_phones_do_not_change_affected_devices(
    observation,
):
    rebooted = update_outage_progress(OutageProgress(), "제 폰은 재부팅했어요.")
    progress = update_outage_progress(rebooted, observation)

    assert not progress.multiple_devices
    assert progress.all_done("restart")
    assert not progress.all_done("network_settings")


def test_router_restart_does_not_complete_phone_restart():
    progress = update_outage_progress(
        OutageProgress(), "공유기는 한 번 껐다 켰는데 그대로네요."
    )

    assert progress.reported == {}


def test_restart_only_corrects_an_earlier_settings_completion():
    completed = update_outage_progress(OutageProgress(), "재부팅과 설정 확인을 했어요.")
    corrected = update_outage_progress(completed, "정정할게요. 재부팅만 한 상태입니다.")

    assert corrected.all_done("restart")
    assert not corrected.all_done("network_settings")
    assert corrected.reported["self"]["network_settings"] is False


@pytest.mark.parametrize(
    "utterance", ["아직 안 재부팅했어요.", "재부팅해 본 적이 없어요."]
)
def test_explicit_restart_negatives_are_reported_as_incomplete(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert progress.reported == {"self": {"restart": False}}


@pytest.mark.parametrize(
    "utterance",
    [
        "네트워크 설정은 아직 확인 안 했습니다.",
        "설정은 안 확인했어요.",
        "초기화는 전혀 안 했어요.",
    ],
)
def test_explicit_setting_negatives_are_reported_as_incomplete(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert progress.reported == {"self": {"network_settings": False}}


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("재부팅했는데도 통화가 끊겨요.", {"restart": True}),
        ("설정을 점검했음에도 문제가 반복돼요.", {"network_settings": True}),
        ("재부팅했으니 다음에는 어떤 점검을 하면 될까요?", {"restart": True}),
        ("설정 확인은 다시 해 봤더니 여전히 느려요.", {"network_settings": True}),
        ("휴대폰을 껐다 켜 봤으나 증상이 그대로예요.", {"restart": True}),
        ("재부팅은 해 보니 계속 안 돼요.", {"restart": True}),
        (
            "재부팅은 했어요, 네트워크 설정 점검은 어떻게 하나요?",
            {"restart": True},
        ),
        (
            "휴대폰을 껐다 켜고 설정도 확인했는데 여전히 안 돼요.",
            {"restart": True, "network_settings": True},
        ),
        (
            "재부팅하고 나서 설정을 확인하지는 않았어요.",
            {"restart": True, "network_settings": False},
        ),
        (
            "재부팅 및 네트워크 설정 점검을 한 번 더 해 보긴 했어요.",
            {"restart": True, "network_settings": True},
        ),
        (
            "재부팅이랑 설정 점검은 해 보지 않았어요.",
            {"restart": False, "network_settings": False},
        ),
        (
            "설정은 안 확인하고 재부팅했어요.",
            {"restart": True, "network_settings": False},
        ),
    ],
)
def test_factual_predicates_report_operations_with_shared_tense_and_polarity(
    utterance,
    expected,
):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert progress.reported == {"self": expected}


@pytest.mark.parametrize(
    "utterance",
    [
        "만약 재부팅했는데도 통화가 계속 끊긴다면 어떻게 하죠?",
        "재부팅했는데도 통화가 계속 끊긴다면 어떻게 하죠?",
        "설정을 확인했는데도 통화가 끊긴다고 가정할게요.",
        "재부팅 완료 예정입니다.",
        "네트워크 설정 초기화 완료 여부를 먼저 확인 부탁드립니다.",
        "휴대폰을 껐다 켜 봤으면 설정을 확인하라는 뜻인가요?",
        "재부팅했어도 네트워크 설정까지 다시 봐야 하나요?",
        "네, 그렇게 할게요. 설정 확인까지 해 보고 알려 드릴게요.",
        "재부팅이나 설정 점검을 한 번 더 해 보라는 건가요?",
        "공유기를 다시 재부팅했는데도 안 돼요.",
        "공유기는 한 번 더 껐다 켜 봤지만 여전해요.",
    ],
)
def test_nonfactual_predicates_do_not_create_operation_reports(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert progress.reported == {}


@pytest.mark.parametrize(
    "utterance",
    [
        "제 휴대폰을 재부팅했는데 통화랑 데이터가 둘 다 안 돼요.",
        "통화랑 데이터가 둘 다 안 돼서 재부팅했어요.",
    ],
)
def test_service_scope_does_not_count_as_multiple_devices(utterance):
    progress = update_outage_progress(OutageProgress(), utterance)

    assert not progress.multiple_devices
    assert progress.reported == {"self": {"restart": True}}


def test_named_phone_pair_can_share_a_factual_predicate():
    progress = update_outage_progress(
        OutageProgress(),
        "제 폰과 동생 폰 모두 재부팅 및 설정 점검을 다시 해봤지만 계속 안 돼요.",
    )

    assert progress.multiple_devices
    assert progress.all_done("restart")
    assert progress.all_done("network_settings")


def test_device_result_tracks_individual_and_collective_corrections():
    completed = update_outage_progress(OutageProgress(), "두 대 모두 재부팅을 했어요.")
    corrected = update_outage_progress(
        completed, "제 휴대폰은 아직 재부팅을 해 보지 않았어요."
    )
    retried = update_outage_progress(corrected, "지금 재부팅을 한 번 더 해봤어요.")
    collective_correction = update_outage_progress(
        retried, "정정합니다. 두 대 모두 재부팅을 해 본 적이 없어요."
    )

    assert completed.device_result("self", "restart") is True
    assert corrected.device_result("self", "restart") is False
    assert corrected.device_result("other", "restart") is True
    assert corrected.device_result("self", "network_settings") is None
    assert not corrected.all_done("restart")
    assert retried.device_result("self", "restart") is True
    assert retried.all_done("restart")
    assert collective_correction.device_result("self", "restart") is False
    assert collective_correction.device_result("other", "restart") is False


def test_distinct_devices_keep_distinct_reports_across_concessive_clauses():
    progress = update_outage_progress(
        OutageProgress(),
        "제 폰을 재부팅했으나 동생 폰은 설정만 한 번 더 확인했어요.",
    )

    assert progress.reported == {
        "self": {"restart": True},
        "other": {"network_settings": True},
    }
