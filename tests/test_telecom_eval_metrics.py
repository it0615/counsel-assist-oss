import pytest

from counsel_assist.telecom_eval import _summary


def _turn(expected, raw, applied, second_label=None):
    return {
        "labels": [expected, second_label or expected],
        "raw": raw,
        "applied": applied,
        "topic": applied.split(".")[0] if applied else None,
        "status": "ok",
        "seconds": 0.1,
        "reading_metrics": {},
    }


@pytest.mark.parametrize("live", [False, True])
def test_goal_changes_and_confusions_use_only_agreed_turns(live):
    account = "billing.account"
    compare = "billing.compare_account"
    cancel = "cancel.lookup"
    outage = "outage.next"
    records = {
        "a": [
            _turn(account, account, account),
            _turn(cancel, outage, cancel),
            _turn(account, compare, compare),
            _turn(outage, None, None),
        ],
        "b": [
            _turn(cancel, outage, account),
            _turn(account, None, account),
            _turn(account, account, compare),
            _turn(account, None, compare, second_label=compare),
        ],
    }
    summary = _summary(records, live=live)
    assert summary["turns"] == 8
    assert summary["missing_readings"] == 3
    assert summary["agreed_goal_turns"] == 7
    assert summary["raw_goal_correct"] == 2
    assert summary["applied_goal_correct"] == 3
    assert summary["goal_transitions"] == {
        "kept_correct": 1, "fixed": 2, "regressed": 1, "still_wrong": 3,
    }
    assert summary["raw_goal_confusions"] == [
        {"expected": cancel, "predicted": outage, "count": 2},
        {"expected": account, "predicted": "<missing>", "count": 1},
        {"expected": account, "predicted": compare, "count": 1},
        {"expected": outage, "predicted": "<missing>", "count": 1},
    ]
    assert summary["applied_goal_confusions"] == [
        {"expected": account, "predicted": compare, "count": 2},
        {"expected": cancel, "predicted": account, "count": 1},
        {"expected": outage, "predicted": "<missing>", "count": 1},
    ]


def test_no_agreed_goals_reports_zero_transitions_and_empty_confusions():
    records = {"a": [_turn("billing.account", None, None, second_label="billing.compare_account")]}
    summary = _summary(records, live=False)
    assert summary["goal_transitions"] == {
        "kept_correct": 0, "fixed": 0, "regressed": 0, "still_wrong": 0,
    }
    assert summary["raw_goal_confusions"] == summary["applied_goal_confusions"] == []
