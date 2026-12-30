import pytest

from counsel_assist.telecom_eval import evaluate


@pytest.mark.asyncio
async def test_bundled_recordings_replay_without_an_inference_server():
    report = await evaluate()
    summary = report["summary"]
    assert report["mode"] == "recorded"
    assert summary["sessions"] == 49 and summary["turns"] == 225
    assert summary["agreed_goal_turns"] == 220
    assert summary["missing_readings"] == 0
    assert "p95_seconds" not in summary
    for rows in report["results"].values():
        assert all(row["say"] and row["actions"] for row in rows)
        assert all("reading_metrics" not in row for row in rows)
