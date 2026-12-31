import hashlib
import json
import sys

import pytest

from counsel_assist import telecom_eval
from counsel_assist.rag.llm import DeterministicGenerator


@pytest.fixture
def bundled(tmp_path, monkeypatch):
    monkeypatch.setattr(telecom_eval, "files", lambda package: tmp_path)
    turn = {"text": "이번 달 청구 금액을 확인해 주세요.", "labels": ["billing.account"] * 2}
    data = json.dumps({"example": [turn]}, ensure_ascii=False).encode()
    (tmp_path / "challenge.json").write_bytes(data)
    return {
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "model": "fixture",
        "revision": "test",
        "readings": {"example": [{"topic": "billing", "goal": "account"}]},
    }


def test_cli_replays_selected_challenge(tmp_path, monkeypatch, capsys, bundled):
    (tmp_path / "challenge-recorded.json").write_text(json.dumps(bundled))
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [
        "counsel-telecom-eval", "--dataset", "challenge", "--recorded", "--output", str(output),
    ])
    telecom_eval.run()
    report = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out)["dataset"] == report["dataset"] == "challenge"
    assert report["input_sha256"] == bundled["input_sha256"]
    assert report["model"] == "fixture"
    row = report["results"]["example"][0]
    assert row["first"] == row["raw"] == "billing.account"
    assert row["refinement"] is None
    assert report["summary"]["incident_reviews"] == 0


@pytest.mark.asyncio
async def test_live_challenge_needs_no_recording(bundled):
    class LocalGenerator(DeterministicGenerator):
        model = "local"

        async def interpret_customer_turn(self, state, utterance):
            return {"topic": "billing", "goal": "account"}

    report = await telecom_eval.evaluate(LocalGenerator(), dataset="challenge")
    assert report["dataset"] == "challenge"
    assert report["mode"] == "live"
    assert report["input_sha256"] == bundled["input_sha256"]
    assert report["summary"]["raw_goal_correct"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [
    {"input_sha256": "wrong"},
    {"readings": {"other": [{}]}},
    {"readings": {"example": []}},
])
async def test_challenge_rejects_mismatched_recordings(tmp_path, bundled, mismatch):
    (tmp_path / "challenge-recorded.json").write_text(json.dumps(bundled | mismatch))
    with pytest.raises(ValueError, match="The recorded readings"):
        await telecom_eval.evaluate(dataset="challenge")


@pytest.mark.asyncio
async def test_dataset_cannot_be_an_arbitrary_path():
    with pytest.raises(ValueError, match="Unknown telecom dataset"):
        await telecom_eval.evaluate(dataset="../sessions.json")


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("status", [None, "accepted", "invalid", "unavailable"])
async def test_holdout_tracks_first_and_refined_goals(tmp_path, monkeypatch, bundled, live, status):
    (tmp_path / "challenge.json").rename(tmp_path / "holdout.json")
    failed = status in ("invalid", "unavailable")
    if failed:
        bundled["readings"]["example"][0] = {"topic": "outage", "goal": "next"}
    generator = None
    if live:
        async def interpret(self, state, text):
            state.reading_metrics = {"duration_ms": 1.0, "result": "accepted"}
            if status:
                state.reading_metrics["refinement"] = status
            return telecom_eval.TelcoTurnReading(**bundled["readings"]["example"][0])

        monkeypatch.setattr(telecom_eval.CustomGraphRAG, "interpret_customer_turn", interpret)
        generator = DeterministicGenerator()
        generator.model = "local"
    else:
        bundled["refinements"] = {"example": [status]}
        (tmp_path / "holdout-recorded.json").write_text(json.dumps(bundled))
    report = await telecom_eval.evaluate(generator, dataset="holdout")
    row = report["results"]["example"][0]
    assert row["first"] == ("outage.next" if status else "billing.account")
    assert row["refinement"] == status
    assert row["raw"] == ("outage.next" if failed else "billing.account")
    summary = report["summary"]
    assert summary["first_goal_correct"] == int(status is None)
    assert summary["raw_goal_correct"] == int(not failed)
    assert summary["incident_reviews"] == int(status is not None)
    assert summary["incident_review_errors"] == int(failed)


@pytest.mark.asyncio
@pytest.mark.parametrize("refinements", [
    None, {}, {"other": [None]}, {"example": [None], "other": []},
    {"example": []}, {"example": [None, None]}, {"example": "x"}, {"example": ["unknown"]},
])
async def test_rejects_invalid_refinements(tmp_path, bundled, refinements):
    bundled["refinements"] = refinements
    (tmp_path / "challenge-recorded.json").write_text(json.dumps(bundled))
    with pytest.raises(ValueError, match="recorded refinements"):
        await telecom_eval.evaluate(dataset="challenge")
