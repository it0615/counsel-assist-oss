import pytest
from fastapi.testclient import TestClient

from counsel_assist.policy_qa.app import create_app
from counsel_assist.policy_qa.demo import demo_inputs
from counsel_assist.policy_qa.models import Target
from counsel_assist.policy_qa.network import validate_endpoint
from counsel_assist.policy_qa.reports import verify_report
from test_policy_qa import TestAuth


def test_impact_preview_selects_linked_cases_and_keeps_drafts_out_of_the_suite():
    pair, cases, _, _ = demo_inputs("http://localhost")
    pair["baseline"]["clauses"].append({"id": "help", "location": "8조", "text": "도움말입니다."})
    pair["candidate"]["clauses"].extend([
        {"id": "help", "location": "8조", "text": "도움말입니다."},
        {"id": "window", "location": "9조", "text": "접수 후 7일 이내에 확인을 요청할 수 있습니다."},
    ])
    cases.append({"id": "help-only", "query": "도움말은 어디서 보나요?", "clause_ids": ["help"], "expected": {}})
    with TestClient(create_app(auth=TestAuth())) as client:
        body = {"pair": pair, "cases": cases}
        response = client.post("/v1/policy-qa/impact", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["selected"] == [{"case_id": "age-70", "clause_ids": ["age"]}]
        assert result["uncovered"] == ["window"]
        assert result["drafts"]
        assert all(draft["evidence"]["quote"] == pair["candidate"]["clauses"][2]["text"] for draft in result["drafts"])
        assert all("expected" not in draft for draft in result["drafts"])
        assert client.post("/v1/policy-qa/impact", json=body).json() == result


def test_impact_flags_stale_citations_when_the_linked_clause_is_removed():
    pair, cases, _, _ = demo_inputs("http://localhost")
    pair["candidate"]["clauses"] = [{"id": "help", "location": "8조", "text": "도움말입니다."}]
    with TestClient(create_app(auth=TestAuth())) as client:
        result = client.post("/v1/policy-qa/impact", json={"pair": pair, "cases": cases}).json()
        assert result["selected"] == [{"case_id": "age-70", "clause_ids": ["age"]}]
        assert result["stale_citations"] == [{"case_id": "age-70", "clause_ids": ["age"]}]
        change = client.post("/v1/policy-qa/changes", json=pair, headers={"x-test-role": "admin"}).json()["id"]
        assert client.post("/v1/policy-qa/suites", json={"change_id": change, "cases": cases}).status_code == 422


def test_demo_requires_explicit_mode_and_produces_exportable_evidence(monkeypatch):
    for name in ("POLICY_QA_DATABASE_URL", "PILOT_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(create_app()) as client:
        assert client.post("/v1/policy-qa/demo/runs", json={"scenario": "bad"}).status_code == 404
    with TestClient(create_app(demo=True)) as client:
        workspace = client.get("/")
        assert workspace.status_code == 200
        assert "Counsel Assist" in workspace.text
        assert client.get("/workbench/app.js").status_code == 200
        assert client.post("/v1/policy-qa/demo/runs", json={"scenario": "bad", "target": "http://example.com"}).status_code == 422
        response = client.post("/v1/policy-qa/demo/runs", json={"scenario": "bad"})
        assert response.status_code == 200
        report = response.json()["report"]
        assert report["gate"] == "BLOCKED" and report["diagnostic_only"]
        assert verify_report(report)
        assert response.json()["markdown"].startswith("# Policy QA")


def test_run_history_returns_only_summaries_from_the_authenticated_tenant():
    pair, cases, target, panel = demo_inputs("http://localhost")
    admin = {"x-test-role": "admin"}
    with TestClient(create_app(auth=TestAuth(), allow_memory_runs=True)) as client:
        change = client.post("/v1/policy-qa/changes", json=pair, headers=admin).json()["id"]
        target_id = client.post("/v1/policy-qa/targets", json=target, headers=admin).json()["id"]
        suite = client.post("/v1/policy-qa/suites", json={"change_id": change, "cases": cases}).json()["id"]
        response = client.post(
            "/v1/policy-qa/runs",
            json={"change_id": change, "suite_id": suite, "target_id": target_id, "panel": panel},
            headers={"Idempotency-Key": "workbench-history"},
        )
        run_id = response.json()["id"]
        history = client.get("/v1/policy-qa/runs").json()
        assert len(history) == 1
        assert history[0]["id"] == run_id and history[0]["status"] == "queued"
        assert "manifest" not in history[0] and "report" not in history[0]
        assert client.get("/v1/policy-qa/runs", headers={"x-test-tenant": "two"}).json() == []


def test_credential_references_require_an_operator_binding_to_the_endpoint(monkeypatch):
    monkeypatch.setenv("POLICY_QA_ALLOWED_ORIGINS", "https://judge.example,https://test.example")
    monkeypatch.delenv("POLICY_QA_CREDENTIAL_BINDINGS", raising=False)
    target = Target(
        url="https://test.example/qa", revision="fixture", knowledge_version="v2", api_key_env="QA_TARGET_TOKEN",
    )
    with pytest.raises(ValueError, match="credential"):
        validate_endpoint(target)
    monkeypatch.setenv("POLICY_QA_CREDENTIAL_BINDINGS", '{"QA_TARGET_TOKEN":"https://test.example"}')
    validate_endpoint(target)
    with pytest.raises(ValueError, match="credential"):
        validate_endpoint(target.model_copy(update={"url": "https://judge.example/qa"}))
    with pytest.raises(ValueError, match="credential"):
        validate_endpoint(target.model_copy(update={"api_key_env": "PILOT_DATABASE_URL"}))


def test_authenticated_api_requires_express_loopback_origin(monkeypatch):
    monkeypatch.delenv("POLICY_QA_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setenv("PILOT_AUTH_MODE", "oidc")
    target = Target(url="http://127.0.0.1:9700/qa", revision="fixture", knowledge_version="v2")
    with pytest.raises(ValueError, match="origin"):
        validate_endpoint(target)
    monkeypatch.setenv("POLICY_QA_ALLOWED_ORIGINS", "http://127.0.0.1:9700")
    validate_endpoint(target)
