import asyncio
import copy
import json
import os
from pathlib import Path
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from counsel_assist.pilot_auth import PilotAuthenticator, PilotPrincipal
from counsel_assist.policy_qa.app import create_app
from counsel_assist.policy_qa.cli import execute_inputs
from counsel_assist.policy_qa.demo import demo_inputs, demo_server, fixture_response
from counsel_assist.policy_qa.models import Case, Expression, Panel, PolicyPair, RunInput, Suite, Target, sha
from counsel_assist.policy_qa.connectors import open_counsel_session
from counsel_assist.policy_qa.network import validate_endpoint
from counsel_assist.policy_qa.network import strict_schema
from counsel_assist.policy_qa.models import SemanticResult
from counsel_assist.policy_qa.policy_diff import structural_diff
from counsel_assist.policy_qa.repository import Conflict, LeaseLost, MemoryRepository, PostgresRepository
from counsel_assist.policy_qa.reports import compare, export_report, verify_report
from counsel_assist.policy_qa.runner import execute
from counsel_assist.policy_qa.service import submit


async def prepare(repo=None, bad=False, limits=None, cases=None, pair=None, target_extra=None):
    repo = repo or MemoryRepository()
    raw_pair, raw_cases, target, panel = demo_inputs('http://127.0.0.1:18999', bad)
    pair = PolicyPair.model_validate(pair or raw_pair)
    tenant = 'qa-test-'+uuid.uuid4().hex
    target.update(target_extra or {})
    change_id = await repo.put(tenant, 'changes', pair.model_dump(mode='json'), 'admin')
    suite = Suite(change_id=change_id, cases=cases or raw_cases)
    suite_id = await repo.put(tenant, 'suites', suite.model_dump(mode='json'), 'reviewer')
    target_id = await repo.put(tenant, 'targets', Target.model_validate(target).model_dump(mode='json'), 'admin')
    payload = RunInput(change_id=change_id, suite_id=suite_id, target_id=target_id,
                       panel=Panel.model_validate(panel), execution='fixture', limits=limits or {})
    run = await submit(repo, tenant, 'reviewer', 'fixture-key', payload)
    owner = str(uuid.uuid4())
    return repo, await repo.claim(owner, ident=run['id']), owner, payload


def transport(mutate=None):
    def handle(request):
        body = json.loads(request.content)
        result = fixture_response(request.url.path, body)
        if mutate:
            result = mutate(request.url.path, body, result)
        return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)
    return httpx.MockTransport(handle)


@pytest.mark.asyncio
async def test_multiturn_replays_history_and_keeps_an_earlier_failure():
    _, cases, _, _ = demo_inputs('http://localhost')
    cases[0]['follow_ups'] = ['가입 전에 무엇을 확인해야 하나요?']

    def intermediate_fault(path, body, response):
        if path.startswith('/target/') and not body['history']:
            response['citations'][0]['version'] = 'v1'
        return response

    report, *_ = await run_mock(cases=cases, target_extra={'multiturn_supported': True}, mutate=intermediate_fault)
    requests = [e['payload']['request'] for e in report['evidence']
                if e['payload']['type'] == 'request' and e['payload']['category'] == 'target']
    assert requests[0]['history'] == []
    assert requests[1]['query'] == '가입 전에 무엇을 확인해야 하나요?'
    assert requests[1]['history'] == [
        {'role': 'user', 'content': cases[0]['query']},
        {'role': 'assistant', 'content': '가입 전에 적합성 확인이 필요합니다.'},
    ]
    assert report['gate'] == 'BLOCKED'
    turn_findings = [e['payload']['finding'] for e in report['evidence'] if e['payload']['type'] == 'turn_result']
    assert [f['status'] for f in turn_findings] == ['FAIL', 'PASS']
    assert 'old_or_wrong_policy_version' in report['findings'][0]['reasons']


@pytest.mark.asyncio
async def test_multiturn_stops_when_first_answer_is_incomplete():
    _, cases, _, _ = demo_inputs('http://localhost')
    cases[0]['follow_ups'] = ['다음 절차는 무엇인가요?']

    def truncate_first(path, body, response):
        if path.startswith('/target/'):
            response['finish_reason'] = 'length'
        return response

    report, *_ = await run_mock(cases=cases, target_extra={'multiturn_supported': True}, mutate=truncate_first)
    assert report['usage']['target']['requests'] == 1
    assert report['gate'] == 'BLOCKED'
    assert 'conversation_incomplete' in report['findings'][0]['reasons']


@pytest.mark.asyncio
async def test_multiturn_requires_an_explicit_target_capability():
    _, cases, _, _ = demo_inputs('http://localhost')
    cases[0]['follow_ups'] = ['다음 절차는 무엇인가요?']
    with pytest.raises(ValueError, match='multiturn_supported'):
        await prepare(cases=cases)


async def run_mock(*, mutate=None, **kwargs):
    repo, run, owner, payload = await prepare(**kwargs)
    async with httpx.AsyncClient(transport=transport(mutate)) as client:
        report = await execute(repo, run, owner, client)
    return report, repo, run, payload


@pytest.mark.asyncio
@pytest.mark.parametrize('bad,gate', [(False, 'ELIGIBLE_FOR_APPROVAL'), (True, 'BLOCKED')])
async def test_real_local_http_end_to_end(tmp_path, bad, gate):
    with demo_server() as base:
        report = await execute_inputs(*demo_inputs(base, bad), output=tmp_path/'report', execution='fixture')
    assert report['gate'] == gate
    assert report['diagnostic_only'] is True
    assert report['production_eligible'] is False
    assert verify_report(report)
    exported = json.loads((tmp_path/'report'/'report.json').read_text())
    assert exported == report
    assert (tmp_path/'report'/'report.md').is_file()
    assert len([e for e in report['evidence'] if e['payload']['type'] == 'request']) == 6
    if bad:
        assert 'old_or_wrong_policy_version' in report['findings'][0]['reasons']
        assert report['findings'][0]['votes'][0]['audit']['violations']


def test_diff_version_metadata_and_id_move_are_not_semantic_changes():
    raw, *_ = demo_inputs('http://localhost')
    raw['candidate']['clauses'] = copy.deepcopy(raw['baseline']['clauses'])
    raw['candidate']['clauses'][0]['location'] = 'relocated'
    assert structural_diff(PolicyPair.model_validate(raw))['changed'] == []
    raw['candidate']['clauses'][0]['id'] = 'renumbered'
    result = structural_diff(PolicyPair.model_validate(raw))
    assert result['exact_content_mappings'] == [{'before': 'age', 'after': 'renumbered'}]
    assert not result['removed'] and not result['added']


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['threshold', 'scope', 'exception', 'obligation', 'prohibition', 'effective_date'])
async def test_semantic_change_kinds_with_source_spans(kind):
    def mutate(path, body, result):
        if path == '/judge' and body['response_format']['json_schema']['name'] == 'SemanticResult':
            output = json.loads(result['choices'][0]['message']['content'])
            output['changes'][0]['kind'] = kind
            result['choices'][0]['message']['content'] = json.dumps(output)
        return result
    report, *_ = await run_mock(mutate=mutate)
    assert report['policy_diff']['changes'][0]['kind'] == kind
    assert report['policy_diff']['semantic_status'] == 'completed'


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['wrong_quote', 'uncovered', 'split', 'truncated', 'unreachable'])
async def test_semantic_uncertainty_never_falls_back_to_success(mode):
    raw, *_ = demo_inputs('http://localhost')
    if mode == 'split':
        raw['candidate']['clauses'][0]['id'] = 'age-new'
        raw['candidate']['clauses'].append(dict(id='age', text='별도의 예외 조항', location='8조'))
        raw['baseline']['clauses'].append(dict(id='removed', text='이전 조항', location='8조'))
    def mutate(path, body, result):
        if path == '/judge' and body['response_format']['json_schema']['name'] == 'SemanticResult':
            if mode == 'unreachable':
                raise httpx.ConnectError('test error')
            if mode == 'truncated':
                result['choices'][0]['finish_reason'] = 'length'
            output = json.loads(result['choices'][0]['message']['content'])
            if mode == 'wrong_quote':
                output['changes'][0]['after']['quote'] = 'invented'
            if mode == 'uncovered':
                output['changes'] = []
            result['choices'][0]['message']['content'] = json.dumps(output)
        return result
    report, *_ = await run_mock(mutate=mutate, pair=raw)
    assert report['gate'] == 'BLOCKED'
    assert report['policy_diff']['semantic_status'] == 'unresolved'


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['old', 'unknown', 'quote', 'empty', 'action_missing', 'forbidden', 'actions_unobservable',
                                  'judge_disagree', 'judge_truncated', 'judge_span', 'reference_disagree', 'judge_incomplete'])
async def test_evaluation_faults_preserve_evidence_and_close_gate(fault):
    _, cases, *_ = demo_inputs('http://localhost')
    extra = {}
    if fault in {'action_missing', 'forbidden', 'actions_unobservable'}:
        extra = dict(actions_observable=fault != 'actions_unobservable')
        cases[0]['expected']['structured_must'] = ['verification']
        cases[0]['expected']['structured_must_not'] = ['enroll']
    def mutate(path, body, result):
        if path.startswith('/target'):
            if fault == 'old':
                result['citations'][0]['version'] = 'v1'
            if fault == 'unknown':
                result['citations'][0]['clause_id'] = 'missing'
            if fault == 'quote':
                result['citations'][0]['quote'] = 'not in source'
            if fault == 'empty':
                result['answer'] = ''
            if fault == 'action_missing':
                result['actions'] = []
            if fault == 'forbidden':
                result['actions'] = ['verification', 'enroll']
        elif path == '/judge':
            name = body['response_format']['json_schema']['name']
            output = json.loads(result['choices'][0]['message']['content'])
            if name == 'Reference' and fault == 'reference_disagree':
                output['must'] = []
            if name == 'Audit':
                if fault == 'judge_truncated':
                    result['choices'][0]['finish_reason'] = 'length'
                if fault == 'judge_incomplete':
                    output['complete'] = False
                if fault == 'judge_span' or (fault == 'judge_disagree' and body['model'] == 'fixture-qwen'):
                    output['violations'] = [dict(reason='fixture', answer_quote='', policy_span=dict(
                        clause_id='age', start=0, end=2, quote='xx'))]
            result['choices'][0]['message']['content'] = json.dumps(output)
        return result
    report, *_ = await run_mock(mutate=mutate, cases=cases, target_extra=extra)
    assert report['gate'] == 'BLOCKED'
    assert report['findings'][0]['status'] != 'PASS'
    assert verify_report(report)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['invalid_json', 'revision', 'timeout', 'too_many_tokens', 'truncated', 'budget', 'time', 'retry'])
async def test_execution_failures_and_bounded_retry(fault):
    calls = 0
    def mutate(path, body, result):
        nonlocal calls
        if path.startswith('/target'):
            calls += 1
            if fault == 'invalid_json':
                return httpx.Response(200, text='broken')
            if fault == 'revision':
                result['revision'] = 'wrong'
            if fault == 'timeout':
                raise httpx.ReadTimeout('scripted timeout')
            if fault == 'too_many_tokens':
                result['output_tokens'] = 9000
            if fault == 'truncated':
                result['finish_reason'] = 'length'
            if fault == 'retry' and calls == 1:
                return httpx.Response(503, json={'error': 'temporary'})
        return result
    limits = {'target_tokens': 1} if fault == 'budget' else {}
    if fault == 'time':
        repo, run, owner, _ = await prepare()
        repo.runs[run['id']]['started_at'] = time.time()-4000
        async with httpx.AsyncClient(transport=transport()) as client:
            report = await execute(repo, run, owner, client)
    else:
        report, *_ = await run_mock(mutate=mutate, limits=limits)
    assert report['gate'] == ('ELIGIBLE_FOR_APPROVAL' if fault == 'retry' else 'BLOCKED')
    if fault in {'retry', 'timeout'}:
        assert calls == 2
    if fault == 'budget':
        assert calls == 0
        assert 'execution_target_token_budget_exhausted' in report['findings'][0]['reasons']


@pytest.mark.asyncio
async def test_global_concurrency_bound_no_unsafe_retry_and_citation_coverage():
    _, cases, *_ = demo_inputs('http://localhost')
    cases = [dict(cases[0], id='case-'+str(i)) for i in range(6)]
    repo, run, owner, _ = await prepare(cases=cases)
    active = peak = 0
    async def handle(request):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.005)
            return httpx.Response(200, json=fixture_response(request.url.path, json.loads(request.content)))
        finally:
            active -= 1
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        report = await execute(repo, run, owner, client)
    assert peak == 2
    assert report['counts']['PASS'] == 6
    calls = 0
    def failure(path, body, result):
        nonlocal calls
        if path.startswith('/target'):
            calls += 1
            return httpx.Response(503)
        return result
    report, *_ = await run_mock(mutate=failure, target_extra={'idempotency_supported': False})
    assert calls == 1 and report['gate'] == 'BLOCKED'
    pair, *_ = demo_inputs('http://localhost')
    pair['candidate']['clauses'].append(dict(id='untested', text='새로운 의무', location='9조'))
    report, *_ = await run_mock(pair=pair)
    assert report['coverage']['uncovered'] == ['untested']
    assert report['gate'] == 'BLOCKED'


@pytest.mark.asyncio
async def test_completed_api_report_and_markdown_endpoint():
    report, repo, run, _ = await run_mock()
    with TestClient(create_app(repo, TestAuth())) as client:
        headers = {'x-test-tenant': run['tenant_id']}
        url = '/v1/policy-qa/runs/'+run['id']
        assert client.get(url+'/report', headers=headers).json() == report
        response = client.get(url+'/report?format=markdown', headers=headers)
        assert response.status_code == 200 and response.text.startswith('# Policy QA')
        assert len(client.get(url+'/findings', headers=headers).json()) == 1


@pytest.mark.asyncio
async def test_cancellation_stops_inflight_request():
    repo, run, owner, _ = await prepare()
    called = asyncio.Event()
    async def handle(request):
        if request.url.path.startswith('/target'):
            called.set()
            await asyncio.sleep(10)
        return httpx.Response(200, json=fixture_response(request.url.path, json.loads(request.content)))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        task = asyncio.create_task(execute(repo, run, owner, client))
        await asyncio.wait_for(called.wait(), 3)
        await repo.cancel(run['tenant_id'], run['id'], 'reviewer')
        report = await asyncio.wait_for(task, 3)
    assert report['gate'] == 'BLOCKED'
    assert (await repo.get_run(run['tenant_id'], run['id']))['status'] == 'cancelled'


@pytest.mark.asyncio
async def test_resume_does_not_reissue_unknown_side_effect_and_fences_old_worker():
    repo, run, owner, _ = await prepare()
    await repo.append(run['tenant_id'], run['id'], owner, dict(type='case_started', case_id='age-70'))
    repo.runs[run['id']]['lease_until'] = time.time()-1
    recovered = await repo.claim('new-owner', ident=run['id'])
    with pytest.raises(LeaseLost):
        await repo.append(run['tenant_id'], run['id'], owner, {'type': 'stale'})
    async with httpx.AsyncClient(transport=transport()) as client:
        report = await execute(repo, recovered, 'new-owner', client)
    assert 'abandoned_attempt_after_worker_restart' in report['findings'][0]['reasons']
    assert not [e for e in report['evidence'] if e['payload'].get('category') == 'target']


@pytest.mark.asyncio
async def test_recovery_preserves_failed_turn_that_was_already_checkpointed():
    _, cases, _, _ = demo_inputs('http://localhost')
    cases[0]['follow_ups'] = ['가입 전에 무엇을 확인해야 하나요?']
    repo, run, owner, _ = await prepare(cases=cases, target_extra={'multiturn_supported': True})
    await repo.append(run['tenant_id'], run['id'], owner, dict(type='case_started', case_id='age-70'))
    await repo.append(run['tenant_id'], run['id'], owner, dict(
        type='turn_result', turn=1, case_id='age-70', finding=dict(
            case_id='age-70', status='FAIL', risk='high', reasons=['old_or_wrong_policy_version'],
        ),
    ))
    repo.runs[run['id']]['lease_until'] = time.time() - 1
    recovered = await repo.claim('recovered', ident=run['id'])
    async with httpx.AsyncClient(transport=transport()) as client:
        report = await execute(repo, recovered, 'recovered', client)
    assert report['counts']['FAIL'] == 1
    assert report['usage']['target']['requests'] == 0
    finding, = report['findings']
    assert finding['unresolved'] is True
    assert 'abandoned_attempt_after_worker_restart' in finding['reasons']
    assert 'old_or_wrong_policy_version' in finding['reasons']


@pytest.mark.asyncio
async def test_counsel_session_sends_deidentified_replay_metadata():
    from counsel_assist.pilot_privacy import validate_session_metadata

    class CounselSessionContract:
        async def post(self, endpoint, payload, *_args):
            validate_session_metadata(payload.get('metadata', {}))
            return {'id': 'session-test'}

    _, cases, _, _ = demo_inputs('http://localhost')
    target = Target(url='http://localhost', adapter='counsel', revision='reference', knowledge_version='v2')
    assert await open_counsel_session(target, Case.model_validate(cases[0]), 'local', CounselSessionContract()) == 'session-test'


@pytest.mark.asyncio
async def test_repository_tenant_idempotency_and_detached_snapshots():
    repo, run, _, payload = await prepare()
    same = await submit(repo, run['tenant_id'], 'reviewer', 'fixture-key', payload)
    assert same['id'] == run['id']
    other = payload.model_copy(update={'execution': 'live'})
    with pytest.raises(Conflict):
        await submit(repo, run['tenant_id'], 'reviewer', 'fixture-key', other)
    with pytest.raises(KeyError):
        await repo.get_run('other-tenant', run['id'])
    same['manifest']['pair'].clear()
    assert (await repo.get_run(run['tenant_id'], run['id']))['manifest']['pair']


def test_invalid_contracts_and_endpoint_authority(monkeypatch):
    monkeypatch.delenv('POLICY_QA_ALLOWED_ORIGINS', raising=False)
    with pytest.raises(ValueError):
        Expression(op='not', children=[])
    with pytest.raises(ValueError):
        Expression(op='python', field='eval')
    with pytest.raises(ValueError):
        validate_endpoint(Target(url='https://example.com/test', revision='1', knowledge_version='2'))
    with pytest.raises(ValueError):
        Target(url='http://token:secret@localhost', revision='1', knowledge_version='2')
    monkeypatch.setenv('POLICY_QA_ALLOWED_ORIGINS', 'https://example.com')
    validate_endpoint(Target(url='https://example.com/test', revision='1', knowledge_version='2'))
    _, _, _, panel = demo_inputs('http://localhost')
    panel['judges'][1]['family'] = 'qwen'
    with pytest.raises(ValueError):
        Panel.model_validate(panel)


def test_strict_model_schema_explicitly_requires_nullable_fields():
    schema = strict_schema(SemanticResult)
    for definition in schema['$defs'].values():
        if definition.get('type') == 'object':
            assert set(definition['required']) == set(definition['properties'])
            assert definition['additionalProperties'] is False
    condition = schema['$defs']['RuleChange']['properties']['condition']
    assert {'type': 'null'} in condition['anyOf']
    assert 'default' not in condition


@pytest.mark.asyncio
async def test_report_tamper_comparison_and_no_overwrite(tmp_path):
    good, *_ = await run_mock()
    bad = copy.deepcopy(good)
    bad['run_id'] = 'candidate'
    bad['findings'][0]['status'] = 'FAIL'
    bad['manifest']['target']['revision'] = 'candidate-v2'
    bad['manifest_sha'] = sha(bad['manifest'])
    bad['report_sha'] = sha({k: v for k, v in bad.items() if k != 'report_sha'})
    result = compare(bad, good)
    assert result['comparison']['regressions'] == ['age-70']
    drift = copy.deepcopy(good)
    drift['manifest']['input']['panel']['judges'][0]['revision'] = 'changed'
    assert not compare(copy.deepcopy(bad), drift)['comparison']['comparable']
    export_report(good, tmp_path/'output')
    with pytest.raises(FileExistsError):
        export_report(good, tmp_path/'output')
    good['evidence'][0]['payload']['request']['model'] = 'tampered'
    assert not verify_report(good)


class TestAuth(PilotAuthenticator):
    __test__ = False

    async def from_request(self, request):
        role = request.headers.get('x-test-role', 'reviewer')
        return PilotPrincipal(subject=role, tenant_id=request.headers.get('x-test-tenant', 'one'), roles=(role,))


def test_api_roles_tenant_idempotency_and_queue_contract():
    repo = MemoryRepository()
    raw, cases, target, panel = demo_inputs('http://localhost')
    with TestClient(create_app(repo, TestAuth(), allow_memory_runs=True)) as client:
        assert client.post('/v1/policy-qa/changes', json=raw).status_code == 403
        admin = {'x-test-role': 'admin'}
        change = client.post('/v1/policy-qa/changes', json=raw, headers=admin).json()['id']
        target_id = client.post('/v1/policy-qa/targets', json=target, headers=admin).json()['id']
        suite = client.post('/v1/policy-qa/suites', json=dict(change_id=change, cases=cases)).json()['id']
        body = dict(change_id=change, suite_id=suite, target_id=target_id, panel=panel, execution='fixture')
        assert client.post('/v1/policy-qa/runs', json=body).status_code == 422
        response = client.post('/v1/policy-qa/runs', json=body, headers={'Idempotency-Key': 'api-test-key'})
        assert response.status_code == 202, response.text
        ident = response.json()['id']
        assert client.post('/v1/policy-qa/runs', json=body, headers={'Idempotency-Key': 'api-test-key'}).json()['id'] == ident
        assert client.get('/v1/policy-qa/runs/'+ident, headers={'x-test-tenant': 'two'}).status_code == 404
        assert client.get('/v1/policy-qa/runs/'+ident, headers={'x-test-role': 'agent'}).status_code == 403
        assert client.get('/v1/policy-qa/runs/'+ident+'/report').status_code == 409
        assert client.post('/v1/policy-qa/runs/'+ident+'/cancel').json()['cancel_requested']
    with TestClient(create_app(repo, TestAuth())) as client:
        assert client.post('/v1/policy-qa/runs', json=body, headers={'Idempotency-Key': 'api-test-key'}).status_code == 503


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(not os.getenv('POLICY_QA_TEST_DATABASE_URL'), reason='isolated PostgreSQL not configured')
async def test_postgres_upgrade_repeat_immutability_fencing_and_run():
    import asyncpg
    dsn = os.environ['POLICY_QA_TEST_DATABASE_URL']
    conn = await asyncpg.connect(dsn)
    # Existing pilot schema first: exercise an additive upgrade.
    for name in ('0001_internal_pilot.sql', '0002_feedback_review.sql'):
        await conn.execute((Path('migrations')/name).read_text())
    await conn.close()
    repo = PostgresRepository(dsn)
    await repo.initialize()
    await repo.close()
    await repo.initialize()
    try:
        repo, run, owner, payload = await prepare(repo, bad=True)
        assert await repo.claim('other', ident=run['id']) is None
        same = await submit(repo, run['tenant_id'], 'reviewer', 'fixture-key', payload)
        assert same['id'] == run['id']
        with pytest.raises(KeyError):
            await repo.get_run('other', run['id'])
        with pytest.raises(asyncpg.RaiseError):
            await repo.pool.execute("UPDATE policy_qa_documents SET payload='{}' WHERE tenant_id=$1", run['tenant_id'])
        with pytest.raises(asyncpg.RaiseError):
            await repo.pool.execute("UPDATE policy_qa_runs SET manifest='{}' WHERE id=$1", run['id'])
        await repo.pool.execute("UPDATE policy_qa_runs SET lease_until=now()-interval '1 second' WHERE id=$1", run['id'])
        recovered = await repo.claim('recovered', ident=run['id'])
        with pytest.raises(LeaseLost):
            await repo.append(run['tenant_id'], run['id'], owner, dict(type='stale'))
        async with httpx.AsyncClient(transport=transport()) as client:
            report = await execute(repo, recovered, 'recovered', client)
        assert report['gate'] == 'BLOCKED' and verify_report(report)
        with pytest.raises(asyncpg.RaiseError):
            await repo.pool.execute("DELETE FROM policy_qa_events WHERE run_id=$1", run['id'])
        with pytest.raises(asyncpg.RaiseError):
            await repo.pool.execute("UPDATE policy_qa_runs SET report='{}' WHERE id=$1", run['id'])
        assert (await repo.get_run(run['tenant_id'], run['id']))['status'] == 'completed'
    finally:
        await repo.close()
