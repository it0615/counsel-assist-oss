"""Fenced worker execution with durable per-case checkpoints."""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import defaultdict

import httpx

from counsel_assist.pilot_privacy import validate_deidentified_text
from .connectors import invoke, open_counsel_session
from .evaluator import evaluate
from .models import Case, Expected, Finding, Limits, Panel, PolicyPair, RunInput, Suite, Target
from .network import ExecutionStopped, Network, RemoteError
from .policy_diff import analyze
from .repository import MemoryRepository
from .reports import build_report, compare
from .service import submit


def summarize_turns(case, findings, execution_reasons):
    reasons = set(execution_reasons)
    if case.follow_ups and len(findings) < 1 + len(case.follow_ups):
        reasons.add('conversation_incomplete')
    unresolved = bool(reasons) or any(finding.unresolved for finding in findings)
    for finding in findings:
        reasons.update(finding.reasons)
    status = 'FAIL' if any(finding.status == 'FAIL' for finding in findings) else ('WARN' if unresolved else 'PASS')
    votes = [dict(vote, turn=turn) for turn, finding in enumerate(findings, start=1) for vote in finding.votes]
    return Finding(case_id=case.id, risk=case.risk, status=status, reasons=sorted(reasons),
                   unresolved=unresolved, votes=votes)


async def execute_turns(case, target, tenant, pair, panel, network):
    queries = [case.query, *case.follow_ups]
    findings = []
    history = []
    reasons = []
    multi = bool(case.follow_ups)
    try:
        session_id = await open_counsel_session(target, case, tenant, network) if multi and target.adapter == 'counsel' else None
        for turn, query in enumerate(queries, start=1):
            response = await invoke(target, case, tenant, network, query=query, history=history, session_id=session_id)
            event = dict(type='target_result', case_id=case.id, response=response.model_dump(mode='json'))
            if multi:
                event['turn'] = turn
            await network.append(event)
            final_turn = turn == len(queries)
            expected = case.expected if final_turn else Expected(structured_must_not=case.expected.structured_must_not)
            finding = await evaluate(case, response, pair, target, panel, network, query=query,
                                     history=history, expected=expected)
            if not multi:
                return finding
            findings.append(finding)
            await network.append(dict(type='turn_result', case_id=case.id, turn=turn,
                                      finding=finding.model_dump(mode='json')))
            if not final_turn and (response.finish_reason != 'stop' or not response.answer.strip()):
                break
            history.extend([dict(role='user', content=query), dict(role='assistant', content=response.answer)])
    except Exception as exc:
        code = str(exc) if isinstance(exc, (ExecutionStopped, RemoteError)) else type(exc).__name__
        reasons.append('execution_' + code)
    return summarize_turns(case, findings, reasons)


async def execute_ephemeral(pair, cases, target, panel, *, limits=None, execution='live', tenant='qa-local'):
    pair = PolicyPair.model_validate(pair)
    cases = [Case.model_validate(case) for case in cases]
    target, panel = Target.model_validate(target), Panel.model_validate(panel)
    validate_deidentified_text(pair.model_dump_json())
    validate_deidentified_text(json.dumps([case.model_dump(mode='json') for case in cases], ensure_ascii=False))
    repo = MemoryRepository()
    change_id = await repo.put(tenant, 'changes', pair.model_dump(mode='json'), 'local')
    suite = Suite(change_id=change_id, cases=cases)
    suite_id = await repo.put(tenant, 'suites', suite.model_dump(mode='json'), 'local')
    target_id = await repo.put(tenant, 'targets', target.model_dump(mode='json'), 'local')
    payload = RunInput(change_id=change_id, suite_id=suite_id, target_id=target_id, panel=panel,
                       limits=Limits.model_validate(limits or {}), execution=execution)
    run = await submit(repo, tenant, 'local', str(uuid.uuid4()), payload)
    owner = str(uuid.uuid4())
    claimed = await repo.claim(owner, ident=run['id'])
    return await execute(repo, claimed, owner)


async def execute(repository, run, owner, client=None):
    if client is None:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as real:
            return await execute(repository, run, owner, real)
    manifest = run['manifest']
    pair, suite, target = (PolicyPair.model_validate(manifest['pair']),
                           Suite.model_validate(manifest['suite']), Target.model_validate(manifest['target']))
    panel = Panel.model_validate(manifest['input']['panel'])
    network = Network(repository, run, owner, client)
    events = await repository.events(run['tenant_id'], run['id'])
    completed = {e['payload']['finding']['case_id']: e['payload']['finding'] for e in events
                 if e['payload'].get('type') == 'case_result'}
    started = {e['payload']['case_id'] for e in events if e['payload'].get('type') == 'case_started'}
    diffs = [e['payload']['result'] for e in events if e['payload'].get('type') == 'policy_diff']
    checkpointed_turns = defaultdict(list)
    for event in events:
        payload = event['payload']
        if payload.get('type') == 'turn_result':
            checkpointed_turns[payload['case_id']].append(Finding.model_validate(payload['finding']))
    limitations = []

    async def pulse():
        while True:
            await asyncio.sleep(10)
            await repository.heartbeat(run['tenant_id'], run['id'], owner)

    async def work():
        diff = diffs[-1] if diffs else await analyze(pair, panel, network)
        if not diffs:
            await network.append(dict(type='policy_diff', result=diff))

        async def case_work(case):
            if case.id in completed:
                return
            if case.id in started:
                finding = summarize_turns(case, checkpointed_turns[case.id], ['abandoned_attempt_after_worker_restart'])
            else:
                await network.append(dict(type='case_started', case_id=case.id))
                finding = await execute_turns(case, target, run['tenant_id'], pair, panel, network)
            await network.append(dict(type='case_result', finding=finding.model_dump(mode='json')))
            completed[case.id] = finding.model_dump(mode='json')

        semaphore = asyncio.Semaphore(network.limits.concurrency)
        async def bounded(case):
            async with semaphore:
                await case_work(case)
        tasks = [asyncio.create_task(bounded(c)) for c in suite.cases]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return diff

    heartbeat = asyncio.create_task(pulse())
    main = asyncio.create_task(work())
    try:
        done, _ = await asyncio.wait({heartbeat, main}, return_when=asyncio.FIRST_COMPLETED)
        if heartbeat in done:
            # Never let a stale worker publish a report after losing its fence.
            heartbeat.result()
            raise RuntimeError('heartbeat_ended')
        diff = await main
    finally:
        heartbeat.cancel()
        if not main.done():
            main.cancel()
        await asyncio.gather(heartbeat, main, return_exceptions=True)
    events = await repository.events(run['tenant_id'], run['id'])
    for event in events:
        if event['payload'].get('type') == 'request_error':
            # Successful retries are accounted for by the final case finding.
            if event['payload']['error'] in {'cancelled', 'time_budget_exhausted', 'lease_lost'}:
                limitations.append(event['payload']['error'])
    if any(
        any(reason.startswith('execution_') or reason in {'abandoned_attempt_after_worker_restart', 'conversation_incomplete'}
            for reason in finding['reasons'])
        for finding in completed.values()
    ):
        limitations.append('incomplete_execution')
    current = await repository.get_run(run['tenant_id'], run['id'])
    if current['cancel_requested']:
        limitations.append('cancel_requested')
    report = build_report(run, events, diff, [completed[c.id] for c in suite.cases if c.id in completed], limitations)
    baseline_id = manifest['input']['baseline_run_id']
    if baseline_id:
        baseline = await repository.get_run(run['tenant_id'], baseline_id)
        report = compare(report, baseline['report'])
    status = 'cancelled' if current['cancel_requested'] else ('failed' if limitations else 'completed')
    await repository.finish(run['tenant_id'], run['id'], owner, status, report)
    return (await repository.get_run(run['tenant_id'], run['id']))['report']
