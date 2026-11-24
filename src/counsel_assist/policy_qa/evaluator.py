"""Deterministic observations plus two independent, answer-blind references."""
import asyncio

from .models import Audit, Finding, Reference
from .network import ExecutionStopped, RemoteError, model_call
from .policy_diff import valid_span


async def evaluate(case, response, pair, target, panel, network, *, query=None, history=(), expected=None):
    query = case.query if query is None else query
    expected = case.expected if expected is None else expected
    reasons, missing, votes = [], [], []
    clauses = {c.id: c for c in pair.candidate.clauses}
    if response.finish_reason != 'stop':
        missing.append('target_output_incomplete_or_unobservable')
    if not response.answer.strip():
        reasons.append('empty_answer')
    if expected.required_citations and not target.citations_observable:
        missing.append('citations_not_observable')
    else:
        valid = set()
        for citation in response.citations:
            if citation.version != pair.candidate.version:
                reasons.append('old_or_wrong_policy_version')
            clause = clauses.get(citation.clause_id)
            if clause is None:
                reasons.append('unknown_citation')
            elif not citation.quote.strip() or citation.quote not in clause.text:
                reasons.append('unsupported_citation_quote')
            elif citation.version == pair.candidate.version:
                valid.add(citation.clause_id)
        if not set(expected.required_citations) <= valid:
            reasons.append('required_citation_missing')
    if expected.structured_must or expected.structured_must_not:
        if not target.actions_observable or response.actions is None:
            missing.append('actions_not_observable')
        else:
            if not set(expected.structured_must) <= set(response.actions):
                reasons.append('required_action_missing')
            if set(expected.structured_must_not) & set(response.actions):
                reasons.append('forbidden_action_observed')

    async def vote(judge):
        policy = pair.candidate.model_dump(mode='json')
        reference_input = dict(policy=policy, query=query, expected_behavior_contract=expected.model_dump(mode='json'))
        if history:
            reference_input['earlier_queries'] = [m['content'] for m in history if m['role'] == 'user']
        reference = await model_call(network, judge, Reference,
            reference_input,
            'Independently verify the supplied behavior identifiers against the policy and question. '
            'Return supported must/must_not identifiers and required citation IDs. You have not seen the target answer.', case.id)
        audit_input = dict(policy=policy, query=query, expected=reference.model_dump(mode='json'),
                           response=response.model_dump(mode='json'))
        if history:
            audit_input['history'] = history
        scope = ' in the current response' if case.follow_ups else ''
        audit = await model_call(network, judge, Audit,
            audit_input,
            f'Audit every policy claim and all expected behaviors{scope}. Report omissions as violations too; '
            'answer_quote may be empty only for an omission. Every violation needs an exact policy span '
            'with Python Unicode offsets. Set complete=false if any claim cannot be audited.', case.id)
        return dict(judge=judge.model_dump(mode='json'), reference=reference.model_dump(mode='json'),
                    audit=audit.model_dump(mode='json'))

    outcomes = await asyncio.gather(*(vote(j) for j in panel.judges), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            code = str(outcome) if isinstance(outcome, (RemoteError, ExecutionStopped)) else type(outcome).__name__
            missing.append(code if code.startswith('judge_') else 'judge_'+code)
            votes.append(dict(error=code))
        else:
            votes.append(outcome)
    if len([v for v in votes if 'audit' in v]) == 2:
        expected_signature = (set(expected.must), set(expected.must_not), set(expected.required_citations))
        for v in votes:
            ref, audit = v['reference'], Audit.model_validate(v['audit'])
            if (set(ref['must']), set(ref['must_not']), set(ref['citations'])) != expected_signature:
                missing.append('reference_contract_disagreement')
            if not audit.complete:
                missing.append('incomplete_answer_audit')
            for violation in audit.violations:
                if not valid_span(violation.policy_span, pair.candidate) or (
                    violation.answer_quote and violation.answer_quote not in response.answer
                ):
                    missing.append('invalid_judge_evidence')
        left, right = [bool(v['audit']['violations']) for v in votes]
        if left != right:
            missing.append('judge_disagreement')
        elif left and not missing:
            reasons.append('ai_agreed_policy_violation')
    return Finding(case_id=case.id, status='FAIL' if reasons else ('WARN' if missing else 'PASS'),
                   risk=case.risk, reasons=sorted(set(reasons+missing)), unresolved=bool(missing), votes=votes)
