"""Application service shared by API and CLI."""
from .models import PolicyPair, RunInput, Suite, Target, sha
from .network import validate_endpoint


def validate_case_references(pair, cases, *, allow_baseline_citations=False):
    candidates = {c.id for c in pair.candidate.clauses}
    all_clauses = candidates | {c.id for c in pair.baseline.clauses}
    citation_ids = all_clauses if allow_baseline_citations else candidates
    for case in cases:
        if not set(case.clause_ids) <= all_clauses or not set(case.expected.required_citations) <= citation_ids:
            raise ValueError('case references an unknown policy clause')


async def submit(repository, tenant, actor, key, payload: RunInput):
    pair = PolicyPair.model_validate(await repository.get(tenant, 'changes', payload.change_id))
    suite = Suite.model_validate(await repository.get(tenant, 'suites', payload.suite_id))
    target = Target.model_validate(await repository.get(tenant, 'targets', payload.target_id))
    if suite.change_id != payload.change_id:
        raise ValueError('suite/change mismatch')
    if len(suite.cases) > payload.limits.max_cases:
        raise ValueError('case limit exceeded')
    validate_case_references(pair, suite.cases)
    multi = any(case.follow_ups for case in suite.cases)
    if multi and not target.multiturn_supported:
        raise ValueError('multiturn_supported is required for cases with follow-ups')
    for endpoint in [target, *payload.panel.judges]:
        validate_endpoint(endpoint)
    manifest = dict(schema_version='policy-qa-manifest-v1', input=payload.model_dump(mode='json'),
                    pair=pair.model_dump(mode='json'), suite=suite.model_dump(mode='json'),
                    target=target.model_dump(mode='json'),
                    evaluator_revision='policy-qa-multiturn-v1' if multi else 'policy-qa-evaluator-v1.1',
                    gate_revision='policy-qa-gate-v1',
                    semantic_prompt_revision='policy-qa-semantic-v1.1',
                    pair_sha=sha(pair), suite_sha=sha(suite), target_sha=sha(target))
    if payload.baseline_run_id:
        baseline = await repository.get_run(tenant, payload.baseline_run_id)
        if baseline['status'] != 'completed' or not baseline['report']:
            raise ValueError('baseline run must be completed with evidence')
    return await repository.enqueue(tenant, actor, key, manifest)
