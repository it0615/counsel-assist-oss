"""Preview linked regression cases and evidence-backed drafts without invoking a model."""

import re

from .models import ImpactInput, sha
from .policy_diff import structural_diff
from .service import validate_case_references


_BOUNDARY = re.compile(
    r"(?<![\d,.])([1-9]\d{0,3})\s*(세|일|시간|개월|년)\s*(?=이내|미만|이하|이상|초과|까지)"
)


def _draft_questions(clause, removed):
    if removed:
        yield 'removed', f'{clause.location}의 이전 기준이 현재도 적용되나요?'
        return
    yield 'missing_information', f'{clause.location}을 적용하려면 어떤 조건을 먼저 확인해야 하나요?'
    matches = list(_BOUNDARY.finditer(clause.text))
    if len(matches) == 1:
        value, unit = matches[0].groups()
        threshold = int(value)
        for nearby in range(threshold - 1, threshold + 2):
            yield 'boundary', f'{clause.location} 기준에서 {nearby}{unit}인 경우에는 어떻게 처리하나요?'


def preview_impact(payload: ImpactInput) -> dict:
    pair, cases = payload.pair, payload.cases
    validate_case_references(pair, cases, allow_baseline_citations=True)
    if len({case.id for case in cases}) != len(cases):
        raise ValueError('duplicate case IDs')
    diff = structural_diff(pair)
    old = {clause.id: clause for clause in pair.baseline.clauses}
    new = {clause.id: clause for clause in pair.candidate.clauses}
    categories = {ident: kind for kind in ('changed', 'added', 'removed') for ident in diff[kind]}
    affected = set(categories)
    selected = []
    stale_citations = []
    covered = set()
    for case in cases:
        stale = set(case.expected.required_citations) - new.keys()
        if stale:
            stale_citations.append(dict(case_id=case.id, clause_ids=sorted(stale)))
        linked = affected.intersection(case.clause_ids)
        if linked:
            selected.append(dict(case_id=case.id, clause_ids=sorted(linked)))
            covered.update(linked)
    uncovered = sorted(affected - covered)
    drafts = []
    for ident in uncovered:
        removed = ident not in new
        clause = old[ident] if removed else new[ident]
        version = pair.baseline.version if removed else pair.candidate.version
        evidence = dict(clause_id=ident, version=version, location=clause.location, quote=clause.text)
        for kind, query in _draft_questions(clause, removed):
            drafts.append(dict(id=sha([version, ident, kind, query])[:16], kind=kind, query=query,
                               clause_ids=[ident], evidence=evidence))
    return dict(structural=diff, clauses=[
        dict(id=ident, kind=categories[ident],
             before=old[ident].model_dump(mode='json') if ident in old else None,
             after=new[ident].model_dump(mode='json') if ident in new else None)
        for ident in sorted(affected)
    ], selected=selected, uncovered=uncovered, stale_citations=stale_citations, drafts=drafts)
