"""Structural matching plus separately qualified semantic interpretation."""
from .models import PolicyPair, SemanticResult, Span, sha
from .network import ExecutionStopped, RemoteError, model_call


def valid_span(span: Span, policy):
    clause = next((c for c in policy.clauses if c.id == span.clause_id), None)
    return bool(clause and 0 <= span.start < span.end <= len(clause.text)
                and clause.text[span.start:span.end] == span.quote)


def structural_diff(pair: PolicyPair):
    old = {c.id: c for c in pair.baseline.clauses}
    new = {c.id: c for c in pair.candidate.clauses}
    changed = [key for key in sorted(old.keys() & new.keys()) if
               (old[key].text, old[key].effective_from, old[key].effective_to) !=
               (new[key].text, new[key].effective_from, new[key].effective_to)]
    removed, added = sorted(old.keys()-new.keys()), sorted(new.keys()-old.keys())
    mappings = []
    for key in list(removed):
        matches = [n for n in added if (old[key].text, old[key].effective_from, old[key].effective_to) ==
                   (new[n].text, new[n].effective_from, new[n].effective_to)]
        if len(matches) == 1 and sum(old[r].text == new[matches[0]].text for r in removed) == 1:
            mappings.append({'before': key, 'after': matches[0]})
            removed.remove(key)
            added.remove(matches[0])
    return dict(baseline_sha=sha(pair.baseline), candidate_sha=sha(pair.candidate),
                changed=changed, removed=removed, added=added, exact_content_mappings=mappings)


async def analyze(pair, panel, network):
    structural = structural_diff(pair)
    unresolved = []
    if structural['added'] and structural['removed']:
        unresolved.append('ambiguous_clause_mapping')
    if not any(structural[k] for k in ('changed', 'removed', 'added')):
        return dict(structural=structural, changes=[], unresolved=[], semantic_status='not_needed')
    try:
        result = await model_call(network, panel.judges[0], SemanticResult,
                                  dict(pair=pair.model_dump(mode='json'), structural=structural),
                                  'Extract threshold, scope, exception, obligation, prohibition and effective_date changes. '
                                  'Cite exact substrings with Python Unicode start/end offsets (end exclusive). '
                                  'Use null before/after only for a genuinely added/removed clause. '
                                  'Account for every changed clause; uncertain interpretation belongs in unresolved.', '__diff__')
        covered_before, covered_after = set(), set()
        for change in result.changes:
            if change.before is None and change.after is None:
                raise ValueError('missing_change_spans')
            if change.before:
                if not valid_span(change.before, pair.baseline):
                    raise ValueError('invalid_before_span')
                covered_before.add(change.before.clause_id)
            if change.after:
                if not valid_span(change.after, pair.candidate):
                    raise ValueError('invalid_after_span')
                covered_after.add(change.after.clause_id)
            if change.before is None and change.after.clause_id not in structural['added']:
                raise ValueError('not_an_added_clause')
            if change.after is None and change.before.clause_id not in structural['removed']:
                raise ValueError('not_a_removed_clause')
        if not set(structural['changed']+structural['removed']) <= covered_before or not set(
            structural['changed']+structural['added']
        ) <= covered_after:
            unresolved.append('semantic_coverage_incomplete')
        unresolved.extend(result.unresolved)
        return dict(structural=structural, changes=[c.model_dump(mode='json') for c in result.changes],
                    unresolved=unresolved, semantic_status='unresolved' if unresolved else 'completed')
    except Exception as exc:
        code = str(exc) if isinstance(exc, (RemoteError, ExecutionStopped)) else type(exc).__name__
        return dict(structural=structural, changes=[], unresolved=unresolved+['semantic_'+code],
                    semantic_status='unresolved')
