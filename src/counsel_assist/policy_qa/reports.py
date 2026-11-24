"""Pure gate computation and self-verifiable report exports."""
from __future__ import annotations

import json
from pathlib import Path

from .models import sha


def build_report(run, events, diff, findings, limitations):
    manifest = run['manifest']
    expected_ids = {c['id'] for c in manifest['suite']['cases']}
    actual_ids = {f['case_id'] for f in findings}
    limitations = list(limitations)
    if expected_ids != actual_ids or len(findings) != len(expected_ids):
        limitations.append('missing_case_results')
    if diff.get('unresolved'):
        limitations.append('semantic_diff_unresolved')
    changed = set(diff.get('structural', {}).get('changed', []) + diff.get('structural', {}).get('added', [])
                  + diff.get('structural', {}).get('removed', []))
    tested = {clause for case in manifest['suite']['cases'] for clause in case['clause_ids']}
    uncovered = sorted(changed-tested)
    if uncovered:
        limitations.append('changed_clause_coverage_incomplete')
    if any(e['content_sha'] != sha(e['payload']) for e in events):
        limitations.append('evidence_digest_mismatch')
    if any(any(r in {'citations_not_observable', 'actions_not_observable'} for r in f['reasons']) for f in findings):
        limitations.append('required_dimension_not_observable')
    if any(any(r in {'incomplete_answer_audit', 'invalid_judge_evidence', 'target_output_incomplete_or_unobservable'} or
               (r.startswith('judge_') and r != 'judge_disagreement') for r in f['reasons']) for f in findings):
        limitations.append('required_evaluation_evidence_incomplete')
    high = any(f['risk'] in {'high', 'critical'} and (f['status'] != 'PASS' or f['unresolved']) for f in findings)
    gate = 'BLOCKED' if limitations or high else (
        'REVIEW_REQUIRED' if any(f['status'] != 'PASS' or f['unresolved'] for f in findings) else 'ELIGIBLE_FOR_APPROVAL')
    reservations = [e['payload'] for e in events if e['payload'].get('type') == 'request']
    pair = manifest['pair']
    report = dict(schema_version='policy-qa-report-v1', run_id=run['id'],
                  tenant_id=run['tenant_id'], gate=gate,
                  diagnostic_only=manifest['input']['execution'] == 'fixture' or any(
                      pair[p]['origin'] == 'synthetic' for p in ('baseline', 'candidate')) or any(
                      c['origin'] == 'synthetic' for c in manifest['suite']['cases']),
                  production_eligible=False, human_validated=False, annotation_origin='ai_judge',
                  comparison_mode='new_policy_potential_violation',
                  target_revision_assurance='operator_declared_and_adapter_observed_not_independently_attested',
                  manifest=manifest, manifest_sha=sha(manifest), policy_diff=diff,
                  coverage=dict(changed_clause_ids=sorted(changed), tested_clause_ids=sorted(tested), uncovered=uncovered),
                  counts={status: sum(f['status'] == status for f in findings) for status in ('PASS', 'WARN', 'FAIL')},
                  unresolved=sum(f['unresolved'] for f in findings), findings=findings,
                  evidence=events, evidence_sha=sha(events), limitations=sorted(set(limitations)),
                  usage={category: dict(requests=sum(r['category'] == category for r in reservations),
                      reserved_tokens=sum(r['reserved_tokens'] for r in reservations if r['category'] == category))
                      for category in ('target', 'judge')})
    report['report_sha'] = sha(report)
    return report


def verify_report(report):
    return (report.get('report_sha') == sha({k: v for k, v in report.items() if k != 'report_sha'})
            and report.get('manifest_sha') == sha(report['manifest'])
            and report.get('evidence_sha') == sha(report['evidence'])
            and all(e['content_sha'] == sha(e['payload']) for e in report['evidence']))


def compare(report, baseline):
    def identity(r):
        m = r['manifest']
        return (m['pair'], m['suite'], m['input']['panel'], m['evaluator_revision'], m['gate_revision'],
                m['input']['execution'], m['target']['adapter'], m['target']['knowledge_version'],
                m['target']['citations_observable'], m['target']['actions_observable'])
    if (not verify_report(baseline) or identity(report) != identity(baseline)
            or report['limitations'] or baseline['limitations'] or report['unresolved'] or baseline['unresolved']):
        report['comparison'] = dict(comparable=False, reason='conditions_or_evidence_not_comparable')
    else:
        previous = {f['case_id']: f for f in baseline['findings']}
        if set(previous) != {f['case_id'] for f in report['findings']}:
            report['comparison'] = dict(comparable=False, reason='case_set_mismatch')
        else:
            report['comparison_mode'] = 'declared_target_revision_comparison'
            report['comparison'] = dict(comparable=True, baseline_run_id=baseline['run_id'],
                regressions=[f['case_id'] for f in report['findings'] if f['status'] == 'FAIL' and previous[f['case_id']]['status'] == 'PASS'],
                improvements=[f['case_id'] for f in report['findings'] if f['status'] == 'PASS' and previous[f['case_id']]['status'] == 'FAIL'])
    report['report_sha'] = sha({k: v for k, v in report.items() if k != 'report_sha'})
    return report


def markdown(report):
    if not verify_report(report):
        raise ValueError('report evidence integrity failed')
    # Untrusted evidence is fenced with a delimiter longer than any content run.
    raw = json.dumps(report, ensure_ascii=False, indent=2)
    longest = max((len(part) for part in __import__('re').findall(r'`+', raw)), default=0)
    fence = '`' * max(3, longest+1)
    lines = ['# Policy QA 실행 보고서', '', f"판정: **{report['gate']}**", '',
             'AI 기준 진단·승인 권고입니다. 운영 승인·배포 권한이나 사람 정답 대비 정확도가 아닙니다.', '',
             f"PASS {report['counts']['PASS']} / WARN {report['counts']['WARN']} / FAIL {report['counts']['FAIL']}",
             f"미해결: {report['unresolved']} · 진단 전용: {report['diagnostic_only']}", '',
             '## 사례별 결과', '']
    for f in report['findings']:
        # JSON escaping also keeps arbitrary case IDs out of Markdown syntax.
        lines.append(fence+'json\n'+json.dumps(f, ensure_ascii=False, indent=2)+'\n'+fence)
    lines += ['', '## 실행·정책·요청/응답·판정 전체 증거', '', fence+'json', raw, fence, '']
    return '\n'.join(lines)


def export_report(report, directory):
    if not verify_report(report):
        raise ValueError('report evidence integrity failed')
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    outputs = {'report.json': report, 'manifest.json': report['manifest'], 'evidence.json': report['evidence']}
    for name, data in outputs.items():
        with (path/name).open('x', encoding='utf-8') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    with (path/'report.md').open('x', encoding='utf-8') as handle:
        handle.write(markdown(report))
