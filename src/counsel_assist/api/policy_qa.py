"""QA routes; production work is queued for a separate PostgreSQL worker."""
import json

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from counsel_assist.pilot_privacy import validate_deidentified_text
from counsel_assist.policy_qa.impact import preview_impact
from counsel_assist.policy_qa.models import ImpactInput, PolicyPair, RunInput, Suite, Target
from counsel_assist.policy_qa.network import validate_endpoint
from counsel_assist.policy_qa.repository import Conflict
from counsel_assist.policy_qa.reports import markdown
from counsel_assist.policy_qa.service import submit, validate_case_references


router = APIRouter(prefix='/v1/policy-qa', tags=['policy-qa'])


async def principal(request: Request):
    auth = request.app.state.pilot_auth
    if auth.enabled and request.method != 'GET' and not auth._bearer(request.headers.get('authorization')):
        raise HTTPException(403, 'QA writes require bearer authentication')
    subject = await auth.from_request(request)
    auth.require(subject, 'reviewer')
    return subject


def repository(request):
    return request.app.state.qa_repository


async def put(request, subject, kind, payload):
    try:
        validate_deidentified_text(json.dumps(payload.model_dump(mode='json'), ensure_ascii=False))
        ident = await repository(request).put(subject.tenant_id, kind, payload.model_dump(mode='json'), subject.subject)
        return dict(id=ident, revision=ident)
    except ValueError:
        raise HTTPException(422, 'invalid or identifying QA input') from None


@router.post('/changes', status_code=201)
async def changes(payload: PolicyPair, request: Request, subject=Depends(principal)):
    request.app.state.pilot_auth.require(subject, 'admin')
    return await put(request, subject, 'changes', payload)


@router.get('/changes/{ident}')
async def change(ident: str, request: Request, subject=Depends(principal)):
    try:
        return await repository(request).get(subject.tenant_id, 'changes', ident)
    except KeyError:
        raise HTTPException(404, 'change not found') from None


@router.post('/impact')
async def impact(payload: ImpactInput, subject=Depends(principal)):
    try:
        validate_deidentified_text(payload.model_dump_json())
        return preview_impact(payload)
    except ValueError:
        raise HTTPException(422, 'invalid clause references, case IDs, or identifying QA input') from None


@router.post('/targets', status_code=201)
async def targets(payload: Target, request: Request, subject=Depends(principal)):
    request.app.state.pilot_auth.require(subject, 'admin')
    try:
        validate_endpoint(payload)
    except ValueError:
        raise HTTPException(422, 'target origin not allowed') from None
    return await put(request, subject, 'targets', payload)


@router.post('/suites', status_code=201)
async def suites(payload: Suite, request: Request, subject=Depends(principal)):
    try:
        pair = PolicyPair.model_validate(await repository(request).get(subject.tenant_id, 'changes', payload.change_id))
        validate_case_references(pair, payload.cases)
    except KeyError:
        raise HTTPException(404, 'change not found') from None
    except ValueError:
        raise HTTPException(422, 'suite clause references invalid') from None
    return await put(request, subject, 'suites', payload)


@router.post('/runs', status_code=202)
async def runs(payload: RunInput, request: Request, idempotency_key: str = Header(min_length=8, max_length=128), subject=Depends(principal)):
    repo = repository(request)
    if not repo.durable and not getattr(request.app.state, 'qa_allow_memory_runs', False):
        raise HTTPException(503, 'configure POLICY_QA_DATABASE_URL and start the QA worker; memory API cannot queue durable work')
    try:
        return await submit(repo, subject.tenant_id, subject.subject, idempotency_key, payload)
    except KeyError:
        raise HTTPException(404, 'QA input not found') from None
    except Conflict:
        raise HTTPException(409, 'idempotency payload conflict') from None
    except ValueError:
        raise HTTPException(422, 'invalid QA run configuration') from None


@router.get('/runs')
async def recent_runs(request: Request, limit: int = Query(default=20, ge=1, le=100), subject=Depends(principal)):
    return await repository(request).recent_runs(subject.tenant_id, limit)


@router.get('/runs/{ident}')
async def run(ident: str, request: Request, subject=Depends(principal)):
    try:
        return await repository(request).get_run(subject.tenant_id, ident)
    except KeyError:
        raise HTTPException(404, 'run not found') from None


@router.post('/runs/{ident}/cancel', status_code=202)
async def cancel(ident: str, request: Request, subject=Depends(principal)):
    current = await run(ident, request, subject)
    if current['actor'] != subject.subject:
        request.app.state.pilot_auth.require(subject, 'admin')
    await repository(request).cancel(subject.tenant_id, ident, subject.subject)
    return await run(ident, request, subject)


@router.get('/runs/{ident}/findings')
async def findings(ident: str, request: Request, subject=Depends(principal)):
    await run(ident, request, subject)
    return [e['payload']['finding'] for e in await repository(request).events(subject.tenant_id, ident)
            if e['payload'].get('type') == 'case_result']


@router.get('/runs/{ident}/report')
async def report(ident: str, request: Request, format: str = 'json', subject=Depends(principal)):
    current = await run(ident, request, subject)
    if not current['report']:
        raise HTTPException(409, 'report not finalized')
    if format == 'markdown':
        return PlainTextResponse(markdown(current['report']), media_type='text/markdown',
                                 headers={'Content-Disposition': 'attachment; filename="policy-qa-report.md"'})
    if format != 'json':
        raise HTTPException(422, 'format must be json or markdown')
    return current['report']
