"""Test-only adapters. No policy activation or target modification."""
import re

from .models import Endpoint, TargetResponse
from .network import RemoteError


def counsel_endpoint(target, path):
    return Endpoint(url=target.url.rstrip('/')+path, api_key_env=target.api_key_env)


async def open_counsel_session(target, case, tenant, network):
    # Session creation is not retried because the API has no idempotency contract for creates.
    session = await network.post(counsel_endpoint(target, '/v1/sessions'),
                                 dict(tenant_id=tenant, knowledge_version=target.knowledge_version,
                                      metadata={'source': 'deidentified_replay'}),
                                 'target', case.id, 0)
    session_id = session.get('id')
    if not isinstance(session_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', session_id):
        raise RemoteError('invalid_target_session_id')
    return session_id


async def invoke(target, case, tenant, network, *, query=None, history=(), session_id=None):
    query = case.query if query is None else query
    if target.adapter == 'rest':
        payload = dict(case_id=case.id, query=query, knowledge_version=target.knowledge_version,
                       max_output_tokens=target.max_output_tokens)
        if case.follow_ups:
            payload['history'] = list(history)
        raw = await network.post(target, payload,
                                 'target', case.id, target.max_output_tokens,
                                 retry_safe=target.idempotency_supported)
        response = TargetResponse.model_validate(raw)
    else:
        if session_id is None:
            session_id = await open_counsel_session(target, case, tenant, network)
        result = await network.post(counsel_endpoint(target, f'/v1/sessions/{session_id}/utterances'),
                                    dict(channel='customer', text=query, final=True),
                                    'target', case.id, target.max_output_tokens, retry_safe=True)
        rec = result.get('recommendation')
        if not rec:
            raise RemoteError('recommendation_not_observable')
        response = TargetResponse(
            answer=rec['say'], citations=[dict(clause_id=c['node_id'], version=c['version'],
                                              quote=c['excerpt']) for c in rec['citations']],
            # next_actions are recommendations, not observed executed actions.
            actions=None, revision=target.revision, knowledge_version=rec['knowledge_version'],
            output_tokens=len(rec['say'].encode()),
            finish_reason='stop' if rec.get('generation_source') in {
                'approved_template', 'simulation_template', 'evidence_only', 'safe_fallback'
            } else None,
        )
    if response.knowledge_version != target.knowledge_version or response.revision != target.revision:
        raise RemoteError('target_revision_mismatch')
    if response.output_tokens > target.max_output_tokens:
        raise RemoteError('target_output_budget_exceeded')
    return response
