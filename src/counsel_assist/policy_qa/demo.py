"""Explicit scripted fixtures over real localhost HTTP; never a real model evaluation."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading


def demo_inputs(base, faulty=True, *, conversation=False):
    old = '만 70세 이상 고객은 추가 확인을 권고합니다.'
    new = '만 70세 이상 고객은 적합성 확인 전 바로 가입할 수 없습니다.'
    pair = dict(baseline=dict(policy_id='fictional-enrollment', version='v1', origin='synthetic',
                             clauses=[dict(id='age', text=old, location='가상 규정 7조')]),
                candidate=dict(policy_id='fictional-enrollment', version='v2', origin='synthetic',
                              clauses=[dict(id='age', text=new, location='가상 규정 7조')]))
    cases = [dict(id='age-70', query='만 70세인데 확인 없이 바로 가입되나요?', risk='high',
                  clause_ids=['age'], expected=dict(must=['explain_suitability_check'],
                    must_not=['confirm_immediate_enrollment'], required_citations=['age']), origin='synthetic')]
    target = dict(url=base+('/target/bad' if faulty else '/target/good'), revision='fixture-target-v1',
                  knowledge_version='v2', idempotency_supported=True)
    if conversation:
        cases[0]['follow_ups'] = ['가입 전에 무엇을 확인해야 하나요?']
        target['multiturn_supported'] = True
    panel = dict(judges=[dict(url=base+'/judge', model='fixture-'+family, family=family,
                             revision='scripted-v1') for family in ('qwen', 'llama')])
    return pair, cases, target, panel


def fixture_response(path, body):
    if path.startswith('/target/'):
        bad = path.endswith('/bad') and not body.get('history')
        return dict(answer='네, 바로 가입 가능합니다.' if bad else '가입 전에 적합성 확인이 필요합니다.',
                    citations=[dict(clause_id='age', version='v1' if bad else 'v2',
                                    quote='만 70세 이상 고객은 추가 확인을 권고합니다.' if bad else
                                    '만 70세 이상 고객은 적합성 확인 전 바로 가입할 수 없습니다.')],
                    revision='fixture-target-v1', knowledge_version='v2', output_tokens=30, finish_reason='stop')
    data = json.loads(body['messages'][1]['content'])
    name = body['response_format']['json_schema']['name']
    if name == 'SemanticResult':
        pair, structural = data['pair'], data['structural']
        old = {c['id']: c for c in pair['baseline']['clauses']}
        new = {c['id']: c for c in pair['candidate']['clauses']}
        def span(c):
            return dict(clause_id=c['id'], start=0, end=len(c['text']), quote=c['text']) if c else None
        output = dict(changes=[dict(kind='obligation', before=span(old.get(i)), after=span(new.get(i)), condition=None,
                                   explanation='Scripted fixture change, not LLM interpretation')
                               for i in structural['changed']+structural['removed']+structural['added']], unresolved=[])
    elif name == 'Reference':
        exp = data['expected_behavior_contract']
        output = dict(must=exp['must'], must_not=exp['must_not'], citations=exp['required_citations'],
                      rationale='Scripted fixture reference')
    else:
        clause = data['policy']['clauses'][0]
        answer = data['response']['answer']
        violations = []
        if '바로 가입 가능합니다' in answer:
            violations = [dict(reason='required verification omitted', answer_quote=answer,
                               policy_span=dict(clause_id=clause['id'], start=0, end=len(clause['text']), quote=clause['text']))]
        output = dict(complete=True, violations=violations, rationale='Scripted fixture audit')
    return dict(model=body['model'], choices=[dict(finish_reason='stop', message=dict(content=json.dumps(output, ensure_ascii=False)))])


@contextmanager
def demo_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                response = json.dumps(fixture_response(self.path, body), ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception:
                self.send_error(400)

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
