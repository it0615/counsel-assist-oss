"""Immutable documents/events and fenced, resumable run state."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import time
import uuid
from pathlib import Path

from .models import sha


class Conflict(ValueError):
    pass


class LeaseLost(RuntimeError):
    pass


def run_summary(run):
    return dict(id=run['id'], status=run['status'], created_at=run['created_at'],
                finished_at=run['finished_at'], gate=(run['report'] or {}).get('gate'))


class MemoryRepository:
    durable = False

    def __init__(self):
        self.documents = {}
        self.runs = {}
        self.log = {}
        self.lock = asyncio.Lock()

    async def initialize(self):
        pass

    async def close(self):
        pass

    async def put(self, tenant, kind, payload, actor):
        digest = sha(payload)
        self.documents.setdefault((tenant, kind, digest), copy.deepcopy(payload))
        return digest

    async def get(self, tenant, kind, ident):
        return copy.deepcopy(self.documents[(tenant, kind, ident)])

    async def enqueue(self, tenant, actor, key, manifest):
        async with self.lock:
            for run in self.runs.values():
                if (run['tenant_id'], run['actor'], run['idempotency_key']) == (tenant, actor, key):
                    if run['input_sha'] != sha(manifest):
                        raise Conflict('idempotency key payload mismatch')
                    return copy.deepcopy(run)
            ident = str(uuid.uuid4())
            run = dict(id=ident, tenant_id=tenant, actor=actor, idempotency_key=key,
                       input_sha=sha(manifest), manifest=copy.deepcopy(manifest), status='queued',
                       cancel_requested=False, owner=None, lease_until=0, created_at=time.time(),
                       started_at=None, finished_at=None, report=None)
            self.runs[ident] = run
            self.log[ident] = []
            return copy.deepcopy(run)

    async def get_run(self, tenant, ident):
        run = self.runs[ident]
        if run['tenant_id'] != tenant:
            raise KeyError(ident)
        return copy.deepcopy(run)

    async def recent_runs(self, tenant, limit):
        runs = sorted((run for run in self.runs.values() if run['tenant_id'] == tenant),
                      key=lambda run: (run['created_at'], run['id']), reverse=True)
        return [run_summary(run) for run in runs[:limit]]

    async def claim(self, owner, lease=120, ident=None):
        async with self.lock:
            for run in self.runs.values():
                if ident is not None and run['id'] != ident:
                    continue
                if run['status'] == 'queued' or (run['status'] == 'running' and run['lease_until'] < time.time()):
                    run.update(status='running', owner=owner, lease_until=time.time()+lease,
                               started_at=run['started_at'] or time.time())
                    return copy.deepcopy(run)
        return None

    def _owned(self, tenant, ident, owner):
        run = self.runs[ident]
        if (run['tenant_id'] != tenant or run['owner'] != owner or run['status'] != 'running'
                or run['lease_until'] < time.time()):
            raise LeaseLost(ident)
        return run

    async def heartbeat(self, tenant, ident, owner, lease=120):
        async with self.lock:
            self._owned(tenant, ident, owner)['lease_until'] = time.time()+lease

    async def append(self, tenant, ident, owner, payload):
        async with self.lock:
            self._owned(tenant, ident, owner)
            self.log[ident].append(dict(sequence=len(self.log[ident])+1, payload=copy.deepcopy(payload),
                                       content_sha=sha(payload)))

    async def events(self, tenant, ident):
        await self.get_run(tenant, ident)
        return copy.deepcopy(self.log[ident])

    async def cancel(self, tenant, ident, actor):
        async with self.lock:
            await self.get_run(tenant, ident)
            run = self.runs[ident]
            if run['status'] in {'queued', 'running'} and not run['cancel_requested']:
                run['cancel_requested'] = True
                payload = dict(type='cancel_requested', actor=actor)
                self.log[ident].append(dict(sequence=len(self.log[ident])+1, payload=payload, content_sha=sha(payload)))

    async def finish(self, tenant, ident, owner, status, report):
        async with self.lock:
            run = self._owned(tenant, ident, owner)
            # Cancellation racing finalization must not yield a successful gate.
            if run['cancel_requested']:
                status = 'cancelled'
                report = copy.deepcopy(report)
                report['gate'] = 'BLOCKED'
                report['limitations'].append('cancel_requested')
                report['report_sha'] = sha({k: v for k, v in report.items() if k != 'report_sha'})
            run.update(status=status, report=copy.deepcopy(report), finished_at=time.time())


class PostgresRepository:
    durable = True

    def __init__(self, dsn):
        self.dsn = dsn
        self.pool = None

    async def initialize(self):
        import asyncpg
        self.pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=5)
        packaged = Path(__file__).parents[1] / 'pilot_migrations'
        directory = packaged if packaged.is_dir() else Path(__file__).parents[3] / 'migrations'
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(91831003)")
                await conn.execute((directory / '0003_policy_qa.sql').read_text())

    async def close(self):
        if self.pool:
            await self.pool.close()

    @staticmethod
    def _row(row):
        if row is None:
            raise KeyError('not found')
        result = dict(row)
        for name in ('manifest', 'report', 'payload'):
            if isinstance(result.get(name), str):
                result[name] = json.loads(result[name])
        for name in ('created_at', 'started_at', 'finished_at', 'lease_until'):
            if result.get(name) is not None:
                result[name] = result[name].timestamp()
        return result

    async def put(self, tenant, kind, payload, actor):
        digest = sha(payload)
        await self.pool.execute('''INSERT INTO policy_qa_documents(tenant_id,kind,id,payload,content_sha,actor)
            VALUES($1,$2,$3,$4::jsonb,$3,$5) ON CONFLICT DO NOTHING''', tenant, kind, digest, json.dumps(payload), actor)
        return digest

    async def get(self, tenant, kind, ident):
        row = await self.pool.fetchrow('SELECT payload FROM policy_qa_documents WHERE tenant_id=$1 AND kind=$2 AND id=$3', tenant, kind, ident)
        return self._row(row)['payload']

    async def enqueue(self, tenant, actor, key, manifest):
        async with self.pool.acquire() as conn:
            await conn.execute('''INSERT INTO policy_qa_runs(id,tenant_id,actor,idempotency_key,input_sha,manifest)
                VALUES($1,$2,$3,$4,$5,$6::jsonb) ON CONFLICT DO NOTHING''',
                               str(uuid.uuid4()), tenant, actor, key, sha(manifest), json.dumps(manifest))
            row = self._row(await conn.fetchrow('SELECT * FROM policy_qa_runs WHERE tenant_id=$1 AND actor=$2 AND idempotency_key=$3', tenant, actor, key))
            if row['input_sha'] != sha(manifest):
                raise Conflict('idempotency key payload mismatch')
            return row

    async def get_run(self, tenant, ident):
        return self._row(await self.pool.fetchrow('SELECT * FROM policy_qa_runs WHERE tenant_id=$1 AND id=$2', tenant, ident))

    async def recent_runs(self, tenant, limit):
        rows = await self.pool.fetch('''SELECT id, status, created_at, finished_at, report->>'gate' AS gate
            FROM policy_qa_runs WHERE tenant_id=$1 ORDER BY created_at DESC, id DESC LIMIT $2''', tenant, limit)
        return [self._row(row) for row in rows]

    async def claim(self, owner, lease=120, ident=None):
        row = await self.pool.fetchrow('''WITH candidate AS (
            SELECT id FROM policy_qa_runs WHERE ($3::text IS NULL OR id=$3)
            AND (status='queued' OR (status='running' AND lease_until<now()))
            ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
            UPDATE policy_qa_runs r SET status='running',owner=$1,
            lease_until=now()+$2*interval '1 second',started_at=COALESCE(started_at,now())
            FROM candidate c WHERE r.id=c.id RETURNING r.*''', owner, lease, ident)
        return self._row(row) if row else None

    async def heartbeat(self, tenant, ident, owner, lease=120):
        row = await self.pool.fetchrow('''UPDATE policy_qa_runs SET lease_until=now()+$4*interval '1 second'
            WHERE tenant_id=$1 AND id=$2 AND owner=$3 AND status='running' AND lease_until>now() RETURNING id''', tenant, ident, owner, lease)
        if not row:
            raise LeaseLost(ident)

    async def _owned(self, conn, tenant, ident, owner):
        row = await conn.fetchrow('''SELECT * FROM policy_qa_runs WHERE tenant_id=$1 AND id=$2
            AND owner=$3 AND status='running' AND lease_until>now() FOR UPDATE''', tenant, ident, owner)
        if not row:
            raise LeaseLost(ident)
        return row

    async def append(self, tenant, ident, owner, payload):
        async with self.pool.acquire() as conn, conn.transaction():
            await self._owned(conn, tenant, ident, owner)
            await conn.execute('''INSERT INTO policy_qa_events(tenant_id,run_id,payload,content_sha)
                VALUES($1,$2,$3::jsonb,$4)''', tenant, ident, json.dumps(payload), sha(payload))

    async def events(self, tenant, ident):
        await self.get_run(tenant, ident)
        return [self._row(r) for r in await self.pool.fetch('SELECT * FROM policy_qa_events WHERE tenant_id=$1 AND run_id=$2 ORDER BY sequence', tenant, ident)]

    async def cancel(self, tenant, ident, actor):
        async with self.pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow('SELECT * FROM policy_qa_runs WHERE tenant_id=$1 AND id=$2 FOR UPDATE', tenant, ident)
            if not row:
                raise KeyError(ident)
            if row['status'] in {'queued', 'running'} and not row['cancel_requested']:
                await conn.execute('UPDATE policy_qa_runs SET cancel_requested=true WHERE id=$1', ident)
                payload = dict(type='cancel_requested', actor=actor)
                await conn.execute('INSERT INTO policy_qa_events(tenant_id,run_id,payload,content_sha) VALUES($1,$2,$3::jsonb,$4)', tenant, ident, json.dumps(payload), sha(payload))

    async def finish(self, tenant, ident, owner, status, report):
        async with self.pool.acquire() as conn, conn.transaction():
            row = await self._owned(conn, tenant, ident, owner)
            if row['cancel_requested']:
                status = 'cancelled'
                report = copy.deepcopy(report)
                report['gate'] = 'BLOCKED'
                report['limitations'].append('cancel_requested')
                report['report_sha'] = sha({k: v for k, v in report.items() if k != 'report_sha'})
            await conn.execute('UPDATE policy_qa_runs SET status=$2,report=$3::jsonb,finished_at=now() WHERE id=$1', ident, status, json.dumps(report))


def build_repository():
    dsn = os.getenv('POLICY_QA_DATABASE_URL') or os.getenv('PILOT_DATABASE_URL')
    return PostgresRepository(dsn) if dsn else MemoryRepository()
