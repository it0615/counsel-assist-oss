SELECT pg_advisory_xact_lock(91831003);
CREATE TABLE IF NOT EXISTS policy_qa_documents (
    tenant_id text NOT NULL,
    kind text NOT NULL,
    id text NOT NULL,
    payload jsonb NOT NULL,
    content_sha text NOT NULL,
    actor text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, kind, id)
);
CREATE TABLE IF NOT EXISTS policy_qa_runs (
    id text PRIMARY KEY,
    tenant_id text NOT NULL,
    actor text NOT NULL,
    idempotency_key text NOT NULL,
    input_sha text NOT NULL,
    manifest jsonb NOT NULL,
    status text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued','running','completed','failed','cancelled')),
    cancel_requested boolean NOT NULL DEFAULT false,
    owner text,
    lease_until timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    finished_at timestamptz,
    report jsonb,
    UNIQUE (tenant_id, actor, idempotency_key),
    UNIQUE (tenant_id, id)
);
CREATE TABLE IF NOT EXISTS policy_qa_events (
    sequence bigserial PRIMARY KEY,
    tenant_id text NOT NULL,
    run_id text NOT NULL,
    payload jsonb NOT NULL,
    content_sha text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id,run_id) REFERENCES policy_qa_runs(tenant_id,id)
);
CREATE INDEX IF NOT EXISTS policy_qa_claim_idx ON policy_qa_runs(status, lease_until);
CREATE INDEX IF NOT EXISTS policy_qa_events_run_idx ON policy_qa_events(tenant_id, run_id, sequence);
CREATE OR REPLACE FUNCTION policy_qa_immutable() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'policy QA evidence is append-only';
END;
$$ LANGUAGE plpgsql;
CREATE OR REPLACE FUNCTION policy_qa_run_guard() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'policy QA run cannot be deleted';
    END IF;
    IF OLD.status IN ('completed','failed','cancelled') OR
       ROW(NEW.id,NEW.tenant_id,NEW.actor,NEW.idempotency_key,NEW.input_sha,NEW.manifest,NEW.created_at)
       IS DISTINCT FROM
       ROW(OLD.id,OLD.tenant_id,OLD.actor,OLD.idempotency_key,OLD.input_sha,OLD.manifest,OLD.created_at) THEN
        RAISE EXCEPTION 'policy QA manifest and finalized report are immutable';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname='policy_qa_run_immutable') THEN
        CREATE TRIGGER policy_qa_run_immutable BEFORE UPDATE OR DELETE ON policy_qa_runs
        FOR EACH ROW EXECUTE FUNCTION policy_qa_run_guard();
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname='policy_qa_documents_immutable') THEN
        CREATE TRIGGER policy_qa_documents_immutable BEFORE UPDATE OR DELETE ON policy_qa_documents
        FOR EACH ROW EXECUTE FUNCTION policy_qa_immutable();
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname='policy_qa_events_immutable') THEN
        CREATE TRIGGER policy_qa_events_immutable BEFORE UPDATE OR DELETE ON policy_qa_events
        FOR EACH ROW EXECUTE FUNCTION policy_qa_immutable();
    END IF;
END;
$$;
