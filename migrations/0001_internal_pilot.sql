CREATE TABLE IF NOT EXISTS pilot_schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pilot_sessions (
    id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    knowledge_version text NOT NULL,
    created_by text NOT NULL,
    created_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    next_event_sequence bigint NOT NULL DEFAULT 0,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    CHECK (expires_at > created_at)
);
CREATE INDEX IF NOT EXISTS pilot_sessions_tenant_created_idx
    ON pilot_sessions (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS pilot_session_events (
    session_id uuid NOT NULL REFERENCES pilot_sessions(id) ON DELETE CASCADE,
    sequence bigint NOT NULL,
    event_type text NOT NULL,
    payload jsonb NOT NULL,
    payload_sha256 char(64) NOT NULL,
    actor_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, sequence)
);

CREATE TABLE IF NOT EXISTS pilot_idempotency (
    session_id uuid NOT NULL REFERENCES pilot_sessions(id) ON DELETE CASCADE,
    idempotency_key text NOT NULL,
    request_sha256 char(64) NOT NULL,
    response jsonb,
    response_sha256 char(64),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, idempotency_key)
);
ALTER TABLE pilot_idempotency
    ADD COLUMN IF NOT EXISTS request_sha256 char(64) NOT NULL
    DEFAULT '0000000000000000000000000000000000000000000000000000000000000000';
ALTER TABLE pilot_idempotency ALTER COLUMN response DROP NOT NULL;
ALTER TABLE pilot_idempotency ALTER COLUMN response_sha256 DROP NOT NULL;

CREATE TABLE IF NOT EXISTS pilot_feedback (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES pilot_sessions(id) ON DELETE CASCADE,
    recommendation_id text NOT NULL,
    outcome text NOT NULL CHECK (outcome IN ('used', 'edited', 'ignored', 'wrong')),
    edited_text text,
    reason text,
    actor_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pilot_feedback_session_idx
    ON pilot_feedback (session_id, created_at);

CREATE TABLE IF NOT EXISTS pilot_audit_events (
    id bigserial PRIMARY KEY,
    tenant_id text NOT NULL,
    actor_id text NOT NULL,
    action text NOT NULL,
    target_type text NOT NULL,
    target_id text NOT NULL,
    reason_code text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    metadata_sha256 char(64) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pilot_audit_tenant_created_idx
    ON pilot_audit_events (tenant_id, created_at DESC);

CREATE OR REPLACE FUNCTION pilot_reject_audit_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'pilot audit events are append-only';
END;
$$;
DROP TRIGGER IF EXISTS pilot_audit_append_only ON pilot_audit_events;
CREATE TRIGGER pilot_audit_append_only
BEFORE UPDATE OR DELETE ON pilot_audit_events
FOR EACH ROW EXECUTE FUNCTION pilot_reject_audit_mutation();

CREATE TABLE IF NOT EXISTS pilot_policy_snapshots (
    tenant_id text NOT NULL,
    version text NOT NULL,
    content_sha256 char(64) NOT NULL,
    node_count integer NOT NULL CHECK (node_count > 0),
    status text NOT NULL CHECK (status IN ('staged', 'active', 'superseded')),
    diff_sha256 char(64) NOT NULL,
    diff_summary jsonb NOT NULL,
    created_by text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    activated_at timestamptz,
    PRIMARY KEY (tenant_id, version)
);
ALTER TABLE pilot_policy_snapshots
    ADD COLUMN IF NOT EXISTS diff_sha256 char(64) NOT NULL DEFAULT '0000000000000000000000000000000000000000000000000000000000000000';
ALTER TABLE pilot_policy_snapshots
    ADD COLUMN IF NOT EXISTS diff_summary jsonb NOT NULL DEFAULT '{}'::jsonb;

CREATE TABLE IF NOT EXISTS pilot_policy_approvals (
    tenant_id text NOT NULL,
    version text NOT NULL,
    reviewer_id text NOT NULL,
    content_sha256 char(64) NOT NULL,
    reason text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, version, reviewer_id),
    FOREIGN KEY (tenant_id, version)
        REFERENCES pilot_policy_snapshots(tenant_id, version) ON DELETE RESTRICT
);

INSERT INTO pilot_schema_migrations(version)
VALUES ('0001_internal_pilot')
ON CONFLICT (version) DO NOTHING;
