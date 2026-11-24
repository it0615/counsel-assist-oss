ALTER TABLE pilot_feedback
    ADD COLUMN IF NOT EXISTS review_status text NOT NULL DEFAULT 'pending';
ALTER TABLE pilot_feedback
    ADD COLUMN IF NOT EXISTS resolution_code text;
ALTER TABLE pilot_feedback
    ADD COLUMN IF NOT EXISTS review_note text;
ALTER TABLE pilot_feedback
    ADD COLUMN IF NOT EXISTS reviewed_by text;
ALTER TABLE pilot_feedback
    ADD COLUMN IF NOT EXISTS reviewed_at timestamptz;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'pilot_feedback_review_status_check'
    ) THEN
        ALTER TABLE pilot_feedback
            ADD CONSTRAINT pilot_feedback_review_status_check
            CHECK (review_status IN ('pending', 'triaged', 'resolved'));
    END IF;
END;
$$;

CREATE INDEX IF NOT EXISTS pilot_feedback_review_queue_idx
    ON pilot_feedback (review_status, created_at DESC);

INSERT INTO pilot_schema_migrations(version)
VALUES ('0002_feedback_review')
ON CONFLICT (version) DO NOTHING;
