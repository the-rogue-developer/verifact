-- 0001 (M4, PR A): the check log and the API's database role.
--
-- One `checks` row per /verify request that passed the rate limit (also the 422/503/504/500 ones), and one
-- `check_claims` row per extracted claim. There is NO message text, no claim text, no IP address and no
-- Telegram id anywhere: the message appears only as an HMAC (message_hmac), keyed with a file only the API
-- can read, so it can't be confirmed by guessing the text. docs/plans/m4.md, "Check log".
--
-- Rules for every migration (tests/test_migrations.py enforces them; docs/operations.md, "Database"):
--   * expand only: new tables, indexes, views, nullable columns, grants, comments. Never drop, rename,
--     change a column or add a constraint to an existing table: the previous release must keep working
--     against the new schema, because a rollback does not undo migrations.
--   * enum-like columns are plain text without CHECK constraints; the API validates their values.
--   * a file never changes once merged (deploy/migrations/CHECKSUMS).

-- The API's role. NOLOGIN until deploy.sh gives it its password (from secrets/api/db_password) and LOGIN:
-- before that file exists, nobody can log in as it.
CREATE ROLE verifact_app NOLOGIN;
-- A slow or locked database must never hold up the API's writer thread for long.
ALTER ROLE verifact_app SET statement_timeout = '2s';
ALTER ROLE verifact_app SET lock_timeout = '1s';
ALTER ROLE verifact_app SET idle_in_transaction_session_timeout = '10s';

CREATE TABLE checks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at      timestamptz NOT NULL,          -- when the API answered (not when the row was written)
    request_id      uuid NOT NULL UNIQUE,          -- the X-Request-ID the client saw; links check_claims
    channel         text NOT NULL,                 -- web | bot | api
    status          smallint NOT NULL,             -- the HTTP status of the answer
    message_hmac    bytea,                         -- HMAC-SHA256(key, clean_text(message)); never the text
    hmac_key_id     smallint,                      -- which key made message_hmac (key rotation)
    language        text,                          -- en | hi | hi-Latn
    verdict         text,                          -- TRUE | FALSE | PARTLY VERIFIED | UNVERIFIED
    n_claims        smallint,
    cache_hit       boolean,
    latency_ms      integer,
    model_key       text,                          -- the verdict cache's model key (models + config)
    verifier_sha256 text,
    git_sha         text
);
CREATE INDEX checks_created_at ON checks (created_at);   -- retention (1 year) and time-range statistics

-- Linked by request_id, not by checks.id: reading back a generated id (INSERT ... RETURNING) needs SELECT,
-- and the API's role has none. The API already has a unique request id when it writes the row.
CREATE TABLE check_claims (
    request_id       uuid NOT NULL REFERENCES checks (request_id),
    position         smallint NOT NULL,             -- 0, 1, ... in the order the claims were extracted
    label            text NOT NULL,                 -- SUPPORTS | REFUTES | NOT ENOUGH INFO
    confidence       real,
    best_evidence_id text,                          -- a corpus passage id (public Wikipedia text)
    evidence_ids     text[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (request_id, position)
);

-- The API may only add rows: it can't read, change or delete anything (tests/test_migrations.py lists
-- every grant to verifact_app; the real-compose test checks them on a live database).
GRANT INSERT ON checks, check_claims TO verifact_app;

COMMENT ON TABLE checks IS 'One row per /verify that passed the rate limit. No message text: message_hmac only.';
COMMENT ON TABLE check_claims IS 'The claims of a check: labels, confidences and corpus passage ids; no claim text.';
