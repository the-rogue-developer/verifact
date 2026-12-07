-- 0002 (M4, PR B): feedback on checks (👍/👎, a reason, an optional comment).
--
-- Stored ONLY when someone rates a check, next to a consent line on the web page and in the bot
-- (docs/plans/m4.md, "PR B"). Unlike the check log, this keeps text: the claims found in the message and
-- the comment, both scrubbed by the API first (verifact.privacy.scrub: phone numbers, emails, links,
-- @handles, UPI IDs, Aadhaar and PAN become [PHONE], [EMAIL], [URL], [HANDLE], [UPI], [ID]).
-- Retention (deploy.sh nightly): the text after 180 days, the whole row after 1 year, like the check log.
--
-- One vote per check: check_id is a random token handed to exactly one requester with the result, so a
-- later vote on the same check replaces the earlier one (INSERT ... ON CONFLICT (check_id) DO UPDATE).
-- No voter identity is stored. Not linked to checks by a foreign key: the check-log row is written in the
-- background and may arrive later than the vote, or not at all (dropped while the database was down).

CREATE TABLE feedback (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,   -- what `deploy.sh review` takes
    check_id        text NOT NULL UNIQUE,          -- the token from /verify (128 random bits); the conflict target
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),   -- the latest vote on this check
    request_id      uuid NOT NULL,                 -- joins checks.request_id (the check log), when that row exists
    channel         text NOT NULL,                 -- web | bot | api
    rating          text NOT NULL,                 -- up | down
    reason          text,                          -- wrong_verdict | claim_wrong | evidence_not_relevant |
                                                   -- claims_split_wrong | outdated | other
    comment         text,                          -- scrubbed, at most 280 characters; NULL after 180 days
    language        text,
    verdict         text,
    model_key       text,
    message_hmac    bytea,                         -- the check log's fingerprint of the message
    hmac_key_id     smallint,
    claims_scrubbed jsonb NOT NULL DEFAULT '{}',   -- what kinds were removed from the claims, e.g. {"phone": 1}
    review_status   text NOT NULL DEFAULT 'new',   -- new | exported | accepted | rejected (owner only)
    reviewed_at     timestamptz,
    text_removed_at timestamptz                    -- when retention removed the claims' and comment's text
);
CREATE INDEX feedback_created_at ON feedback (created_at);       -- retention and the export

CREATE TABLE feedback_claims (
    check_id     text NOT NULL REFERENCES feedback (check_id),
    position     smallint NOT NULL,
    claim        text,                             -- scrubbed claim text; NULL after 180 days
    label        text NOT NULL,                    -- SUPPORTS | REFUTES | NOT ENOUGH INFO
    confidence   real,
    evidence_ids text[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (check_id, position)
);

-- The API's role: still INSERT-only on the check log (0001). On feedback, exactly what the upsert needs,
-- found by trying it on Postgres 19 (docs/plans/m4.md, "Changes made while building PR B"):
--   * INSERT on the columns the API sets (never review_status, reviewed_at or the timestamps' defaults);
--   * UPDATE on the columns a later vote may change;
--   * SELECT on check_id only: ON CONFLICT (check_id) reads it to find the conflicting row. The new values
--     are passed as parameters, not as EXCLUDED.rating: reading EXCLUDED.<column> needs SELECT on it too.
-- feedback_claims rows are written with ON CONFLICT DO NOTHING without a conflict target, which needs no
-- SELECT. Retention, export and review run as the owner on the local socket, never as verifact_app.
GRANT INSERT (check_id, request_id, channel, rating, reason, comment, language, verdict, model_key,
              message_hmac, hmac_key_id, claims_scrubbed) ON feedback TO verifact_app;
GRANT UPDATE (rating, reason, comment, updated_at) ON feedback TO verifact_app;
GRANT SELECT (check_id) ON feedback TO verifact_app;
GRANT INSERT ON feedback_claims TO verifact_app;

COMMENT ON TABLE feedback IS 'Ratings of checks, stored only when given (with consent). Scrubbed text, kept 180 days.';
COMMENT ON TABLE feedback_claims IS 'The scrubbed claims of a rated check, with labels and passage ids.';
