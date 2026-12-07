"""Database migrations (deploy/migrations) are expand-only, numbered, checksummed, and give the API's role
nothing but what it needs. The rules live in scripts/check_migrations.py (CI also runs it with --base)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_migrations", ROOT / "scripts" / "check_migrations.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def test_the_repository_migrations_follow_every_rule():
    assert cm.problems() == []


def test_every_privilege_of_the_api_role_is_pinned():
    """Every privilege verifact_app holds, across all migrations. A new grant must be added here on purpose.

    Check log (0001): INSERT only. Feedback (0002, docs/plans/m4.md, change 1): exactly what the upsert
    INSERT ... ON CONFLICT (check_id) DO UPDATE needs: INSERT on the columns the API sets, UPDATE on the
    columns a later vote may change, SELECT on the conflict target only. Nothing on review_status, nothing
    to read the stored text back. tests/test_deploy_compose.py checks the same on a live database."""
    granted = set()
    for path in cm.files():
        for statement in cm.statements(path.read_text(encoding="utf-8")):
            for role, privilege, table in cm.grants(statement):
                assert role == cm.APP_ROLE, f"{path.name}: a grant to {role}"
                granted.add((privilege, table))
    assert granted == {
        ("INSERT", "checks"), ("INSERT", "check_claims"),
        ("INSERT (CHECK_ID, REQUEST_ID, CHANNEL, RATING, REASON, COMMENT, LANGUAGE, VERDICT, MODEL_KEY, "
         "MESSAGE_HMAC, HMAC_KEY_ID, CLAIMS_SCRUBBED)", "feedback"),
        ("UPDATE (RATING, REASON, COMMENT, UPDATED_AT)", "feedback"),
        ("SELECT (CHECK_ID)", "feedback"),
        ("INSERT", "feedback_claims"),
    }


def test_the_feedback_sql_needs_no_more_than_those_grants():
    """The API's statements read only check_id (the conflict target) and never EXCLUDED.<column>, which
    would need SELECT on that column; the claims use DO NOTHING without a target (no SELECT at all)."""
    from verifact.store.feedback import INSERT_FEEDBACK_CLAIM, UPSERT_FEEDBACK

    assert "EXCLUDED" not in UPSERT_FEEDBACK.upper()
    assert "ON CONFLICT (check_id) DO UPDATE SET rating = %s, reason = %s, comment = %s, updated_at = now()"         in UPSERT_FEEDBACK
    assert INSERT_FEEDBACK_CLAIM.endswith("ON CONFLICT DO NOTHING")
    assert "RETURNING" not in UPSERT_FEEDBACK.upper() + INSERT_FEEDBACK_CLAIM.upper()


ALLOWED = [
    "CREATE TABLE feedback (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, note text)",
    "CREATE INDEX feedback_created ON feedback (created_at)",
    "CREATE UNIQUE INDEX feedback_check ON feedback (check_id)",
    "CREATE VIEW daily AS SELECT 1",
    "CREATE ROLE verifact_reader NOLOGIN",
    "ALTER ROLE verifact_app SET statement_timeout = '2s'",
    "ALTER TABLE checks ADD COLUMN client_version text",
    "ALTER TABLE checks ADD COLUMN retries smallint NOT NULL DEFAULT 0",
    "ALTER TABLE checks ADD COLUMN amount numeric(5, 2)",
    "GRANT INSERT ON checks, check_claims TO verifact_app",
    "GRANT SELECT (check_id), UPDATE (rating, reason) ON feedback TO verifact_app",
    "COMMENT ON TABLE checks IS 'one row per check; never DROP it'",
]
FORBIDDEN = [
    "DROP TABLE checks",
    "ALTER TABLE checks DROP COLUMN git_sha",
    "ALTER TABLE checks RENAME COLUMN git_sha TO commit",
    "ALTER TABLE checks RENAME TO check_log",
    "ALTER TABLE checks ALTER COLUMN status TYPE integer",
    "ALTER TABLE checks ADD CONSTRAINT channel_ok CHECK (channel IN ('web', 'bot'))",
    "ALTER TABLE checks ADD COLUMN retries smallint NOT NULL",
    "ALTER TABLE checks ADD COLUMN ref text REFERENCES other (id)",
    "ALTER TABLE checks ADD COLUMN a text, DROP COLUMN b",
    "ALTER TABLE checks ADD COLUMN a text, ADD COLUMN b text",
    "CREATE INDEX CONCURRENTLY x ON checks (status)",
    "CREATE OR REPLACE VIEW daily AS SELECT 2",
    "CREATE ROLE admin LOGIN PASSWORD 'x'",
    "CREATE ROLE admin NOLOGIN SUPERUSER",
    "ALTER ROLE verifact_app PASSWORD 'x'",
    "DELETE FROM checks",
    "UPDATE checks SET channel = 'web'",
    "TRUNCATE checks",
    "REVOKE INSERT ON checks FROM verifact_app",
    "INSERT INTO checks (status) VALUES (200)",
    "BEGIN",
    "SET search_path = evil",
]


@pytest.mark.parametrize("statement", ALLOWED)
def test_expand_statements_are_allowed(statement):
    assert cm.statement_problem(" ".join(statement.split())) is None


@pytest.mark.parametrize("statement", FORBIDDEN)
def test_contracting_or_risky_statements_are_refused(statement):
    problem = cm.statement_problem(statement)
    assert problem is not None


def test_a_refusal_points_to_the_manual_procedure():
    assert "Contracting the schema" in cm.statement_problem("DROP TABLE checks")


def test_dollar_quoted_bodies_are_refused():
    with pytest.raises(ValueError):
        cm.statements("DO $$ BEGIN DROP TABLE checks; END $$;")


def test_statements_ignore_comments_and_semicolons_in_strings():
    sql = "-- DROP TABLE checks;\nCREATE TABLE t (a text); -- trailing\nCOMMENT ON TABLE t IS 'a; b';\n"
    assert cm.statements(sql) == ["CREATE TABLE t (a text)", "COMMENT ON TABLE t IS 'a; b'"]


def write(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir()
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


def test_numbering_names_and_checksums(tmp_path):
    good = write(tmp_path / "good", {"0001_a.sql": "CREATE TABLE a (x text);\n", "0002_b.sql": "CREATE TABLE b (x text);\n"})
    (good / "CHECKSUMS").write_text(cm.checksum_lines(good), encoding="utf-8", newline="\n")
    assert cm.problems(good) == []
    (good / "0001_a.sql").write_text("CREATE TABLE a (x text, y text);\n", encoding="utf-8", newline="\n")
    assert any("CHECKSUMS does not match" in p for p in cm.problems(good))      # an edited migration
    gap = write(tmp_path / "gap", {"0001_a.sql": "CREATE TABLE a (x text);\n", "0003_c.sql": "CREATE TABLE c (x text);\n"})
    (gap / "CHECKSUMS").write_text(cm.checksum_lines(gap), encoding="utf-8", newline="\n")
    assert any("expected number 0002" in p for p in cm.problems(gap))
    bad = write(tmp_path / "bad", {"0001_Bad Name.sql": "CREATE TABLE a (x text);\n"})
    assert any("the name must be" in p for p in cm.problems(bad))


def test_merged_migrations_never_change_or_disappear():
    base = {"0001_a.sql": b"A", "CHECKSUMS": b"1\n"}
    assert cm.append_only_problems(base, {**base, "0002_b.sql": b"B", "CHECKSUMS": b"1\n2\n"}) == []   # appended
    assert "may only grow" in cm.append_only_problems(base, {**base, "CHECKSUMS": b"9\n"})[0]
    assert "was changed" in cm.append_only_problems(base, {"0001_a.sql": b"A2", "CHECKSUMS": b"1\n"})[0]
    assert "was deleted" in cm.append_only_problems(base, {"CHECKSUMS": b"1\n"})[0]


@pytest.mark.parametrize("statement", ["GRANT ALL ON checks TO verifact_app", "GRANT SELECT ON checks TO PUBLIC",
                                       "GRANT INSERT ON checks TO verifact_app WITH GRANT OPTION"])
def test_broad_grants_are_refused(statement):
    assert cm.statement_problem(statement) is not None


def test_column_grants_are_parsed_per_column_list():
    assert cm.grants("GRANT SELECT (check_id), UPDATE (rating, reason) ON feedback TO verifact_app") == [
        ("verifact_app", "SELECT (CHECK_ID)", "feedback"), ("verifact_app", "UPDATE (RATING, REASON)", "feedback")]
