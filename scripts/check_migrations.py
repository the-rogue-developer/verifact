"""Check the database migrations (deploy/migrations): expand-only statements, numbering, checksums, and
(in CI) that merged migrations never change.

    python scripts/check_migrations.py                      # the rules (also run by tests/test_migrations.py)
    python scripts/check_migrations.py --base origin/main   # + append-only against the base branch (CI)

Why expand-only: deploy.sh applies migrations before it starts the new API, and a rollback does NOT undo
them. So the previous release must keep working against the newer schema: a migration may only add
(tables, indexes, views, nullable columns, grants, comments). Removing or changing something is done by
hand, a release later, once no running code uses it (docs/operations.md, "Contracting the schema").

Why append-only: deploy.sh records each applied file's SHA-256 and refuses one whose checksum changed, so
editing a merged migration would stop the check log on the server. CHECKSUMS may only grow.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "deploy" / "migrations"
NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
APP_ROLE = "verifact_app"
CONTRACT = ("forbidden in a migration (expand-only). To remove or change something, do it by hand a release "
            "later: docs/operations.md, \"Contracting the schema\"")

ALLOWED = [
    ("CREATE TABLE", re.compile(r"^CREATE TABLE (IF NOT EXISTS )?\w+ \(.*\)$")),
    ("CREATE INDEX", re.compile(r"^CREATE (UNIQUE )?INDEX (IF NOT EXISTS )?\w+ ON \w+ .*$")),
    ("CREATE VIEW", re.compile(r"^CREATE VIEW \w+ .*AS .*$")),
    ("CREATE ROLE ... NOLOGIN", re.compile(r"^CREATE ROLE \w+ NOLOGIN$")),
    ("ALTER ROLE ... SET", re.compile(r"^ALTER ROLE \w+ SET \w+ (=|TO) [^;]+$")),
    ("ADD COLUMN", re.compile(r"^ALTER TABLE \w+ ADD COLUMN (IF NOT EXISTS )?\w+ [^,]+$")),
    ("GRANT", re.compile(r"^GRANT .+ ON (TABLE )?[\w, ]+ TO \w+$")),
    ("COMMENT", re.compile(r"^COMMENT ON (TABLE|COLUMN|VIEW|INDEX) [\w.]+ IS '.*'$")),
]
# Inside an otherwise allowed shape, these still make it a contraction or a risk.
NEVER = re.compile(r"\b(DROP|RENAME|TRUNCATE|DELETE|UPDATE|REVOKE|CONCURRENTLY|OR REPLACE|ALTER COLUMN|"
                   r"ADD CONSTRAINT|SUPERUSER|PASSWORD|LOGIN|BEGIN|COMMIT|ROLLBACK)\b")
NEVER_IN_ADD_COLUMN = re.compile(r"\b(PRIMARY KEY|UNIQUE|CHECK|REFERENCES|GENERATED)\b")


def statements(sql: str) -> list[str]:
    """Split on ; outside quotes, drop -- comments, collapse whitespace. Dollar quoting (functions, DO blocks)
    is refused outright: it can hide anything."""
    out, current, i, quote = [], [], 0, False
    while i < len(sql):
        ch = sql[i]
        if quote:
            current.append(ch)
            if ch == "'":
                quote = False
        elif ch == "'":
            quote = True
            current.append(ch)
        elif sql.startswith("--", i):
            i = sql.find("\n", i)
            if i == -1:
                break
            continue
        elif ch == "$" and re.match(r"\$\w*\$", sql[i:]):
            raise ValueError("dollar-quoted bodies (functions, DO blocks) are not allowed in migrations")
        elif ch == ";":
            out.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    out.append("".join(current))
    return [" ".join(s.split()) for s in out if s.strip()]


def _without_strings_and_parens(statement: str) -> str:
    text = re.sub(r"'[^']*'", "''", statement)
    previous = None
    while previous != text:                               # nested parentheses, innermost first
        previous, text = text, re.sub(r"\([^()]*\)", "()", text)
    return text


def statement_problem(statement: str) -> str | None:
    """None if the statement is allowed, else why not."""
    upper = statement.upper()
    bare = _without_strings_and_parens(upper)
    words = re.sub(r"'[^']*'", "''", upper)                # keywords outside string literals (comments)
    if upper.startswith("GRANT "):
        # UPDATE, DELETE and SELECT are privileges here, not statements. Which privileges the API's role
        # holds is pinned by a test (tests/test_migrations.py); never ALL, PUBLIC or the grant option.
        if re.search(r"\b(ALL|PUBLIC|WITH GRANT OPTION)\b", words):
            return "GRANT ALL / TO PUBLIC / WITH GRANT OPTION: grant only the privileges a role needs"
    elif NEVER.search(words):
        return f"{NEVER.search(words).group(0)}: {CONTRACT}"
    for kind, pattern in ALLOWED:
        if pattern.match(upper if kind in ("CREATE TABLE", "COMMENT") else bare):
            if kind == "ADD COLUMN":
                if NEVER_IN_ADD_COLUMN.search(words):
                    return f"a constraint on an added column: {CONTRACT}"
                if "NOT NULL" in words and "DEFAULT" not in words:
                    return "ADD COLUMN ... NOT NULL needs a DEFAULT, or the previous release's INSERTs fail"
            return None
    return f"not an allowed statement ({', '.join(kind for kind, _ in ALLOWED)}): {CONTRACT}"


def grants(statement: str) -> list[tuple[str, str, str]]:
    """GRANT <privileges> ON <tables> TO <role> -> [(role, privilege, table)]; column lists are kept,
    e.g. ("verifact_app", "UPDATE (rating)", "feedback")."""
    match = re.match(r"^GRANT (.+) ON (?:TABLE )?([\w, ]+) TO (\w+)$", statement, re.I)
    if not match:
        return []
    privileges = [p.strip() for p in re.split(r",(?![^()]*\))", match.group(1))]
    tables = [t.strip() for t in match.group(2).split(",")]
    return [(match.group(3).lower(), " ".join(p.split()).upper().replace("( ", "(").replace(" )", ")"), t.lower())
            for p in privileges for t in tables]


def files(folder: Path = MIGRATIONS) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix == ".sql")


def checksum_lines(folder: Path = MIGRATIONS) -> str:
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files(folder))


def problems(folder: Path = MIGRATIONS) -> list[str]:
    found = []
    paths = files(folder)
    for expected, path in enumerate(paths, start=1):
        match = NAME.match(path.name)
        if not match:
            found.append(f"{path.name}: the name must be NNNN_lower_case_words.sql")
        elif int(match.group(1)) != expected:
            found.append(f"{path.name}: expected number {expected:04d} (numbers are contiguous from 0001)")
        try:
            for statement in statements(path.read_text(encoding="utf-8")):
                problem = statement_problem(statement)
                if problem:
                    found.append(f"{path.name}: {problem}\n    {statement[:120]}")
        except ValueError as error:
            found.append(f"{path.name}: {error}")
        if b"\r" in path.read_bytes():
            found.append(f"{path.name}: CRLF line endings (the server's checksum is over the LF file)")
    listed = (folder / "CHECKSUMS").read_text(encoding="utf-8") if (folder / "CHECKSUMS").exists() else ""
    if listed != checksum_lines(folder):
        found.append("CHECKSUMS does not match the files: append the new file's line "
                     "(python scripts/check_migrations.py --print-checksums); never edit an existing line")
    return found


def append_only_problems(base: dict[str, bytes], head: dict[str, bytes]) -> list[str]:
    """base/head: {file name: bytes} of deploy/migrations on the base branch and in this change."""
    found = []
    for name, data in base.items():
        if name not in head:
            found.append(f"{name} was deleted: merged migrations are never removed")
        elif name == "CHECKSUMS":
            if not head[name].startswith(data):
                found.append("CHECKSUMS: existing lines were changed or removed; it may only grow at the end")
        elif head[name] != data:
            found.append(f"{name} was changed: merged migrations never change (add a new one instead)")
    return found


def _tree(ref: str) -> dict[str, bytes]:
    listing = subprocess.run(["git", "ls-tree", "--name-only", f"{ref}:deploy/migrations"], cwd=ROOT,
                             capture_output=True, text=True)
    if listing.returncode != 0:          # the base has no migrations yet
        return {}
    return {name: subprocess.run(["git", "show", f"{ref}:deploy/migrations/{name}"], cwd=ROOT,
                                 capture_output=True, check=True).stdout
            for name in listing.stdout.split()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="git ref of the base branch: also check that merged files are unchanged")
    parser.add_argument("--print-checksums", action="store_true", help="print what CHECKSUMS should hold")
    args = parser.parse_args(argv)
    if args.print_checksums:
        print(checksum_lines(), end="")
        return 0
    found = problems()
    if args.base:
        head = {p.name: p.read_bytes() for p in MIGRATIONS.iterdir() if p.is_file()}
        found += append_only_problems(_tree(args.base), head)
    for problem in found:
        print(f"migrations: {problem}", file=sys.stderr)
    print(f"migrations: {len(files())} files, {'OK' if not found else f'{len(found)} problem(s)'}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
