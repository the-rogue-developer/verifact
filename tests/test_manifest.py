import hashlib
import json
import runpy
from pathlib import Path

from verifact.experiments.manifest import fingerprint_rows

ROOT = Path(__file__).resolve().parents[1]


def test_data_manifest_writes_and_verifies_relative_file_hashes(tmp_path):
    main = runpy.run_path(str(ROOT / "scripts" / "hash_data.py"))["main"]
    data = tmp_path / "data"
    (data / "sample").mkdir(parents=True)
    (data / ".git").mkdir()
    (data / ".git" / "config").write_text("ignored")
    (data / ".env.local").write_text("ignored")
    source = data / "sample" / "claim.jsonl"
    source.write_bytes(b"abc")
    output = data / "MANIFEST.json"
    args = ["--set", f"manifest.root={data.as_posix()}", f"manifest.output={output.as_posix()}"]

    assert main(args) == 0
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["files"] == [{
        "path": "sample/claim.jsonl", "size_bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest(),
    }]
    before = output.read_bytes()
    assert main(args) == 0
    assert output.read_bytes() == before
    assert main(["--verify", *args]) == 0
    source.write_bytes(b"xyz")
    assert main(["--verify", *args]) == 1
    source.unlink()
    assert main(["--verify", *args]) == 1


def test_effective_rows_are_order_sensitive_and_ignore_key_order():
    first = {"claim": "दावा", "label": "SUPPORTS"}
    second = {"claim": "second", "label": "REFUTES"}
    original = fingerprint_rows([first, second])
    assert original["n"] == 2
    assert original == fingerprint_rows([dict(reversed(list(first.items()))), second])
    assert original != fingerprint_rows([second, first])
    assert original != fingerprint_rows([first])
