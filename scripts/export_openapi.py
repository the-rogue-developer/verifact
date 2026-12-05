"""Write the API's OpenAPI spec to docs/openapi.json (no models are loaded).

    python scripts/export_openapi.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.api.app import create_app  # noqa: E402


def main(out: str = "docs/openapi.json") -> dict:
    # A loader that is never called: the spec comes from the routes and schemas alone.
    spec = create_app(loader=lambda cfg: None, env={}).openapi()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}: {sorted(spec['paths'])}")
    return spec


if __name__ == "__main__":
    main(*sys.argv[1:2])
