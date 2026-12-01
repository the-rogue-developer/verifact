"""Write or verify a SHA-256 manifest for the data directory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.manifest import fingerprint_path, write_metadata  # noqa: E402
from verifact.experiments.tracking import EXPERIMENT_CONFIG  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=EXPERIMENT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    settings = load_config(args.config, args.set)["manifest"]
    root = Path(settings["root"])
    output = Path(settings["output"])
    if not root.is_dir():
        parser.error(f"Manifest root is not a directory: {root}")
    resolved_output = output.resolve()
    exclude = resolved_output.relative_to(root.resolve()).as_posix() if resolved_output.is_relative_to(root.resolve()) else None
    manifest = {"schema_version": 1, **fingerprint_path(root, exclude=exclude)}
    if args.verify:
        if manifest != json.loads(output.read_text(encoding="utf-8")):
            print(f"Manifest differs from current files: {output}", file=sys.stderr)
            return 1
        print(f"Verified {output}")
    else:
        write_metadata(output, manifest)
        print(f"Wrote {output} ({len(manifest['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
