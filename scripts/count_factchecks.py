"""Count available Fact Check API reviews per publisher and language, then project dataset sizes.

Metadata only: no article is downloaded. Needs FACTCHECK_API_KEY in the environment.

    python scripts/count_factchecks.py --pilot-report data/processed/factchecks/pilot-nli-v2/report.json \
        --out data/processed/factchecks/api_counts.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.data.factchecks import SearchError  # noqa: E402
from verifact.experiments.factcheck_scale import count_available, project_sizes  # noqa: E402
from verifact.experiments.manifest import write_metadata  # noqa: E402


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/factcheck_data.yaml")
    parser.add_argument("--pilot-report", type=Path, help="report.json of a screened pilot replay (for the projection)")
    parser.add_argument("--reuse-counts", type=Path, help="Project from a previous --out file instead of querying again")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--page-cap", type=int, default=400, help="Safety cap on 100-review pages per stratum")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    if args.reuse_counts:
        available = json.loads(args.reuse_counts.read_text(encoding="utf-8"))["available"]
    else:
        try:
            available = count_available(config, page_cap=args.page_cap)
        except SearchError as exc:
            parser.exit(1, f"{exc}\n")
    report = {"available": available}
    if args.pilot_report:
        pilot = json.loads(args.pilot_report.read_text(encoding="utf-8"))
        report.update(pilot_report=str(args.pilot_report),
                      projection_full_profile=project_sizes(available, pilot, config, include_pilot_only=False),
                      projection_with_pilot_only_publishers=project_sizes(available, pilot, config,
                                                                          include_pilot_only=True))
    write_metadata(args.out, report)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
