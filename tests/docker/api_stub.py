"""The REAL VeriFact API with a fake model loader, for tests/test_deploy_compose.py (M4).

Runs inside the API image (verifact-api:ci) in place of `uvicorn verifact.api.app:app`: the image's own
create_app, config, rate limits, Redis cache and check-log writer (psycopg, Postgres on the `data`
network), with a pipeline that answers instantly and loads no model. It also serves the Telegram stand-in
of bot_stub.py on port 8081, so the real bot in the same compose project has someone to poll.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_stub  # noqa: E402 - the Telegram stand-in (STUB_TOKEN / STUB_KEY from the environment)
import uvicorn  # noqa: E402

from verifact.api.app import create_app  # noqa: E402
from verifact.labels import SUPPORTS  # noqa: E402
from verifact.pipeline.aggregate import ClaimVerdict, EvidenceJudgement, aggregate_message  # noqa: E402
from verifact.serving.loader import Loaded  # noqa: E402

PASSAGE = {"id": "p1", "title": "Ranchi", "text": "Ranchi is the capital of Jharkhand.",
           "url": "https://en.wikipedia.org/wiki/Ranchi", "lang": "en", "source": "wikipedia", "score": 0.1,
           "rerank_score": 3.2}
INFO = {"verifier_sha256": "stub0000", "verifier_backend": "stub", "reranker": "stub", "reranker_backend": "stub",
        "dense_model": "stub", "config_sha256": "stub", "threads_per_request": 1, "max_concurrent_inference": 1,
        "corpus_passages": 1}


class FakePipeline:
    def verify(self, message, checkpoint=None):
        probs = {"SUPPORTS": 0.95, "REFUTES": 0.03, "NOT ENOUGH INFO": 0.02}
        claim = ClaimVerdict(message.strip(), SUPPORTS, 0.95, [EvidenceJudgement(PASSAGE, probs)], PASSAGE)
        return aggregate_message([claim], "en")


if __name__ == "__main__":
    bot_stub.serve((8081,))
    app = create_app(loader=lambda cfg: Loaded(FakePipeline(), dict(INFO)))
    # The same address, proxy settings and access log as the compose file's uvicorn command.
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False, proxy_headers=True,
                forwarded_allow_ips="172.30.0.10")
