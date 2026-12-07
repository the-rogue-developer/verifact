"""Request and response models. FastAPI turns these into the OpenAPI spec
(docs/openapi.json, written by scripts/export_openapi.py)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# A hard ceiling for the schema. The configured limit (api.max_chars, applied after
# cleaning) is lower and is checked in the route, where the config is known.
SCHEMA_MAX_CHARS = 10000


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=SCHEMA_MAX_CHARS,
                      description="The message to check (English, Hindi or Hinglish). At most api.max_chars "
                                  "characters after cleaning (2,000 by default).",
                      examples=["Ranchi is the capital of Bihar."])
    include_retrieved: bool = Field(False, description="Also return every passage retrieved before the relevance "
                                                       "floor, for debugging.")


class Evidence(BaseModel):
    passage_id: str
    title: str | None = None
    text: str
    url: str | None = None
    source: str | None = None
    licence: str | None = None
    language: str | None = None
    rerank_score: float | None = Field(None, description="Cross-encoder score; the relevance floor applies to it.")
    probabilities: dict[str, float] | None = Field(None, description="Verifier probabilities for this passage.")


class ClaimResult(BaseModel):
    claim: str
    label: str = Field(..., description="SUPPORTS, REFUTES or NOT ENOUGH INFO")
    confidence: float
    reason: str | None = None
    best_evidence_id: str | None = None
    evidence: list[Evidence]
    retrieved: list[Evidence] | None = None


class ModelInfo(BaseModel):
    verifier_sha256: str
    verifier_backend: str
    reranker: str
    reranker_backend: str
    dense_model: str


class VerifyResponse(BaseModel):
    request_id: str
    verdict: str = Field(..., description="TRUE, FALSE, PARTLY VERIFIED or UNVERIFIED")
    confidence: float
    language: str
    note: str = ""
    claims: list[ClaimResult]
    model: ModelInfo
    cached: bool
    latency_ms: float
    check_id: str | None = Field(None, description="Pass it to POST /feedback to rate this result (for 24 hours). "
                                                   "New on every answer; null when feedback is off on this server.")


COMMENT_MAX_CHARS = 280
Reason = Literal["wrong_verdict", "claim_wrong", "evidence_not_relevant", "claims_split_wrong", "outdated", "other"]


class FeedbackRequest(BaseModel):
    # No claim or message text can be sent: the server stores its own copy of the check's claims.
    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{22}$", description="From the /verify answer.")
    rating: Literal["up", "down"]
    reason: Reason | None = Field(None, description="What was wrong (usually with a down rating).")
    comment: str | None = Field(None, max_length=COMMENT_MAX_CHARS,
                                description="Optional. Phone numbers, emails, links, @handles and ID numbers "
                                            "are removed before it is stored.")


class FeedbackResponse(BaseModel):
    request_id: str
    saved: bool = Field(..., description="Always true: a vote that could not be stored gets a 503 instead.")


class Health(BaseModel):
    status: str = Field(..., description="ok, loading or failed")
    cache: str
    cache_reachable: bool
    error: str | None = None
    database: str = Field("not_configured", description="The check log's database: ok, down, starting (the "
                                                        "first seconds) or not_configured. Never affects the "
                                                        "status code.")
    database_dropped: int = Field(0, description="Check-log records dropped since the start (database down, "
                                                 "slow, or the queue full).")


class Version(BaseModel):
    app_version: str
    git_sha: str | None
    model: dict
    started_at: str


class ErrorBody(BaseModel):
    detail: str
    request_id: str | None = None
