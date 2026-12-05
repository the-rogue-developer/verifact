"""The /verify work: cache lookup, bounded inference, response shaping.

Inference is CPU-bound and blocking, so it must not run on the event loop (that
would freeze every other request, including /health). It runs in a thread pool
with ``max_concurrent_inference`` workers. Up to ``max_queue`` more requests may
wait; beyond that the API answers 503 at once rather than letting latency pile up.

A timed-out request returns 504. Its thread can't be killed, so the pipeline is given a
checkpoint that it calls between stages (before each claim's retrieval, before re-ranking,
before verification); once the deadline has passed it raises DeadlineExceeded and the rest
of the work is dropped. A request that waited in the queue past its deadline never starts.
Until its thread stops, the request still counts as in flight, so the overload check stays
honest.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from ..pipeline.pipeline import DeadlineExceeded

from .cache import cache_key, model_key


class Busy(Exception):
    """Too many requests are running or waiting."""


def _evidence(passage: dict, probs: dict | None, licences: dict) -> dict:
    return {"passage_id": str(passage.get("id")), "title": passage.get("title"), "text": passage.get("text", ""),
            "url": passage.get("url"), "source": passage.get("source"),
            "licence": licences.get(passage.get("source")), "language": passage.get("lang"),
            "rerank_score": passage.get("rerank_score"), "probabilities": probs}


def response_body(verdict: dict, include_retrieved: bool, licences: dict, info: dict) -> dict:
    claims = []
    for claim in verdict["claims"]:
        best = claim.get("best_evidence")
        item = {"claim": claim["claim"], "label": claim["label"], "confidence": claim["confidence"],
                "reason": claim.get("reason"), "best_evidence_id": str(best["id"]) if best else None,
                "evidence": [_evidence(j["passage"], j["probs"], licences) for j in claim.get("evidence", [])]}
        if include_retrieved:
            retrieved = claim.get("retrieved_passages")
            item["retrieved"] = ([_evidence(p, None, licences) for p in retrieved] if retrieved is not None
                                 else item["evidence"])
        claims.append(item)
    model = {name: info[name] for name in ("verifier_sha256", "verifier_backend", "reranker", "reranker_backend",
                                           "dense_model")}
    return {"verdict": verdict["verdict"], "confidence": verdict["confidence"], "language": verdict["language"],
            "note": verdict.get("note", ""), "claims": claims, "model": model}


class VerifyService:
    def __init__(self, pipeline, info: dict, cache, serving: dict):
        self.pipeline, self.info, self.cache = pipeline, info, cache
        self.licences = serving.get("source_licences", {})
        self.workers = int(serving["max_concurrent_inference"])
        self.capacity = self.workers + int(serving["max_queue"])
        self.timeout = float(serving["request_timeout_s"])
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="verifact-infer")
        self.model_key = model_key(info)
        self.in_flight = 0
        self.abandoned = 0          # requests dropped at a checkpoint after their deadline

    def _run(self, text: str, include_retrieved: bool, deadline: float) -> dict:
        def checkpoint(stage: str) -> None:
            if time.monotonic() > deadline:
                self.abandoned += 1
                raise DeadlineExceeded(stage)

        checkpoint("queued")
        verdict = self.pipeline.verify(text, checkpoint=checkpoint).to_dict()
        return response_body(verdict, include_retrieved, self.licences, self.info)

    def _release(self, future) -> None:
        self.in_flight -= 1
        if not future.cancelled():
            future.exception()      # mark it retrieved: after a 504 nobody awaits this future

    async def verify(self, text: str, include_retrieved: bool = False) -> tuple[dict, bool]:
        key = cache_key(text, self.model_key, include_retrieved)
        hit = await asyncio.to_thread(self.cache.get, key)
        if hit is not None:
            return hit, True
        if self.in_flight >= self.capacity:
            raise Busy()
        self.in_flight += 1
        deadline = time.monotonic() + self.timeout
        future = asyncio.get_running_loop().run_in_executor(self.executor, self._run, text, include_retrieved,
                                                            deadline)
        future.add_done_callback(self._release)
        try:
            body = await asyncio.wait_for(asyncio.shield(future), self.timeout)
        except DeadlineExceeded:
            # The deadline is set just before wait_for starts its clock, so a checkpoint can fire
            # a moment before wait_for does. It is the same timeout: answer 504, not 500.
            raise asyncio.TimeoutError() from None
        await asyncio.to_thread(self.cache.set, key, body)
        return body, False

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
