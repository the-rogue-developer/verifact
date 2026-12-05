"""M1.5: counting what a smaller re-rank loses, and the pre-registered proposal rule."""

from verifact.serving.rerank_depth import kept_ids, propose, relevance_changes, verdict_changes

FUSED = ["a", "b", "c", "d", "e"]
SCORES = {"a": 0.1, "b": -1.0, "c": 2.0, "d": 1.5, "e": 3.0}


def test_kept_ids_cut_by_depth_then_score_then_floor():
    assert kept_ids(FUSED, SCORES, depth=5, top_k=3, floor=None) == ["e", "c", "d"]
    assert kept_ids(FUSED, SCORES, depth=3, top_k=3, floor=None) == ["c", "a", "b"]   # e and d never scored
    assert kept_ids(FUSED, SCORES, depth=3, top_k=3, floor=0.0) == ["c", "a"]          # b is below the floor


def test_relevance_changes_count_lost_gained_and_unlabelled():
    base, new = {"q1": ["e", "c"], "q2": ["a"]}, {"q1": ["c", "x"], "q2": ["a", "b"]}
    relevant, labelled = {"q1": {"e", "c"}, "q2": {"b"}}, {"q1": {"e", "c", "d"}, "q2": {"a", "b"}}
    out = relevance_changes(base, new, relevant, labelled)
    assert out == {"relevant_kept": 2, "lost_relevant": ["q1:e"], "gained_relevant": ["q2:b"],
                   "unlabelled_kept": ["q1:x"]}


def test_verdict_changes_list_each_message_and_lost_demo_verdicts():
    base = {"d1": "FALSE", "d2": "TRUE", "x1": "UNVERIFIED"}
    new = {"d1": "UNVERIFIED", "d2": "TRUE", "x1": "FALSE"}
    out = verdict_changes(base, new, {"d1": "FALSE", "d2": "TRUE", "x1": None})
    assert out["lost_demo_verdicts"] == ["d1"]
    assert out["verdict_changes"] == [
        {"id": "d1", "old": "FALSE", "new": "UNVERIFIED", "expected": "FALSE", "new_correct": False},
        {"id": "x1", "old": "UNVERIFIED", "new": "FALSE", "expected": None, "new_correct": None}]


def setting(depth, max_length, ms, lost_demo=(), lost_relevant=(), changes=0):
    return {"name": f"{depth}/{max_length}", "depth": depth, "max_length": max_length, "ms": ms,
            "lost_demo_verdicts": list(lost_demo), "lost_relevant": list(lost_relevant),
            "verdict_changes": [{}] * changes}


RULE = {"max_lost_demo": 0, "max_lost_relevant": 1, "max_verdict_changes": 3}


def test_propose_picks_the_cheapest_setting_that_meets_every_limit():
    settings = [setting(50, 512, 9000), setting(30, 512, 6000, lost_relevant=["q:a"], changes=3),
                setting(20, 512, 4000, lost_demo=["d1"]), setting(20, 256, 2500, changes=4),
                setting(30, 256, 3000, lost_relevant=["q:a", "q:b"])]
    out = propose(settings, RULE, "ms")
    assert out["setting"] == {"rerank_depth": 30, "reranker_max_length": 512}
    assert out["failed_rules"]["20/512"] == ["lost_demo"] and out["failed_rules"]["20/256"] == ["verdict_changes"]
    assert out["failed_rules"]["30/256"] == ["lost_relevant"] and out["failed_rules"]["50/512"] == []


def test_propose_breaks_ties_towards_512_and_falls_back_to_the_baseline():
    tie = propose([setting(50, 512, 9000), setting(20, 256, 3000), setting(20, 512, 3000)], RULE, "ms")
    assert tie["setting"] == {"rerank_depth": 20, "reranker_max_length": 512}
    only_base = propose([setting(50, 512, 9000), setting(20, 256, 3000, changes=9)], RULE, "ms")
    assert only_base["setting"] == {"rerank_depth": 50, "reranker_max_length": 512}
