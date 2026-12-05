"""The ONNX variant choice and report metrics used by scripts/check_onnx_parity.py."""

import pytest

from verifact.labels import NEI, NLI_LABELS, REFUTES, SUPPORTS
from verifact.serving.parity import macro_f1, median_ms, present_labels, select_variant, spearman

PASS = {"int8_label_agreement": True, "int8_macro_f1_drop": True}


def test_int8_needs_gates_and_a_clear_speedup():
    assert select_variant(PASS, True, {"fp32": 100.0, "int8": 80.0}, 0.15)["variant"] == "int8"
    slow = select_variant(PASS, True, {"fp32": 100.0, "int8": 90.0}, 0.15)
    assert slow["variant"] == "fp32" and "only 10%" in slow["reason"]
    failing = select_variant({**PASS, "int8_macro_f1_drop": False}, True, {"fp32": 100.0, "int8": 10.0}, 0.15)
    assert failing["variant"] == "fp32" and "gate fails" in failing["reason"]


def test_no_onnx_when_the_fp32_export_is_wrong():
    # int8 is quantised from the fp32 graph: a wrong fp32 export means int8 is not trusted either.
    assert select_variant(PASS, False, {"fp32": 100.0, "int8": 10.0}, 0.15)["variant"] == "pytorch"
    assert select_variant({"int8_label_agreement": False}, False, {"fp32": 1.0, "int8": 1.0}, 0.15)["variant"] == "pytorch"
    assert select_variant({}, True, {"fp32": 1.0, "int8": 1.0}, 0.0)["variant"] == "fp32"


def test_macro_f1_uses_only_labels_present_in_gold():
    gold = [SUPPORTS, REFUTES, SUPPORTS, REFUTES]
    assert present_labels(gold) == [label for label in NLI_LABELS if label != NEI]
    # Perfect on a 2-class set is 1.0, not 2/3 from averaging in an empty NEI class.
    assert macro_f1(gold, gold) == pytest.approx(1.0)
    # A stray NEI prediction still costs recall on the class it should have been.
    assert macro_f1(gold, [SUPPORTS, REFUTES, NEI, REFUTES]) < 1.0
    assert present_labels([]) == list(NLI_LABELS)


def test_median_ms_skips_warmup_and_spearman():
    calls = []
    assert median_ms(calls.append, [1, 2, 3, 4], warmup=2) >= 0
    assert calls == [1, 2, 1, 2, 3, 4]
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_onnx_must_also_beat_pytorch():
    # The cross-encoder case: fp32 is exact but slower than PyTorch on 50 x 512-token pairs.
    slower = select_variant({"int8_floor_flip_rate": False}, True, {"pytorch": 3500.0, "fp32": 5600.0, "int8": 4500.0},
                            0.15)
    assert slower["variant"] == "pytorch" and "not faster than PyTorch" in slower["reason"]
    faster = select_variant(PASS, True, {"pytorch": 443.0, "fp32": 372.0, "int8": 360.0}, 0.15)
    assert faster["variant"] == "fp32"


def test_choose_sets_keeps_only_the_named_sets_and_refuses_unknown_ones():
    from verifact.serving.parity import choose_sets

    sets = {"fever_dev": {"path": "f"}, "hindi_test": {"path": "h"}, "test_time": {"path": "t"}}
    assert choose_sets(sets, None) == sets
    assert list(choose_sets(sets, ["hindi_test", "fever_dev"])) == ["fever_dev", "hindi_test"]
    with pytest.raises(ValueError, match="unknown"):
        choose_sets(sets, ["fever_dev", "newsmeter"])
