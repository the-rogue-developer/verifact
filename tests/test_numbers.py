import random

from verifact.data.numbers import (
    digit_strings,
    find_numbers,
    perturb_claim,
    rewrite_claim,
    same_value_forms,
    string_rule,
    value_rule,
    values,
)
from verifact.labels import REFUTES, SUPPORTS

HEDGES = {"before": ["over", "more than", "about", "लगभग"], "after": ["से अधिक", "तक"]}
SETTINGS = {"hedges": HEDGES, "year_shift": [3, 30], "min_year": 1800, "max_year": 2026,
            "count_factors": [2, 3, 5, 10], "attempts": 6}


def test_finds_latin_devanagari_scaled_currency_and_word_numbers():
    found = {number.text: number for number in find_numbers("In २०१६, Rs 50 lakh and ₹500 notes; पाँच लाख रुपये")}
    assert found["२०१६"].value == 2016 and found["२०१६"].kind == "year" and found["२०१६"].script == "devanagari"
    assert found["Rs 50 lakh"].value == 5_000_000 and found["Rs 50 lakh"].currency
    assert found["₹500"].value == 500
    assert found["पाँच लाख"].value == 500_000 and found["पाँच लाख"].script == "words"
    assert values("1,00,000 members") == {100_000} and values("2.5 crore users") == {25_000_000}


def test_skips_identifiers_ordinals_and_ranges():
    assert find_numbers("COVID-19 spread via 5G in the 21st century, 10-15 people, G20, 5वें दिन") == []
    assert find_numbers("भारत-पाकिस्तान के टी20 मुकाबले") == []  # T20 written in Devanagari is a name


def test_hedged_numbers_are_flagged_and_never_perturbed():
    hedged = find_numbers("Over 100 people came; लगभग 50 लोग; पाँच लाख रुपये तक", HEDGES)
    assert all(number.hedged for number in hedged)
    assert perturb_claim("Over 100 people died.", "Over 100 people died in the flood.", random.Random(0),
                         SETTINGS) is None


def test_perturbation_changes_a_confirmed_number_to_a_value_the_evidence_lacks():
    evidence = "The tsunami of 2004 killed 230,000 people across 14 countries."
    for seed in range(20):
        result = perturb_claim("The 2004 tsunami killed 230,000 people.", evidence, random.Random(seed), SETTINGS)
        assert result and result["claim"] != "The 2004 tsunami killed 230,000 people."
        assert values(result["new_number"]) and not values(result["new_number"]) & values(evidence)
        if result["number_kind"] == "year":
            assert 1800 <= list(values(result["new_number"]))[0] <= 2026
    hindi = perturb_claim("वर्ष २०१६ में नोटबंदी हुई थी।", "नवंबर 2016 में नोटबंदी हुई।", random.Random(1), SETTINGS)
    assert hindi and any("०" <= char <= "९" for char in hindi["new_number"])  # keeps the claim's script


def test_rewrites_keep_the_value_but_break_the_digit_string_rule():
    claim, evidence = "The scheme gives 50 lakh rupees to 2016 winners.", "It gave 50 lakh rupees in 2016."
    rewritten = rewrite_claim(claim, evidence, random.Random(3), SETTINGS)
    assert rewritten and values(rewritten["claim"]) <= values(evidence) | {5.0}
    forms = dict((kind, text) for kind, text in same_value_forms(find_numbers("50 lakh")[0], hindi=False))
    assert forms["scale"] in {"5 million", "5,000,000"}
    assert same_value_forms(find_numbers("2016")[0], hindi=True) == [("script", "२०१६")]
    assert string_rule("वर्ष २०१६ में", "In 2016") == REFUTES and value_rule("वर्ष २०१६ में", "In 2016") == SUPPORTS
    assert string_rule("5 million people", "50 lakh people") == REFUTES
    assert value_rule("5 million people", "50 lakh people") == SUPPORTS
    assert digit_strings("1,00,000 and ५००") == {"100000", "५००"}


def test_small_numbers_become_words_and_rule_reads_them():
    forms = same_value_forms(find_numbers("3 people")[0], hindi=True)
    assert ("word", "तीन") in forms
    assert string_rule("three people were hurt", "3 people were hurt") == REFUTES  # written differently
    assert string_rule("3 people were hurt", "3 people were hurt") == SUPPORTS
    assert value_rule("तीन लोग घायल हुए", "3 people were hurt") == SUPPORTS
    assert value_rule("Water boils at 50 degrees", "Water boils at 100 degrees") == REFUTES
    assert value_rule("No numbers here", "Some 100 numbers") == SUPPORTS
