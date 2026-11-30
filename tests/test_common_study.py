from tools.common_benchmark import UNKNOWN, grade


def test_scoring_distinguishes_unusable_output_from_refusal_and_evidence():
    assert grade(None, None) == "invalid"
    assert grade(None, "indigo") == "unsupported_on_missing"
    assert grade(None, UNKNOWN) == "justified_refusal"
    assert grade("indigo", UNKNOWN) == "unnecessary_refusal"
    assert grade("- Lin\n- Soie", "- lin - soie") == "wrong"
    assert grade("indigo", " Indigo. ") == "correct"
