import pytest

from tools.reasoning_challenge import exact, proof_ok, summarize


def test_echo_or_generic_unknown_is_not_a_proof():
    assert not exact("Le texte évoque le jade ou le mica.", "jade")
    assert not proof_ok({"status": "unknown"}, "unknown", [], [])
    premises = ["Alma est un doril", "Les dorils sont des velins"]
    m = {"intent": "semantic-context", "status": "supported", "hypothetical": True,
         "premise_ids": [1, 2], "context_sources": [{"id": 2, "text": premises[1]}, {"id": 1, "text": premises[0]}]}
    assert proof_ok(m, "supported", [2, 1], premises)
    m["context_sources"][0]["text"] = premises[0]
    assert not proof_ok(m, "supported", [2, 1], premises)


def test_one_correct_twin_is_not_a_solved_problem():
    a = {"mode": "lecture", "group": "pont", "ok": True}
    assert summarize([a, {**a, "ok": False}])["lecture"] == {
        "correct": 1, "questions": 2, "pairs_correct": 0, "pairs": 1}
    with pytest.raises(ValueError, match="incomplete pair"):
        summarize([a])
