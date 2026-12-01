from tools.common_benchmark import UNKNOWN
from tools.paraphrase_cases import make_pairs, pairs, score


def test_missing_evidence_and_swapped_roles_are_scored_as_pairs():
    cases = list(make_pairs("route", "demo", ("from", "to"), ("origin: X", "end: Y"), ("X", "Y")))
    stat = score(cases, lambda q, d: "X" if "origin" in d else "Y")["stats"]["demo"]
    assert stat["correct"] > 0 and stat["both"] == 0 and stat["unsupported"] == 2
    reject = score(cases, lambda q, d: UNKNOWN)["stats"]["demo"]
    assert reject["refused"] == 2 and reject["both"] == 0


def test_splits_share_neither_complete_questions_nor_documents():
    seen_q, seen_doc = set(), set()
    for split in ("train", "dev", "test"):
        cases = list(pairs(split))
        qs = {q for p in cases for q in p.questions}
        docs = {p.document for p in cases}
        assert not qs & seen_q and not docs & seen_doc
        assert len({p.key for p in cases}) == len(cases)
        seen_q |= qs
        seen_doc |= docs
