from tools.common_benchmark import UNKNOWN
from tools.paraphrase_cases import make_pairs, pairs, score
from tools.paraphrase_train import training_examples
from tools.paraphrase_transfer import decision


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


def test_training_arms_change_wording_only_and_never_treat_absence_as_a_city():
    dataset = list(make_pairs("route", "demo", ("source ?", "but ?"), ("Départ : Ax", "Arrivée : Oz"), ("Ax", "Oz")))
    fixed, varied = (list(training_examples(dataset, flag)) for flag in (False, True))
    for a, b in zip(fixed, varied, strict=True):
        assert (a["document"], a["answer"]) == (b["document"], b["answer"])
        assert a["instruction"] != b["instruction"]
    assert [row["answer"] for row in varied] == ["Ax", "Oz", "Ax", "Oz", "Ax", UNKNOWN, UNKNOWN, "Oz"]


def test_paired_gain_needs_strict_lead_full_documents_and_retention():
    def summary(both, full, unsupported):
        return {"novel": {"both": both, "both_full": full, "full_pairs": 4},
                "prose": {"unsupported": unsupported}}
    stats = {"parent": summary(2, 1, 2), "canonical": summary(3, 1, 1), "varied": summary(4, 2, 2)}
    assert decision(stats, {"audio": 1}, [])["broader_progress"]
    assert not decision(stats, {"audio": 1, "toile": 0}, [])["broader_progress"]
    assert not decision(stats, {"audio": 1}, ["old"])["broader_progress"]
    stats["varied"] = summary(4, 1, 2)
    assert not decision(stats, {"audio": 1}, [])["paired_paraphrase_gain"]
    stats["varied"] = summary(3, 2, 2)
    assert not decision(stats, {"audio": 1}, [])["paired_paraphrase_gain"]
