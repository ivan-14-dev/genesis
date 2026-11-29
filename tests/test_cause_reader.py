import json
from pathlib import Path

import pytest

from genesis.__main__ import main
from genesis.lm import cause_reader as cr


MODEL = Path(__file__).resolve().parents[1] / "docs/science/lecture-gi05/model"


def test_frozen_reader_returns_original_character_offsets_and_not_a_verified_claim(capsys):
    q = "Qu’est-ce qui a retardé le carénage ?"
    doc = "Au chantier, un treuil grippé retarde le levage ; le carénage attendra à cause de la marée haute."
    assert main(["extract-cause", "--model", str(MODEL), "--question", q, "--text", doc, "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "extract" and r["verified"] is False
    assert doc[slice(*r["evidence"]["span"])] == r["text"] == "la marée haute"
    assert doc[slice(*r["evidence"]["anchor_span"])] == r["evidence"]["anchor"] == "carénage"


def test_supplied_target_disambiguates_but_never_selects_among_repeated_mentions():
    reader = cr.load(MODEL)
    q = "Sur le chantier, qu’est-ce qui a retardé le carottage ?"
    doc = ("Sur le chantier, un sentier inondé a retardé le carottage. "
           "Le bornage, lui, a dû attendre : une balise manquante empêchait l’équipe de commencer.")
    assert reader.read(q, doc)["reason"] == "no_unique_anchor"
    assert reader.read(q, doc, event="CAROTTAGE")["text"] == "un sentier inondé"
    dup = reader.read(q, doc + " Le carottage est terminé.", event="carottage")
    assert dup["status"] == "insufficient" and dup["text"] is None
    with pytest.raises(ValueError, match="from the question"):
        reader.read(q, doc, event="bornage")


def test_rejects_over_budget_documents_without_extracting_a_prefix():
    reader = cr.load(MODEL)
    with pytest.raises(ValueError, match="nothing was truncated"):
        reader.read("Pourquoi le vernissage ?", "vernissage " + "mot " * 128)


def test_no_extraction_when_two_passages_have_equal_support():
    class Tie:
        def predict_proba(self, ids):
            return [0.05, 0.95]

    r = cr.Reader(Tie(), {}, frozenset({"le", "pourquoi"}))
    result = r.read("Pourquoi le marché ?", "Le marché : une longue attente.")
    assert result["reason"] == "weak_or_competing_passage" and result["text"] is None
