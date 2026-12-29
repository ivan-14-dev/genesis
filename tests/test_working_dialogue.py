from pathlib import Path

import pytest

from genesis.lm import grounded_reply as gr, relation_lessons as lessons, relation_reader as rr
from genesis.lm.working_dialogue import Session, render


ROOT = Path(__file__).resolve().parents[1] / "docs/science"
Q = "Quel format produit l'outil de Sora ?"


@pytest.fixture(scope="module")
def model():
    builtin, speaker = gr.load(ROOT/"generation-gc01/generator")
    core = lessons.extend(rr.load_bundle(ROOT/"relations-r02/reader"), builtin)
    return gr.GroundedReader(lessons.extend(core, gr.read_json(ROOT/"generation-gc01/atelier.json")),
                             speaker, "explique")


def test_hypothesis_preserves_scene_even_on_ambiguity(model):
    s = Session(model)
    base = "Sora emploie Kora. Kora produit ocre. Lino produit rose."
    assert s.answer(base+" "+Q)["answer"] == "ocre"
    # Replacing the distractor makes the actual source ambiguous, without changing its stored version.
    h = s.answer("Et si [3] : Kora produit rose ?")
    assert (h["event"], h["status"], h["revision"]) == ("hypothesis", "ambiguous", 1)
    assert h["alternatives"][1]["source"]["origin"] == "hypothesis"
    assert "inchangé" in render(h)
    assert s.answer(Q)["answer"] == "ocre"
    assert Session(model).answer(Q)["status"] == "no_context"


def test_replacement_is_atomic_and_forgets_last_question(model):
    s = Session(model)
    s.answer("Sora emploie Lino. Lino produit rose. "+Q)
    for bad in ("contexte : Sora emploie Kora. Je change d'avis.",
                "Sora emploie Kora. Quelle est la météo ?", "corrige [8] : Lino produit ciel."):
        r = s.answer(bad)
        assert r["event"] == "refused" and r["revision"] == 1
    assert s.answer(Q)["answer"] == "rose"
    new = s.answer("contexte : Sora emploie Kora. Kora produit azur.")
    assert new["event"] == "context" and new["revision"] == 2
    assert s.answer("et si [2] : Kora produit or.")["status"] == "no_question"
    assert s.answer("corrige [2] : Kora produit or.")["status"] == "stored"
    assert s.answer(Q)["answer"] == "or"
    s.answer("oublie")
    assert s.answer(Q)["status"] == "no_context"


def test_original_offsets_and_facts_are_not_writable_through_receipts(model):
    s = Session(model)
    text = "  contexte :  Sora emploie Kora;\n  Kora produit grès."
    s.answer(text)
    r = s.answer(Q)
    for edge in r["proof"]:
        src = edge["source"]
        assert src["text"] == text[src["start"]:src["end"]] and src["turn"] == 1
    r["proof"][1]["triple"][2] = "FAUX"
    r["proof"][1]["source"]["id"] = 99
    assert s.answer(Q)["answer"] == "grès"
    command = "  Corrige [2] :   Kora produit or."
    updated = s.answer(command)
    src = updated["proof"][1]["source"]
    assert src["text"] == command[src["start"]:src["end"]]
    assert (src["id"], src["turn"], src["origin"]) == (2, 4, "correction")


def test_caps_and_malformed_commands_never_reuse_the_prior_answer(model):
    s = Session(model)
    s.answer("Sora emploie Kora. Kora produit nacre. "+Q)
    for bad in ("contexte : "+("Sora emploie Kora. "*13), "corrige [2] : Kora produit or. Autre chose.",
                "corrige [2] : Kora produit or ?", "x" * (rr.MAX_CHARS+1)):
        r = s.answer(bad)
        assert (r["event"], r["revision"], r["answer"], r["proof"]) == ("refused", 1, None, [])
