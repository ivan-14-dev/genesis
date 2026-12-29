import json
from pathlib import Path

import pytest

from genesis.lm import grounded_reply as gr, relation_lessons as lessons, relation_reader as rr
from tools.evaluate_grounded_reply import surface_ok


ROOT = Path(__file__).resolve().parents[1] / "docs/science"
READER = ROOT / "relations-r02/reader"
GENERATOR = ROOT / "generation-gc01/generator"


def test_new_domain_recombines_only_compatible_question_fragments():
    empty = rr.Reader({}, {})
    lesson = {"facts": [["Soli dirige Noro", "Soli", "dirige", "Noro"],
                        ["Noro forme Hada", "Noro", "forme", "Hada"]],
              "questions": [["Qui apprend", "auprès du groupe de Soli", "Hada"],
                            ["Qui étudie", "avec le groupe de Soli", "Hada"],
                            ["Quel groupe", "est dirigé par Soli", "Noro"]]}
    reader = lessons.extend(empty, lesson)
    story = "Rima dirige Celo. Celo forme Yune. "
    novel = "Qui apprend avec le groupe de Rima ?"
    assert lessons.extend(empty, lesson, compose=False).answer(story+novel)["status"] == "unsupported_question"
    assert reader.answer(story+novel)["answer"] == "yune"
    for bad in ("Qui apprend est dirigé par Rima ?", novel[:-1]+"ou non ?"):
        assert reader.answer(story+bad)["status"] == "unsupported_question"
    assert empty.roles == {} and empty.questions == {}


def test_conflicting_user_lesson_cannot_replace_the_original_reader():
    base = rr.Reader({"@atom dirige @atom": "aime:0"}, {})
    with pytest.raises(ValueError, match="inconsistent"):
        lessons.extend(base, {"facts": [["Aline dirige Bertil", "Aline", "dirige", "Bertil"]],
                              "questions": [["Qui", "suit Aline", "Bertil"]]})
    for bad in ({"facts": {}, "questions": []}, {"facts": [[2, "a", "r", "b"]], "questions": []}):
        with pytest.raises(ValueError):
            lessons.extend(base, bad)


def test_grounding_checks_polarity_order_and_style_not_just_value():
    assert gr.faithful("Selon @s1 puis @s2 , la réponse est @v .".split(), "answered", 2, "explique")
    for words in ("Selon @s2 puis @s1 , la réponse est @v .", "La réponse est @v .",
                  "Selon @s1 puis @s2 , la réponse est @v . Je trouve @v ."):
        assert not gr.faithful(words.split(), "answered", 2, "explique")
    assert not gr.faithful("Je trouve @v .".split(), "ambiguous", 0, "bref")
    assert not surface_ok({"status": "generated", "text": "Selon [1] puis [2], la réponse est sable."},
                          "sable", [2, 1], "explique")


def test_invalid_decoding_never_becomes_a_canned_success():
    class Stuck:
        def next_logits(self, _):
            return [int(word == "@v") for word in gr.VOCAB]
    reply = {"status": "answered", "answer": "secret", "proof": [{"source": {"id": 1}}]}
    utterance = gr.Speaker(Stuck()).utterance(reply, "explique")
    assert utterance["status"] == "rejected" and not utterance["stopped"] and "text" not in utterance
    assert "secret" not in gr.render({**reply, "generation": utterance})


def test_frozen_generator_changes_facts_not_just_its_cached_word_sequence():
    lesson, speaker = gr.load(GENERATOR)
    reader = lessons.extend(rr.load_bundle(READER), lesson)
    reader = lessons.extend(reader, gr.read_json(ROOT / "generation-gc01/atelier.json"))
    pred = gr.GroundedReader(reader, speaker, "explique")
    q = " Quel format donne l'outil employé par Cisèle ?"
    a = pred.answer("Cisèle emploie Karel. Karel produit velin." + q)
    b = pred.answer("Bistre est produit par Rima. Cisèle emploie Rima." + q)
    assert surface_ok(a["generation"], "velin", [1, 2], "explique")
    assert surface_ok(b["generation"], "bistre", [2, 1], "explique")
    assert "velin" not in gr.render(b)
    missing = pred.answer("Cisèle emploie Rima." + q)
    assert missing["generation"]["text"] == "Il manque un lien pour rima."
    one = pred.answer("Cisèle emploie Rima. Quel outil est employé par Cisèle ?")
    assert surface_ok(one["generation"], "rima", [1], "explique")


def test_generator_bundle_rejects_mismatched_weights(tmp_path):
    doc = json.loads((GENERATOR / "generator.json").read_bytes())
    (tmp_path / "generator.json").write_text(json.dumps(doc))
    (tmp_path / "speaker.gnnw").write_bytes(b"not the trained generator")
    with pytest.raises(ValueError, match="differ from manifest"):
        gr.load(tmp_path)
