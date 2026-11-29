from pathlib import Path

import pytest

from genesis.lm import span_instruction as si


MODEL = Path(__file__).resolve().parents[1] / "docs/science/instruction-gi02/model"


@pytest.fixture(scope="module")
def writer():
    return si.load(MODEL)


def test_frozen_reader_and_writer_follow_edits_and_instruction_order(writer):
    q = "Liste Écho puis Miroir."
    for x, y in (("lune pâle", "sable gris"), ("sable gris", "lune pâle")):
        doc = f"Miroir : {y}. Écho : {x}."
        p = writer.draft(q, doc)
        assert (p["status"], p["text"], p["verified"]) == (
            "draft", f"- Écho : {x}\n- Miroir : {y}", False
        )
        assert [(e["entry"], e["value"]) for e in p["evidence"]] == [("Écho", x), ("Miroir", y)]
        for e in p["evidence"]:
            for key in ("entry", "value"):
                assert doc[slice(*e[key + "_span"])] == e[key]


def test_missing_or_conflicting_second_entry_does_not_yield_a_partial_answer(writer):
    for doc in ("Écho : nacre.", "Écho : nacre. Miroir : azur. Miroir : ocre."):
        p = writer.draft("Liste Écho puis Miroir.", doc)
        assert (p["status"], p["text"], p["verified"]) == ("insufficient", None, False)
    with pytest.raises(ValueError, match="nothing was truncated"):
        writer.draft("Liste Écho puis Miroir.", "mot " * (si.MAX_TOKENS + 1))


def test_tagger_rejects_ambiguous_discontinuous_and_anchor_overlapping_spans():
    words = si.tokenize("Aube : du mica.")

    class Tagger:
        def __init__(self, tags):
            self.tags = iter(tags)

        def predict(self, _):
            return next(self.tags)

    for tags in ([0, 0, 1, 1, 0], [0, 0, 1, 0, 2], [1, 0, 0, 0, 0], [0, 0, 0, 2, 0]):
        assert si.find_span(Tagger(tags), {}, words, 0, set()) is None


def test_shared_multiword_slot_keeps_distinct_unicode_source_offsets(writer):
    doc = "Écho : reflet d’or. Miroir : reflet d’or."
    edges = []
    for entry, offset in (("Écho", 0), ("Miroir", doc.index("Miroir"))):
        start = doc.index("reflet d’or", offset)
        edges.append({"entry": entry, "value": "reflet d’or", "entry_span": (offset, offset + len(entry)),
                      "value_span": (start, start + len("reflet d’or"))})
    prompt = si.bind(writer.codec, "Liste Miroir puis Écho.", list(reversed(edges)))
    output = "☀ : reflet d’or / Écho"
    ids = si.encode_target(writer.codec, prompt, output)
    text, copies = writer.codec.decode(prompt, ids[:-1])
    assert ids[-1] == writer.codec.tok.eos_id and text == output
    assert copies[0] == {"word": "reflet d’or", "source_spans": [e["value_span"] for e in reversed(edges)]}
