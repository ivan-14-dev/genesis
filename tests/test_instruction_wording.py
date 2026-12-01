import json

import pytest

from genesis.lm import instruction as lm
from genesis.lm.bpe import BPETokenizer
from genesis.lm.instruction_wording import Wording


@pytest.fixture
def illustrated(tmp_path):
    rows = []
    for name in ("bleu", "gris"):
        for token, side in (("<", "avant"), (">", "après")):
            for opening in ("Marque le libellé", "Annote ce libellé"):
                rows.append({"instruction": f"{opening} {side}.", "document": name,
                             "answer": token + name if side == "avant" else name + token})
    path = tmp_path / "guide.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    codec = lm.Codec(BPETokenizer(special_tokens=lm.SPECIALS), [], False)
    return Wording.load(path, codec, 128), codec


def test_choose_an_illustrated_instruction_not_its_example_answer(illustrated):
    index, codec = illustrated
    expected, why = index.select("Pour ce libellé, marque avant.", "ocre")
    assert expected == "Marque le libellé avant." and why == "rephrased"

    class Frozen:
        config = {"block_size": 128}

        def next_logits(self, ids):
            assert tuple(ids[:len(prompt.ids)]) == prompt.ids
            token = ord("!") if len(ids) == len(prompt.ids) else codec.tok.eos_id
            return [int(i == token) for i in range(codec.tok.vocab_size)]

    prompt = codec.prompt(expected, "ocre")
    result = index.draft(Frozen(), codec, "Pour ce libellé, marque avant.", "ocre")
    assert result["text"] == "!" and result["verified"] is False
    assert result["wording"]["instruction_used"] == expected


def test_refuse_competing_evidence_qualifiers_and_different_document_shape(illustrated):
    index, _ = illustrated
    for q, doc, reason in (("Libellé avant ou après ?", "ocre", "ambiguous"),
                           ("Ce libellé, pas avant.", "ocre", "qualified_request"),
                           ("Un libellé avant.", "ocre clair", "outside_source_shape"),
                           ("Avant demain.", "ocre", "no_shared_context"),
                           ("Marque le libellé avant.", "ocre", "illustrated")):
        assert index.select(q, doc) == (None, reason)
