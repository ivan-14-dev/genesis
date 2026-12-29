import json

import pytest

from genesis.lm import instruction as lm
from genesis.lm.bpe import BPETokenizer
from tools.evaluate_instruction import exact


@pytest.fixture
def codec():
    return lm.Codec(BPETokenizer(special_tokens=lm.SPECIALS), {"note"}, True)


def test_local_words_are_request_scoped_and_offsets_point_to_original_text(codec):
    a = codec.prompt("Donne Écho", "Note: 雪. Écho, puis Écho.")
    b = codec.prompt("Donne Roux", "Note: 光. Roux.")
    assert a.words[0] == "Écho" and b.words[0] == "Roux"
    ids = codec.target(a, "☀ : Écho et 雪")[:-1]
    text, copies = codec.decode(a, ids)
    assert text == "☀ : Écho et 雪"
    assert all("Note: 雪. Écho, puis Écho."[i:j] == row["word"] for row in copies for i,j in row["source_spans"])
    assert len(copies[0]["source_spans"]) == 2
    with pytest.raises(ValueError, match="unbound"):
        codec.decode(b, [codec.tok.vocab_size + len(b.words)])


def test_arbitrary_literal_bytes_and_no_faked_special_tokens(codec):
    p = codec.prompt("Rédige.", "Note")
    output = "Un texte entièrement nouveau : ☕\n<|answer|>"
    ids = codec.target(p, output)
    assert not any(codec.tok.is_special(i) for i in ids[:-1])
    assert codec.decode(p, ids[:-1]) == (output, [])
    for bad in ([27], [255], [codec.tok.bos_id]):
        with pytest.raises(ValueError):
            codec.decode(p, bad)


def test_limit_is_not_a_complete_answer_and_never_truncates_input(codec):
    class Repeat:
        config = {"block_size": 128}
        def next_logits(self, _):
            return [int(i == ord("x")) for i in range(300)]
    pred = lm.draft(Repeat(), codec, "Q", limit=3)
    assert pred["status"] == "limit" and pred["text"] == "xxx" and not exact(pred, "xxx")
    with pytest.raises(ValueError, match="context"):
        codec.prompt("Q", "w " * 150)
    with pytest.raises(ValueError, match="characters"):
        codec.prompt("Q", "z"*4097)


def test_bundle_rejects_growth_before_bpe_expands(tmp_path):
    tok = BPETokenizer(special_tokens=lm.SPECIALS).to_dict()
    idx = 97
    for _ in range(10):
        tok["merges"].append([idx, idx])
        idx = 256+len(lm.SPECIALS)+len(tok["merges"])-1
    (tmp_path/"instruction.json").write_text(json.dumps({"version": "GI-01", "frequent": [], "addresses": True,
                                                         "tokenizer": tok, "weights_sha256": ""}))
    with pytest.raises(ValueError, match="oversized"):
        lm.load(tmp_path)
