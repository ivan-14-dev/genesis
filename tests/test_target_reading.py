import json
from pathlib import Path

import pytest

from genesis.lm import anchor_reader as anchor
from genesis.lm import contrast_reader as base
from genesis.nn.models import MLPClassifier, TinyGPT
from genesis.nn.serialize import save
from tools import contrast_reading as lc
from tools import target_reading as study


def test_paired_anchor_labels_do_not_read_answer_or_source_annotations():
    ps = ("Lina porte ocre", "Sam porte azur")
    group = (lc.Case(ps, "Quel code a Lina ?", None, None), lc.Case(ps, "Quel code a Sam ?", None, None),
             lc.Case(ps, "Quel code ?", None, None))
    common, (negative, positive) = study.examples([group])
    assert not common
    assert positive == [[1, 3], [1, 3]]
    assert [0, 3] in negative


def test_conflicting_or_missing_anchors_clarify_not_first_source(monkeypatch):
    ps = ("lina porte ocre", "sam porte azur")
    common = {"porte", "qui"}
    monkeypatch.setattr(base, "predict", lambda *args: ({"source": 0}, ["ocre", "azur"]))
    model = (None, study.RareWordControl(), common)
    chosen, _ = anchor.classify(*model, ps, "sam porte ?")
    assert chosen == {"source": 1, "answer": "azur", "clarify": False}
    for q in ("lina ou sam ?", "qui porte ?", "jo ?"):
        assert anchor.classify(*model, ps, q)[0]["clarify"]


def test_bundle_rejects_replaced_weights(tmp_path):
    manifest = {"version": "LC-02", "common": ["le"],
                "copy_sha256": save(TinyGPT(**base.CONFIG), str(tmp_path / "copy.gnnw")),
                "tagger_sha256": save(MLPClassifier(**anchor.TAGGER), str(tmp_path / "tagger.gnnw"))}
    (tmp_path / "reader.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert anchor.load_bundle(tmp_path)[2] == {"le"}
    (tmp_path / "tagger.gnnw").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="differ from the manifest"):
        anchor.load_bundle(tmp_path)


def test_shipped_reader_changes_answer_and_clarifies_without_training():
    directory = Path(__file__).resolve().parents[1] / "docs/science/lecture-contrastive/lc02/reader"
    model = anchor.load_bundle(directory)
    ps = ["Le badge de Lina porte le code ocre.", "Le badge de Sam porte le code azur."]
    for who, source, answer in (("Sam", 1, "azur"), ("Lina", 0, "ocre")):
        prediction, _ = anchor.classify(*model, ps, f"Quel code porte le badge de {who} ?")
        assert prediction == {"source": source, "answer": answer, "clarify": False}
    assert anchor.classify(*model, ps, "Quel est le code du badge ?")[0]["clarify"]
