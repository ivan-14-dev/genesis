from collections import Counter
import sys

import pytest

from genesis.lm import contrast_reader as r
from genesis.nn.models import TinyGPT
from genesis.nn.serialize import save
from genesis.nn.tensor import Tensor
from tools import contrast_reading as study


def test_training_refuses_unsupported_platform_before_allocating(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "resource", None)
    with pytest.raises(ValueError, match="requires Linux"):
        study.run(tmp_path / "study")
    assert not (tmp_path / "study").exists()


def test_encoding_preserves_identity_relations_not_domains_or_labels():
    a = r.encode(["Lina porte ocre", "Sam porte azur"], "Code de Lina ?")
    b = r.encode(["Étoile mesure vent", "Atlas mesure gel"], "Signal de Étoile ?")
    assert [p.ids for p in a] == [p.ids for p in b]
    assert a[0].words != b[0].words
    c = r.encode(["Lina porte ocre", "Sam porte azur"], "Code de Sam ?")
    assert [p.ids for p in a] != [p.ids for p in c]
    assert a[0].ids == c[1].ids
    with pytest.raises(ValueError, match="nothing was truncated"):
        r.encode(["court"], "mot " * 70)


def test_paired_loss_pushes_the_two_source_margins_apart():
    a = Tensor([0., 0.], (1, 2), requires_grad=True)
    b = Tensor([0., 0.], (1, 2), requires_grad=True)
    r.ranking_loss(a, b).backward()
    assert list(a.grad) == pytest.approx([0.5, -0.5])
    assert list(b.grad) == pytest.approx([-0.5, 0.5])


def test_arms_match_exposures_and_keep_transfer_entities_out_of_train():
    groups = list(study.scenes(False))
    replay = [c for c, _ in study.heritage("train")]
    paired = list(study.batches(groups, replay, 1, paired=True))
    single = list(study.batches(groups, replay, 1, paired=False))
    assert Counter(c for batch in paired for c in batch) == Counter(c for batch in single for c in batch)
    assert all(a.passages == b.passages == c.passages and a.word != b.word and c.source is None
               for a, b, c, _ in paired)
    assert any(a.passages != b.passages for a, b, _, _ in single)
    train_words = {c.word for group in groups for c in group[:2]}
    transfer_words = {c.word for group in study.scenes(True) for c in group[:2]}
    assert train_words.isdisjoint(transfer_words)
    assert set(replay).isdisjoint(c for c, _ in study.heritage("valid"))


def test_oracle_copy_and_one_correct_question_do_not_count_as_a_pair(monkeypatch):
    a = study.Case(("A vert", "B bleu"), "A ?", 0, "vert")
    b = study.Case(a.passages, "B ?", 1, "bleu")
    vague = study.Case(a.passages, "Couleur ?", None, None)

    def always_first(_, passages, question):
        copies = [p.split()[-1] for p in passages]
        return {"source": 0, "answer": copies[0], "clarify": False}, copies

    import io
    monkeypatch.setattr(r, "predict", always_first)
    result = study.measure(None, [(a, b, vague)], [], io.StringIO())
    assert result["oracle_copy"] == 2 and result["exact"] == 1
    assert result["paired"] == result["paired_reversed"] == result["ambiguous_clarified"] == 0


def test_new_checkpoint_roundtrip_checks_contract_and_case_preservation(tmp_path):
    model = TinyGPT(**r.CONFIG)
    case = study.Case(("Lina porte Indigo.",), "Que porte Lina ?", 0, "Indigo")
    x, src, position = case.example()
    loss = r.objective(model, x, src, position, contrastive=True)
    loss.backward()
    assert any(g for g in model.tok_emb.grad)
    file = tmp_path / "reader.gnnw"
    save(model, str(file))
    assert r.predict(r.load_reader(file), case.passages, case.question) == r.predict(model, case.passages, case.question)
    assert x[0].words[position] == "Indigo"
    save(TinyGPT(20), str(file))
    with pytest.raises(ValueError, match="not a compatible"):
        r.load_reader(file)
