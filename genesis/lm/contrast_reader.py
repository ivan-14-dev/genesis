"""Experimental one-word neural reader. No registry, chat, corpus or network access."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass

from ..nn.models import TinyGPT
from ..nn.serialize import load
from ..nn.tensor import Tensor, add, cross_entropy, embedding, matmul, no_grad, scale


CONFIG = dict(vocab_size=14, block_size=64, dim=16, n_layers=1, n_heads=2, mlp_mult=2, seed=17)
# 0..3: question membership in this/other passage; 4..7: passage membership in question/other.
SEPARATOR, END, ONE, TWO, NO, YES = range(8, 14)
CLARIFICATION = "Peux-tu préciser la cible de ta question ?"


def words(text: str) -> tuple[str, ...]:
    if not isinstance(text, str) or len(text) > 1024:
        raise ValueError("each text must be a string of at most 1024 characters")
    tokens = tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text)))
    if not tokens:
        raise ValueError("each passage and question must contain words")
    return tokens


@dataclass(frozen=True)
class Passage:
    ids: tuple[int, ...]
    words: tuple[str, ...]
    start: int


def encode(passages, question: str) -> tuple[Passage, ...]:
    if not isinstance(passages, (tuple, list)) or not 1 <= len(passages) <= 2:
        raise ValueError("supply one or two passages")
    q = tuple(w.casefold() for w in words(question))
    texts = [words(p) for p in passages]
    bags = [{w.casefold() for w in text} for text in texts]
    result = []
    for i, text in enumerate(texts):
        other = bags[1-i] if len(bags) == 2 else set()
        prefix = [ONE if len(bags) == 1 else TWO,
                  *(int(w in bags[i]) + 2 * (w in other) for w in q), SEPARATOR]
        ids = (*prefix, *(4 + (w.casefold() in q) + 2 * (w.casefold() in other) for w in text), END)
        if len(ids) > CONFIG["block_size"]:
            raise ValueError("question and passage exceed the reader's context; nothing was truncated")
        result.append(Passage(ids, text, len(prefix)))
    return tuple(result)


def _heads(model, passage):
    hidden = model.hidden(passage.ids)
    verdict = matmul(embedding(hidden, [len(passage.ids)-1]), embedding(model.tok_emb, [NO, YES]), trans_b=True)
    keys = embedding(hidden, range(passage.start, passage.start + len(passage.words)))
    # The separator's embedding is also the trainable query of the copy head.
    pointer = matmul(embedding(model.tok_emb, [SEPARATOR]), keys, trans_b=True)
    return verdict, pointer


def ranking_loss(preferred, other):
    """-log sigmoid((yes-no)_preferred - (yes-no)_other), using stable cross entropy."""
    swap = Tensor([0., 1., 1., 0.], (2, 2))
    return cross_entropy(add(preferred, matmul(other, swap)), [1])


def objective(model, passages, source, position, contrastive):
    if (source is None) != (position is None):
        raise ValueError("source and copy position must be both present or both absent")
    if source is not None and (not 0 <= source < len(passages) or not 0 <= position < len(passages[source].words)):
        raise ValueError("target outside its source")
    heads = [_heads(model, p) for p in passages]
    verdicts = [cross_entropy(v, [int(i == source)]) for i, (v, _) in enumerate(heads)]
    loss = verdicts[0] if len(heads) == 1 else scale(add(*verdicts), 0.5)
    if source is not None:
        loss = add(loss, cross_entropy(heads[source][1], [position]))
        if contrastive and len(heads) == 2:
            loss = add(loss, ranking_loss(heads[source][0], heads[1-source][0]))
    return loss


def predict(model, passages, question: str):
    encoded = encode(passages, question)
    with no_grad():
        heads = [_heads(model, p) for p in encoded]
    chosen = [i for i, (v, _) in enumerate(heads) if v.data[1] > v.data[0]]
    copies = [p.words[max(range(len(p.words)), key=ptr.data.__getitem__)] for p, (_, ptr) in zip(encoded, heads)]
    source = chosen[0] if len(chosen) == 1 else None
    return {"source": source, "answer": CLARIFICATION if source is None else copies[source],
            "clarify": source is None}, copies


def load_reader(path):
    model = load(str(path), max_bytes=1024 * 1024)
    if type(model) is not TinyGPT or model.config != CONFIG:
        raise ValueError("not a compatible LC-01 reader checkpoint")
    return model


def main():
    parser = argparse.ArgumentParser(description="LC-01: local experimental one-word reader (source is zero-based)")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--passage", action="append", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    try:
        result, _ = predict(load_reader(args.weights), args.passage, args.question)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
