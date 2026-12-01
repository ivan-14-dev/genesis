"""LC-02: infer the target word from one question; use the frozen LC-01 copy head."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..nn.models import MLPClassifier
from ..nn.serialize import digest, loads
from . import contrast_reader as base


TAGGER = dict(vocab_size=6, n_classes=2, dim=4, hidden=8, seed=17)


def word_features(passages, question, common):
    bags = [{w.casefold() for w in base.words(p)} for p in passages]
    return [(w, [sum(w in bag for bag in bags), 3 + int(w in common)])
            for w in dict.fromkeys(t.casefold() for t in base.words(question))]


def classify(copy_model, tagger, common, passages, question):
    previous, copies = base.predict(copy_model, passages, question)
    if len(passages) == 1:
        return previous, copies
    anchors = [w for w, ids in word_features(passages, question, common) if ids[0] and tagger.predict(ids) == 1]
    supporting = [i for i, p in enumerate(passages)
                  if anchors and set(anchors) <= {w.casefold() for w in base.words(p)}]
    source = supporting[0] if len(supporting) == 1 else None
    return {"source": source, "answer": base.CLARIFICATION if source is None else copies[source],
            "clarify": source is None}, copies


def load_bundle(directory):
    directory = Path(directory)
    with (directory / "reader.json").open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("reader manifest exceeds 64 KiB")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or set(manifest) != {"version", "common", "copy_sha256", "tagger_sha256"}:
        raise ValueError("invalid LC-02 manifest")
    common = manifest["common"]
    if (manifest["version"] != "LC-02" or not isinstance(common, list) or len(common) > 2048
            or any(not isinstance(w, str) or not w or len(w) > 1024 for w in common)
            or sorted(set(common)) != common):
        raise ValueError("invalid LC-02 vocabulary")
    models = []
    for name in ("copy", "tagger"):
        with (directory / f"{name}.gnnw").open("rb") as f:
            data = f.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024 or digest(data) != manifest[f"{name}_sha256"]:
            raise ValueError(f"{name} weights exceed the limit or differ from the manifest")
        models.append(loads(data))
    copy_model, tagger = models
    if (type(copy_model) is not base.TinyGPT or copy_model.config != base.CONFIG
            or type(tagger) is not MLPClassifier or tagger.config != TAGGER):
        raise ValueError("incompatible LC-02 model architecture")
    return copy_model, tagger, frozenset(common)


def main():
    parser = argparse.ArgumentParser(description="Experimental LC-02 local one-word reader")
    parser.add_argument("--model", required=True, help="directory with reader.json and both frozen weights")
    parser.add_argument("--passage", action="append", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    try:
        result, _ = classify(*load_bundle(args.model), args.passage, args.question)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
