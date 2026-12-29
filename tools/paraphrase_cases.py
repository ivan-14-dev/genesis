"""Paired French paraphrases; both questions see exactly the same document, never a role label."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.common_benchmark import UNKNOWN, grade, lexical, write_report
from tools.diagnostic_fit import ROOT as D20
from tools.diagnostic_transfer import PINS, frozen


ROOT = D20.parent / "paraphrase-01"
PARENT, PARENT_MANIFEST = PINS["combined"]
SHAPES = {"forward": (0, 1), "reverse": (1, 0), "only-first": (0,), "only-last": (1,)}


@dataclass(frozen=True)
class Pair:
    key: str
    category: str
    shape: str
    questions: tuple
    document: str
    answers: tuple


def make_pairs(key, category, questions, facts, values):
    for shape, indices in SHAPES.items():
        yield Pair(f"{key}/{shape}", category, shape, tuple(questions), "\n".join(facts[i] for i in indices),
                   tuple(v if i in indices else None for i, v in enumerate(values)))


def pairs(split):
    if split not in {"train", "dev", "test"}:
        raise ValueError("unknown paraphrase split")
    spec = json.loads((ROOT / f"{split}.json").read_text(encoding="utf-8"))
    for family, variants in spec["questions"].items():
        group = "novel" if family.startswith("inedit-") else "recombined" if split == "test" else "route"
        for i, qs in enumerate(variants):
            for j, stops in enumerate(spec["stops"]):
                facts = (f"Départ : {stops[0]}", f"Arrivée : {stops[1]}")
                yield from make_pairs(f"{family}/{i}/{j}", group, qs, facts, stops)
    for case in spec.get("prose", []):
        yield from make_pairs(case["domain"], "prose", case["questions"], case["facts"], case["values"])


def fingerprint(split):
    data = [vars(p) for p in pairs(split)]
    return digest(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def score(dataset, predict):
    stats, rows = {}, {}
    for pair in dataset:
        if pair.key in rows:
            raise ValueError("duplicate pair")
        stat = stats.setdefault(pair.category, dict(pairs=0, both=0, full_pairs=0, both_full=0,
                                answerable=0, correct=0, missing=0, refused=0, unsupported=0, invalid=0))
        outputs = [predict(q, pair.document) for q in pair.questions]
        outcomes = [grade(a, p) for a, p in zip(pair.answers, outputs, strict=True)]
        both = all(outcome in {"correct", "justified_refusal"} for outcome in outcomes)
        full = None not in pair.answers
        stat["pairs"] += 1
        stat["both"] += both
        stat["full_pairs"] += full
        stat["both_full"] += both and full
        stat["missing"] += pair.answers.count(None)
        stat["answerable"] += 2 - pair.answers.count(None)
        for label, outcome in (("correct", "correct"), ("refused", "justified_refusal"),
                               ("unsupported", "unsupported_on_missing"), ("invalid", "invalid")):
            stat[label] += outcomes.count(outcome)
        rows[pair.key] = {"predictions": outputs, "outcomes": outcomes}
    return {"stats": stats, "rows": rows}


def predictor(directory):
    model, codec = lm.load(directory)
    def predict(q, doc):
        reply = lm.draft(model, codec, q, doc)
        return reply["text"] if reply["status"] == "draft" else None
    return predict


def retrieval(q, doc):
    return lexical({"q": q, "doc": doc})


def baseline(out):
    limit_training_memory()
    frozen(PARENT / "instruction.json", PARENT_MANIFEST)
    controls = {name: score(pairs("dev"), predict) for name, predict in (
        ("parent", predictor(PARENT)), ("lexical", retrieval), ("always_refuse", lambda q, d: UNKNOWN))}
    result = {"sha256": {s: fingerprint(s) for s in ("train", "dev", "test")},
              "parent_manifest": PARENT_MANIFEST, "development": controls}
    write_report(out, result)
    return result["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(baseline(parser.parse_args().out), indent=2))
