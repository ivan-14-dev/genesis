"""LC-02: learn question anchors on LC-01 train; open new test scenes only with frozen weights."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import random
import time

from genesis.lm import anchor_reader as anchor
from genesis.lm import contrast_reader as base
from genesis.nn.models import MLPClassifier
from genesis.nn.optim import AdamW, cosine_lr
from genesis.nn.serialize import digest, dumps, save
from genesis.nn.tensor import scale
from tools import contrast_reading as lc


def examples(groups):
    frequency = Counter()
    for a, b, _ in groups:
        frequency.update({w.casefold() for q in (a, b) for w in base.words(q.question)})
    common = frozenset(w for w, count in frequency.items() if count >= 4)
    buckets = ([], [])
    for a, b, _ in groups:
        for case, opposite in ((a, b), (b, a)):
            stable = {w.casefold() for w in base.words(opposite.question)}
            for w, ids in anchor.word_features(case.passages, case.question, common):
                buckets[int(w not in stable)].append(ids)
    return common, buckets


def fit(directory, parent):
    common, buckets = examples(list(lc.scenes(False)))
    model = MLPClassifier(**anchor.TAGGER)
    opt = AdamW(model.parameters(), lr=0.01)
    rng = random.Random(17)
    for step in range(240):
        opt.lr = cosine_lr(step, 240, 0.01)
        opt.zero_grad()
        for label, items in enumerate(buckets):
            for _ in range(4):
                scale(model.loss(rng.choice(items), label), 1 / 8).backward()
        opt.step()
    directory.mkdir(mode=0o700)
    manifest = {"version": "LC-02", "common": sorted(common),
                "copy_sha256": save(parent, str(directory / "copy.gnnw")),
                "tagger_sha256": save(model, str(directory / "tagger.gnnw"))}
    (directory / "reader.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    return {"parameters_added": model.n_params(), "updates": opt.t, "negative_tokens": len(buckets[0]),
            "positive_tokens": len(buckets[1]), "manifest_sha256": digest((directory / "reader.json").read_bytes())}


def reserve():
    families = (
        (("Le livre de {n} a pour titre {v}.", "Le titre {v} désigne le livre de {n}."),
         "Comment se nomme le livre de {k} ?", "À qui appartient le livre intitulé {k} ?", "Quel est son titre ?"),
        (("La pièce {n} utilise le moule {v}.", "Le moule {v} sert à former la pièce {n}."),
         "Indique le moule utilisé par la pièce {k}.", "Quelle pièce utilise le moule {k} ?", "Quel est le moule ?"),
    )
    rng = random.Random(31)
    labels = [a+b+c for a in ("lo", "ve", "si", "ra", "te", "mi", "je", "bu", "za", "pe")
              for b in ("na", "li", "mo", "re", "vo", "ta", "do", "se", "fi", "ba")
              for c in ("me", "ri", "so", "to", "na", "ve", "le", "pu")]
    rng.shuffle(labels)
    for i in range(100):
        forms, direct, inverse, vague = families[i % 2]
        a, b, c, d, missing, distractor = labels[i*6:i*6+6]
        facts = [(a, b), (c, d)]
        rng.shuffle(facts)
        style = rng.randrange(2)
        ps = tuple(forms[(style + j * (i//4 % 2)) % 2].format(n=n, v=v) for j, (n, v) in enumerate(facts))
        rev = i//2 % 2
        pattern = inverse if rev else direct
        qs = tuple(lc.Case(ps, pattern.format(k=p[rev]), j, p[1-rev]) for j, p in enumerate(facts))
        ambiguous = (vague, pattern.format(k=f"{facts[0][rev]} ou {facts[1][rev]}"),
                     pattern.format(k=missing))[i % 3]
        yield (*qs, lc.Case(ps, ambiguous, None, None)), distractor


class RareWordControl:
    @staticmethod
    def predict(ids):
        return int(ids[1] == 3)


def evaluate(out, arms, old):
    entries = list(reserve())
    scenes = [group for group, _ in entries]
    scores = {}
    with (out / "predictions.jsonl.gz").open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        with io.TextIOWrapper(z, encoding="utf-8") as raw:
            for name, (model, predict) in arms.items():
                raw.write(json.dumps({"arm": name}) + "\n")
                s = lc.measure(model, scenes, old, raw, predictor=predict, domains=("bibliotheque", "atelier"))
                strict = 0
                negatives = []
                for group, distractor in entries:
                    hits = []
                    for c in group[:2]:
                        ps = (c.passages[0] + f" Mention annexe : {distractor}.", c.passages[1])
                        pred, _ = predict(model, ps, c.question + f" Ne tiens pas compte de {distractor}.")
                        hits.append(pred["source"] == c.source and pred["answer"] == c.word)
                        negatives.append(pred)
                    strict += all(hits)
                raw.write(json.dumps({"ignored_word_predictions": negatives}, ensure_ascii=False) + "\n")
                scores[name] = {**s, "ignored_word_pairs": strict}
    return scores


def run(parent_dir, out):
    ceiling = lc.limit_training_memory()
    import resource

    start = time.monotonic()
    report_bytes = (parent_dir / "report.json").read_bytes()
    parent_report = json.loads(report_bytes)
    parents = {k: base.load_reader(parent_dir / f"{k}.gnnw") for k in ("paired", "independent")}
    if parent_report["protocol"] != "LC-01" or any(
        digest(dumps(v)) != parent_report["training"][k]["weights_sha256"] for k, v in parents.items()
    ):
        raise ValueError("LC-01 checkpoints do not match their report")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    directory = out / "reader"
    training = fit(directory, parents["paired"])
    bundle = anchor.load_bundle(directory)

    def anchored(model, ps, q):
        return anchor.classify(*model, ps, q)

    scores = evaluate(out, {**{k: (v, base.predict) for k, v in parents.items()},
                            "rare_rule": ((bundle[0], RareWordControl(), bundle[2]), anchored),
                            "target": (bundle, anchored)}, list(lc.heritage("valid")))
    selected = scores["target"]
    report = {"protocol": "LC-02", "activated": False, "parent_report_sha256": digest(report_bytes),
              "training": training, "scores": scores, "meets_thresholds": lc.passes(selected),
              "gain_over_lc01": lc.passes(selected) and all(selected["paired"] > scores[k]["paired"] for k in parents),
              "beats_rare_rule_on_pairs": selected["paired"] > scores["rare_rule"]["paired"],
              "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes()),
              "inputs_sha256": {p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(lc.__file__),
                               Path(anchor.__file__), Path(base.__file__), lc.RECORD / "protocole-cible.md")},
              "as_limit_bytes": ceiling, "threads": 1, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "seconds": round(time.monotonic() - start, 2)}
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="frozen LC-01 output directory")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    try:
        report = run(args.parent, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2))
