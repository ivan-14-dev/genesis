"""Reproduce the CPU-only LC-01 comparison; see docs/science/lecture-contrastive/protocole.md."""
from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from genesis.lm import contrast_reader as reader
from genesis.nn import backend
from genesis.nn.models import TinyGPT
from genesis.nn.optim import AdamW, clip_grad_norm, cosine_lr
from genesis.nn.serialize import digest, dumps, save
from genesis.nn.tensor import scale


RECORD = Path(__file__).resolve().parents[1] / "docs/science/lecture-contrastive"
EPOCHS = 8
MIB = 1024 * 1024


@dataclass(frozen=True)
class Case:
    passages: tuple[str, ...]
    question: str
    source: int | None
    word: str | None

    def example(self):
        x = reader.encode(self.passages, self.question)
        if self.source is None:
            if self.word is not None:
                raise ValueError("ambiguous case has an answer")
            return x, None, None
        indices = [i for i, w in enumerate(x[self.source].words) if w == self.word]
        if len(indices) != 1:
            raise ValueError("copy supervision must identify a unique word in the training passage")
        return x, self.source, indices[0]


# Each tuple contains two orders for the same fact, forward/inverse questions and an ambiguous question.
TRAIN = (
    (("Le badge de {n} porte le code {v}.", "Le code {v} figure sur le badge de {n}."),
     "Quel code porte le badge de {k} ?", "Qui a le badge portant le code {k} ?", "Quel est le code du badge ?"),
    (("Le train {n} part à {v}.", "À {v} part le train {n}."),
     "À quelle heure part le train {k} ?", "Quel train part à {k} ?", "À quelle heure part le train ?"),
)
TRANSFER = (
    (("Le dossier de {n} contient la note {v}.", "La note {v} appartient au dossier de {n}."),
     "Pour {k}, indique la note du dossier.", "Retrouve le titulaire du dossier qui contient {k}.",
     "Quelle note a été inscrite ?"),
    (("La station {n} relève le signal {v}.", "Le signal {v} vient de la station {n}."),
     "Pour la station {k}, donne le signal relevé.", "De quelle station provient le signal {k} ?",
     "Indique le signal, s'il te plaît."),
)


def scenes(transfer: bool):
    families, size, seed = (TRANSFER, 100, 19) if transfer else (TRAIN, 96, 7)
    rng = random.Random(seed)
    for i in range(size):
        domain = i % 2
        templates, direct, inverse, ambiguous = families[domain]
        # Vocabulary is disjoint even when both sets use the same scene number.
        n, v = ("Orme", "Iris") if transfer else ("Lune", "Ocre")
        facts = [(f"{n}{2*i+j}", f"{v}{2*i+j}") for j in range(2)]
        rng.shuffle(facts)
        form = rng.randrange(2)
        passages = tuple(templates[(form + j * (i // 4 % 2)) % 2].format(n=a, v=b)
                         for j, (a, b) in enumerate(facts))
        reverse = i // 2 % 2
        qs = [Case(passages, (inverse if reverse else direct).format(k=pair[reverse]), j, pair[1-reverse])
              for j, pair in enumerate(facts)]
        vague = ambiguous if i // 8 % 2 == 0 else (
            f"{ambiguous} Il est question de {facts[0][reverse]} et de {facts[1][reverse]}.")
        yield (*qs, Case(passages, vague, None, None))


def heritage(split):
    if split not in ("train", "valid"):
        raise ValueError("historical test split is not used")
    for line in (RECORD / f"heritage-{split}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        yield Case((row["passage"],), row["question"], 0, row["word"]), row.get("previous_correct")


def batches(groups, replay, epoch, paired):
    rng = random.Random(100 + epoch)
    order = list(groups)
    rng.shuffle(order)
    old = [rng.choice(replay) for _ in order]
    items = [q for group in order for q in group]
    if not paired:
        rng.shuffle(items)
    for i, previous in enumerate(old):
        yield (*items[3*i:3*i+3], previous)


def train(path, groups, replay, paired):
    model = TinyGPT(**reader.CONFIG)
    initial = digest(dumps(model))
    params = model.parameters()
    opt = AdamW(params, lr=0.003)
    total = EPOCHS * len(groups)
    for epoch in range(EPOCHS):
        for batch in batches(groups, replay, epoch, paired):
            opt.lr = cosine_lr(opt.t, total, 0.003)
            opt.zero_grad()
            for case in batch:
                scale(reader.objective(model, *case, paired), 1 / len(batch)).backward()
            clip_grad_norm(params, 1.0)
            opt.step()
    return {"initial_sha256": initial, "weights_sha256": save(model, str(path)), "updates": opt.t,
            "parameters": model.n_params()}


def measure(model, groups, old, raw, *, predictor=None, domains=("dossiers", "mesures")):
    predict = reader.predict if predictor is None else predictor

    def evaluate(group, flipped):
        rows = []
        for c in group:
            passages = c.passages[::-1] if flipped else c.passages
            src = (1-c.source if flipped else c.source) if c.source is not None else None
            pred, copies = predict(model, passages, c.question)
            rows.append({"source": src, "word": c.word, "pred": pred,
                         "oracle_copy": None if src is None else copies[src]})
        return rows

    def correct(r):
        return r["pred"]["source"] == r["source"] and r["pred"]["answer"] == r["word"]

    totals = dict(scenes=0, paired=0, paired_reversed=0, ambiguous_clarified=0, source=0, oracle_copy=0,
                  exact=0, false_clarifications=0)
    by_domain = [{"scenes": 0, "paired": 0} for _ in domains]
    for i, group in enumerate(groups):
        rows, rev = evaluate(group, False), evaluate(group, True)
        ok = all(correct(r) for r in rows[:2])
        totals["scenes"] += 1
        totals["paired"] += ok
        by_domain[i % 2]["scenes"] += 1
        by_domain[i % 2]["paired"] += ok
        totals["paired_reversed"] += all(correct(r) for r in rev[:2])
        totals["ambiguous_clarified"] += rows[2]["pred"]["clarify"]
        for r in rows[:2]:
            totals["source"] += r["pred"]["source"] == r["source"]
            totals["oracle_copy"] += r["oracle_copy"] == r["word"]
            totals["exact"] += correct(r)
            totals["false_clarifications"] += r["pred"]["clarify"]
        raw.write(json.dumps({"scene": i, "original": rows, "reversed": rev}, ensure_ascii=False) + "\n")
    retained = previous = correct_old = 0
    for c, was_correct in old:
        pred, _ = predict(model, c.passages, c.question)
        hit = pred["source"] == 0 and pred["answer"] == c.word
        retained += was_correct and hit
        previous += was_correct
        correct_old += hit
        raw.write(json.dumps({"retention": c.question, "passage": c.passages[0], "word": c.word,
                              "previous_correct": was_correct, "pred": pred}, ensure_ascii=False) + "\n")
    return {**totals, "by_domain": dict(zip(domains, by_domain)),
            "retained": retained, "previous_correct": previous, "correct_old": correct_old, "old": len(old)}


def passes(scores):
    return (scores["scenes"] == 100 and scores["paired"] >= 80 and scores["ambiguous_clarified"] >= 90
            and scores["retained"] == scores["previous_correct"] == 18)


def limit_training_memory():
    if sys.platform != "linux":
        raise ValueError("LC-01 training requires Linux for the measured address-space limit")
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    ceiling = min([512*MIB] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard))
    backend.set_threads(1)
    return ceiling


def run(out):
    ceiling = limit_training_memory()
    import resource

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    groups = [tuple(c.example() for c in group) for group in scenes(False)]
    replay = [c.example() for c, _ in heritage("train")]
    arms = {name: train(out / f"{name}.gnnw", groups, replay, paired)
            for name, paired in (("independent", False), ("paired", True))}
    # Freeze both arms before opening either evaluation set.
    initial = TinyGPT(**reader.CONFIG)
    if not all(digest(dumps(initial)) == record["initial_sha256"] for record in arms.values()):
        raise RuntimeError("comparison arms did not start at the same weights")
    reserve = list(scenes(True))
    old = list(heritage("valid"))
    scores = {}
    traces = {}
    for name in ("initial", *arms):
        path = out / f"{name}.jsonl.gz"
        model = initial if name == "initial" else reader.load_reader(out / f"{name}.gnnw")
        if name in arms and digest(dumps(model)) != arms[name]["weights_sha256"]:
            raise RuntimeError("evaluation weights differ from frozen weights")
        with path.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8") as raw:
                scores[name] = measure(model, reserve, old, raw)
        traces[path.name] = digest(path.read_bytes())
    candidate, control = scores["paired"], scores["independent"]
    report = {"protocol": "LC-01", "activated": False, "training": arms, "scores": scores,
              "candidate_meets_thresholds": passes(candidate),
              "contrastive_gain": passes(candidate) and candidate["paired"] > control["paired"]
              and candidate["retained"] >= control["retained"], "traces_sha256": traces,
              "inputs_sha256": {p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(reader.__file__),
                               RECORD / "protocole.md", RECORD / "heritage-train.jsonl", RECORD / "heritage-valid.jsonl")},
              "resource": {"backend": backend.backend_name(), "kernel_sha256": backend.kernel_source_digest(),
                           "threads": 1, "as_limit_bytes": ceiling,
                           "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           "seconds": round(time.monotonic() - start, 2)}}
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for both checkpoints, scores and traces")
    try:
        result = run(parser.parse_args().out)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2))
