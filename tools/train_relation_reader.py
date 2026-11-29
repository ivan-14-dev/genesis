"""Fit R-02 using invented demonstrations only; does not import the evaluation suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from genesis.lm import relation_reader as rr
from genesis.lm.relation_lessons import agree, fact_frame, question_frame
from genesis.nn.models import MLPClassifier
from genesis.nn.serialize import digest, save
from genesis.nn.train import train_classifier
from tools.contrast_reading import limit_training_memory


def demonstrations():
    forms = [
        ("recoit", "{a} reçoit {b}", "{b} revient à {a}"),
        ("contenu", "{a} contient du {b}", "{b} se trouve dans {a}"),
        ("relais", "{a} dépend de {b}", "{b} sert de relais pour {a}"),
        ("destination", "{a} dessert {b}", "{b} est accessible depuis {a}"),
        ("signe", "{a} expose le signe {b}", "Le signe {b} est visible à {a}"),
    ]
    for i, name in enumerate(("nerane", "avoli", "mirène", "lavir", "lélia", "benor", "tilune", "yanor")):
        suffix = ("ba", "to", "lo", "vu", "ne", "je", "su", "pa")[i]
        kind = ("coffret", "casier", "sachet", "panier")[i % 4]
        item = f"le {kind} de pel{suffix}"
        material, relay, site, sign = [p + suffix for p in ("ivi", "tal", "nor", "ac")]
        pairs = [(name, item), (item, material), (name, relay), (relay, site), (site, sign)]
        graph = [(a, relation, b) for (a, b), (relation, _, _) in zip(pairs, forms)]
        facts = [(surface.format(a=a, b=b), triple) for (a, b), (_, *surfaces), triple in zip(pairs, forms, graph)
                 for surface in surfaces]
        questions = [(f"Quel matériau {name} trouvera-t-elle dans son {kind}", material),
                     (f"Quel est le contenu du {kind} reçu par {name}", material),
                     (f"Quel signe {name} permet-il de retrouver", sign),
                     (f"En partant de {name}, quel signe verra-t-on", sign)]
        yield facts, graph, questions


def train(out):
    ceiling = limit_training_memory()
    import resource

    start = time.monotonic()
    facts, questions, samples = {}, {}, []
    for statements, graph, queries in demonstrations():
        for sentence, triple in statements:
            frame, label = fact_frame(sentence, triple)
            agree(facts, frame, label)
            samples.append((frame, label))
        for question, answer in queries:
            agree(questions, *question_frame(question, graph, answer))
    rr._validate_frames(facts, questions)
    vocab, labels, config = rr.architecture(facts)
    data = [([vocab[f] for f in rr.features(p)], labels.index(y)) for p, y in samples]
    if len(data) != 80:
        raise ValueError("R-02 budget requires 80 training statements")
    out.mkdir(parents=True, exist_ok=False)
    model = MLPClassifier(**config)
    history = train_classifier(model, data, epochs=48, lr=0.01, seed=29, batch_size=8)
    manifest = {"version": "R-02", "facts": facts, "questions": questions,
                "sha256": save(model, str(out / "roles.gnnw"))}
    encoded = json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    (out / "reader.json").write_text(encoded, encoding="utf-8")
    return {"samples": len(data), "updates": 480, "parameters": model.n_params(), "train_accuracy": history["accuracy"][-1],
            "manifest_sha256": digest(encoded.encode()), "trainer_sha256": digest(Path(__file__).read_bytes()),
            "threads": 1, "as_limit_bytes": ceiling, "seconds": round(time.monotonic() - start, 2),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the frozen reader")
    args = parser.parse_args()
    print(json.dumps(train(args.out), sort_keys=True, indent=2))
