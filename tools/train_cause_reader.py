"""GI-05 train only: bind novel names to causal passages, not to label or document position."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from genesis.lm import cause_reader as cr
from genesis.nn.budget import limit_training_memory
from genesis.nn.models import MLPClassifier
from genesis.nn.optim import AdamW, cosine_lr
from genesis.nn.serialize import digest, save
from genesis.nn.tensor import scale


PHRASES = (
    "Le {e} est reporté : {r}", "Pour le {e}, le motif est {r}", "{r} retarde le {e}",
    "On repousse le {e} car {r} gêne le travail", "Le {e} doit attendre. Motif : {r}",
    "En cause pour le {e} : {r}", "C'est {r} qui empêche le {e}", "Pour le {e}, on signale {r}",
    "{r} explique le retard du {e}", "Le {e} attend en raison de {r}", "On reporte le {e} à cause de {r}",
    "{r} a obligé à différer le {e}", "Une note précise que {r} bloque le {e}",
    "Le {e} est remis à demain ; en cause : {r}", "Le {e} ne peut commencer : {r} persiste",
    "{r} compromet le {e} cette semaine", "Le {e} a pris du retard. La raison : {r}",
)
QUESTIONS = ("Pourquoi reporte-t-on le {e} ?", "Qu'est-ce qui retarde le {e} ?",
             "Indique le motif du report du {e}.", "Quelle est la cause du retard pour le {e} ?",
             "Quel obstacle empêche le {e} de commencer ?", "Qu'est-ce qui explique le retard du {e} ?",
             "À quoi tient le report du {e} ?", "D'où vient ce délai pour le {e} ?")
MISSING = ("Le {e} figure dans la note, sans motif indiqué", "Le {e} est prévu demain matin",
           "Un avis annonce le {e} pour lundi", "Le {e} est reporté ; aucune raison précisée")
EVENTS = "concert match débat cours défilé salon spectacle repas".split()
REASONS = ("la brise", "la neige fraîche", "la fermeture du pont", "une fuite de vapeur", "un rail déformé",
           "une alarme", "le courant instable", "les pluies", "la montée des eaux", "une panne de moteur",
           "des débris au sol", "le sol humide", "la marée", "un orage", "une livraison manquée",
           "la longue coupure de courant", "un manque de place", "une crevaison", "les chutes de pierre",
           "le fort vent de travers", "un câble rompu", "une grève locale", "la vitre cassée", "des infiltrations")
HEADERS = ("", "Au dépôt, ", "Dans la note du jour, ", "D'après le registre, ")
GLUE = (". ", " ; ", ", tandis que ", ". Dans le même temps, ")


def syntax():
    forms = (*PHRASES, *QUESTIONS, *MISSING, *HEADERS, *GLUE, *cr.LINKS)
    return frozenset(w.casefold() for s in forms for w, *_ in cr.tokenize(s.format(e="", r="")) if w.isalpha())


def scenes():
    rng = random.Random(107)
    for i in range(320):
        a, b = rng.sample(EVENTS, 2)
        x, y = rng.sample(REASONS, 2)
        missing = i % 4 == 0
        lines = [rng.choice(MISSING if missing else PHRASES).format(e=a, r=x),
                 rng.choice(PHRASES).format(e=b, r=y)]
        if rng.randrange(2):
            lines.reverse()
        doc = rng.choice(HEADERS) + rng.choice(GLUE).join(lines) + "."
        for name, gold in ((a, None if missing else x), (b, y)):
            yield rng.choice(QUESTIONS).format(e=name), doc, gold


def train(out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    lex, rng, samples = syntax(), random.Random(107), [[], []]
    for q, doc, gold in scenes():
        words, anchor = cr.analyze(q, doc, lex)
        if anchor is None:
            raise ValueError("unidentifiable training event")
        spans = list(cr.candidates(words, anchor, lex))
        hits = [(span, fs) for span, fs, _ in spans if doc[slice(*span)] == gold]
        if len(hits) != int(gold is not None):
            raise ValueError("training span unavailable or ambiguous")
        if hits:
            (left, right), fs = hits[0]
            samples[1].append(fs)
        else:
            left = right = 0
        hard, other = [], []
        for (a, b), fs, _ in spans:
            if (a, b) != (left, right):
                (hard if a < right and left < b else other).append(fs)
        for pool in (hard, other):
            samples[0].extend(rng.sample(pool, min(len(pool), 8)))
    counts = Counter(f for group in samples for fs in group for f in fs)
    vocab = {f: i for i, f in enumerate(sorted(f for f, n in counts.items() if n >= 2), 1)}
    by_label = [[[vocab.get(f, 0) for f in fs] for fs in group] for group in samples]
    model = MLPClassifier(**cr.config(len(vocab)))
    params = model.parameters()
    opt = AdamW(params, lr=0.007)
    steps = 1152
    for step in range(steps):
        opt.lr = cosine_lr(step, steps, 0.007, warmup=24)
        opt.zero_grad()
        for label in (0, 0, 0, 0, 0, 1, 1, 1):
            scale(model.loss(rng.choice(by_label[label]), label), 1/8).backward()
        opt.step()
    out.mkdir(parents=True, exist_ok=False)
    man = {"version": "GI-05", "syntax": sorted(lex), "features": sorted(vocab),
           "weights_sha256": save(model, str(out / "reader.gnnw"))}
    encoded = json.dumps(man, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    (out / "reader.json").write_text(encoded, encoding="utf-8")
    rec = {"steps": steps, "seed": 107, "samples": list(map(len, samples)), "parameters": model.n_params(),
           "manifest_sha256": digest(encoded.encode()), "trainer_sha256": digest(Path(__file__).read_bytes()),
           "seconds": round(time.monotonic()-start, 2), "threads": 1, "as_limit_bytes": cap,
           "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / "entrainement.json").write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(train(parser.parse_args().out), indent=2))
