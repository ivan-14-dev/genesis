"""GI-01: train two native open-vocabulary GPTs on identical invented instruction/answer pairs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from genesis.lm import instruction as lm
from genesis.lm.bpe import BPETokenizer
from genesis.nn.models import TinyGPT
from genesis.nn.optim import AdamW, clip_grad_norm, cosine_lr
from genesis.nn.serialize import digest, dumps, save
from genesis.nn.tensor import cross_entropy, embedding, scale
from tools.contrast_reading import limit_training_memory


def training_groups():
    rng = random.Random(59)
    labels = [a+b+c for a in ("da", "pe", "mo", "ta", "si", "re", "bé", "fi", "lo", "vu", "ne", "go", "ma")
              for b in ("lan", "ven", "tol", "sir", "dir", "nal", "ser", "bar", "col", "van", "min", "zil")
              for c in ("is", "a", "on", "el", "u", "et", "in", "ir", "as", "ou")]
    rng.shuffle(labels)
    lex = iter(labels)
    for i in range(120):
        a, b, unseen = (next(lex).capitalize() for _ in range(3))
        x = " ".join(next(lex) for _ in range(1+i % 3))
        y = " ".join(next(lex) for _ in range(1+(i//3) % 3))
        tag = next(lex).capitalize() if i % 4 else None
        topic = ("théâtre", "cartographie", "cuisine", "imprimerie")[i % 4]
        style = (i//4) % 5
        def clause(n, value):
            return (f"{n} : {value}.", f"Pour {n}, la fiche indique {value}.",
                    f"La valeur de {n} est {value}.", f"{n} porte la mention « {value} ».",
                    f"Le dossier {n} retient {value}.")[style]
        lines = [clause(a, x), clause(b, y)]
        if rng.randrange(2):
            lines.reverse()
        header = (f"Carnet de {topic}. " if i % 2 else "") + (f"Série {tag}. " if tag and i % 3 == 0 else "")
        doc = header+" ".join(lines)
        examples = []
        for n, value, m, other in ((a,x,b,y), (b,y,a,x)):
            examples.extend([
                ((f"Quelle est la valeur de {n} ?", f"Donne seulement la valeur de {n}.")[i%2], doc, value),
                ((f"Donne un titre court pour {n}.", f"Écris un titre court pour {n}.")[i%2], doc, f"{n} — {value}"),
                ((f"Rédige une phrase pour {n}.", f"Présente {n} en une phrase.")[i%2], doc, f"Pour {n}, on retient {value}."),
                ((f"Liste {n} puis {m}.", f"Fais une liste : {n} puis {m}.")[i%2], doc,
                 f"- {n} : {value}\n- {m} : {other}")])
        examples.append((f"Quelle est la valeur de {unseen} ?", doc, "Non précisé."))
        yield examples


def prepare(groups):
    vocabulary = Counter()
    pieces = []
    for group in groups:
        seen = set()
        for s in {s for example in group for s in example}:
            parts = lm.PART.findall(s)
            pieces.extend(parts)
            seen.update(p.casefold() for p in parts if p[0].isalnum())
        vocabulary.update(seen)
    frequent = sorted(w for w,n in vocabulary.items() if n >= 4)
    tok = BPETokenizer.train(pieces, 544, special_tokens=lm.SPECIALS)
    return tok, frequent


def fit(directory, codec, examples):
    model = TinyGPT(**lm.config(codec.tok.vocab_size))
    initial = digest(dumps(model))
    samples = []
    for q, doc, answer in examples:
        prompt = codec.prompt(q, doc)
        seq = (*prompt.ids, *codec.target(prompt, answer))
        if len(seq)-1 > model.config["block_size"]:
            raise ValueError(f"training example exceeds context ({len(seq)-1})")
        samples.append((seq, len(prompt.ids)-1))
    opt, rng = AdamW(model.parameters(), lr=0.003), random.Random(59)
    for step in range(1536):
        opt.lr = cosine_lr(step, 1536, 0.003, warmup=40)
        opt.zero_grad()
        for i in rng.sample(range(len(samples)), 4):
            seq, begin = samples[i]
            logits = embedding(model.forward(seq[:-1]), range(begin, len(seq)-1))
            scale(cross_entropy(logits, seq[begin+1:]), 0.25).backward()
        clip_grad_norm(model.parameters(), 1.)
        opt.step()
    directory.mkdir()
    manifest = {"version": "GI-01", "frequent": sorted(codec.frequent), "addresses": codec.use_addresses,
                "tokenizer": codec.tok.to_dict(), "weights_sha256": save(model, str(directory/"instruction.gnnw"))}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))+"\n"
    (directory/"instruction.json").write_text(encoded, encoding="utf-8")
    return {"updates": opt.t, "initial_sha256": initial, "manifest_sha256": digest(encoded.encode()),
            "parameters": model.n_params(), "max_training_tokens": max(len(s) for s,_ in samples)-1}


def train(out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    groups = list(training_groups())
    tok, frequent = prepare(groups)
    examples = [row for group in groups for row in group]
    out.mkdir(parents=True, exist_ok=False)
    arms = {name: fit(out/name, lm.Codec(tok, frequent, use), examples)
            for name, use in (("bpe", False), ("local", True))}
    if arms["bpe"]["initial_sha256"] != arms["local"]["initial_sha256"]:
        raise RuntimeError("comparison arms did not start at identical weights")
    report = {"protocol": "GI-01", "groups": len(groups), "examples": len(examples), "arms": arms,
              "examples_sha256": digest(json.dumps(examples, ensure_ascii=False).encode()),
              "tokenizer_sha256": tok.digest(), "training_code_sha256": digest(Path(__file__).read_bytes()),
              "as_limit_bytes": cap, "threads": 1, "seconds": round(time.monotonic()-start,2),
              "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/"entrainement.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(train(parser.parse_args().out), indent=2))
