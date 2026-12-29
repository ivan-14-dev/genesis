"""Train only the GC-01 surface realizer, never on a story or held-out question."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from genesis.lm import grounded_reply as gr
from genesis.nn.models import TinyGPT
from genesis.nn.optim import AdamW, cosine_lr
from genesis.nn.serialize import digest, save
from genesis.nn.tensor import cross_entropy, embedding, scale
from tools.contrast_reading import limit_training_memory


STUDY = Path(__file__).resolve().parents[1] / "docs/science/generation-gc01"


def examples():
    for style in gr.STYLES:
        for hops in range(1, 4):
            refs = " puis ".join(f"@s{i+1}" for i in range(hops))
            forms = (("Je trouve @v .", "La réponse est @v .") if style == "bref" else
                     (f"Selon {refs} , la réponse est @v .", f"Les faits {refs} donnent @v ."))
            for sentence in forms:
                yield ("answered", hops, style), sentence
        yield ("missing", 0, style), "Il manque un lien pour @point ."
        yield ("ambiguous", 0, style), "Plusieurs liens sont possibles pour @point ."


def train(out):
    ceiling = limit_training_memory()
    import resource

    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    model = TinyGPT(**gr.CONFIG)
    samples = []
    for condition, surface in examples():
        ids = gr.prefix(*condition)
        seq = ids + [gr.VOCAB.index(w) for w in (*surface.split(), "<end>")]
        samples.append((seq, len(ids)-1))
    rng, opt, steps = random.Random(43), AdamW(model.parameters(), lr=0.005), 768
    for step in range(steps):
        opt.lr = cosine_lr(step, steps, 0.005, warmup=16)
        opt.zero_grad()
        for seq, begin in rng.sample(samples, 4):
            logits = embedding(model.forward(seq[:-1]), range(begin, len(seq)-1))
            scale(cross_entropy(logits, seq[begin+1:]), 0.25).backward()
        opt.step()
    manifest = {"version": "GC-01", "lesson": gr.read_json(STUDY / "lecon.json"),
                "weights_sha256": save(model, str(out / "speaker.gnnw"))}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    (out / "generator.json").write_text(encoded, encoding="utf-8")
    return {"protocol": "GC-01", "manifest_sha256": digest(encoded.encode()), "updates": opt.t,
            "examples": len(samples), "parameters": model.n_params(), "threads": 1, "as_limit_bytes": ceiling,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "seconds": round(time.monotonic()-start, 2), "trainer_sha256": digest(Path(__file__).read_bytes())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the trained generator")
    print(json.dumps(train(parser.parse_args().out), indent=2))
