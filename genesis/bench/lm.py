"""French language modelling: how well Genesis's own models predict unseen French prose, in bits per byte.

Corpus: five French novels in the public domain (Hugo, Zola, Flaubert, Dumas, Verne), from the Project Gutenberg
mirror on GitHub (GITenberg). Only the text between the ``*** START`` and ``*** END`` lines is kept, so the
Project Gutenberg licence and trademark text are dropped and what remains is public-domain prose. Each book is cut
into paragraphs, in order: the first 80 % train, the next 10 % are the development split (used to choose
settings), the last 10 % are the test split (measured once per report).

Every model is trained here from zero, on the train split only, with Genesis's own code: the byte-level BPE
tokenizer, the Kneser-Ney n-gram model and the TinyGPT Transformer of ``genesis.nn``. Nothing is pretrained. The
score is bits per byte of UTF-8 text on the test split (lower is better), the same measure the model registry
reports. ``zlib`` (level 9, on the test text alone) and the unigram model frame the scale.
"""

from __future__ import annotations

import glob
import math
import os
import random
import re
import time
import zlib
from array import array

BOOKS = (  # (GITenberg repository, Project Gutenberg number, commit measured)
    ("Les-mis-rables-Tome-I--13-Fantine_17489", 17489, "4ce250e"),
    ("Germinal_5711", 5711, "f0adaf5"),
    ("Madame-Bovary_14155", 14155, "defa45e"),
    ("Le-comte-de-Monte-Cristo-Tome-I_17989", 17989, "3b61aa0"),
    ("Vingt-mille-Lieues-Sous-Les-Mers---Complete_5097", 5097, "2e34691"),
)
REPO = "https://github.com/GITenberg/{}"
SPLITS = (0.8, 0.9)
PROMPT = "Le lendemain matin,"

# "before": the settings Genesis shipped with (registry defaults). "after": chosen on the development split.
NGRAM_BEFORE = {"order": 3, "vocab_size": 2000}
NGRAM_AFTER = {"order": 5, "vocab_size": 2000}
GPT_BEFORE = {"vocab_size": 1000, "dim": 64, "n_layers": 2, "n_heads": 4, "block_size": 64, "steps": 300,
              "batch_size": 4, "lr": 3e-3}
GPT_AFTER = {"vocab_size": 2000, "dim": 128, "n_layers": 4, "n_heads": 4, "block_size": 128, "steps": 4000,
             "batch_size": 8, "lr": 3e-3}


def clean(path: str) -> list:
    """Paragraphs of one Project Gutenberg text, without its licence header and footer."""
    with open(path, encoding="latin-1") as fh:
        text = fh.read().replace("\r\n", "\n")
    start = text.index("*** START")
    start = text.index("***", start + 5) + 3
    end = text.index("*** END")
    paras = [re.sub(r"\s+", " ", p).strip() for p in text[start:end].split("\n\n")]
    return [p for p in paras if len(p) > 40]


def load(root: str) -> dict:
    """``{"train", "dev", "test"}`` lists of paragraphs, every book split in reading order."""
    out = {"train": [], "dev": [], "test": []}
    for repo, number, _ in BOOKS:
        files = glob.glob(os.path.join(root, repo, f"{number}*.txt"))
        if not files:
            raise FileNotFoundError(f"{repo}: no text file (python -m genesis eval fetch --suite lm)")
        paras = clean(sorted(files)[0])
        a, b = int(len(paras) * SPLITS[0]), int(len(paras) * SPLITS[1])
        out["train"] += paras[:a]
        out["dev"] += paras[a:b]
        out["test"] += paras[b:]
    return out


def zlib_bpb(texts: list) -> float:
    data = "\n".join(texts).encode("utf-8")
    return round(len(zlib.compress(data, 9)) * 8 / len(data), 4)


def ngram(train: list, test: list, order: int, vocab_size: int) -> dict:
    from ..lm import registry
    from ..lm.bpe import BPETokenizer
    from ..lm.ngram import NGramLM, UnigramLM
    t0 = time.perf_counter()
    tok = BPETokenizer.train(train, vocab_size)
    seqs = [tok.encode(t) for t in train]
    model = NGramLM(order).fit(seqs, tok.vocab_size, tok.bos_id, tok.eos_id)
    uni = UnigramLM().fit(seqs, tok.vocab_size, tok.bos_id, tok.eos_id)
    seconds = time.perf_counter() - t0
    ev = registry._ngram_eval(model, uni, [tok.encode(t) for t in test], test)
    sample = tok.decode(model.generate(tok.encode(PROMPT), 40, random.Random(0)))
    return {"config": {"order": order, "vocab_size": vocab_size}, "bits_per_byte": ev["bits_per_byte"],
            "unigram_bits_per_byte": ev["unigram_bits_per_byte"], "train_seconds": round(seconds, 1),
            "ngrams": model.num_ngrams, "sample": PROMPT + sample, "_objects": (model, tok)}


def token_logprobs_gpt(model, tok, texts: list) -> list:
    """Natural log-probability of every predicted token (document then EOS), scored like the registry does:
    consecutive windows of ``block_size`` tokens."""
    from ..nn import backend
    from ..nn.tensor import no_grad
    B, V = model.config["block_size"], model.tok_emb.shape[0]
    out = []
    with no_grad():
        for t in texts:
            ids = [tok.bos_id] + tok.encode(t) + [tok.eos_id]
            for s in range(0, len(ids) - 1, B):
                y = ids[s + 1:s + B + 1]
                logits = model.forward(ids[s:s + len(y)]).data
                _, probs = backend.ops().cross_entropy(logits, array("i", y), len(y), V)
                out += [math.log(max(probs[i * V + c], 1e-300)) for i, c in enumerate(y)]
    return out


def token_logprobs_ngram(model, tok, texts: list) -> list:
    k = model.order - 1
    out = []
    for t in texts:
        s = [tok.bos_id] * k + tok.encode(t) + [tok.eos_id]
        out += [math.log(model.prob(s[i], s[i - k:i])) for i in range(k, len(s))]
    return out


def mix_bpb(a: list, b: list, weight: float, texts: list) -> float:
    """Bits per byte of ``weight * p_a + (1 - weight) * p_b``, token by token."""
    total = -sum(math.log(weight * math.exp(x) + (1 - weight) * math.exp(y)) for x, y in zip(a, b))
    return round(total / math.log(2) / sum(len(t.encode("utf-8")) for t in texts), 4)


def gpt(train: list, test: list, cfg: dict, seed: int = 0, threads=None) -> dict:
    from ..lm import registry
    from ..lm.bpe import BPETokenizer
    from ..lm.ngram import UnigramLM
    from ..nn import TinyGPT, backend, train_lm
    if threads:
        backend.set_threads(threads)
    t0 = time.perf_counter()
    tok = BPETokenizer.train(train, cfg["vocab_size"])
    uni = UnigramLM().fit([tok.encode(t) for t in train], tok.vocab_size, tok.bos_id, tok.eos_id)
    model = TinyGPT(tok.vocab_size, cfg["block_size"], cfg["dim"], cfg["n_layers"], cfg["n_heads"], seed=seed)
    hist = train_lm(model, registry._stream(tok, train), cfg["steps"], cfg["batch_size"], cfg["lr"], seed,
                    warmup=min(50, cfg["steps"] // 10))
    seconds = time.perf_counter() - t0
    ev = registry._gpt_eval(model, uni, tok, test)
    ids = tok.encode(PROMPT)
    sample = tok.decode(model.generate(ids, 40, random.Random(0), temperature=0.8, top_k=40))
    tail = hist["train_loss"][-20:]
    return {"config": dict(cfg), "params": model.n_params(), "bits_per_byte": ev["bits_per_byte"],
            "unigram_bits_per_byte": ev["unigram_bits_per_byte"], "train_seconds": round(seconds, 1),
            "final_train_loss": round(sum(tail) / len(tail), 4), "backend": backend.backend_name(),
            "threads": backend.backend_info().get("threads"), "sample": PROMPT + sample, "_objects": (model, tok)}


MIX_WEIGHTS = tuple(round(0.1 * i, 1) for i in range(1, 10))


def mixture(gpt_res: dict, ngram_res: dict, dev: list, test: list) -> dict:
    """The Transformer and the n-gram model mixed token by token (same tokenizer); the weight is chosen on the
    development split, then applied once to the test split."""
    (g, gtok), (n, ntok) = gpt_res["_objects"], ngram_res["_objects"]
    if gtok.digest() != ntok.digest():
        raise ValueError("the two models must share one tokenizer")
    dg, dn = token_logprobs_gpt(g, gtok, dev), token_logprobs_ngram(n, ntok, dev)
    on_dev = {w: mix_bpb(dg, dn, w, dev) for w in MIX_WEIGHTS}
    w = min(on_dev, key=on_dev.get)
    tg, tn = token_logprobs_gpt(g, gtok, test), token_logprobs_ngram(n, ntok, test)
    return {"weight_gpt": w, "dev_bits_per_byte": on_dev, "bits_per_byte": mix_bpb(tg, tn, w, test),
            "check_gpt_alone": mix_bpb(tg, tn, 1.0, test), "check_ngram_alone": mix_bpb(tg, tn, 0.0, test)}


def run(root: str, split: str = "test", threads=None, quick: bool = False) -> dict:
    """Train every model on the train split and score it on ``split`` (``"dev"`` to try settings)."""
    data = load(root)
    train, test = data["train"], data[split]
    gpt_before, gpt_after = (dict(GPT_BEFORE, steps=20), dict(GPT_AFTER, steps=20)) if quick else \
        (GPT_BEFORE, GPT_AFTER)
    models = {
        "ngram_before": ngram(train, test, **NGRAM_BEFORE),
        "ngram_after": ngram(train, test, **NGRAM_AFTER),
        "gpt_before": gpt(train, test, gpt_before, threads=threads),
        "gpt_after": gpt(train, test, gpt_after, threads=threads),
    }
    mixed = mixture(models["gpt_after"], models["ngram_after"], data["dev"], test)
    for m in models.values():
        m.pop("_objects")
    scores = {k: v["bits_per_byte"] for k, v in models.items()}
    scores["mixed_after"] = mixed["bits_per_byte"]
    summary = {"zlib": zlib_bpb(test), "unigram": models["ngram_before"]["unigram_bits_per_byte"], **scores,
               "best": min(scores, key=scores.get)}
    from .common import git_commit
    books = {b[0]: {"gutenberg": b[1], "commit": (git_commit(os.path.join(root, b[0])) or "")[:7],
                    "measured": b[2]} for b in BOOKS}
    return {"split": split, "books": books, "bytes": {k: sum(len(t.encode("utf-8")) for t in v)
                                                      for k, v in data.items()},
            "models": models, "mixture": mixed, "summary": summary, "quick": quick}
