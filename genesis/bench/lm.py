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
# More public-domain French novels, used for training only: the development and test splits stay those of BOOKS,
# so scores remain comparable with reports made without them.
EXTRA_BOOKS = (
    ("Les-mis-rables-Tome-II--13-Cosette_17493", 17493, "86ef8b4"),
    ("Les-mis-rables-Tome-III--13-Marius_17494", 17494, "788e4a4"),
    ("Les-mis-rables-Tome-IV--13-L-idylle-rue-Plumet-et-l--pop-e-rue-Saint-Denis_17518", 17518, "09e17ac"),
    ("Les-mis-rables-Tome-V--13-Jean-Valjean_17519", 17519, "2b70857"),
    ("Le-comte-de-Monte-Cristo-Tome-II_17990", 17990, "f070c33"),
    ("Le-comte-de-Monte-Cristo-Tome-III_17991", 17991, "be5ab3b"),
    ("Le-comte-de-Monte-Cristo-Tome-IV_17992", 17992, "7d14e14"),
    ("Les-trois-mousquetaires_13951", 13951, "a6a5986"),
    ("Le-Rouge-et-le-noir--chronique-du-XIXe-si-cle_798", 798, "2db65aa"),
    ("L-Assommoir_6497", 6497, "b89e91f"),
    ("Nana_5250", 5250, "0bf54ae"),
    ("Au-bonheur-des-dames_16852", 16852, "cfe91d8"),
    ("Le-tour-du-monde-en-quatre-vingts-jours_800", 800, "28573e0"),
    ("Voyage-au-Centre-de-la-Terre_4791", 4791, "d1e9a0a"),
)
REPO = "https://github.com/GITenberg/{}"
SPLITS = (0.8, 0.9)
PROMPT = "Le lendemain matin,"

# "before": the settings Genesis shipped with (registry defaults). "after": chosen on the development split.
NGRAM_BEFORE = {"order": 3, "vocab_size": 2000}
NGRAM_AFTER = {"order": 5, "vocab_size": 2000}
GPT_BEFORE = {"vocab_size": 1000, "dim": 64, "n_layers": 2, "n_heads": 4, "block_size": 64, "steps": 300,
              "batch_size": 4, "lr": 3e-3}
GPT_AFTER = {"vocab_size": 2000, "dim": 128, "n_layers": 4, "n_heads": 4, "block_size": 128, "steps": 12000,
             "batch_size": 8, "lr": 3e-3}


def book_file(root: str, repo: str, number: int) -> tuple:
    """The plain-text file of a book and its encoding: ``-8.txt`` is Latin-1, ``-0.txt`` and ``.txt`` UTF-8."""
    for suffix, encoding in (("-8.txt", "latin-1"), ("-0.txt", "utf-8"), (".txt", "utf-8")):
        path = os.path.join(root, repo, f"{number}{suffix}")
        if os.path.exists(path):
            return path, encoding
    raise FileNotFoundError(f"{repo}: no text file (python -m genesis eval fetch --suite lm)")


def clean(path: str, encoding: str = "latin-1") -> list:
    """Paragraphs of one Project Gutenberg text, without its licence header and footer."""
    with open(path, encoding=encoding) as fh:
        text = fh.read().replace("\r\n", "\n")
    start = text.index("*** START")
    start = text.index("***", start + 5) + 3
    end = text.index("*** END")
    paras = [re.sub(r"\s+", " ", p).strip() for p in text[start:end].split("\n\n")]
    return [p for p in paras if len(p) > 40 and "Project Gutenberg" not in p]


def load(root: str, extra: bool = False) -> dict:
    """``{"train", "dev", "test"}`` lists of paragraphs, every book split in reading order; with ``extra``, the
    books of ``EXTRA_BOOKS`` are added whole to the train split."""
    out = {"train": [], "dev": [], "test": []}
    for repo, number, _ in BOOKS:
        paras = clean(*book_file(root, repo, number))
        a, b = int(len(paras) * SPLITS[0]), int(len(paras) * SPLITS[1])
        out["train"] += paras[:a]
        out["dev"] += paras[a:b]
        out["test"] += paras[b:]
    if extra:
        for repo, number, _ in EXTRA_BOOKS:
            out["train"] += clean(*book_file(root, repo, number))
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


def run(root: str, split: str = "test", threads=None, quick: bool = False, extra: bool = True) -> dict:
    """Train every model on the train split and score it on ``split`` (``"dev"`` to try settings). ``extra``
    adds the training-only books to the train split of the "after" models; the "before" models keep the shipped
    settings and the original corpus, as measured on Dec 26, 2026."""
    data = load(root)
    more = load(root, extra=True)["train"] if extra else data["train"]
    train, test = data["train"], data[split]
    gpt_before, gpt_after = (dict(GPT_BEFORE, steps=20), dict(GPT_AFTER, steps=20)) if quick else \
        (GPT_BEFORE, GPT_AFTER)
    models = {
        "ngram_before": ngram(train, test, **NGRAM_BEFORE),
        "ngram_after": ngram(more, test, **NGRAM_AFTER),
        "gpt_before": gpt(train, test, gpt_before, threads=threads),
        "gpt_after": gpt(more, test, gpt_after, threads=threads),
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
                    "measured": b[2], "role": role} for role, group in (("scored", BOOKS), ("train only", EXTRA_BOOKS))
             for b in group if role == "scored" or extra}
    sizes = {k: sum(len(t.encode("utf-8")) for t in v) for k, v in data.items()}
    sizes["train_after"] = sum(len(t.encode("utf-8")) for t in more)
    return {"split": split, "books": books, "bytes": sizes, "extra": extra,
            "models": models, "mixture": mixed, "summary": summary, "quick": quick}
