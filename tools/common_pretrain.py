"""Train native TinyGPT from scratch on the original prose; deterministic epoch-boundary restart."""
import argparse
from collections import Counter
import hashlib
import json
from itertools import islice
from pathlib import Path
import random
import tempfile

from genesis.lm import instruction as lm
from genesis.lm.bpe import BPETokenizer
from genesis.nn import backend
from genesis.nn.budget import limit_training_memory
from genesis.nn.models import TinyGPT
from genesis.nn.optim import AdamW, clip_grad_norm, cosine_lr
from genesis.nn.serialize import digest, dumps, save
from genesis.nn.tensor import no_grad, scale
from tools.common_data import records, sources


def prose(split):
    for src in sources(split):
        yield from records(src, "prose")


def provenance():
    h = hashlib.sha256()
    for text in prose("train"):
        h.update((text + "\n").encode())
    return h.hexdigest()


def vocabulary():
    tok = BPETokenizer.train((p for text in prose("train") for p in lm.PART.findall(text)),
                             544, special_tokens=lm.SPECIALS)
    counts = Counter(w.casefold() for text in prose("train") for w in set(lm.PART.findall(text)) if w[0].isalnum())
    return lm.Codec(tok, sorted(w for w, n in counts.items() if n >= 4), True)


def sequences(codec, split):
    for text in prose(split):
        ids = [codec.tok.bos_id, *(i for part in lm.PART.findall(text) for i in codec.tok.encode(part)), codec.tok.eos_id]
        if len(ids) - 1 > lm.config(codec.tok.vocab_size)["block_size"]:
            raise ValueError("prose exceeds context")
        yield ids


def shuffled(stream, seed):
    rng = random.Random(seed)
    buf = list(islice(stream, 64))
    for row in stream:
        j = rng.randrange(len(buf))
        yield buf[j]
        buf[j] = row
    rng.shuffle(buf)
    yield from buf


def dev_nll(model, codec):
    loss = tokens = 0
    with no_grad():
        for ids in sequences(codec, "dev"):
            n = len(ids) - 1
            loss += n * model.loss(ids[:-1], ids[1:]).item()
            tokens += n
    return loss / tokens


def checkpoint(path, model, codec, receipt):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "epoch"
        staged.mkdir()
        sha = save(model, str(staged / "instruction.gnnw"))
        manifest = {"version": "GI-01", "frequent": sorted(codec.frequent), "addresses": True,
                    "tokenizer": codec.tok.to_dict(), "weights_sha256": sha}
        (staged / "instruction.json").write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
        (staged / "pretrain.json").write_text(json.dumps({**receipt, "weights_sha256": sha}, indent=2) + "\n")
        staged.rename(path)


def train(out, parent=None, epochs=3):
    cap = limit_training_memory()
    import resource
    fingerprint = provenance()
    if out.exists() or not 1 <= epochs <= 3:
        raise ValueError("choose a new run directory and 1 to 3 additional epochs")
    if parent is None:
        codec = vocabulary()
        model = TinyGPT(**lm.config(codec.tok.vocab_size))
        start = 0
    else:
        model, codec = lm.load(parent)
        prior = json.loads((parent / "pretrain.json").read_text())
        if (prior["training_sha256"] != fingerprint or prior["weights_sha256"] != digest(dumps(model))
                or prior["backend"] != backend.backend_name() or prior["tokenizer_sha256"] != codec.tok.digest()):
            raise ValueError("checkpoint is not from this training run")
        start = prior["epoch"]
    out.mkdir(parents=True)
    for epoch in range(start + 1, start + epochs + 1):
        initial = digest(dumps(model))
        before = dev_nll(model, codec)
        opt = AdamW(model.parameters(), lr=0.003)
        stream = shuffled(sequences(codec, "train"), 223 + epoch)
        samples = updates = 0
        total_updates = (sum(1 for _ in prose("train")) + 3) // 4
        while batch := list(islice(stream, 4)):
            opt.lr = cosine_lr(updates, total_updates, 0.003, warmup=5)
            opt.zero_grad()
            for ids in batch:
                scale(model.loss(ids[:-1], ids[1:]), 1 / len(batch)).backward()
            clip_grad_norm(model.parameters(), 1)
            opt.step()
            samples += len(batch)
            updates += 1
        receipt = {"epoch": epoch, "updates": updates, "texts": samples, "parent_sha256": initial,
                   "training_sha256": fingerprint, "tokenizer_sha256": codec.tok.digest(),
                   "parameters": model.n_params(), "dev_nll_before": before, "dev_nll_after": dev_nll(model, codec),
                   "threads": 1, "as_limit_bytes": cap, "backend": backend.backend_name(),
                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        checkpoint(out / f"epoch-{epoch}", model, codec, receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args.out, args.parent, args.epochs)
