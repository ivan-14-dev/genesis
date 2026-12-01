"""Adapt a local instruction GPT to explicitly supplied JSONL examples, not to chat history."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import random
import time

from ..nn import backend
from ..nn.budget import limit_training_memory
from ..nn.optim import AdamW, clip_grad_norm, cosine_lr
from ..nn.serialize import digest, dumps, save
from ..nn.tensor import cross_entropy, embedding, scale
from . import instruction as lm


MAX_RECORD_BYTES = 32 * 1024
MAX_FILE_BYTES = 8 * 1024**2
MAX_EXAMPLES = 2048
MAX_STEPS = 1200
SEED = 79


def _unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON field")
    return row


@dataclass
class InputBudget:
    count: int = 0
    size: int = 0


def iter_examples(path, codec, block_size, *, budget=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError("supply a regular JSONL file")
    budget = InputBudget() if budget is None else budget
    number = 0
    with path.open("rb") as stream:
        while raw := stream.readline(MAX_RECORD_BYTES + 1):
            number += 1
            budget.size += len(raw)
            budget.count += 1
            if len(raw) > MAX_RECORD_BYTES or budget.size > MAX_FILE_BYTES or budget.count > MAX_EXAMPLES:
                raise ValueError(f"line {number}: dataset budget exceeded; nothing was truncated")
            try:
                row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
                if not isinstance(row, dict) or set(row) not in (
                    {"instruction", "answer"}, {"instruction", "document", "answer"}
                ):
                    raise ValueError("expected instruction, optional document, and answer")
                answer = row["answer"]
                if (not isinstance(answer, str) or not answer.strip() or len(answer) > lm.MAX_CHARS
                        or any(not c.isprintable() and c not in "\n\t" for c in answer)):
                    raise ValueError("invalid answer text")
                prompt = codec.prompt(row["instruction"], row.get("document", ""))
                target = codec.target(prompt, answer)
                seq = (*prompt.ids, *target)
                if len(target) > lm.MAX_NEW or len(seq) - 1 > block_size:
                    raise ValueError("target or complete example exceeds the generation budget")
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            yield row, (seq, len(prompt.ids) - 1), raw
    if not number:
        raise ValueError("supply at least one authorized training example")


def read_examples(path, codec, block_size, *, budget=None):
    examples, fingerprint = [], hashlib.sha256()
    for _, sample, raw in iter_examples(path, codec, block_size, budget=budget):
        examples.append(sample)
        fingerprint.update(raw)
    return examples, fingerprint.hexdigest()


def batches(examples, replay, steps):
    rng, old_rng = random.Random(SEED), random.Random(SEED + 1)
    for _ in range(steps):
        batch = [rng.choice(examples) for _ in range(4)]
        if replay is not None:
            # Keep the first three new draws identical to the no-replay control at *every* step.
            batch[-1] = old_rng.choice(replay)
        yield batch


def adapt(base, data, out, steps, *, replay=None):
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be in [1, {MAX_STEPS}]")
    out = Path(out)
    if out.exists():
        raise ValueError("choose a new output directory; no model will be overwritten")
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    model, codec = lm.load(base)
    initial = digest(dumps(model))
    budget = InputBudget()
    examples, file_hash = read_examples(data, codec, model.config["block_size"], budget=budget)
    previous, replay_record = None, {}
    if replay is not None:
        try:
            previous, old_hash = read_examples(replay, codec, model.config["block_size"], budget=budget)
        except ValueError as exc:
            raise ValueError(f"replay: {exc}") from exc
        replay_record = {"replay_sha256": old_hash, "replay_examples": len(previous), "replay_per_batch": 1}
    params = model.parameters()
    opt = AdamW(params, lr=0.0025)
    for step, batch in enumerate(batches(examples, previous, steps)):
        opt.lr = cosine_lr(step, steps, 0.0025, warmup=min(24, steps // 8))
        opt.zero_grad()
        for seq, first in batch:
            logits = embedding(model.forward(seq[:-1]), range(first, len(seq) - 1))
            scale(cross_entropy(logits, seq[first + 1:]), 0.25).backward()
        clip_grad_norm(params, 1.0)
        opt.step()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    weights = save(model, str(out / "instruction.gnnw"))
    manifest = {"version": "GI-01", "frequent": sorted(codec.frequent), "addresses": codec.use_addresses,
                "tokenizer": codec.tok.to_dict(), "weights_sha256": weights}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    receipt = {"version": "GI-04" if replay is not None else "GI-03", **replay_record,
               "parent_weights_sha256": initial, "weights_sha256": weights,
               "manifest_sha256": digest(encoded.encode()), "dataset_sha256": file_hash, "examples": len(examples),
               "steps": steps, "batch": 4, "seed": SEED, "as_limit_bytes": cap, "threads": 1,
               "backend": backend.backend_name(), "seconds": round(time.monotonic() - start, 2),
               "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / "adaptation.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (out / "instruction.json").write_text(encoded, encoding="utf-8")
    return receipt
