"""Supervised stages of the common-model experiment. Never reads the final test set."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.lm.instruction_adaptation import adapt
from tools.common_data import ROOT, records, sources


def training_file(data, stage):
    name = f"train-{stage}.jsonl"
    expected = json.loads((ROOT / "corpus.json").read_text())[name]["sha256"]
    path = data / name
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"{name}: fingerprint differs from the authorized corpus")
    return path


def development(model_dir, stage):
    model, codec = lm.load(model_dir)
    counts = {}
    for src in sources("dev"):
        for row in records(src, stage):
            family = counts.setdefault(row["instruction"], Counter())
            # First four examples per wording in each development domain.
            if family[src["id"]] >= 4:
                continue
            result = lm.draft(model, codec, row["instruction"], row["document"])
            family[src["id"]] += 1
            family["tested"] += 1
            if result["status"] == "draft" and result["text"] == row["answer"]:
                family["exact"] += 1
    return counts


def tune(data, out):
    base = ROOT / "pretrained"
    receipt = adapt(base, training_file(data, "instruct"), out, 840)
    report = {"before": development(base, "instruct"), "after": development(out, "instruct")}
    (out / "dev.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(tune(args.data, args.out), indent=2))
