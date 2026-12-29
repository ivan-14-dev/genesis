"""D20: diagnose a native model's 20-example overfit before changing its architecture."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from genesis.lm import instruction as lm
from genesis.lm.instruction_adaptation import adapt
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.common_benchmark import ROOT as COMMON, write_report


ROOT = COMMON.parent / "diagnostic-20"
PARENT = COMMON / "reasoned"
QUESTIONS = ("Quelle est la ville de départ ?", "Quelle est la ville d’arrivée ?")
CITIES = (("Lyon", "Lille"), ("Dijon", "Tours"), ("Niort", "Nancy"), ("Metz", "Brest"),
          ("Rouen", "Caen"), ("Albi", "Agen"), ("Vannes", "Arles"), ("Gap", "Dieppe"),
          ("Dole", "Sète"), ("Troyes", "Chinon"))


def routes():
    for i, (start, end) in enumerate(CITIES):
        lines = (f"Départ : {start}", f"Arrivée : {end}")
        for role, q in enumerate(QUESTIONS):
            yield {"instruction": q, "document": "\n".join(lines[::-1] if i % 2 else lines),
                   "answer": (start, end)[role]}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def inspect(model, codec, rows):
    groups = defaultdict(Counter)
    samples = []
    for row in rows:
        prompt = codec.prompt(row["instruction"], row["document"])
        target = codec.target(prompt, row["answer"])
        if codec.decode(prompt, target[:-1])[0] != row["answer"]:
            raise ValueError("the supervised target does not decode to its answer")
        groups[prompt.ids][tuple(target)] += 1
        prefix, predictions = list(prompt.ids), []
        for token in target:
            logits = model.next_logits(prefix)
            predictions.append(logits.index(max(logits)))
            prefix.append(token)
        reply = lm.decode_prompt(model, codec, prompt)
        samples.append({**row, "prompt_sha256": digest(json.dumps(prompt.ids).encode()),
                        "target_ids": target, "forced_ids": predictions, "free_text": reply["text"],
                        "free_ids": reply["tokens"], "status": reply["status"],
                        "exact": reply["status"] == "draft" and reply["text"] == row["answer"]})
    return {"rows": samples, "examples": len(samples), "distinct_prompts": len(groups),
            "conflicting_prompts": sum(len(t) > 1 for t in groups.values()),
            "canonical_sequence_ceiling": sum(max(t.values()) for t in groups.values()),
            "first_token_exact": sum(x["forced_ids"][0] == x["target_ids"][0] for x in samples),
            "forced_eos_exact": sum(x["forced_ids"][-1] == x["target_ids"][-1] for x in samples),
            "forced_sequence_exact": sum(x["forced_ids"] == x["target_ids"] for x in samples),
            "free_exact": sum(x["exact"] for x in samples)}


def run(out):
    limit_training_memory()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "twenty.jsonl"
        write_rows(path, routes())
        before = inspect(*lm.load(PARENT), routes())
        receipt = adapt(PARENT, path, out, 840)
    after = inspect(*lm.load(out), routes())
    write_report(out / "fit.json", {"before": before, "after": after, "weights_sha256": receipt["weights_sha256"]})
    return {k: v for k, v in after.items() if k != "rows"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
