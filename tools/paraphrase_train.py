"""Adapt two copies under the same budget: only the wording of the question changes."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from genesis.lm import instruction as lm
from genesis.lm.instruction_adaptation import adapt
from genesis.nn.budget import limit_training_memory
from tools.common_benchmark import UNKNOWN, write_report
from tools.diagnostic_fit import QUESTIONS, write_rows
from tools.diagnostic_remedy import replay_file, successes
from tools.diagnostic_transfer import frozen, image_peak_kib
from tools.paraphrase_cases import PARENT, PARENT_MANIFEST, ROOT, fingerprint, pairs, predictor, score


def training_examples(dataset, varied):
    for pair in dataset:
        for role, answer in enumerate(pair.answers):
            yield {"instruction": (pair.questions if varied else QUESTIONS)[role],
                   "document": pair.document, "answer": UNKNOWN if answer is None else answer}


def matched_rows(path, varied):
    h = hashlib.sha256()
    def rows():
        for row in training_examples(pairs("train"), varied):
            h.update((json.dumps([row["document"], row["answer"]], ensure_ascii=False) + "\n").encode())
            yield row
    write_rows(path, rows())
    return h.hexdigest()


def run(out):
    cap = limit_training_memory()
    frozen(PARENT / "instruction.json", PARENT_MANIFEST)
    baseline = json.loads((ROOT / "baseline.json").read_text())
    for split in ("train", "dev"):
        if fingerprint(split) != baseline["sha256"][split]:
            raise ValueError(f"{split} has changed since preregistration")
    out.mkdir(parents=True, exist_ok=False)
    old = set(successes(*lm.load(PARENT)))
    report = {"as_limit_bytes": cap, "parent_old_successes": sorted(old), "arms": {}}
    with TemporaryDirectory() as work:
        tmp = Path(work)
        replay = replay_file(tmp)
        for name in ("canonical", "varied"):
            directory = out / name
            data = tmp / f"{name}.jsonl"
            matched = matched_rows(data, varied=name == "varied")
            receipt = adapt(PARENT, data, directory, 840, replay=replay)
            dev = score(pairs("dev"), predictor(directory))
            retained = set(successes(*lm.load(directory)))
            report["arms"][name] = {
                "training": receipt, "documents_and_targets_sha256": matched, "development": dev,
                "old_losses": sorted(old - retained), "old_gains": sorted(retained - old)}
    left, right = report["arms"].values()
    if (left["documents_and_targets_sha256"] != right["documents_and_targets_sha256"]
            or any(left["training"][k] != right["training"][k] for k in
                   ("parent_weights_sha256", "examples", "replay_sha256", "seed", "steps", "batch"))
            or left["training"]["dataset_sha256"] == right["training"]["dataset_sha256"]):
        raise ValueError("the arms did not differ in wording alone")
    report["process_image_peak_kib"] = image_peak_kib()
    write_report(out / "training.json", report)
    return {k: v["development"]["stats"] for k, v in report["arms"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
