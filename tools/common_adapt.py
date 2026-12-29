"""Supervised stages of the common-model experiment. Never reads the final test set."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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


def evidence_data(data, directory):
    replay, lesson = directory / "replay.jsonl", directory / "lesson.jsonl"
    with training_file(data, "instruct").open("rb") as src, replay.open("xb") as dst:
        for i, line in enumerate(src):
            if i % 2 == 0:
                dst.write(line)
    causes = ("le passage est fermé", "la porte est bloquée", "la rampe est occupée",
              "la salle est pleine", "la clef manque", "le signal est éteint", "la voie est coupée")
    k = 0
    with training_file(data, "evidence").open(encoding="utf-8") as src, lesson.open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if row["answer"] == causes[0]:
                reason = causes[k % len(causes)]
                row["document"] = row["document"].replace(causes[0], reason)
                row["answer"] = reason
                k += 1
            dst.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return lesson, replay


def contrast(model_dir):
    model, codec = lm.load(model_dir)
    pairs = (
        ("Indique le total.", ("On reçoit 3 bols puis 4.", "7"), ("On reçoit 3 bols puis 6.", "9")),
        ("Recopie la raison du retard.", ("Zénith attend car le toit est ouvert.", "le toit est ouvert"),
         ("Zénith attend car le banc est mouillé.", "le banc est mouillé")),
        ("Une attente est-elle nécessaire ?", ("Zénith est bleu. Tout objet bleu doit attendre.", "oui"),
         ("Zénith est bleu. Aucun objet bleu ne doit attendre.", "non")),
        ("Quel est le dessin choisi ?", ("La fiche du Four donne le motif : spirale.", "spirale"),
         ("La fiche du Four ne dit rien du motif.", "Non précisé.")),
    )
    results = []
    for q, left, right in pairs:
        outputs = []
        for doc, expected in (left, right):
            result = lm.draft(model, codec, q, doc)
            outputs.append({"document": doc, "expected": expected, "text": result["text"], "status": result["status"],
                            "exact": result["status"] == "draft" and result["text"] == expected})
        results.append({"instruction": q, "variants": outputs, "both_exact": all(r["exact"] for r in outputs)})
    return results


def refine(data, out):
    base = ROOT / "instructed"
    with TemporaryDirectory() as tmp:
        lesson, replay = evidence_data(data, Path(tmp))
        receipt = adapt(base, lesson, out, 840, replay=replay)
    report = {"evidence_before": development(base, "evidence"), "evidence_after": development(out, "evidence"),
              "instruction_after": development(out, "instruct"),
              "pairs_before": contrast(base), "pairs_after": contrast(out)}
    (out / "dev.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("instruct", "evidence"), default="instruct")
    args = parser.parse_args()
    print(json.dumps((tune if args.stage == "instruct" else refine)(args.data, args.out), indent=2))
