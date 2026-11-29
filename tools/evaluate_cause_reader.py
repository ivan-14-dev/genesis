"""Inference-only GI-05 comparison; both questions and both assignments must follow their source."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from genesis.lm import cause_reader as cr, instruction as lm
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools import train_cause_reader as training


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/science/lecture-gi05"
GI04 = ROOT / "docs/science/instruction-gi04"
NO_MOTIVE = (
    "Le {e} reste au programme, sa date sera communiquée demain.",
    "Le conseil a bien évoqué le {e} mais personne n'a fourni d'explication.",
    "Dans le registre, le {e} porte un numéro de dossier.",
    "Un courrier confirme le {e}. Rien n'en précise le motif.",
)


def cases(rows):
    for i, row in enumerate(rows):
        a, b = row["a"], row["b"]
        for swap, (x, y) in enumerate(((row["x"], row["y"]), (row["y"], row["x"]))):
            doc = row["document"].format(a=a, b=b, x=x, y=y)
            for side, (name, value) in enumerate(((a, x), (b, y))):
                q = row["question"].format(target=name)
                if doc.count(value) != 1:
                    raise ValueError(f"group {i}: expected a unique gold extract")
                start = doc.index(value)
                yield i, side, swap, q, doc, value, [start, start + len(value)]


def absent(rows):
    for i, r in enumerate(rows):
        name, other = r["a"], r["b"]
        doc = r["document"].format(**r)
        if i % 3 == 0:
            q = r["question"].format(target="zéphyr")
            label = "missing"
        elif i % 3 == 1:
            q = r["question"].format(target=name)
            doc += f" Le {name} fait aussi l'objet d'une rectification."
            label = "repeated"
        else:
            q = r["question"].format(target=name)
            doc = NO_MOTIVE[i // 3].format(e=name) + f" Le {other} est retardé : {r['y']}."
            label = "no_motive"
        yield i, label, q, doc


def run(model_dir, out):
    limit_training_memory()
    reader = cr.load(model_dir)
    training_record = json.loads((model_dir / "entrainement.json").read_bytes())
    manifest = digest((model_dir / "reader.json").read_bytes())
    if manifest != training_record["manifest_sha256"]:
        raise ValueError("reader and training record disagree")
    base = GI04 / "models/revision"
    if digest((base / "instruction.json").read_bytes()) != json.loads(
            (GI04 / "mesure/rapport.json").read_bytes())["models_sha256"]["revision"]:
        raise ValueError("wrong frozen GPT control")
    writer, codec = lm.load(base)
    fixtures = {k: json.loads(p.read_bytes()) for k, p in
                (("new", STUDY / "reserve.json"), ("known", GI04 / "reserve.json"))}
    old_events, old_reasons = set(training.EVENTS), set(training.REASONS)
    if len(fixtures["new"]) != 12 or any({r["a"], r["b"]} & old_events or {r["x"], r["y"]} & old_reasons
                                         for r in fixtures["new"]):
        raise ValueError("unexpected size or training overlap in the new reserve")
    out.mkdir(parents=True, exist_ok=False)
    scores, abstentions, statuses = defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter), defaultdict(Counter)
    results = defaultdict(dict)
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def measure(q, doc, **meta):
            predictions = {"gpt": lm.draft(writer, codec, q, doc), "proximity": reader.read(q, doc, proximity=True),
                           "reader": reader.read(q, doc)}
            for arm, pred in predictions.items():
                statuses[arm][pred["status"]] += 1
            raw.write((json.dumps({**meta, "question": q, "document": doc, "responses": predictions},
                                  ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            return predictions

        for suite, rows in fixtures.items():
            for group, side, swap, q, doc, value, span in cases(rows):
                preds = measure(q, doc, suite=suite, group=group, side=side, swap=swap, expected=value, span=span)
                for arm, p in preds.items():
                    ok = p["text"] == value and (p["status"] == "draft" if arm == "gpt" else
                                                 p["status"] == "extract" and p["evidence"]["span"] == span)
                    scores[suite][arm]["answers"] += ok
                    results[suite, arm, group][side, swap] = ok
            for arm in preds:
                for i in range(len(rows)):
                    verdict = results[suite, arm, i]
                    if len(verdict) != 4:
                        raise ValueError("incomplete group")
                    scores[suite][arm]["groups"] += all(verdict.values())
                    scores[suite][arm]["one_target_pairs"] += verdict[i % 2, 0] and verdict[i % 2, 1]
        for group, reason, q, doc in absent(fixtures["new"]):
            preds = measure(q, doc, suite="insufficient", group=group, category=reason, expected=None)
            for arm, p in preds.items():
                ok = p["status"] == "insufficient" or (p["status"] == "draft" and p["text"] == "Non précisé.")
                abstentions[arm][reason] += ok
    score = scores["new"]["reader"]["groups"]
    sources = [Path(__file__), Path(cr.__file__), Path(training.__file__), STUDY / "reserve.json",
               STUDY / "protocole.md", GI04 / "reserve.json", base / "instruction.json"]
    report = {"version": "GI-05", "scores": scores, "abstentions": abstentions, "statuses": statuses,
              "qualified": score >= 8 and score > scores["new"]["proximity"]["groups"]
              and sum(abstentions["reader"].values()) >= 10,
              "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources},
              "manifest_sha256": manifest, "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes())}
    (out / "rapport.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.out), indent=2))
