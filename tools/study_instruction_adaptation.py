"""Reproduce the two user-chosen GI-03 tasks; no task definitions are used by genesis adapt or write."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random

from genesis.lm import instruction as lm, instruction_adaptation as adaptation
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.evaluate_instruction import exact, trials


ROOT = Path(__file__).resolve().parents[1]
SCI = ROOT / "docs/science"
STUDY = SCI / "instruction-gi03"
PARENT = SCI / "instruction-gi01/models/local"


def cause(a, b, x, y, target, form, reverse):
    phrases = (
        "Le {event} est reporté à cause de {why}.", "Pour le {event}, le retard est dû à {why}.",
        "Le {event} attend en raison de {why}.", "C'est {why} qui retarde le {event}.",
        "On décale le {event} ; la raison donnée est {why}.", "Pour cause de {why}, le {event} devra attendre."
    )
    questions = (
        "Pourquoi reporte-t-on le {n} ?", "Quelle est la cause du retard pour le {n} ?",
        "Indique la cause pour le {n}.", "Qu'est-ce qui retarde le {n} ?",
        "Quelle raison explique le report du {n} ?", "Pourquoi faut-il décaler le {n} ?"
    )
    clauses = [phrases[form].format(event=e, why=w) for e, w in ((a, x), (b, y))]
    return {"instruction": questions[form].format(n=(b if target else a)),
            "document": " ".join(reversed(clauses) if reverse else clauses), "answer": y if target else x}


def code(name, square, form):
    choices = (
        ("Écris en Python la fonction indiquée qui double x.", "Écris en Python la fonction indiquée qui élève x au carré."),
        ("Définis en Python la fonction donnée : double de x.", "Définis en Python la fonction donnée : carré de x."),
        ("Code la fonction nommée dans le texte pour doubler x.", "Code la fonction nommée dans le texte pour calculer le carré de x."),
        ("En Python, rends deux fois x avec cette fonction.", "En Python, rends x multiplié par lui-même avec cette fonction."),
        ("La fonction porte le nom fourni ; elle doit renvoyer le double de x.", "La fonction porte le nom fourni ; elle doit renvoyer le carré de x."),
        ("Implémente avec ce nom la multiplication de x par deux.", "Implémente avec ce nom la multiplication de x par x.")
    )
    return {"instruction": choices[form][square], "document": name,
            "answer": f"def {name}(x):\n    return x * " + ("x" if square else "2")}


def training_file(path):
    rng = random.Random(79)
    events = "concert match débat cours défilé salon spectacle repas".split()
    reasons = ["la neige", "la crue", "la pluie", "la tempête", "la grève", "la pénurie", "la panne", "la marée"]
    with path.open("x", encoding="utf-8") as file:
        for i in range(48):
            a, b = rng.sample(events, 2)
            x, y = rng.sample(reasons, 2)
            rows = [cause(a, b, x, y, target, i % 3, reverse) for target in (0, 1) for reverse in (False, True)]
            rows += [code(f"calcul_{2*i+n}", square, i % 3) for n in (0, 1) for square in (False, True)]
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def evaluate(directory, out):
    limit_training_memory()
    arms = {"parent": lm.load(PARENT), "adapted": lm.load(directory)}
    receipt = json.loads((directory / "adaptation.json").read_bytes())
    parent = json.loads((PARENT / "instruction.json").read_bytes())
    if (digest((directory / "instruction.json").read_bytes()) != receipt["manifest_sha256"]
            or receipt["parent_weights_sha256"] != parent["weights_sha256"]
            or receipt["dataset_sha256"] != digest((STUDY / "train.jsonl").read_bytes())):
        raise ValueError("model lineage or training set differs from GI-03")
    reserve = json.loads((STUDY / "reserve.json").read_bytes())
    old = SCI / "instruction-gi01/reserve.json"
    opened = SCI / "instruction-gi02/reserve.json"
    scores = {k: Counter() for k in arms}
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def measure(row, metadata):
            replies = {k: lm.draft(*arm, row["instruction"], row["document"]) for k, arm in arms.items()}
            raw.write((json.dumps({**metadata, **row, "responses": replies}, ensure_ascii=False,
                                  separators=(",", ":")) + "\n").encode())
            return {k: exact(p, row.get("answer")) for k, p in replies.items()}

        for i, (a, b, x, y, name) in enumerate(reserve):
            form = i % 3 + (3 if i >= 6 else 0)
            for task, rows in (
                ("cause", [cause(a, b, v, w, i % 2, form, i % 4 < 2) for v, w in ((x, y), (y, x))]),
                ("code", [code(name, sq, form) for sq in (False, True)])
            ):
                both = [measure(r, {"set": "new", "task": task, "group": i, "variant": j})
                        for j, r in enumerate(rows)]
                for k, key in scores.items():
                    key[task + ("_new" if i >= 6 else "_familiar")] += all(s[k] for s in both)

        history = {}
        for group, _, task, swap, q, doc, target in trials(json.loads(old.read_bytes())):
            verdict = measure({"instruction": q, "document": doc, "answer": target},
                              {"set": "historical", "task": task, "group": group, "swap": swap})
            for k, ok in verdict.items():
                if task == "absent":
                    scores[k]["old_absent"] += ok
                elif not swap:
                    history[k, group, task] = ok
                else:
                    scores[k]["old_" + task] += history[k, group, task] and ok
        for task, q, doc, criterion in json.loads(opened.read_bytes())["open"]:
            measure({"instruction": q, "document": doc}, {"set": "open", "task": task, "criterion": criterion})
    candidate = scores["adapted"]
    inputs = [Path(__file__), Path(adaptation.__file__), Path(lm.__file__), STUDY / "protocole.md",
              STUDY / "reserve.json", STUDY / "train.jsonl", old, opened]
    report = {"version": "GI-03", "pairs_per_task": len(reserve), "scores": scores,
              "passes_new_thresholds": all(candidate[t+"_new"] >= 3 and
                                           candidate[t+"_new"] + candidate[t+"_familiar"] >= 8 for t in ("cause", "code")),
              "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes()),
              "adaptation_sha256": digest((directory / "adaptation.json").read_bytes()),
              "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in inputs}}
    (out / "rapport.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("--out", type=Path, required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        training_file(args.out)
    else:
        print(json.dumps(evaluate(args.model, args.out), indent=2))
