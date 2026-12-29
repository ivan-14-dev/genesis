"""Inference-only GI-01 transfer, graded on whole outputs (never on mere word presence)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

from genesis.lm import instruction as lm
from genesis.nn.models import TinyGPT
from genesis.nn.serialize import digest, dumps
from tools.contrast_reading import limit_training_memory


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"docs/science/instruction-gi01"


def trials(fixtures):
    for i, (domain, a, b, x, y, form) in enumerate(fixtures["groups"]):
        for swap in (False, True):
            v, w = (y, x) if swap else (x, y)
            doc = form.format(a=a,b=b,x=v,y=w)
            n, m, value, other = (b, a, w, v) if i % 2 else (a, b, v, w)
            for task, q, answer in (
                    ("value", f"Quelle est la valeur de {n} ?", value),
                    ("title", f"Donne un titre court pour {n}.", f"{n} — {value}"),
                    ("sentence", f"Rédige une phrase pour {n}.", f"Pour {n}, on retient {value}."),
                    ("list", f"Liste {n} puis {m}.", f"- {n} : {value}\n- {m} : {other}")):
                yield i, domain, task, swap, q, doc, answer
            if not swap:
                yield i, domain, "absent", False, "Quelle est la valeur de Lunelle ?", doc, "Non précisé."


def exact(reply, expected):
    return reply["status"] == "draft" and reply["text"] == expected


def run(models, out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    arms = {k: lm.load(models/k) for k in ("local","bpe")}
    init = TinyGPT(**arms["local"][0].config)
    train = json.loads((models/"entrainement.json").read_bytes())
    if any(digest(dumps(init)) != train["arms"][k]["initial_sha256"] or
           digest((models/k/"instruction.json").read_bytes()) != train["arms"][k]["manifest_sha256"] for k in arms):
        raise ValueError("models do not match frozen training record")
    arms["initial"] = (init, arms["local"][1])
    fixtures = json.loads((STUDY/"reserve.json").read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    scores, pairs = defaultdict(Counter), defaultdict(dict)
    statuses = defaultdict(Counter)
    with (out/"predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def write(row):
            raw.write((json.dumps(row, ensure_ascii=False, separators=(",",":"))+"\n").encode())
        for group, domain, task, swap, q, doc, answer in trials(fixtures):
            responses = {}
            for name, arm in arms.items():
                pred = lm.draft(*arm, q, doc)
                ok = exact(pred, answer)
                responses[name] = pred
                statuses[name][pred["status"]] += 1
                if task == "absent":
                    scores[name]["absent_correct"] += ok
                else:
                    scores[name][task+"_exact"] += ok
                    pairs[name][group, task, swap] = ok
            write({"group": group, "domain": domain, "task": task, "swap": swap, "instruction": q,
                   "document": doc, "expected": answer, "responses": responses})
        for category, q, doc, criteria in fixtures["open"]:
            write({"category": category, "instruction": q, "document": doc, "criteria": criteria,
                   "responses": {k: lm.draft(*arm, q, doc) for k, arm in arms.items()}})
    tasks = ("value","title","sentence","list")
    for name in arms:
        for task in tasks:
            scores[name][task+"_pairs"] = sum(pairs[name][g,task,False] and pairs[name][g,task,True] for g in range(24))
    selected = scores["local"]
    inputs = [Path(__file__), ROOT/"tools/train_instruction.py", Path(lm.__file__), STUDY/"reserve.json", STUDY/"protocole.md"]
    rep = {"protocol": "GI-01", "scores": scores, "groups": 24, "closed_statuses": statuses, "open_probes": 8,
           "passes_closed_thresholds": all(selected[t+"_pairs"] >= 18 for t in tasks) and selected["absent_correct"] >= 22,
           "predictions_sha256": digest((out/"predictions.jsonl.gz").read_bytes()),
           "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in inputs},
           "training_sha256": digest((models/"entrainement.json").read_bytes()), "as_limit_bytes": cap,
           "threads": 1, "seconds": round(time.monotonic()-start,2), "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/"rapport.json").write_text(json.dumps(rep, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.models, args.out), indent=2))
