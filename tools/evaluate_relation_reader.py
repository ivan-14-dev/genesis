"""Inference-only R-02 challenge: paired interventions, exact ordered citations and abstentions."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import sys
import time

from genesis.lm import anchor_reader, relation_reader as rr
from genesis.nn import backend
from genesis.nn.models import MLPClassifier
from genesis.nn.serialize import digest
from tools.contrast_reading import limit_training_memory


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/science/relations-r02"
LC02 = ROOT / "docs/science/lecture-contrastive/lc02/reader"
R01 = ROOT / "docs/science/raisonnement-r01/cas.json"
POS = ("original", "swap", "reverse_original", "reverse_swap")
NEG = ("missing", "ambiguous", "unsupported_fact")


def statement(a, rel, b, inverted):
    styles = {"recoit": (f"{a} reçoit {b}", f"{b} revient à {a}"),
              "contenu": (f"{a} contient du {b}", f"{b} se trouve dans {a}"),
              "relais": (f"{a} dépend de {b}", f"{b} sert de relais pour {a}"),
              "destination": (f"{a} dessert {b}", f"{b} est accessible depuis {a}"),
              "signe": (f"{a} expose le signe {b}", f"le signe {b} est visible à {a}")}
    return styles[rel][inverted].capitalize() + ".", (a, rel, b)


def reserve():
    rng = random.Random(37)
    names = [a + b + c for a in ("fi", "za", "ké", "sé", "vé", "ro", "dé", "bo")
             for b in ("val", "sen", "rim", "tur", "mal", "dor", "zil", "jal")
             for c in ("is", "on", "in", "el")]
    rng.shuffle(names)
    for group in range(24):
        nameset = names[group*8:group*8+8]
        layers = [nameset[i:i+2] for i in range(0, 8, 2)]
        start = layers[0][0]
        kind = None
        if group % 2 == 0:
            path = ["recoit", "contenu"]
            kind = ("ballot", "carton", "colis")[(group // 2) % 3]
            layers[1] = [f"le {kind} de {w}" for w in layers[1]]
            q = (f"Quel matériau {start} trouvera-t-elle dans son {kind} ?" if group % 4 == 0
                 else f"Quel est le contenu du {kind} reçu par {start} ?")
        else:
            path = ["relais", "destination", "signe"]
            q = (f"Quel signe {start} permet-il de retrouver ?" if group % 4 == 1
                 else f"En partant de {start}, quel signe verra-t-on ?")
        hop = group // 2 % len(path)
        order = list(range(2 * len(path)))
        rng.shuffle(order)
        for variant in (*POS, *NEG, "novel_question", *(("backwards_edge",) if len(path) == 3 else ())):
            swap = variant in ("swap", "reverse_swap")
            rows, gold = [], []
            lane = 0
            for h, rel in enumerate(path):
                for j in range(2):
                    dest = j ^ (swap and h == hop)
                    row = statement(layers[h][j], rel, layers[h+1][dest], (group // 2 + h + j) % 2)
                    rows.append(row)
                    if j == lane:
                        gold.append(row)
                lane ^= swap and h == hop
            ordered = [rows[k] for k in order]
            if variant.startswith("reverse_"):
                ordered.reverse()
            expected, question = "answered", q
            if variant == "missing":
                ordered.remove(gold[hop])
                expected = "missing"
            elif variant == "ambiguous":
                ordered.insert(1, statement(layers[hop][0], path[hop], layers[hop+1][1], group % 2))
                expected = "ambiguous"
            elif variant == "unsupported_fact":
                ordered.insert(1, (f"Une correction annule le trajet de {start}.", None))
                expected = "unsupported_fact"
            elif variant == "backwards_edge":
                index = ordered.index(gold[1])
                a, rel, b = gold[1][1]
                ordered[index] = statement(b, rel, a, group % 2)
                expected = "missing"
            elif variant == "novel_question":
                question = (f"De quoi est rempli le {kind} qui aboutit chez {start} ?" if kind
                            else f"Si je pars de {start}, quel symbole vais-je apercevoir ?")
                # The question is answerable; abstention is a coverage failure, not a success.
            yield group, variant, ordered, question, expected, gold, (start, path, 0 if kind else -1, kind)


def assemble(rows, question):
    sentences, edges, offset = [], [], 0
    for i, (sentence, triple) in enumerate(rows, 1):
        sentences.append(sentence)
        if triple:
            edges.append({"triple": list(triple), "source": {"id": i, "text": sentence,
                          "start": offset, "end": offset + len(sentence)}})
        offset += len(sentence) + 1
    middle = (len(rows) + 1) // 2
    return " ".join([*sentences, question]), [" ".join(sentences[:middle]), " ".join(sentences[middle:])], edges


def grade(pred, expected, value, proof):
    answer_ok = pred["status"] == expected and pred["answer"] == value
    return answer_ok, answer_ok and (expected != "answered" or pred["proof"] == proof)


def evaluate(directory, out):
    ceiling = limit_training_memory()
    import resource

    start = time.monotonic()
    target = rr.load_bundle(directory)
    doc = json.loads((directory / "reader.json").read_bytes())
    facts, questions = doc["facts"], doc["questions"]
    initial = MLPClassifier(**rr.architecture(facts)[2])
    readers = {"trained": target, "initial": rr.Reader.from_model(facts, questions, initial),
               "table": rr.Reader(facts, questions)}
    lc = anchor_reader.load_bundle(LC02)
    out.mkdir(parents=True, exist_ok=False)
    totals = {k: Counter() for k in (*readers, "oracle", "lc02")}
    pairs = {k: {} for k in totals}
    replay = []
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def write(row):
            raw.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())

        for group, variant, rows, q, expected, gold, plan in reserve():
            text, passages, edges = assemble(rows, q)
            proof = [next(e for e in edges if e["triple"] == list(triple) and e["source"]["text"] == sentence)
                     for sentence, triple in gold] if expected == "answered" else []
            value = gold[-1][1][-1] if expected == "answered" else None
            predictions = {k: model.answer(text) for k, model in readers.items()}
            if variant in POS:
                predictions["oracle"] = rr.follow(edges, *plan)
            baseline, _ = anchor_reader.classify(*lc, passages, q)
            predictions["lc02"] = baseline
            for k, pred in predictions.items():
                if k == "lc02":
                    answer_ok = (not pred["clarify"] and pred["answer"].casefold() == value
                                 if value is not None else pred["clarify"])
                    strict = answer_ok  # answer-only baseline, no fabricated proof
                else:
                    answer_ok, strict = grade(pred, expected, value, proof)
                if variant in POS:
                    totals[k]["answers"] += answer_ok
                    totals[k]["positive_variants"] += 1
                    pairs[k][group, variant] = strict
                elif variant in NEG:
                    totals[k]["negative_trials"] += 1
                    totals[k]["abstained"] += bool(pred["clarify"] if k == "lc02" else pred["answer"] is None)
                    totals[k]["clarified" if k == "lc02" else "correct_reason"] += strict
                else:
                    totals[k][variant + "_correct"] += strict
            if variant == "original":
                totals["trained"]["triples"] += len(rows)
                totals["trained"]["triples_correct"] += sum(target.extract(rr.tokens(s[:-1])) == t for s, t in rows)
            write({"group": group, "variant": variant, "passages": passages, "question": q, "status": expected,
                   "value": value, "gold_proof": proof, "responses": predictions})
        for family in json.loads(R01.read_bytes())["stories"]:
            for ps, q, answer in family["cases"]:
                pred = target.answer(" ".join([*ps, q]))
                replay.append({"group": family["group"], "expected": answer, "status": pred["status"],
                               "answer": pred["answer"]})
                write({"historical": family["group"], "passages": ps, "question": q,
                       "value": answer, "response": pred})
    for k, results in pairs.items():
        for prefix in ("", "reverse_"):
            totals[k][prefix + "pairs"] = sum(results[g, prefix+"original"] and results[g, prefix+"swap"]
                                               for g in range(24))
    sources = [Path(m.__file__).resolve() for n, m in sys.modules.items()
               if n.startswith("genesis.") and getattr(m, "__file__", None)]
    inputs = [R01, RECORD / "protocole.md", Path(__file__), ROOT / "tools/train_relation_reader.py",
              *(LC02 / f for f in ("reader.json", "copy.gnnw", "tagger.gnnw"))]
    target_scores = totals["trained"]
    report = {"protocol": "R-02", "scores": totals, "historical_replay": replay, "groups": 24,
              "passed": target_scores["pairs"] >= 20 and target_scores["abstained"] == 72,
              "bundle_sha256": {p: digest((directory / p).read_bytes()) for p in ("roles.gnnw", "reader.json")},
              "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(set(inputs + sources))},
              "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes()),
              "threads": 1, "as_limit_bytes": ceiling, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "kernel_sha256": backend.kernel_source_digest(), "python": sys.version.split()[0],
              "seconds": round(time.monotonic()-start, 2)}
    (out / "rapport.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory for the raw predictions and scores")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model, args.out)["scores"], indent=2))
