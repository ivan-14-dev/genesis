"""GC-01 frozen evaluation. Grade the *rendered words* separately from the graph result."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import re
import sys
import time

from genesis.lm import grounded_reply as gr, relation_lessons as lessons, relation_reader as rr
from genesis.nn import backend
from genesis.nn.models import TinyGPT
from genesis.nn.serialize import digest
from tools.contrast_reading import limit_training_memory
from tools.evaluate_relation_reader import assemble, statement


ROOT = Path(__file__).resolve().parents[1]
R02 = ROOT / "docs/science/relations-r02"
STUDY = ROOT / "docs/science/generation-gc01"


def stories():
    rng = random.Random(53)
    names = [a+b+c for a in ("cal", "fer", "sil", "tou", "bel", "dor", "pal", "zou")
             for b in ("ma", "do", "lé", "so", "li", "tu", "bo", "vi") for c in ("lle", "nin", "ris", "net")]
    rng.shuffle(names)
    for group in range(24):
        fam, i = divmod(group, 8)
        layers = [names[8*group+j:8*group+j+2] for j in range(0, 8, 2)]
        who = layers[0][0]
        if fam == 0:
            noun = ("pli", "sac", "carton", "ballot")[i % 4]
            layers[1] = [f"le {noun} de {n}" for n in layers[1]]
            first = ("De quoi est rempli", "Quelle matière contient", "Qu'y a-t-il dans")
            last = (f"le {noun} remis à {who}", f"le {noun} qui aboutit chez {who}", f"le {noun} destiné à {who}")
            path = ("recoit", "contenu")
        elif fam == 1:
            first = (f"Si je pars de {who},", f"Au départ de {who},", f"En passant par {who},")
            last = ("quel signe vais-je découvrir", "quel symbole vais-je apercevoir", "quel emblème est visible")
            path = ("relais", "destination", "signe")
        else:
            first = ("Quel format produit", "Quel format donne", "Quel format fournit")
            last = (f"l'outil employé par {who}", f"l'outil de {who}", f"l'outil que {who} emploie")
            path = ("emploie", "produit")
        # No diagonal (demonstrated) or (0, 1) (the historical R-02 paraphrases).
        left, right = ((0, 2), (1, 0), (1, 2), (2, 0), (2, 1))[i % 5]
        question = f"{first[left]} {last[right]} ?"
        def line(a, rel, b, inverted):
            if rel in ("emploie", "produit"):
                text = f"{b} est produit par {a}" if inverted and rel == "produit" else f"{a} {rel} {b}"
                return text.capitalize()+".", (a, rel, b)
            return statement(a, rel, b, inverted)
        order = list(range(2*len(path)))
        rng.shuffle(order)
        hop = i % len(path)
        for variant in ("original", "swap", "missing", "ambiguous", "unsupported_fact", "unsupported_question"):
            q, rows, gold, lane = question, [], [], 0
            for h, rel in enumerate(path):
                for j in (0, 1):
                    dest = j ^ (variant == "swap" and h == hop)
                    row = line(layers[h][j], rel, layers[h+1][dest], (i+h+j) % 2)
                    rows.append(row)
                    if j == lane:
                        gold.append(row)
                lane ^= variant == "swap" and h == hop
            rows = [rows[k] for k in order]
            if variant == "missing":
                rows.remove(gold[hop])
            elif variant == "ambiguous":
                rows.append(line(layers[hop][0], path[hop], layers[hop+1][1], False))
            elif variant == "unsupported_fact":
                rows.append((f"Une exception annule le choix de {who}.", None))
            elif variant == "unsupported_question":
                q = question[:-1] + f"ou bien son contraire pour {layers[0][1]} ?"
            text, _, edges = assemble(rows, q)
            proof = [next(e for e in edges if e["triple"] == list(tr)) for _, tr in gold
                     ] if variant in ("original", "swap") else []
            yield group, variant, text, proof


def surface_ok(generation, answer, refs, style):
    if generation.get("status") != "generated":
        return False
    text = generation["text"]
    if style == "bref":
        return text in (f"Je trouve {answer}.", f"La réponse est {answer}.")
    citations = " puis ".join(f"[{n}]" for n in refs)
    return (re.findall(r"\[(\d+)\]", text) == list(map(str, refs)) and
            text in (f"Selon {citations}, la réponse est {answer}.", f"Les faits {citations} donnent {answer}."))


def historical(reader):
    hits = defaultdict(Counter)
    with gzip.open(R02 / "mesure/predictions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            case = json.loads(line)
            if "variant" not in case:
                continue
            pred = reader.answer(" ".join([*case["passages"], case["question"]]))
            expected = case["status"]
            ok = (pred["status"] == expected and pred["answer"] == case["value"]
                  and (expected != "answered" or pred["proof"] == case["gold_proof"]))
            hits[case["variant"]]["correct"] += ok
            hits[case["variant"]]["total"] += 1
    return hits


def run(model_dir, out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    builtin, trained = gr.load(model_dir)
    orig = rr.load_bundle(R02 / "reader")
    extra = gr.read_json(STUDY / "atelier.json")
    core = lessons.extend(orig, builtin)
    readers = {"r02": orig, "whole": lessons.extend(lessons.extend(orig, builtin, compose=False), extra, compose=False),
               "no_user_lesson": core, "composed": lessons.extend(core, extra)}
    speakers = {"trained": trained, "initial": gr.Speaker(TinyGPT(**gr.CONFIG))}
    scores, good = defaultdict(Counter), defaultdict(dict)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        for group, variant, text, proof in stories():
            positive = bool(proof)
            value = proof[-1]["triple"][2] if positive else None
            row = {"group": group, "variant": variant, "text": text, "answer": value, "proof": proof}
            replies = {k: model.answer(text) for k, model in readers.items()}
            for name, response in replies.items():
                if positive:
                    strict = response["status"] == "answered" and response["answer"] == value and response["proof"] == proof
                    good[name][group, variant] = strict
                else:
                    scores[name]["abstained"] += response["answer"] is None
                    scores[name]["right_reason"] += response["status"] == variant and response["answer"] is None
            row["reading"] = replies
            resp = replies["composed"]
            utterances = {}
            for name, speaker in speakers.items():
                both = True
                for style in gr.STYLES:
                    gen = speaker.utterance(resp, style)
                    utterances[f"{name}/{style}"] = gen
                    if positive:
                        ok = good["composed"][group, variant] and surface_ok(gen, value, [e["source"]["id"] for e in proof], style)
                        scores[name][style+"_correct"] += ok
                        both = both and ok
                    else:
                        raw_text = gen.get("text", "")
                        expected = ({"missing": f'Il manque un lien pour {resp.get("at")}.',
                                     "ambiguous": f'Plusieurs liens sont possibles pour {resp.get("at")}.'}.get(variant))
                        valid = (gen["status"] == "generated" and raw_text == expected if expected is not None
                                 else gen["status"] == "not_applicable" and not raw_text)
                        both = both and valid and resp["status"] == variant and resp["answer"] is None
                if positive:
                    good[name][group, variant] = both
                else:
                    scores[name]["correct_abstention_both_styles"] += both
            row["generation"] = utterances
            raw.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode())
    for name, results in good.items():
        scores[name]["pairs"] = sum(results[g, "original"] and results[g, "swap"] for g in range(24))
    inputs = [Path(__file__), ROOT / "tools/train_grounded_reply.py", STUDY / "atelier.json", STUDY / "lecon.json",
              STUDY / "protocole.md", R02 / "reader/reader.json", R02 / "reader/roles.gnnw",
              R02 / "mesure/predictions.jsonl.gz", ROOT / "tools/evaluate_relation_reader.py"]
    sources = [Path(m.__file__).resolve() for n, m in sys.modules.items()
               if n.startswith("genesis.") and getattr(m, "__file__", None)]
    report = {"protocol": "GC-01", "scores": scores, "historical_r02": historical(core),
              "passed": scores["trained"]["pairs"] >= 20 and scores["trained"]["correct_abstention_both_styles"] == 96,
              "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(set(inputs+sources))},
              "model_sha256": {n: digest((model_dir/n).read_bytes()) for n in ("generator.json", "speaker.gnnw")},
              "predictions_sha256": digest((out/"predictions.jsonl.gz").read_bytes()),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "as_limit_bytes": cap,
              "threads": 1, "seconds": round(time.monotonic()-start, 2), "python": sys.version.split()[0],
              "kernel_sha256": backend.kernel_source_digest()}
    (out/"rapport.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.out)["scores"], indent=2))
