"""GC-02: check revision, provenance and isolation against fresh one-shot inferences."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random

from genesis.lm import grounded_reply as gr, relation_lessons as lessons, relation_reader as rr
from genesis.lm.working_dialogue import Session
from genesis.nn.serialize import digest
from tools.contrast_reading import limit_training_memory


STUDY = Path(__file__).resolve().parents[1] / "docs/science/generation-gc01"


def scenes():
    names = [a+b for a in ("pil", "vic", "bex", "col", "jul", "wol", "kir", "xel", "rol")
             for b in ("ané", "uri", "ève", "oni", "ari", "imo", "ué", "osi", "ure")]
    random.Random(47).shuffle(names)
    for i in range(12):
        a, b, c, val, other = names[5*i:5*i+5]
        if i % 2:
            facts = [f"{a} emploie {b}.", f"{b} produit {val}.", f"{other} est produit par {c}."]
            replace = f"{a} emploie {c}."
            q = f"Quel format fournit l'outil de {a} ?"
        else:
            facts = [f"{a} reçoit le pli de {b}.", f"Le pli de {b} contient du {val}.",
                     f"Le pli de {c} contient du {other}."]
            replace = f"{a} reçoit le pli de {c}."
            q = f"Quelle matière contient le pli destiné à {a} ?"
        order = list(range(3))
        random.Random(47+i).shuffle(order)
        yield [facts[j] for j in order], [order.index(j)+1 for j in range(3)], replace, q, val, other


def run(out):
    cap = limit_training_memory()
    import resource

    base = STUDY.parent/"relations-r02/reader"
    builtin, speaker = gr.load(STUDY/"generator")
    core = lessons.extend(lessons.extend(rr.load_bundle(base), builtin), gr.read_json(STUDY/"atelier.json"))
    model = gr.GroundedReader(core, speaker, "explique")
    scores = Counter()
    out.mkdir(parents=True, exist_ok=False)
    with (out/"tours.jsonl.gz").open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as raw:
        for g, (facts, (n, original, alt), replacement, q, val, other) in enumerate(scenes()):
            full = " ".join(facts)
            changed = list(facts)
            changed[n-1] = replacement
            turns = ["contexte : "+full, q, f"Et si [{n}] : {replacement}", q,
                     f"Corrige [{n}] : Une reformulation incomprise.", q,
                     f"Corrige [{n}] : {replacement}", q, "oublie", q]
            session = Session(model)
            responses = [session.answer(t) for t in turns]
            stateless = model.answer(q)
            oracles = [model.answer(f+" "+q) for f in (full, " ".join(changed))]
            grades = []
            for idx, swapped, source_turn in ((1, False, 1), (2, True, 3), (3, False, 1), (5, False, 1),
                                              (6, True, 7), (7, True, 7)):
                resp = responses[idx]
                target = other if swapped else val
                oracle = oracles[int(swapped)]
                expected_origin = {1: "story", 3: "hypothesis", 7: "correction"}[source_turn]
                sources = [e["source"] for e in resp["proof"]]
                grades.append(resp["answer"] == oracle["answer"] == target
                              and resp["generation"]["status"] == "generated"
                              and resp["generation"]["text"] == oracle["generation"]["text"]
                              and [e["triple"] for e in resp["proof"]] == [e["triple"] for e in oracle["proof"]]
                              and [(s["id"], s["turn"], s["origin"]) for s in sources]
                              == [(n, source_turn, expected_origin), (alt if swapped else original, 1, "story")]
                              and all(turns[s["turn"]-1][s["start"]:s["end"]] == s["text"] for s in sources))
            stable = ([r["revision"] for r in responses] == [1,1,1,1,1,1,2,2,3,3] and
                      [r["event"] for r in responses] == ["context","answer","hypothesis","answer","refused",
                                                          "answer","corrected","answer","cleared","refused"])
            cleared = responses[-1]["status"] == "no_context" and responses[-1]["answer"] is None
            valid = all(grades) and stable and cleared and responses[4]["status"] == "unsupported_fact"
            scores["complete"] += valid
            scores["proof_and_realization"] += sum(grades)
            scores["stable_revisions"] += stable
            scores["cleared"] += cleared
            scores["stateless_isolated_question_correct"] += stateless["answer"] == val
            row = {"group": g, "turns": turns, "responses": responses, "stateless": stateless,
                   "explicit_oracles": oracles, "expected": [val, other], "grades": grades, "complete": valid}
            raw.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode())
    from genesis.lm import working_dialogue
    files = [Path(m.__file__) for m in (gr, rr, lessons, working_dialogue)]
    files += [Path(__file__), STUDY/"protocole-dialogue.md", STUDY/"atelier.json", base/"roles.gnnw", base/"reader.json",
              STUDY/"generator/speaker.gnnw", STUDY/"generator/generator.json"]
    report = {"protocol": "GC-02", "scores": scores, "groups": 12, "turns": 120, "passed": scores["complete"] == 12,
              "cap_bytes": cap, "threads": 1, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "inputs_sha256": {str(p.relative_to(STUDY.parents[2])): digest(p.read_bytes()) for p in files},
              "turns_sha256": digest((out/"tours.jsonl.gz").read_bytes())}
    (out/"rapport.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
