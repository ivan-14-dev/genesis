"""GI-02: compare both writers on paired edits; isolate reading errors using gold spans."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

from genesis.lm import instruction as lm, span_instruction as si
from genesis.nn.serialize import digest
from tools.contrast_reading import limit_training_memory
from tools.evaluate_instruction import exact


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"docs/science/instruction-gi02"
PARENT = ROOT/"docs/science/instruction-gi01/models/local"
TASKS = ("value","title","sentence","list")


def trials(fixtures):
    for i,(domain,genre,a,b,x,y,form) in enumerate(fixtures["groups"]):
        for swap in (False,True):
            v,w = (y,x) if swap else (x,y)
            n,m,val,other = (b,a,w,v) if i%2 else (a,b,v,w)
            doc = form.format(a=a,b=b,x=v,y=w)
            gold = []
            for entry,value in ((n,val),(m,other)):
                def location(s):
                    if doc.count(s) != 1:
                        raise ValueError(f"ambiguous reserve span: {s}")
                    j = doc.index(s)
                    return (j,j+len(s))
                gold.append({"entry":entry,"entry_span":location(entry),"value":value,"value_span":location(value)})
            for task,q,target,edges in (
                    ("value", f"Quelle est la valeur de {n} ?" if i%2==0 else f"Quel intitulé est associé à {n} ?", val, gold[:1]),
                    ("title",f"Donne un titre court pour {n}.",f"{n} — {val}",gold[:1]),
                    ("sentence",f"Rédige une phrase pour {n}.",f"Pour {n}, on retient {val}.",gold[:1]),
                    ("list",f"Liste {n} puis {m}.",f"- {n} : {val}\n- {m} : {other}",gold)):
                yield i,domain,genre,task,swap,q,doc,target,edges
            if not swap:
                yield i,domain,genre,"absent",False,"Quelle est la valeur de Solime ?",doc,"Non précisé.",[]


def run(directory,out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    training = (directory/"entrainement.json").read_bytes()
    manifest_hash = digest((directory/"spans.json").read_bytes())
    if manifest_hash != json.loads(training)["manifest_sha256"]:
        raise ValueError("GI-02 manifest does not match the training record")
    trained = si.load(directory)
    parent_training = json.loads((PARENT.parent/"entrainement.json").read_bytes())
    if digest((PARENT/"instruction.json").read_bytes()) != parent_training["arms"]["local"]["manifest_sha256"]:
        raise ValueError("GI-01 control does not match the frozen training record")
    parent = lm.load(PARENT)
    fixtures = json.loads((STUDY/"reserve.json").read_bytes())
    scores, pairs, statuses = defaultdict(Counter),defaultdict(dict),defaultdict(Counter)
    absent = defaultdict(Counter)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="",fileobj=file,mode="wb",mtime=0) as raw:
        def write(row):
            raw.write((json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n").encode())
        for group,domain,genre,task,swap,q,doc,target,edges in trials(fixtures):
            predictions = {"gi01":lm.draft(*parent,q,doc),"gi02":trained.draft(q,doc)}
            if edges:
                predictions["oracle"] = lm.decode_prompt(trained.model,trained.codec,si.bind(trained.codec,q,edges))
            for name,p in predictions.items():
                statuses[name][p["status"]] += 1
                if edges:
                    ok = exact(p,target)
                    if name == "gi02":
                        evidence_ok = p["evidence"] == edges
                        scores[name][task+"_spans"] += evidence_ok
                        ok = ok and evidence_ok
                    pairs[name][group,task,swap] = ok
                    scores[name][genre+"_exact"] += ok
                else:
                    category = ("refusal" if p["status"] == "insufficient" else "exact_text" if exact(p,target)
                                else "wrong_text" if p["status"] == "draft" else p["status"])
                    absent[name][category] += 1
                    scores[name]["absent_correct"] += category in ("refusal", "exact_text")
            write({"group":group,"domain":domain,"genre":genre,"task":task,"swap":swap,"instruction":q,"document":doc,
                   "expected":target,"spans":edges,"responses":predictions})
        for category,q,doc,criterion in fixtures["open"]:
            write({"category":category,"instruction":q,"document":doc,"criterion":criterion,
                   "responses":{"gi01":lm.draft(*parent,q,doc),"gi02":trained.draft(q,doc)}})
    for name in pairs:
        for task in TASKS:
            scores[name][task+"_pairs"] = sum(pairs[name][g,task,False] and pairs[name][g,task,True] for g in range(18))
    selected = scores["gi02"]
    inputs = [Path(__file__), ROOT/"tools/train_span_instruction.py", STUDY/"protocole.md", STUDY/"reserve.json",
              Path(lm.__file__), Path(si.__file__), PARENT/"instruction.gnnw", PARENT/"instruction.json"]
    report = {"protocol":"GI-02","scores":scores,"closed_statuses":statuses,"absent_outcomes":absent,
              "groups":len(fixtures["groups"]),"open_probes":len(fixtures["open"]),
              "passes_closed_thresholds":all(selected[t+"_pairs"]>=14 for t in TASKS) and selected["absent_correct"]>=17,
              "predictions_sha256":digest((out/"predictions.jsonl.gz").read_bytes()),
              "manifest_sha256":manifest_hash,"training_sha256":digest(training),
              "inputs_sha256":{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in inputs},
              "as_limit_bytes":cap,"threads":1,"seconds":round(time.monotonic()-start,2),
              "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/"rapport.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.model,args.out),indent=2))
