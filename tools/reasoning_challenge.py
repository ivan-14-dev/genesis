"""R-01: fixed, inference-only challenges for the reader, ordinary chat and bounded reasoner."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

from genesis.agent import Genesis
from genesis.chat import ChatEngine
from genesis.lm import anchor_reader
from genesis.nn import backend


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/science/raisonnement-r01"
READER = ROOT / "docs/science/lecture-contrastive/lc02/reader"
VERDICTS = {"supported": "oui", "opposed": "non", "conflict": "contradictoire", "unknown": "indéterminé"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chat(prompt):
    agent = Genesis(":memory:")
    try:
        if agent.ltm.get_meta("active_lm") is not None:
            raise RuntimeError("chat must start without an active language model")
        engine = ChatEngine(agent)
        reply = engine.send(engine.new_conversation("fr")["id"], prompt, "fr")["reply"]
        keys = ("intent", "status", "hypothetical", "premise_ids", "context_sources", "next_terms")
        return {"text": reply["text"], "meta": {k: reply["meta"][k] for k in keys if k in reply["meta"]}}
    finally:
        agent.close()


def exact(text, expected):
    return text.strip().rstrip(".!?").strip().casefold() == expected.casefold()


def proof_ok(meta, status, ids, premises):
    if (meta.get("intent") != "semantic-context" or meta.get("hypothetical") is not True
            or meta.get("status") != status or sorted(meta.get("premise_ids", [])) != sorted(ids)):
        return False
    sources = meta.get("context_sources")
    return (isinstance(sources, list) and len(sources) == len(ids)
            and {(s["id"], s["text"]) for s in sources} == {(i, premises[i-1]) for i in ids})


def trials(fixtures, bundle):
    def row(mode, group, i, prompt, expected, response, ok):
        return {"mode": mode, "group": group, "variant": i, "prompt": prompt,
                "expected": expected, "response": response, "ok": ok}

    for family in fixtures["stories"]:
        group = family["group"]
        kind = group if group in ("direct", "insuffisant") else "calcul" if family.get("chat_only") else "composition"
        for i, (ps, q, answer) in enumerate(family["cases"], 1):
            if not family.get("chat_only"):
                pred, _ = anchor_reader.classify(*bundle, ps, q)
                ok = pred["clarify"] if answer is None else not pred["clarify"] and exact(pred["answer"], answer)
                yield row("lecteur/" + kind, group, i, {"passages": ps, "question": q}, answer, pred, ok)
            instruction = ("Réponds uniquement par le nombre en chiffres." if family.get("chat_only") else
                           "Réponds en un mot. Si les indices ne suffisent pas, réponds « indéterminé ».")
            prompt = " ".join((*ps, q, instruction))
            reply = chat(prompt)
            expected = "indéterminé" if answer is None else answer
            yield row("chat/" + kind, group, i, prompt, expected, reply, exact(reply["text"], expected))

    for family in fixtures["logic"]:
        group, q = family["group"], family["question"]
        for i, (premises, verdict, ids) in enumerate(family["cases"], 1):
            for reverse in (False, True):
                ps = premises[::-1] if reverse else premises
                proof = [len(ps)+1-k for k in ids] if reverse else ids
                prompt = "suppose : " + "; ".join((*ps, q))
                reply = chat(prompt)
                yield row("logique/inversée" if reverse else "logique/structurée", group, i, prompt,
                          {"status": verdict, "premise_ids": proof}, reply, proof_ok(reply["meta"], verdict, proof, ps))
            prompt = ("Voici les faits. " + ". ".join(premises) + ". " + q
                      + " Réponds en un mot : oui, non, indéterminé ou contradictoire.")
            reply = chat(prompt)
            yield row("chat/logique-libre", group, i, prompt, VERDICTS[verdict], reply,
                      exact(reply["text"], VERDICTS[verdict]))

    for family in fixtures["sequences"]:
        for i, (prefix, future) in enumerate(family["cases"], 1):
            prompt = "suite : " + ", ".join(map(str, prefix))
            reply = chat(prompt)
            predictions = reply["meta"].get("next_terms", [])[:3]
            yield row("induction/genesis", family["group"], i, prompt, future, reply, predictions == future)
            baseline = [prefix[-1] + j * (prefix[-1]-prefix[-2]) for j in (1, 2, 3)]
            yield row("induction/dernier-écart", family["group"], i, prefix, future, baseline, baseline == future)


def summarize(rows):
    modes = defaultdict(lambda: defaultdict(list))
    for r in rows:
        modes[r["mode"]][r["group"]].append(r["ok"])
    result = {}
    for k, groups in modes.items():
        if any(len(pair) != 2 for pair in groups.values()):
            raise ValueError(f"incomplete pair in {k}")
        result[k] = {"correct": sum(sum(pair) for pair in groups.values()), "questions": 2*len(groups),
                     "pairs_correct": sum(all(pair) for pair in groups.values()), "pairs": len(groups)}
    return result


def run(path):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    if sys.platform != "linux":
        raise ValueError("this measured protocol requires Linux resource accounting")
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = min([512 * 1024**2] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    backend.set_threads(1)
    frozen = [RECORD / "cas.json", RECORD / "protocole.md", Path(__file__),
              *(READER / n for n in ("reader.json", "copy.gnnw", "tagger.gnnw"))]
    inputs = {str(f.relative_to(ROOT)): digest(f) for f in frozen}
    start = time.monotonic()
    rows = list(trials(json.loads(frozen[0].read_text(encoding="utf-8")), anchor_reader.load_bundle(READER)))
    if any(digest(ROOT / rel) != h for rel, h in inputs.items()):
        raise RuntimeError("a frozen input changed during evaluation")
    sources = {Path(module.__file__).resolve() for name, module in sys.modules.items()
               if name.startswith("genesis.") and getattr(module, "__file__", None)}
    report = {"protocol": "R-01", "training": False, "inputs_sha256": inputs,
              "runtime_sources_sha256": {str(src.relative_to(ROOT)): digest(src) for src in sorted(sources)},
              "python": sys.version.split()[0], "kernel_sha256": backend.kernel_source_digest(),
              "as_limit_bytes": cap, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "seconds": round(time.monotonic()-start, 2), "summary": summarize(rows), "trials": rows}
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return report["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new report file in an existing directory")
    try:
        summary = run(parser.parse_args().out)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
