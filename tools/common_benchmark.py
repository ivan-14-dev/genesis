"""Frozen exact-answer pilot; run from the project root: python -m tools.common_benchmark."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from genesis.agent import Genesis
from genesis.chat import ChatEngine
from genesis.nn.budget import limit_training_memory


ROOT = Path(__file__).resolve().parents[1] / "docs/science/common-01"
RESERVE = ROOT / "reserve.jsonl"
UNKNOWN = "Non précisé."


def normalize(text):
    return "\n".join(" ".join(line.split()) for line in text.strip().casefold().splitlines()).rstrip(".")


def document(case):
    return "\n".join(x for x in (*case.get("history", []), case["doc"]) if x)


def lexical(case):
    def words(text):
        return set(re.findall(r"\w{3,}", text.casefold()))
    lines = document(case).splitlines()
    scored = [(len(words(case["q"]) & words(line)), i, line) for i, line in enumerate(lines)]
    if not scored:
        return UNKNOWN
    score, _, line = max(scored)
    return line.split(":", 1)[-1].strip() if score else UNKNOWN


def incumbent(case, mode):
    agent = Genesis(":memory:")
    try:
        engine = ChatEngine(agent)
        cid = engine.new_conversation("fr")["id"]
        if mode == "chat":
            for turn in case.get("history", []):
                engine.send(cid, turn, "fr")
            reply = engine.send(cid, "\n".join(filter(None, [case["doc"], case["q"]])), "fr")["reply"]
        else:
            reply = engine.send(cid, case["q"], "fr", mode="write", document=document(case))["reply"]
        meta = reply["meta"]
        if meta["intent"] == "policy-denied" or meta.get("status") in {"unavailable", "invalid_input", "withheld"}:
            raise RuntimeError(f"{mode}: {meta}")
        if mode == "write" and meta.get("status") == "draft":
            return reply["text"].rsplit(" :\n\n", 1)[-1]
        if meta.get("intent") in {"unknown-topic", "not-understood"} or meta.get("status") == "insufficient":
            return UNKNOWN
        if mode == "write":
            return None
        return reply["text"]
    finally:
        agent.close()


def grade(answer, prediction):
    if prediction is None:
        return "invalid"
    abstained = normalize(prediction) == normalize(UNKNOWN)
    if answer is None:
        return "justified_refusal" if abstained else "unsupported_on_missing"
    if abstained:
        return "unnecessary_refusal"
    return "correct" if normalize(prediction) == normalize(answer) else "wrong"


def evaluate(cases, predict):
    counts, records = {}, []
    for case in cases:
        prediction = predict(case)
        outcome = grade(case["answer"], prediction)
        counts.setdefault(case["family"], Counter())[outcome] += 1
        records.append(dict(source=case["source"], prediction=prediction, outcome=outcome))
    return {"by_family": counts, "records": records}


def read_cases():
    with RESERVE.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def write_report(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")


def run(path):
    cap = limit_training_memory()
    import resource
    cases = read_cases()
    report = {"reserve_sha256": hashlib.sha256(RESERVE.read_bytes()).hexdigest(), "as_limit_bytes": cap}
    for arm, predict in (("chat", lambda c: incumbent(c, "chat")), ("writer", lambda c: incumbent(c, "write")),
                         ("lexical", lexical)):
        report[arm] = evaluate(cases, predict)
    report["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_report(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
