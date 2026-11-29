"""R-01 D: change the presentation, never the questions, facts or model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.reasoning_challenge import RECORD, ChatEngine, Genesis, chat, digest


def conversation(premises, question, status, references):
    agent = Genesis(":memory:")
    try:
        if agent.ltm.get_meta("active_lm") is not None:
            raise RuntimeError("expected an empty chat memory")
        engine = ChatEngine(agent)
        cid = engine.new_conversation("fr")["id"]
        teaches = []
        for premise in premises:
            meta = engine.send(cid, premise, "fr")["reply"]["meta"]
            teaches.append({"text": premise, "intent": meta.get("intent"), "ids": meta.get("knowledge_ids", [])})
        reply = engine.send(cid, question, "fr")["reply"]
        registered = all(t["intent"] == "semantic-teach" and len(t["ids"]) == 1 for t in teaches)
        expected = [teaches[k-1]["ids"][0] for k in references] if registered else None
        meta = reply["meta"]
        actual = meta.get("knowledge_ids", [])
        ok = (registered and meta.get("intent") == "semantic-query" and meta.get("status") == status
              and sorted(actual) == sorted(expected))
        return {"teaches": teaches, "question": question, "expected_status": status, "expected_ids": expected,
                "status": meta.get("status"), "ids": actual, "intent": meta.get("intent"),
                "answer": reply["text"], "ok": ok}
    finally:
        agent.close()


def run(path):
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = min([512 * 1024**2] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    cases = json.loads((RECORD / "cas.json").read_text(encoding="utf-8"))
    stories, logic = [], []
    for family in cases["stories"]:
        for i, (ps, q, answer) in enumerate(family["cases"], 1):
            prompt = " ".join((*ps, q))
            stories.append({"group": family["group"], "variant": i, "prompt": prompt,
                            "expected": answer, "response": chat(prompt)})
    for family in cases["logic"]:
        for i, (ps, status, references) in enumerate(family["cases"], 1):
            logic.append({"group": family["group"], "variant": i,
                          **conversation(ps, family["question"], status, references)})
    report = {"protocol": "R-01 D", "script_sha256": digest(Path(__file__)),
              "protocol_sha256": digest(RECORD / "protocole-dialogue.md"), "cases_sha256": digest(RECORD / "cas.json"),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "stories_for_review": stories, "logic": logic}
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.out)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
