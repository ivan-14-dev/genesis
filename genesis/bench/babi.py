"""bAbI: 20 reading-and-reasoning tasks on short English stories (Weston et al., 2015; the
``tasks_1-20_v1-2`` release, English, 1k training stories per task).

A story is a numbered list of sentences with questions interleaved; each question carries its answer. GENESIS
reads the story through its ordinary chat, one sentence per message, in a fresh memory per story, and answers
each question when it comes. Only a structured answer counts: the answer of the story reader, or a semantic query
that GENESIS answers "supported" (scored as ``yes``) or "opposed" (``no``). Anything else (an abstention, an unrecognised sentence, an answer
that is not one word) scores as no answer. This is strict on purpose: the reply text is never searched for the
expected word, so an echo of the question cannot pass for an answer.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections import Counter
from typing import Optional

from .common import run_isolated

TASK_FILE = re.compile(r"^qa(\d+)_(.+)_(train|test)\.txt$")


def parse(text: str) -> list:
    """Stories as ``[{"lines": [(kind, text, answer)]}]``, kind ``s`` (statement) or ``q`` (question)."""
    stories, cur = [], None
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        num, _, rest = raw.partition(" ")
        if num == "1" or cur is None:
            cur = {"lines": []}
            stories.append(cur)
        if "\t" in rest:
            q, answer, *_ = rest.split("\t")
            cur["lines"].append(("q", q.strip(), answer.strip()))
        else:
            cur["lines"].append(("s", rest.strip(), None))
    return stories


def task_files(data_dir: str, lang: str = "en") -> dict:
    """``{task number: {"name", "train", "test"}}`` found under ``<data_dir>/<lang>/`` (or ``data_dir``)."""
    d = os.path.join(data_dir, lang) if os.path.isdir(os.path.join(data_dir, lang)) else data_dir
    out: dict = {}
    for f in sorted(os.listdir(d)):
        m = TASK_FILE.match(f)
        if m:
            out.setdefault(int(m.group(1)), {"name": m.group(2)})[m.group(3)] = os.path.join(d, f)
    return out


def majority_answer(stories: list) -> Optional[str]:
    answers = Counter(a for s in stories for k, _, a in s["lines"] if k == "q")
    return answers.most_common(1)[0][0] if answers else None


def answer_from_reply(meta: dict) -> Optional[str]:
    """The structured answer of one reply (see the module docstring), or None: a semantic verdict, or the answer
    the story reader (genesis.reader) gives from what it read."""
    if meta.get("intent") == "semantic-query":
        return {"supported": "yes", "opposed": "no"}.get(meta.get("status"))
    if meta.get("intent") == "reader-answer":
        return meta.get("answer")
    return None


def read_story_with_genesis(story: dict) -> dict:
    """Runs in a child process: one story, one fresh memory, sentences sent as chat messages."""
    from ..agent import Genesis
    from ..chat import ChatEngine
    answers, intents = [], Counter()
    with tempfile.TemporaryDirectory() as d:
        agent = Genesis(os.path.join(d, "memory.db"))
        try:
            engine = ChatEngine(agent)
            cid = engine.new_conversation("en")["id"]
            for kind, text, expected in story["lines"]:
                meta = engine.send(cid, text, "en")["reply"]["meta"] or {}
                intents[meta.get("intent", "none")] += 1
                if kind == "q":
                    got = answer_from_reply(meta)
                    answers.append({"question": text, "expected": expected, "answer": got, "correct": got == expected})
        finally:
            agent.close()
    return {"answers": answers, "intents": dict(intents)}


def run(data_dir: str, questions_per_task: int = 100, lang: str = "en", timeout: float = 120.0,
        workers: int = 1, tasks: Optional[list] = None, progress=None) -> dict:
    files = task_files(data_dir, lang)
    report_tasks, digest = [], hashlib.sha256()
    for num in sorted(files):
        if tasks and num not in tasks:
            continue
        info = files[num]
        with open(info["test"], encoding="utf-8") as fh:
            test = parse(fh.read())
        train = []
        if "train" in info:
            with open(info["train"], encoding="utf-8") as fh:
                train = parse(fh.read())
        chosen, n_q = [], 0
        for s in test:  # whole stories, in file order, until the question budget is reached
            if n_q >= questions_per_task:
                break
            chosen.append(s)
            n_q += sum(1 for k, _, _ in s["lines"] if k == "q")
        digest.update(f"{num}:{len(chosen)}\n".encode())
        outs = run_isolated(read_story_with_genesis, chosen, timeout, workers, progress)
        majority = majority_answer(train)
        rows = []
        for s, out in zip(chosen, outs):
            qs = [(t, a) for k, t, a in s["lines"] if k == "q"]
            got = out.get("answers") if isinstance(out, dict) and "answers" in out else \
                [{"question": t, "expected": a, "answer": None, "correct": False, "status": out.get("status")}
                 for t, a in qs]
            for g in got:
                g["majority_baseline"] = majority is not None and g["expected"] == majority
            rows += got
        n = len(rows)
        report_tasks.append({
            "task": num, "name": info["name"], "questions": n, "stories": len(chosen),
            "genesis": {"correct": sum(r["correct"] for r in rows),
                        "answered": sum(r["answer"] is not None for r in rows)},
            "majority_baseline": {"answer": majority, "correct": sum(r["majority_baseline"] for r in rows)},
            "items": rows})
    total = sum(t["questions"] for t in report_tasks)
    return {"suite": "babi", "lang": lang, "questions_per_task": questions_per_task,
            "sample_sha256": digest.hexdigest(), "tasks": report_tasks,
            "summary": {"questions": total,
                        "genesis_correct": sum(t["genesis"]["correct"] for t in report_tasks),
                        "genesis_answered": sum(t["genesis"]["answered"] for t in report_tasks),
                        "majority_correct": sum(t["majority_baseline"]["correct"] for t in report_tasks),
                        "tasks_passed_95": sum(1 for t in report_tasks
                                               if t["questions"] and t["genesis"]["correct"] >= 0.95 * t["questions"])}}
