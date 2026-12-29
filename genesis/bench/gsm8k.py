"""GSM8K: 1,319 grade-school word problems in English (OpenAI, MIT licence), the answer being one number.

GENESIS answers with ``genesis.word_problems``: it reads the numbers of the problem and builds a calculation step by
step, with a model learned from the worked solutions of GSM8K's *training* split only (``data/word_problems.json``,
rebuilt with ``python -m genesis words --train .../train.jsonl``). A problem counts as solved when the number found
equals the reference answer exactly. Baselines: the last number of the problem, and the sum of its numbers.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

REPO = "https://github.com/openai/grade-school-math"


def load(root: str, split: str = "test") -> list:
    path = os.path.join(root, "grade_school_math", "data", f"{split}.jsonl")
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _one(p: dict) -> dict:
    from .. import word_problems as W
    truth = W.gold_answer(p["answer"])
    t0 = time.time()
    r = W.solve(p["question"])
    nums = [q.value for q in W.read(p["question"])[0] if q.kind != "const"]
    return {"solved": r is not None and r["answer"] == truth, "answered": r is not None,
            "steps": r["steps"] if r else [], "seconds": round(time.time() - t0, 2),
            "baselines": {"last_number": bool(nums) and nums[-1] == truth, "sum_of_numbers": sum(nums) == truth}}


def run(root: str, split: str = "test", workers: int = 1, limit: int = None) -> dict:
    problems = load(root, split)[:limit]
    if workers > 1 and hasattr(os, "fork"):
        with mp.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_one, problems, chunksize=4)
    else:
        rows = [_one(p) for p in problems]
    items = [{"index": k, **r} for k, r in enumerate(rows)]
    return {"suite": "gsm8k", "split": split, "items": items,
            "summary": {"genesis": {"solved": sum(r["solved"] for r in rows), "of": len(rows),
                                    "answered": sum(r["answered"] for r in rows)},
                        "baselines": {b: {"solved": sum(r["baselines"][b] for r in rows)}
                                      for b in ("last_number", "sum_of_numbers")}}}
