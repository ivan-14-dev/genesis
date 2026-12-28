"""ARC-AGI-1: abstraction from two to five example grids (https://github.com/fchollet/ARC-AGI, Apache 2.0).

Each task gives input/output grid pairs and one or more test inputs; the answer is the exact output grid. The
official scoring allows up to 3 attempts per test input, which GENESIS's grid module (genesis.grids) uses; the
baselines get one. A task where GENESIS finds no program that fits every example is counted as abstained.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Callable, Optional


def load(data_dir: str, split: str = "evaluation") -> list:
    """Tasks of ``data/<split>/*.json``, sorted by id."""
    d = os.path.join(data_dir, "data", split)
    tasks = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                t = json.load(fh)
            tasks.append({"id": f[:-5], "train": t["train"], "test": t["test"]})
    return tasks


# ------------------------------------------------------------------ baselines (one attempt each)
def baseline_identity(task: dict, test_input: list) -> list:
    """The output is the input, unchanged."""
    return test_input


def baseline_constant_output(task: dict, test_input: list) -> Optional[list]:
    """If every training output is the same grid, answer that grid."""
    outs = [json.dumps(p["output"]) for p in task["train"]]
    return json.loads(outs[0]) if len(set(outs)) == 1 else None


def baseline_majority_fill(task: dict, test_input: list) -> Optional[list]:
    """When every training output has the shape of its input, the input's shape filled with the colour that
    covers most training-output cells."""
    if not all(len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0])
               for p in task["train"]):
        return None
    colours = Counter(c for p in task["train"] for row in p["output"] for c in row)
    colour = colours.most_common(1)[0][0]
    return [[colour] * len(test_input[0]) for _ in test_input]


def _rot(g: list) -> list:
    return [list(r) for r in zip(*g[::-1])]


SYMMETRIES = {
    "rot90": _rot,
    "rot180": lambda g: _rot(_rot(g)),
    "rot270": lambda g: _rot(_rot(_rot(g))),
    "flip_h": lambda g: [r[::-1] for r in g],
    "flip_v": lambda g: [list(r) for r in g[::-1]],
    "transpose": lambda g: [list(r) for r in zip(*g)],
    "anti_transpose": lambda g: [list(r) for r in zip(*g[::-1])][::-1],
}


def baseline_symmetry(task: dict, test_input: list) -> Optional[list]:
    """A one-step program search: the first rotation, flip or transposition that maps every training input
    to its output, applied to the test input."""
    for fn in SYMMETRIES.values():
        if all(fn(p["input"]) == p["output"] for p in task["train"]):
            return fn(test_input)
    return None


BASELINES: dict = {"identity": baseline_identity, "constant_output": baseline_constant_output,
                   "majority_fill": baseline_majority_fill, "symmetry": baseline_symmetry}


def genesis_solver() -> Optional[Callable]:
    """GENESIS's grid module (genesis.grids): ``task -> [[candidate grids] per test input]``, at most three each."""
    from .. import grids
    return lambda task: [[a["grid"] for a in outs] for outs in grids.solve(task)]


def _row(t: dict) -> dict:
    """One task, scored: Genesis's attempts (the answers never reach the solver) and the baselines."""
    solver = genesis_solver()
    tests = [(case["input"], case.get("output")) for case in t["test"]]

    def solved(fn) -> bool:
        # A task counts when every test input gets the exact grid.
        return all(out is not None and fn(t, inp) == out for inp, out in tests)

    if solver is None:
        g = {"status": "unsupported", "solved": False}
    else:
        attempts = solver({"train": t["train"], "test": [{"input": inp} for inp, _ in tests]})
        answered = all(attempts)
        g = {"status": "answered" if answered else "abstained",
             "solved": answered and all(out is not None and out in cand for cand, (_, out) in zip(attempts, tests))}
    return {"id": t["id"], "tests": len(tests), "genesis": g,
            "baselines": {name: solved(fn) for name, fn in BASELINES.items()}}


def run(data_dir: str, split: str = "evaluation", workers: int = 1) -> dict:
    """Every task of the split, ``workers`` at a time (each task is independent; the order of the report stays
    the order of the tasks, so the report is the same whatever the number of workers)."""
    tasks = load(data_dir, split)
    solver = genesis_solver()
    if workers > 1 and hasattr(os, "fork"):
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_row, tasks, chunksize=1)
    else:
        rows = [_row(t) for t in tasks]
    n = len(rows)

    def rate(pred) -> dict:
        k = sum(1 for r in rows if pred(r))
        return {"solved": k, "of": n, "rate": round(k / n, 4) if n else None}

    return {"suite": "arc-agi-1", "split": split, "attempts_per_test": {"genesis": 3, "baselines": 1},
            "task_ids_sha256": hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest(),
            "items": rows,
            "summary": {"genesis": {**rate(lambda r: r["genesis"]["solved"]),
                                    "status": "unsupported" if solver is None else "attempted",
                                    "answered": sum(1 for r in rows if r["genesis"]["status"] == "answered")},
                        "baselines": {b: rate(lambda r, b=b: r["baselines"][b]) for b in BASELINES}}}
