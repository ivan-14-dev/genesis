"""Tools that Genesis makes for itself from the programs that solved grid tasks.

After a batch of tasks (the "wake" phase), every program that solved one is cut into its steps. The steps and the
two-step pieces that solved tasks become *tools*: named shortcuts kept in a small library (``tools.json`` in the
memory directory, or the one shipped in ``genesis/data``). On a new task, when nothing in one step explains the
examples, Genesis tries each tool followed by, or preceded by, one ordinary step, all fitted on the examples as
usual. So a tool that took two steps to find once costs one step afterwards, and programs of three steps become
reachable without searching all of them. This is the idea of a library that grows with every solved task, in the
spirit of DreamCoder (Ellis et al., 2021), kept small and exact.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Callable, Optional

SHIPPED = os.path.join(os.path.dirname(__file__), "data", "grid_tools.json")
USER = os.path.join(os.path.expanduser("~"), ".genesis", "grid_tools.json")


def steps_of(program: str) -> list:
    """The steps of a program name, first step first: 'recolor∘crop∘dedupe' -> ['dedupe', 'crop', 'recolor']."""
    # a tool used inside a program, or a chain found by the search in C, counts as its steps
    flat = program.replace("tool[", "").replace("deep[", "").replace("]", "")
    return list(reversed(flat.split("∘")))


def learn(programs: list, min_uses: int = 1) -> list:
    """Tools from the programs that solved tasks: every chain of two or more steps, used ``min_uses`` times at
    least. ``recolor`` is left out of the chains, because it is refitted on every task anyway."""
    uses: Counter = Counter()
    for p in programs:
        if p.startswith("rule:"):
            continue
        steps = [s for s in steps_of(p) if s != "recolor"]
        if len(steps) >= 2:
            uses[tuple(steps)] += 1
    return [list(chain) for chain, n in sorted(uses.items(), key=lambda t: (-t[1], t[0])) if n >= min_uses]


def save(tools: list, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"tools": tools}, f, indent=1)


def load(path: Optional[str] = None) -> list:
    for p in ([path] if path else []) + [os.environ.get("GENESIS_GRID_TOOLS", ""), USER, SHIPPED]:
        if p and os.path.exists(p):
            with open(p) as f:
                return json.load(f).get("tools", [])
    return []


def build(chain: list, by_name: dict) -> Optional[Callable]:
    """The function of a tool on this task, if every step exists among this task's candidates."""
    if not all(s in by_name for s in chain):
        return None
    fs = [by_name[s] for s in chain]

    def run(g, fs=fs):
        for f in fs:
            if g is None:
                return None
            g = f(g)
        return g
    return run


def _solve_one(args):
    from . import grids
    t, tools = args
    answers = grids.solve(t, tools=tools)
    if all(answers) and all(c.get("output") in [a["grid"] for a in outs] for c, outs in zip(t["test"], answers)):
        return next(a["program"] for a in answers[0] if a["grid"] == t["test"][0]["output"])
    return None


def wake_sleep(tasks: list, rounds: int = 2, tools: Optional[list] = None, log=print, workers: int = 1) -> tuple:
    """Solve every task with the current tools (wake), then make the tools again from every program that solved a
    task (sleep); repeat. A task counts as solved only if its test answers are right, so only tasks with known
    answers (training tasks) may be used here. Returns (tools, solved per round)."""
    tools = list(tools or [])
    history = []
    for r in range(rounds):
        jobs = [(t, tools) for t in tasks]
        if workers > 1 and hasattr(os, "fork"):
            import multiprocessing as mp
            with mp.get_context("fork").Pool(workers) as pool:
                found = pool.map(_solve_one, jobs, chunksize=1)
        else:
            found = [_solve_one(j) for j in jobs]
        programs = [p for p in found if p]
        history.append(len(programs))
        tools = learn(programs)
        log(f"round {r + 1}: {len(programs)}/{len(tasks)} tasks solved, {len(tools)} tools")
    return tools, history


def add_parser(sub) -> None:
    p = sub.add_parser("tools", help="grid tools GENESIS makes for itself from the programs that solved tasks")
    p.add_argument("action", choices=["list", "learn"])
    p.add_argument("--data", default=os.path.join(os.path.expanduser("~"), ".genesis", "bench"),
                   help="folder holding ARC-AGI (python -m genesis eval fetch --suite arc)")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    p.add_argument("--out", default=USER, help=f"where to save the tools (default {USER})")


def main(args) -> int:
    if args.action == "list":
        tools = load()
        for chain in tools:
            print("∘".join(reversed(chain)))
        print(f"{len(tools)} tools")
        return 0
    from .bench import arc
    root = os.path.join(args.data, "ARC-AGI")
    if not os.path.isdir(root):
        print("ARC-AGI missing: python -m genesis eval fetch --suite arc")
        return 1
    # training tasks only: their answers are known
    tools, _ = wake_sleep(arc.load(root, "training"), args.rounds, load(), workers=args.workers)
    save(tools, args.out)
    print(f"{len(tools)} tools saved to {args.out}")
    return 0
