"""Harder planning: goals that need several actions in a row, alone or two at once, in larger causal worlds.

The old stage-5 check poses goals two to four random actions away with eight steps allowed, so a random agent
already reaches most of them. Here every task is chosen by a breadth-first search over the world's *true*
physics (harness side only): the goal is first reachable at exactly ``depth`` actions, and the agent gets
``depth + SLACK`` steps. Two baselines frame the score: ``random`` (a random action each step) and ``oracle``
(a planner with the true physics, the ceiling).

Everything is generated from seeds; nothing is downloaded.
"""

from __future__ import annotations

import random
import time
from collections import deque

from ..environments import CausalWorld

SLACK = 2
SEEDS = (0, 1, 2, 3, 4)  # reported; seeds 10-14 were used to try ideas
DEPTHS = (3, 4, 5, 6, 7, 8)
WORLDS = {"4x4": {"n_props": 4, "n_actions": 4}, "6x6": {"n_props": 6, "n_actions": 6},
          "6x6-noise": {"n_props": 6, "n_actions": 6, "noise": 0.1}}


def _key(props, s):
    return tuple(s[p] for p in props)


def first_reach(world: CausalWorld, start: dict, max_depth: int) -> dict:
    """For each single goal ``(p, v)`` and each pair of goals, the fewest true actions that reach it."""
    props = world.props
    out = {}
    frontier, seen, depth = [start], {_key(props, start)}, 0
    while frontier and depth <= max_depth:
        for s in frontier:
            singles = [(p, s[p]) for p in props]
            for g in singles:
                out.setdefault(g, depth)
            for i in range(len(singles)):
                for j in range(i + 1, len(singles)):
                    out.setdefault((singles[i], singles[j]), depth)
        nxt = []
        for s in frontier:
            for a in world.actions:
                n = world._true_next(s, a)
                k = _key(props, n)
                if k not in seen:
                    seen.add(k)
                    nxt.append(n)
        frontier, depth = nxt, depth + 1
    return out


def make_tasks(world: CausalWorld, seed: int, per_depth: int, depths=DEPTHS, pairs: bool = False) -> list:
    """Tasks whose goal is first reachable at exactly each depth; ``pairs`` asks for two goals at once."""
    rng = random.Random(seed)
    want = {d: [] for d in depths}
    tries = 0
    while any(len(v) < per_depth for v in want.values()) and tries < 4000:
        tries += 1
        start = {p: rng.randrange(world.n_values) for p in world.props}
        reach = first_reach(world, start, max(depths))
        goals = [g for g, d in reach.items() if d in want and len(want[d]) < per_depth
                 and (isinstance(g[0], tuple)) == pairs]
        if not goals:
            continue
        g = rng.choice(goals)
        d = reach[g]
        want[d].append({"start": start, "goal": [list(x) for x in g] if pairs else [list(g)], "depth": d})
    return [t for d in depths for t in want[d]]


def oracle_plan(world: CausalWorld, state: dict, goal: list, max_depth: int):
    goal = [tuple(x) for x in goal]
    props = world.props
    frontier, seen = deque([(state, [])]), {_key(props, state)}
    while frontier:
        s, path = frontier.popleft()
        if all(s[p] == v for p, v in goal):
            return path
        if len(path) >= max_depth:
            continue
        for a in world.actions:
            n = world._true_next(s, a)
            k = _key(props, n)
            if k not in seen:
                seen.add(k)
                frontier.append((n, path + [a]))
    return None


def run_world(seed: int, world_name: str, per_depth: int = 5, learn_budget: int = 120,
              strategies=("plan", "random", "oracle"), kinds=(False, True), depths=DEPTHS) -> dict:
    from ..experiments import _tmpdb, run_lab_benchmark
    opts = WORLDS[world_name]
    out = {"seed": seed, "world": world_name, "tasks": []}
    with _tmpdb() as path:
        _, agent, world, sb = run_lab_benchmark(seed, db=path, keep_agent=True, world_options=opts,
                                                checkpoints=(0, learn_budget))
        try:
            for pairs in kinds:
                tasks = make_tasks(world, seed * 7919 + (1 if pairs else 0), per_depth, depths, pairs=pairs)
                for i, t in enumerate(tasks):
                    row = {"depth": t["depth"], "pairs": pairs, "goal": t["goal"]}
                    budget = t["depth"] + SLACK
                    for strat in strategies:
                        posed = world.set_task(t["start"], t["goal"], budget)
                        if strat == "oracle":
                            ok = _run_oracle(world, posed, budget)
                            row[strat] = ok
                            continue
                        t0 = time.process_time()
                        res = agent.pursue_goal(sb, 50_000 + i, strat, max_steps=budget, task=posed)
                        row[strat] = res["success"]
                        if strat == "plan":
                            row["plan_cpu"] = round(time.process_time() - t0, 3)
                    out["tasks"].append(row)
        finally:
            agent.close()
    return out


def _run_oracle(world: CausalWorld, posed: dict, budget: int) -> bool:
    state, goal = posed["state"], posed["goal"]
    goal = [goal] if isinstance(goal[0], str) else goal
    for _ in range(budget):
        plan = oracle_plan(world, state, goal, budget)
        if not plan:
            return False
        res = world.act(plan[0])
        state = res["state"]
        if res["reward"] > 0:
            return True
        if res["done"]:
            return False
    return False


def summarize(runs: list, strategies=("plan", "random", "oracle")) -> dict:
    rows = [r for run in runs for r in run["tasks"]]
    out = {}
    for world in sorted({run["world"] for run in runs}):
        wrows = [r for run in runs if run["world"] == world for r in run["tasks"]]
        for pairs in (False, True):
            prow = [r for r in wrows if r["pairs"] == pairs]
            if not prow:
                continue
            name = f"{world}/{'two goals' if pairs else 'one goal'}"
            out[name] = {s: f"{sum(r[s] for r in prow)}/{len(prow)}" for s in strategies}
            out[name]["by_depth"] = {d: {s: f"{sum(r[s] for r in prow if r['depth'] == d)}/"
                                            f"{sum(1 for r in prow if r['depth'] == d)}" for s in strategies}
                                     for d in sorted({r["depth"] for r in prow})}
    out["total"] = {s: f"{sum(r[s] for r in rows)}/{len(rows)}" for s in strategies}
    cpus = [r["plan_cpu"] for r in rows if "plan_cpu" in r]
    out["plan_cpu_mean"] = round(sum(cpus) / max(1, len(cpus)), 3)
    return out


def run(seeds=SEEDS, worlds=tuple(WORLDS), per_depth: int = 3, learn_budget: int = 120,
        kinds=(False, True), depths=DEPTHS) -> dict:
    runs = [run_world(s, w, per_depth, learn_budget, kinds=kinds, depths=depths) for w in worlds for s in seeds]
    return {"runs": runs, "summary": summarize(runs), "seeds": list(seeds), "slack": SLACK, "depths": list(depths),
            "learn_budget": learn_budget}
