"""Planning through a learned world model: which actions, in which order, bring the world to a goal.

A goal is one ``(property, value)`` pair or several pairs that must all hold at once. The search is
breadth-first through the agent's own predictions, never through the world, and never deeper than the safety
policy's ``max_plan_depth``. When no plan reaches the goal within that depth, the search still names the path
toward the imagined state closest to the goal, so the agent can walk there and plan again from where it lands.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Optional


def goal_pairs(goal) -> list:
    """``(property, value)`` or a list of such pairs, as a list of pairs."""
    return [tuple(goal)] if goal and isinstance(goal[0], str) else [tuple(x) for x in goal]


def goal_gap(state: dict, goals: list) -> tuple:
    """How far a state is from the goals: unmet goals first, then the summed distance of their values."""
    unmet = [(g, v) for g, v in goals if state[g] != v]
    return len(unmet), sum(abs(state[g] - v) for g, v in unmet)


def search(predict: Callable, props: list, actions: list, state: dict, goal, max_depth: int,
           min_confidence: float = 0.5) -> tuple:
    """``predict(state, action) -> (next_state | None, confidence)``. Returns ``(plan, toward)``: ``plan``
    reaches every goal, or is ``None``; ``toward`` leads to the imagined state closest to the goals when no plan
    does, or is ``None`` when nothing imagined is closer than the current state."""
    goals = goal_pairs(goal)
    best_gap: tuple = goal_gap(state, goals)
    if best_gap[0] == 0:
        return [], None
    toward: Optional[list] = None
    frontier = deque([(state, [])])
    seen = {tuple(state[p] for p in props)}
    while frontier:
        s, path = frontier.popleft()
        if len(path) >= max_depth:
            continue
        for a in actions:
            nxt, conf = predict(s, a)
            if nxt is None or conf < min_confidence:
                continue
            gap = goal_gap(nxt, goals)
            if gap[0] == 0:
                return path + [a], None
            if gap < best_gap:
                best_gap, toward = gap, path + [a]
            sig = tuple(nxt[p] for p in props)
            if sig not in seen:
                seen.add(sig)
                frontier.append((nxt, path + [a]))
    return None, toward
