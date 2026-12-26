import random

from genesis import planner
from genesis.bench import planning as P
from genesis.environments import CausalWorld


def counter_world(state, action):
    """Two counters: ``a`` adds one to x, ``b`` adds one to y."""
    nxt = dict(state)
    nxt["x" if action == "a" else "y"] += 1
    return nxt, 1.0


def test_one_plan_meets_two_goals_at_once():
    plan, toward = planner.search(counter_world, ["x", "y"], ["a", "b"], {"x": 0, "y": 0},
                                  [("x", 2), ("y", 1)], max_depth=6)
    assert sorted(plan) == ["a", "a", "b"] and toward is None


def test_beyond_the_plan_depth_it_walks_toward_the_closest_state():
    plan, toward = planner.search(counter_world, ["x", "y"], ["a", "b"], {"x": 0, "y": 0}, ("x", 9), max_depth=3)
    assert plan is None and toward == ["a", "a", "a"]
    # already there: an empty plan; no progress possible: nothing to walk toward
    assert planner.search(counter_world, ["x"], ["a"], {"x": 9, "y": 0}, ("x", 9), 3) == ([], None)
    assert planner.search(lambda s, a: (None, 0.0), ["x"], ["a"], {"x": 0}, ("x", 9), 3) == (None, None)


def test_begin_task_is_unchanged_and_set_task_poses_joint_goals():
    w = CausalWorld(3)
    assert w.begin_task(7) == CausalWorld(3).begin_task(7)
    posed = w.set_task({p: 0 for p in w.props}, [["p0", 1], ["p1", 2]], 3)
    assert posed["goal"] == [["p0", 1], ["p1", 2]]
    for _ in range(3):
        res = w.act("a0")
    assert res["done"] and res["reward"] == 0.0


def test_tasks_are_first_reachable_at_their_depth():
    w = CausalWorld(5, n_props=6, n_actions=6)
    for pairs in (False, True):
        for t in P.make_tasks(w, 11, 1, depths=(3, 5), pairs=pairs):
            plan = P.oracle_plan(w, t["start"], t["goal"], t["depth"])
            assert plan is not None and len(plan) == t["depth"]
            assert P.oracle_plan(w, t["start"], t["goal"], t["depth"] - 1) is None


def test_genesis_reaches_goals_deeper_than_its_plan_depth():
    run = P.run_world(0, "4x4", per_depth=2, depths=(7, 8), kinds=(False,))
    assert sum(t["plan"] for t in run["tasks"]) >= 3
    assert all(t["oracle"] for t in run["tasks"])
    s = P.summarize([run])
    assert s["total"]["oracle"] == "4/4"


def test_the_family_reads_the_planning_score():
    from genesis import family
    rep = {"suites": {"planning": {"summary": {"total": {"plan": "3/4", "random": "0/4", "oracle": "4/4"}}}}}
    assert family.scores(rep)["planning"] == {"suite": "planning", "solved": 3, "of": 4, "score": 0.75}
