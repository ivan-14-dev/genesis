from genesis import grid_tree, grids


def _task(pairs, test):
    return {"train": [{"input": a, "output": b} for a, b in pairs], "test": [{"input": t} for t in test]}


def test_builds_a_rule_that_fills_enclosed_holes():
    a = [[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]]
    b = [[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 4, 1, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]]
    c = [[1, 1, 1, 1, 0, 0], [1, 0, 0, 1, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]]
    d = [[1, 1, 1, 1, 0, 0], [1, 4, 4, 1, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]]
    t = [[0, 0, 0, 0], [1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0]]
    rule = grid_tree.learn(_task([(a, b), (c, d)], [t]))
    assert rule is not None and "enclosed" in grid_tree.describe(rule)
    assert grid_tree.solve(_task([(a, b), (c, d)], [t])) == [
        [[0, 0, 0, 0], [1, 1, 1, 0], [1, 4, 1, 0], [1, 4, 1, 0], [1, 1, 1, 0]]]


def test_a_colour_never_seen_takes_the_no_branch():
    pairs = [([[5, 0], [0, 2]], [[2, 0], [0, 2]]), ([[0, 5], [3, 0]], [[0, 3], [3, 0]])]
    out = grid_tree.solve(_task(pairs, [[[7, 5], [0, 0]]]))
    assert out == [[[7, 7], [0, 0]]]


def test_nothing_built_when_nothing_changes_or_shapes_differ():
    assert grid_tree.learn(_task([([[1]], [[1]])], [[[1]]])) is None
    assert grid_tree.learn(_task([([[1, 2]], [[1]])], [[[1]]])) is None


def test_grids_offers_the_built_rule():
    pairs = [([[5, 0], [0, 2]], [[2, 0], [0, 2]]), ([[0, 5], [3, 0]], [[0, 3], [3, 0]])]
    ans = grids.solve(_task(pairs, [[[7, 5], [0, 0]]]))
    assert [[7, 7], [0, 0]] in [a["grid"] for a in ans[0]]
