from genesis import grid_rules, grids


def test_a_neighbourhood_rule_is_learned_from_two_examples():
    # every background cell next to a 1 (above, below, left or right) becomes 2
    def make(points, h=5, w=5):
        g = [[0] * w for _ in range(h)]
        for i, j in points:
            g[i][j] = 1
        out = [row[:] for row in g]
        for i, j in points:
            for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if 0 <= i + a < h and 0 <= j + b < w and g[i + a][j + b] == 0:
                    out[i + a][j + b] = 2
        return {"input": g, "output": out}
    task = {"train": [make([(1, 1)]), make([(3, 2), (0, 4)])], "test": [make([(2, 2)])]}
    want = task["test"][0]["output"]
    found = grid_rules.solve(task)
    assert found and found[0][1][0] == want
    assert want in [a["grid"] for a in grids.solve(task)[0]]


def test_it_stays_silent_when_the_test_shows_something_new():
    task = {"train": [{"input": [[1, 0]], "output": [[1, 2]]}, {"input": [[0, 1]], "output": [[2, 1]]}],
            "test": [{"input": [[3, 3]]}]}  # colour 3 never appeared in the examples
    assert grid_rules.solve(task) == []


def test_a_rule_that_contradicts_an_example_is_dropped():
    task = {"train": [{"input": [[1]], "output": [[2]]}, {"input": [[1]], "output": [[3]]}],
            "test": [{"input": [[1]]}]}
    assert grid_rules.learn(task, grid_rules.VIEWS[0][1]) is None
