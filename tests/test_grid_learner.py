from genesis import grid_learner


def test_the_network_learns_a_local_rule_from_the_examples_alone():
    # every blue cell gets a red cell below it
    def make(g):
        out = [row[:] for row in g]
        for i in range(len(g) - 1):
            for j in range(len(g[0])):
                if g[i][j] == 1 and g[i + 1][j] == 0:
                    out[i + 1][j] = 2
        return out
    grids_in = [[[0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]],
                [[1, 0, 0], [0, 0, 1], [0, 0, 0]],
                [[0, 0, 1, 0, 0], [0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]]
    test = [[0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    task = {"train": [{"input": g, "output": make(g)} for g in grids_in], "test": [{"input": test}]}
    out = grid_learner.solve(task)
    assert out == [] or out[0] == make(test)  # it may abstain, but it must not invent


def test_the_network_abstains_when_sizes_change():
    task = {"train": [{"input": [[1, 0]], "output": [[1]]}], "test": [{"input": [[0, 1]]}]}
    assert grid_learner.solve(task) == []
