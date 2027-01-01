from genesis import grid_resize


def _task(pairs, test):
    return {"train": [{"input": a, "output": b} for a, b in pairs], "test": [{"input": t} for t in test]}


def test_two_halves_with_a_line_are_combined():
    # red where either half is coloured
    a = [[1, 0, 5, 0, 0], [0, 0, 5, 0, 1]]
    b = [[2, 0], [0, 2]]
    c = [[0, 1, 5, 1, 0], [0, 0, 5, 0, 0]]
    d = [[2, 2], [0, 0]]
    rule = grid_resize.learn(_task([(a, b), (c, d)], [[[0, 0, 5, 1, 1], [1, 0, 5, 0, 0]]]))
    assert rule is not None and rule["way"].startswith("2 parts side by side with a line")
    assert rule["test"] == [[[2, 2], [2, 0]]]


def test_a_grid_grown_into_copies_of_itself():
    # each coloured cell becomes a copy of the whole grid (a fractal), each empty cell stays empty
    a = [[1, 0], [0, 1]]
    b = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    c = [[0, 3], [3, 3]]
    d = [[0, 0, 0, 3], [0, 0, 3, 3], [0, 3, 0, 3], [3, 3, 3, 3]]
    out = grid_resize.solve(_task([(a, b), (c, d)], [[[4, 4], [0, 0]]]))
    assert out == [[[4, 4, 4, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]]


def test_same_size_tasks_are_left_to_the_cell_rules():
    assert grid_resize.learn(_task([([[1]], [[2]])], [[[1]]])) is None


def test_one_cell_for_each_block_between_the_lines():
    # each block between the grey lines becomes one cell: coloured when the block holds two coloured cells
    a = [[1, 1, 5, 0, 0], [0, 0, 5, 0, 1], [5, 5, 5, 5, 5], [0, 1, 5, 0, 0], [0, 0, 5, 0, 0]]
    b = [[7, 0], [0, 0]]
    c = [[0, 0, 5, 1, 0], [0, 0, 5, 0, 1], [5, 5, 5, 5, 5], [1, 0, 5, 1, 1], [0, 1, 5, 0, 0]]
    d = [[0, 7], [7, 7]]
    t = [[1, 0, 5, 0, 0], [1, 0, 5, 0, 0], [5, 5, 5, 5, 5], [0, 0, 5, 1, 0], [0, 0, 5, 0, 0]]
    assert grid_resize.solve(_task([(a, b), (c, d)], [t])) == [[[7, 0], [0, 0]]]
