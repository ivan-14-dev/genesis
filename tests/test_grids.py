from genesis import grids


def _task(pairs, test_in, test_out=None):
    return {"train": [{"input": a, "output": b} for a, b in pairs], "test": [{"input": test_in, "output": test_out}]}


def test_the_shortest_program_that_explains_every_example_answers_the_test():
    t = _task([([[1, 2], [3, 4]], [[3, 1], [4, 2]]), ([[5, 0, 0]], [[5], [0], [0]])], [[7, 8, 9]])
    ans = grids.solve(t)[0]
    assert ans[0]["grid"] == [[7], [8], [9]] and ans[0]["program"] == "rot90"


def test_fitted_parameters_and_compositions():
    # a 2x scale learned from the shapes, then a fitted recolouring
    t = _task([([[1, 0]], [[2, 2, 0, 0], [2, 2, 0, 0]]), ([[0, 1]], [[0, 0, 2, 2], [0, 0, 2, 2]])], [[1, 1]])
    assert grids.solve(t)[0][0]["grid"] == [[2, 2, 2, 2], [2, 2, 2, 2]]
    # the bounding box of the non-background cells
    t = _task([([[0, 0, 0], [0, 3, 3], [0, 0, 0]], [[3, 3]]), ([[4, 0], [0, 0]], [[4]])], [[0, 0], [0, 6]])
    assert grids.solve(t)[0][0]["grid"] == [[6]]


def test_holes_halves_and_gravity():
    ring = [[0] * 5, [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0] * 5]
    assert grids.fill_holes(ring, 4)[2][2] == 4 and grids.fill_holes(ring, 4)[0][0] == 0
    assert grids.halves([[1, 0, 5, 0, 1]])[-1] == ([[1, 0]], [[0, 1]])
    assert grids.combine([[1, 0]], [[1, 1]], "and", 7) == [[7, 0]]
    assert grids.gravity([[1, 0], [0, 0]], "down") == [[0, 0], [1, 0]]


def test_no_program_no_answer():
    t = _task([([[1]], [[2, 3, 4]]), ([[5]], [[9, 9]])], [[1]])
    assert grids.solve(t) == [[]]
