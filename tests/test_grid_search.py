from genesis import grid_search, grids


def _task(make, inputs, test):
    return {"train": [make(g) for g in inputs], "test": [make(test)]}


def test_the_kernel_finds_a_chain_of_three_steps():
    def make(g):
        return {"input": g, "output": grids.upscale(grids.SYMMETRIES["rot90"](grids.crop(g)), 2, 2)}
    task = _task(make, [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 0, 0], [0, 0, 0, 0]],
                        [[0, 0, 0, 0, 0], [0, 0, 4, 5, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 0]]],
                 [[7, 8, 0], [0, 9, 0], [0, 0, 0]])
    if not grid_search.available():  # no C compiler here: the deep search is simply skipped
        assert grid_search.search(task) == []
        return
    want = task["test"][0]["output"]
    assert want in [a["grid"] for a in grids.solve(task)[0]]


def test_every_kernel_operation_matches_its_python_twin():
    if not grid_search.available():
        return
    g = [[0, 1, 1, 0, 2], [0, 1, 0, 0, 2], [3, 3, 0, 0, 0], [0, 0, 0, 4, 4]]
    task = {"train": [{"input": g, "output": g}], "test": []}
    for op, p in grid_search.operations(task):
        name, f = grid_search._python_op(op, p)
        want = f(g)
        if want is None or want == g:  # a step that changes nothing leads back to the start, already seen
            continue
        found = grid_search.search({"train": [{"input": g, "output": want}], "test": []}, max_depth=1, max_out=8)
        assert any(name in [n for n, _ in steps] or grid_search.chain(steps)(g) == want for steps in found), name


def test_the_guided_search_goes_deeper_than_the_exhaustive_one():
    # five steps: crop, turn, keep the top half, scale by two, then mirror below
    def make(g):
        x = grids.part_of(grids.SYMMETRIES["rot90"](grids.crop(g)), "top")
        x = grids.upscale(x, 2, 2)
        return {"input": g, "output": x + grids.SYMMETRIES["flip_v"](x)}
    task = _task(make, [[[0, 0, 0, 0, 0], [0, 1, 2, 0, 0], [0, 3, 4, 0, 0], [0, 5, 6, 0, 0]],
                        [[0, 0, 0, 0], [0, 0, 7, 8], [0, 0, 9, 1], [0, 0, 2, 3]]],
                 [[4, 5, 0], [6, 7, 0], [8, 9, 0]])
    if not grid_search.available():
        return
    found = grid_search.search(task, max_depth=2)  # too shallow for the exhaustive search: the guided one runs
    assert grid_search.LAST["guided"]
    want = task["test"][0]["output"]
    assert any(grid_search.chain(steps)(task["test"][0]["input"]) == want for steps in found)


def test_object_operations_in_the_kernel_match_their_python_twins_on_ties():
    # two colours tie inside one object, and mirrored cells collide: the kernel must follow Python's order
    if not grid_search.available():
        return
    g = [[0, 1, 2, 0, 0], [0, 2, 1, 0, 3], [0, 0, 0, 0, 3], [4, 4, 0, 0, 0]]
    for op, k in ((19, 0), (19, 1), (18, 2), (15, 1), (16, 0), (17, 1)):
        name, f = grid_search._python_op(op, k)
        want = f(g)
        if want is None or want == g:
            continue
        found = grid_search.search({"train": [{"input": g, "output": want}], "test": []}, max_depth=1, max_out=64)
        assert any(grid_search.chain(steps)(g) == want for steps in found), name


def test_attempts_left_are_filled_by_deeper_programs():
    # one step explains the examples, but the attempts left are still offered to deeper programs
    def make(g):
        return {"input": g, "output": grids.upscale(grids.SYMMETRIES["rot90"](grids.crop(g)), 2, 2)}
    task = _task(make, [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 0, 0], [0, 0, 0, 0]],
                        [[0, 0, 0, 0, 0], [0, 0, 4, 5, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 0]]],
                 [[7, 8, 0], [0, 9, 0], [0, 0, 0]])
    answers = grids.solve(task)[0]
    assert 1 <= len(answers) <= grids.MAX_ATTEMPTS
    assert len({str(a["grid"]) for a in answers}) == len(answers)
