from genesis import grid_objects, grids


def _grid(h, w, cells):
    g = [[0] * w for _ in range(h)]
    for (i, j), c in cells.items():
        g[i][j] = c
    return g


def test_an_object_slides_down_as_one_piece():
    g = _grid(4, 3, {(0, 0): 2, (0, 1): 2, (1, 1): 2})
    assert grid_objects.slide(g, "down") == _grid(4, 3, {(2, 0): 2, (2, 1): 2, (3, 1): 2})


def test_rays_are_fitted_per_colour_and_solve_a_new_grid():
    # colour 3 draws a horizontal line, colour 2 a vertical one
    def make(points, h=6, w=6):
        g = _grid(h, w, points)
        out = [row[:] for row in g]
        for (i, j), c in sorted(points.items(), key=lambda t: t[1]):  # where two lines cross, 3 is drawn last
            for x in range(h):
                for y in range(w):
                    if g[x][y] == 0 and ((c == 3 and x == i) or (c == 2 and y == j)):
                        out[x][y] = c
        return {"input": g, "output": out}
    task = {"train": [make({(1, 1): 3, (4, 4): 2}), make({(2, 3): 2, (5, 0): 3})],
            "test": [make({(0, 2): 2, (3, 5): 3})]}
    want = task["test"][0]["output"]
    assert want in [a["grid"] for a in grids.solve(task)[0]]


def test_a_periodic_pattern_gets_its_missing_cells_back():
    full = [[(i + j) % 3 + 1 for j in range(6)] for i in range(6)]
    holed = [row[:] for row in full]
    for i, j in ((0, 0), (2, 3), (5, 5), (4, 1)):
        holed[i][j] = 0
    assert grid_objects.complete_pattern(holed, 0) == full


def test_a_class_table_needs_a_class_seen_twice():
    one = {"input": [[1, 0], [0, 0]], "output": [[5]]}
    two = {"input": [[1, 1], [0, 0]], "output": [[6]]}
    assert grid_objects.fit_classify([one, two], "cells") is None  # each example its own class: nothing learned
    again = {"input": [[0, 0], [0, 1]], "output": [[5]]}
    assert grid_objects.fit_classify([one, two, again], "cells") == {1: ((5,),), 2: ((6,),)}
