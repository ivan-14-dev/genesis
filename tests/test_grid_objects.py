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


def test_a_hidden_patch_is_repaired_from_the_mirror_cells():
    # a grid symmetric left-right and top-bottom, with a 2 x 2 patch hidden under colour 9
    full = [[1, 2, 3, 3, 2, 1], [4, 5, 6, 6, 5, 4], [7, 8, 1, 1, 8, 7],
            [7, 8, 1, 1, 8, 7], [4, 5, 6, 6, 5, 4], [1, 2, 3, 3, 2, 1]]
    hidden = [row[:] for row in full]
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        hidden[i][j] = 9
    assert grid_objects.repair_symmetry(hidden, 9) == full
    assert grid_objects.extract_hidden(hidden, 9) == [[1, 2], [4, 5]]


def test_an_object_is_completed_into_a_symmetric_shape():
    g = _grid(4, 5, {(1, 1): 3, (1, 2): 3, (2, 1): 3})
    assert grid_objects.symmetric_objects(g, "h") == _grid(4, 5, {(1, 1): 3, (1, 2): 3, (2, 1): 3, (2, 2): 3})


def test_a_stamp_is_learned_per_colour():
    # every 2 paints 4 on its four diagonals; 5 paints nothing
    def make(points):
        g = _grid(7, 7, points)
        out = [row[:] for row in g]
        for (i, j), c in points.items():
            if c == 2:
                for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    if 0 <= i + a < 7 and 0 <= j + b < 7 and g[i + a][j + b] == 0:
                        out[i + a][j + b] = 4
        return {"input": g, "output": out}
    train = [make({(1, 1): 2, (5, 5): 5}), make({(4, 2): 2, (1, 5): 2, (6, 0): 5})]
    plan = grid_objects.fit_stamps(train)
    assert plan == {2: {(-1, -1): 4, (-1, 1): 4, (1, -1): 4, (1, 1): 4}}
    test = make({(3, 3): 2, (0, 6): 5})
    assert grid_objects.stamp(test["input"], plan) == test["output"]


def test_objects_are_recoloured_by_a_property():
    # the largest object becomes 1, the others 2
    def make(objs):
        g = _grid(8, 8, {cell: 5 for o in objs for cell in o})
        big = max(objs, key=len)
        out = _grid(8, 8, {cell: (1 if o is big else 2) for o in objs for cell in o})
        return {"input": g, "output": out}
    train = [make([[(0, 0), (0, 1), (0, 2)], [(4, 4)]]), make([[(2, 2)], [(6, 1), (6, 2), (7, 1), (7, 2)]])]
    largest = dict(grid_objects._predicates({"train": train}))["largest"]
    assert grid_objects.fit_recolour_by(train, largest) == (1, 2)


def test_a_tiling_with_turns_is_fitted_block_by_block():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]

    def make(g):
        r90 = grids.SYMMETRIES["rot90"](g)
        return {"input": g, "output": [x + y for x, y in zip(g, r90)]}
    fit = grid_objects.fit_tile_turns([make(a), make(b)])
    assert fit == (1, 2, [["identity", "rot90"]])
    c = [[9, 1], [2, 3]]
    assert grid_objects.tile_turns(c, fit[2]) == make(c)["output"]


def test_a_repeating_grid_is_carried_on():
    g = [[1, 2], [3, 3], [1, 2], [3, 3]]
    assert grid_objects.carry_on(g, 6, 2) == g + [[1, 2], [3, 3]]
    assert grid_objects.carry_on([[1, 2], [3, 4]], 4, 2) is None  # nothing repeats


def test_parts_of_a_grid():
    g = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert grids.part_of(g, "top_left") == [[1, 2], [4, 5]]
    assert grids.part_of(g, "bottom") == [[4, 5, 6], [7, 8, 9]]


def test_the_box_of_each_object_is_filled():
    g = _grid(5, 5, {(1, 1): 8, (2, 1): 8, (2, 2): 8})
    assert grid_objects.fill_object_boxes(g, 1, False) == _grid(5, 5, {(1, 1): 8, (2, 1): 8, (2, 2): 8, (1, 2): 1})
    two = _grid(5, 5, {(0, 1): 3, (2, 3): 3})
    assert grid_objects.fill_colour_boxes(two) == _grid(5, 5, {(i, j): 3 for i in range(3) for j in range(1, 4)})


def test_the_fullest_block_is_filled_and_the_others_cleared():
    g = [[1, 0, 5, 0, 0], [0, 0, 5, 1, 1], [5, 5, 5, 5, 5], [0, 0, 5, 0, 1], [0, 0, 5, 0, 0]]
    assert grid_objects.fill_blocks_most(g, None, None) == \
        [[0, 0, 5, 1, 1], [0, 0, 5, 1, 1], [5, 5, 5, 5, 5], [0, 0, 5, 0, 0], [0, 0, 5, 0, 0]]


def test_each_object_changes_by_a_table_of_its_colour():
    # objects of colour 1 are mirrored left-right, objects of colour 2 are removed
    def make(objs):
        g = _grid(8, 8, {cell: c for c, cells in objs for cell in cells})
        out_cells = {}
        for c, cells in objs:
            if c == 1:
                j0, j1 = min(j for _, j in cells), max(j for _, j in cells)
                out_cells.update({(i, j0 + j1 - j): 1 for i, j in cells})
        return {"input": g, "output": _grid(8, 8, out_cells)}
    ell = [(0, 0), (1, 0), (1, 1), (1, 2)]
    train = [make([(1, ell), (2, [(5, 5), (5, 6)])]),
             make([(1, [(4, 3), (5, 3), (5, 4), (5, 5)]), (2, [(0, 6)])])]
    plan = grid_objects.fit_per_object(train, "colour", True)
    assert plan == {1: "flip_h", 2: "remove"}
    test = make([(1, [(2, 2), (3, 2), (3, 3), (3, 4)]), (2, [(7, 7), (6, 7)])])
    assert grid_objects.per_object(test["input"], "colour", True, plan) == test["output"]


def test_rays_from_object_tips_and_colour_order_at_crossings():
    from genesis import grid_objects as o
    g = [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    assert o.rays(g, {1: "ul"}, True, None, tips=True)[0][0] == 1  # only the top-left tip sends a ray
    assert o.rays(g, {1: "ul"}, True, None, tips=True)[0][1] == 0
    a = [[0, 0, 0], [2, 0, 0], [0, 0, 0]]
    a[0][1] = 3
    b = o.rays(a, {2: "h", 3: "v"}, False, None)
    pairs = [{"input": a, "output": [[0, 3, 0], [2, 2, 2], [0, 3, 0]]}]
    order = o.fit_order(pairs, {2: "h", 3: "v"}, False, False)
    assert order == (2, 3) and b[1][1] == 3
    assert o.rays(a, {2: "h", 3: "v"}, False, None, order=order)[1][1] == 2
