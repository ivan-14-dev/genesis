"""Objects on grids: move them, let them fall, copy them, count them, pick the one that stands out.

The cell-by-cell programs of ``genesis.grids`` and the local rules of ``genesis.grid_rules`` see cells. Many ARC
tasks are about objects instead: a shape slides until it touches a wall, every piece of one colour moves by the
same step, the output is the one shape that differs from the others, or a row as long as the number of objects.
These operations are innate and declared in ``OPERATIONS``; their parameters (a direction, a colour, a step) are
fitted on the examples by the same search as the other programs, and kept only if they explain every example.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from .grids import Grid, _box, background, objects, shape

OPERATIONS = {
    "slide": "every object moves as one piece in a direction until it meets the border or another object",
    "shift colour": "every cell of one colour moves by the same step (fitted on the examples)",
    "extract": "the object that stands out: unique shape, unique colour, most cells, fewest cells, most colours",
    "count": "a 1 x n row (or n x 1 column) of one colour, n being the number of objects",
    "copy": "every object of one colour is copied once more, one step further in a direction",
}

DIRS = {"down": (1, 0), "up": (-1, 0), "left": (0, -1), "right": (0, 1)}


def slide(g: Grid, direction: str, diagonal: bool = True) -> Grid:
    """Objects (8-connected, any colours) fall rigidly in ``direction``, the nearest to the wall first."""
    bg = background(g)
    h, w = shape(g)
    di, dj = DIRS[direction]
    comps = objects(g, bg, diagonal)
    key = {"down": lambda c: -max(i for i, _ in c), "up": lambda c: min(i for i, _ in c),
           "right": lambda c: -max(j for _, j in c), "left": lambda c: min(j for _, j in c)}[direction]
    out = [[bg] * w for _ in range(h)]
    for comp in sorted(comps, key=key):
        cells = [(i, j, g[i][j]) for i, j in comp]
        k = 0
        while all(0 <= i + (k + 1) * di < h and 0 <= j + (k + 1) * dj < w
                  and out[i + (k + 1) * di][j + (k + 1) * dj] == bg for i, j, _ in cells):
            k += 1
        for i, j, c in cells:
            out[i + k * di][j + k * dj] = c
    return out


def shift_colour(g: Grid, colour: int, di: int, dj: int) -> Optional[Grid]:
    """Cells of ``colour`` move by (di, dj); they must stay inside the grid."""
    bg = background(g)
    h, w = shape(g)
    out = [[bg if c == colour else c for c in row] for row in g]
    for i in range(h):
        for j in range(w):
            if g[i][j] == colour:
                x, y = i + di, j + dj
                if not (0 <= x < h and 0 <= y < w):
                    return None
                out[x][y] = colour
    return out


def fit_shift(pairs: list) -> list:
    """(colour, di, dj) steps that are the same in every example: the colour's cells all move by one step."""
    found = None
    for p in pairs:
        a, b = p["input"], p["output"]
        if shape(a) != shape(b):
            return []
        bg = background(a)
        steps = set()
        for colour in {c for row in a for c in row} - {bg}:
            src = [(i, j) for i, row in enumerate(a) for j, c in enumerate(row) if c == colour]
            dst = [(i, j) for i, row in enumerate(b) for j, c in enumerate(row) if c == colour]
            if len(src) == len(dst) and src:
                di, dj = dst[0][0] - src[0][0], dst[0][1] - src[0][1]
                if (di or dj) and sorted((i + di, j + dj) for i, j in src) == sorted(dst):
                    steps.add((colour, di, dj))
        found = steps if found is None else found & steps
    return sorted(found or [])


def _colour_of(g: Grid, comp: list) -> int:
    return Counter(g[i][j] for i, j in comp).most_common(1)[0][0]


def _form(comp: list) -> tuple:
    i0, j0 = min(i for i, _ in comp), min(j for _, j in comp)
    return tuple(sorted((i - i0, j - j0) for i, j in comp))


def extract(g: Grid, which: str) -> Optional[Grid]:
    """The bounding box of the one object that stands out by ``which``, or None if no single one does."""
    bg = background(g)
    comps = objects(g, bg, True)
    if len(comps) < 2:
        return None
    if which in ("unique_shape", "unique_colour"):
        keys = [_form(c) if which == "unique_shape" else _colour_of(g, c) for c in comps]
        counts = Counter(keys)
        odd = [c for c, k in zip(comps, keys) if counts[k] == 1]
        return _box(g, odd[0]) if len(odd) == 1 else None
    score = {"most_cells": len, "fewest_cells": lambda c: -len(c),
             "most_colours": lambda c: len({g[i][j] for i, j in c})}[which]
    ranked = sorted(comps, key=score, reverse=True)
    if score(ranked[0]) == score(ranked[1]):
        return None
    return _box(g, ranked[0])


def count_row(g: Grid, colour: int, vertical: bool, by_colour: bool) -> Optional[Grid]:
    n = len(objects(g, background(g), True, by_colour))
    if not 1 <= n <= 30:
        return None
    return [[colour] for _ in range(n)] if vertical else [[colour] * n]


def copy_colour(g: Grid, colour: int, di: int, dj: int) -> Optional[Grid]:
    """Cells of ``colour`` are copied once more at (di, dj), over the background only."""
    bg = background(g)
    h, w = shape(g)
    out = [row[:] for row in g]
    for i in range(h):
        for j in range(w):
            if g[i][j] == colour:
                x, y = i + di, j + dj
                if 0 <= x < h and 0 <= y < w and out[x][y] == bg:
                    out[x][y] = colour
    return out


def candidates(task: dict) -> list:
    """(name, 1, function) for the object operations whose parameters fit this task."""
    train = task["train"]
    out = []
    for d in DIRS:
        out.append((f"slide:{d}", 1, lambda g, d=d: slide(g, d)))
    for colour, di, dj in fit_shift(train):
        out.append((f"shift_colour:{colour}:{di},{dj}", 1, lambda g, c=colour, a=di, b=dj: shift_colour(g, c, a, b)))
    for which in ("unique_shape", "unique_colour", "most_cells", "fewest_cells", "most_colours"):
        out.append((f"extract:{which}", 1, lambda g, w=which: extract(g, w)))
    out_shapes = {shape(p["output"]) for p in train}
    if all(h == 1 or w == 1 for h, w in out_shapes):
        colours = sorted({c for p in train for row in p["output"] for c in row})
        if len(colours) == 1:
            c = colours[0]
            for vertical in (False, True):
                for by_colour in (False, True):
                    out.append((f"count:{c}:{'column' if vertical else 'row'}:{'colour' if by_colour else 'any'}",
                                1, lambda g, c=c, v=vertical, b=by_colour: count_row(g, c, v, b)))
    if all(shape(p["input"]) == shape(p["output"]) for p in train):
        colours = sorted({c for p in train for row in p["input"] for c in row})
        for colour in colours:
            for di in range(-3, 4):
                for dj in range(-3, 4):
                    if di or dj:
                        out.append((f"copy:{colour}:{di},{dj}", 1,
                                    lambda g, c=colour, a=di, b=dj: copy_colour(g, c, a, b)))
    return out + line_candidates(task) + move_candidates(task) + block_candidates(task) + small_candidates(task) \
        + symmetry_candidates(task) + property_candidates(task) + tiling_candidates(task) \
        + box_candidates(task) + block_fill_candidates(task) + per_object_candidates(task)


# ------------------------------------------------------------------ lines and patterns
OPERATIONS.update({
    "rays": "every cell of a colour sends lines in the directions fitted for that colour, over the background",
    "connect": "two cells of the same colour on one row, column or diagonal are joined by a line of that colour",
    "complete pattern": "a grid that repeats with a period (rows, columns or diagonals) gets its missing cells back",
})

RAY_SETS = {
    "up": ((-1, 0),), "down": ((1, 0),), "left": ((0, -1),), "right": ((0, 1),),
    "h": ((0, -1), (0, 1)), "v": ((-1, 0), (1, 0)), "hv": ((0, -1), (0, 1), (-1, 0), (1, 0)),
    "diag": ((-1, -1), (-1, 1), (1, -1), (1, 1)),
    "all": ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)),
    "ul": ((-1, -1),), "ur": ((-1, 1),), "dl": ((1, -1),), "dr": ((1, 1),),
}


def _ray_cells(g: Grid, i: int, j: int, dirs: tuple, stop: bool) -> list:
    bg = background(g)
    h, w = shape(g)
    out = []
    for di, dj in dirs:
        x, y = i + di, j + dj
        while 0 <= x < h and 0 <= y < w:
            if g[x][y] != bg:
                if stop:
                    break
            else:
                out.append((x, y))
            x, y = x + di, y + dj
    return out


def _sources(g: Grid, colour: int, dirs: tuple, tips: bool) -> list:
    """(i, j, dirs) the rays of ``colour`` start from: every cell of that colour, or with ``tips`` only the cells of
    each object (8-connected, one colour) that lie furthest in each direction, the tip the ray leaves from."""
    cells = [(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c == colour]
    if not tips:
        return [(i, j, dirs) for i, j in cells]
    out = []
    for comp in objects(g, background(g), True, True):
        if g[comp[0][0]][comp[0][1]] != colour:
            continue
        for di, dj in dirs:
            best = max(di * i + dj * j for i, j in comp)
            out += [(i, j, ((di, dj),)) for i, j in comp if di * i + dj * j == best]
    return out


def rays(g: Grid, plan: dict, stop: bool, cross: Optional[int], tips: bool = False,
         order: Optional[tuple] = None) -> Grid:
    """``plan`` maps a colour to a key of ``RAY_SETS``. A cell reached by two colours takes ``cross`` if given, else
    the colour that comes first in ``order`` (learned from the crossings in the examples), else the highest."""
    out = [row[:] for row in g]
    owner: dict = {}
    for c, key in plan.items():
        for i, j, dirs in _sources(g, c, RAY_SETS[key], tips):
            for cell in _ray_cells(g, i, j, dirs, stop):
                owner.setdefault(cell, set()).add(c)
    for (x, y), cs in owner.items():
        if len(cs) == 1:
            out[x][y] = next(iter(cs))
        elif cross is not None:
            out[x][y] = cross
        elif order is not None and all(c in order for c in cs):
            out[x][y] = min(cs, key=order.index)
        else:
            out[x][y] = max(cs)
    return out


def fit_order(pairs: list, plan: dict, stop: bool, tips: bool) -> Optional[tuple]:
    """The colours of ``plan`` ranked so that, wherever rays of several colours cross in an example, the output
    shows the first-ranked one. None if no single ranking fits, or if no example has a crossing."""
    beats: set = set()
    for p in pairs:
        a, b = p["input"], p["output"]
        owner: dict = {}
        for c, key in plan.items():
            for i, j, dirs in _sources(a, c, RAY_SETS[key], tips):
                for cell in _ray_cells(a, i, j, dirs, stop):
                    owner.setdefault(cell, set()).add(c)
        for (x, y), cs in owner.items():
            if len(cs) > 1:
                win = b[x][y]
                if win not in cs:
                    return None
                beats.update((win, c) for c in cs if c != win)
    if not beats:
        return None
    colours = sorted(plan)
    ranked = []
    while colours:  # a topological order of "beats"
        free = [c for c in colours if not any((d, c) in beats for d in colours if d != c)]
        if not free:
            return None
        ranked.append(free[0])
        colours.remove(free[0])
    return tuple(ranked)


def fit_rays(pairs: list, stop: bool, tips: bool = False) -> Optional[dict]:
    """For every colour, the smallest set of directions whose lines cover what that colour added in each example."""
    if any(shape(p["input"]) != shape(p["output"]) for p in pairs):
        return None
    colours = sorted({c for p in pairs for row in p["input"] for c in row} - {background(pairs[0]["input"])})
    plan = {}
    for c in colours:
        best = None
        for key in sorted(RAY_SETS, key=lambda k: len(RAY_SETS[k])):
            ok = True
            for p in pairs:
                a, b = p["input"], p["output"]
                bg = background(a)
                added = {(i, j) for i, row in enumerate(b) for j, v in enumerate(row) if v == c and a[i][j] == bg}
                reach = set()
                for i, j, dirs in _sources(a, c, RAY_SETS[key], tips):
                    reach.update(_ray_cells(a, i, j, dirs, stop))
                if not added <= reach or any(b[x][y] == bg for x, y in reach):
                    ok = False
                    break
            if ok:
                best = key
                break
        added_any = any(v == c and p["input"][i][j] != c for p in pairs
                        for i, row in enumerate(p["output"]) for j, v in enumerate(row))
        if best is None:
            if added_any:
                return None
            continue
        if added_any:
            plan[c] = best
    return plan or None


def connect(g: Grid, diagonal: bool) -> Grid:
    """Join every two cells of one colour that face each other with only background between."""
    bg = background(g)
    h, w = shape(g)
    out = [row[:] for row in g]
    dirs = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if diagonal else [])
    for i in range(h):
        for j in range(w):
            c = g[i][j]
            if c == bg:
                continue
            for di, dj in dirs:
                x, y, path = i + di, j + dj, []
                while 0 <= x < h and 0 <= y < w and g[x][y] == bg:
                    path.append((x, y))
                    x, y = x + di, y + dj
                if path and 0 <= x < h and 0 <= y < w and g[x][y] == c:
                    for a, b in path:
                        out[a][b] = c
    return out


def complete_pattern(g: Grid, unknown: int) -> Optional[Grid]:
    """Cells of ``unknown`` are filled from the smallest period (rows x columns, or along a diagonal) that every
    other cell agrees with, and that gives every class a known colour."""
    h, w = shape(g)
    if not any(unknown in row for row in g):
        return None
    tries = []
    for p in range(1, h + 1):
        for q in range(1, w + 1):
            if p * q < h * w:
                tries.append((p * q, "rect", p, q))
    for p in range(2, max(h, w) + 1):
        tries.append((p, "diag", p, 0))
        tries.append((p, "anti", p, 0))
    tries.sort()
    for _, mode, p, q in tries:
        key = {"rect": lambda i, j: (i % p, j % q), "diag": lambda i, j: (i + j) % p,
               "anti": lambda i, j: (i - j) % p}[mode]
        seen: dict = {}
        ok = True
        for i in range(h):
            for j in range(w):
                c = g[i][j]
                if c == unknown:
                    continue
                if seen.setdefault(key(i, j), c) != c:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if any(g[i][j] == unknown and key(i, j) not in seen for i in range(h) for j in range(w)):
            continue
        return [[seen[key(i, j)] if g[i][j] == unknown else g[i][j] for j in range(w)] for i in range(h)]
    return None


def line_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    out = []
    for tips in (False, True):
        for stop in (True, False):
            plan = fit_rays(train, stop, tips)
            if not plan:
                continue
            label = ",".join(f"{c}{k}" for c, k in sorted(plan.items())) + (":tips" if tips else "")
            out.append((f"rays:{label}:{'stop' if stop else 'through'}", 1,
                        lambda g, pl=plan, s=stop, t=tips: rays(g, pl, s, None, t)))
            colours = sorted({c for p in train for row in p["output"] for c in row})
            for x in colours:
                out.append((f"rays:{label}:{'stop' if stop else 'through'}:cross{x}", 1,
                            lambda g, pl=plan, s=stop, x=x, t=tips: rays(g, pl, s, x, t)))
            order = fit_order(train, plan, stop, tips)
            if order:
                out.append((f"rays:{label}:{'stop' if stop else 'through'}:order{''.join(map(str, order))}", 1,
                            lambda g, pl=plan, s=stop, t=tips, o=order: rays(g, pl, s, None, t, o)))
    for diagonal in (False, True):
        out.append((f"connect:{'8' if diagonal else '4'}", 1, lambda g, d=diagonal: connect(g, d)))
    for u in sorted({c for p in train for row in p["input"] for c in row}):
        out.append((f"complete_pattern:{u}", 1, lambda g, u=u: complete_pattern(g, u)))
    return out


# ------------------------------------------------------------------ moves relative to the grid or to an anchor
OPERATIONS.update({
    "shift all": "everything that is not background moves by the same step (fitted on the examples)",
    "move to anchor": "objects slide toward the object of an anchor colour until they touch it",
    "align to anchor": "objects move along one axis until their edge lines up with the anchor's",
})


def shift_all(g: Grid, di: int, dj: int) -> Optional[Grid]:
    bg = background(g)
    h, w = shape(g)
    out = [[bg] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            if g[i][j] != bg:
                x, y = i + di, j + dj
                if not (0 <= x < h and 0 <= y < w):
                    return None
                out[x][y] = g[i][j]
    return out


def fit_shift_all(pairs: list) -> Optional[tuple]:
    step = None
    for p in pairs:
        a, b = p["input"], p["output"]
        if shape(a) != shape(b):
            return None
        bg = background(a)
        src = [(i, j) for i, row in enumerate(a) for j, c in enumerate(row) if c != bg]
        dst = [(i, j) for i, row in enumerate(b) for j, c in enumerate(row) if c != bg]
        if not src or len(src) != len(dst):
            return None
        s = (dst[0][0] - src[0][0], dst[0][1] - src[0][1])
        if step not in (None, s) or s == (0, 0):
            return None
        step = s
    return step


def _cells_of(comp: list, g: Grid) -> list:
    return [(i, j, g[i][j]) for i, j in comp]


def move_to_anchor(g: Grid, anchor: int) -> Optional[Grid]:
    bg = background(g)
    h, w = shape(g)
    anchor_cells = {(i, j) for i in range(h) for j in range(w) if g[i][j] == anchor}
    if not anchor_cells:
        return None
    ai0, ai1 = min(i for i, _ in anchor_cells), max(i for i, _ in anchor_cells)
    aj0, aj1 = min(j for _, j in anchor_cells), max(j for _, j in anchor_cells)
    out = [[anchor if (i, j) in anchor_cells else bg for j in range(w)] for i in range(h)]
    movers = [c for c in objects(g, bg, True) if not any(g[i][j] == anchor for i, j in c)]
    for comp in movers:
        i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
        j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
        if i1 < ai0:
            d = (1, 0)
        elif i0 > ai1:
            d = (-1, 0)
        elif j1 < aj0:
            d = (0, 1)
        elif j0 > aj1:
            d = (0, -1)
        else:
            d = (0, 0)
        cells = _cells_of(comp, g)
        k = 0
        if d != (0, 0):
            def free(k):
                return all(0 <= i + k * d[0] < h and 0 <= j + k * d[1] < w
                           and out[i + k * d[0]][j + k * d[1]] == bg for i, j, _ in cells)
            def touches(k):
                return any((i + k * d[0] + d[0], j + k * d[1] + d[1]) in anchor_cells for i, j, _ in cells)
            while not touches(k) and free(k + 1):
                k += 1
            if not touches(k):
                return None
        for i, j, c in cells:
            out[i + k * d[0]][j + k * d[1]] = c
    return out


def align_to_anchor(g: Grid, anchor: int, axis: str, edge: str) -> Optional[Grid]:
    """Objects move vertically (axis 'rows') or sideways ('cols') so their first ('start') or last ('end') row or
    column is the anchor object's."""
    bg = background(g)
    h, w = shape(g)
    anchor_cells = [(i, j) for i in range(h) for j in range(w) if g[i][j] == anchor]
    if not anchor_cells:
        return None
    k = 0 if axis == "rows" else 1
    target = (min if edge == "start" else max)(c[k] for c in anchor_cells)
    out = [[bg] * w for _ in range(h)]
    for comp in objects(g, bg, True):
        here = (min if edge == "start" else max)(c[k] for c in comp)
        step = target - here
        for i, j in comp:
            x, y = (i + step, j) if k == 0 else (i, j + step)
            if not (0 <= x < h and 0 <= y < w):
                return None
            out[x][y] = g[i][j]
    return out


def move_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    out = []
    step = fit_shift_all(train)
    if step:
        out.append((f"shift_all:{step[0]},{step[1]}", 1, lambda g, s=step: shift_all(g, *s)))
    colours = set.intersection(*[{c for row in p["input"] for c in row} - {background(p["input"])} for p in train])
    for a in sorted(colours):
        out.append((f"move_to_anchor:{a}", 1, lambda g, a=a: move_to_anchor(g, a)))
        for axis in ("rows", "cols"):
            for edge in ("start", "end"):
                out.append((f"align:{a}:{axis}:{edge}", 1,
                            lambda g, a=a, x=axis, e=edge: align_to_anchor(g, a, x, e)))
    return out


# ------------------------------------------------------------------ grids divided into blocks
OPERATIONS.update({
    "pick block": "a grid cut into blocks by full lines: the block that stands out (its colours, its content)",
    "block count": "a grid cut into blocks: a grid with one cell per block",
})


def partition(g: Grid) -> Optional[list]:
    """Blocks of a grid cut by full rows and columns of one colour: ``[[block, ...] per band of rows]``."""
    h, w = shape(g)
    best = None
    for d in {c for row in g for c in row}:
        rows = [i for i in range(h) if all(c == d for c in g[i])]
        cols = [j for j in range(w) if all(g[i][j] == d for i in range(h))]
        if (rows or cols) and (best is None or len(rows) + len(cols) > best[0]):
            best = (len(rows) + len(cols), d, rows, cols)
    if best is None:
        return None
    _, d, rows, cols = best

    def spans(cut, n):
        out, start = [], 0
        for k in cut + [n]:
            if k > start:
                out.append((start, k))
            start = k + 1
        return out

    rs, cs = spans(rows, h), spans(cols, w)
    if len(rs) * len(cs) < 2:
        return None
    return [[[row[c0:c1] for row in g[r0:r1]] for c0, c1 in cs] for r0, r1 in rs]


def pick_block(g: Grid, which: str) -> Optional[Grid]:
    parts = partition(g)
    if not parts:
        return None
    blocks = [b for band in parts for b in band]
    if which == "unique_colours":
        keys = [frozenset(c for row in b for c in row) for b in blocks]
    elif which == "unique_content":
        keys = [tuple(map(tuple, b)) for b in blocks]
    elif which == "unique_mask":
        keys = []
        for b in blocks:
            bg = background(b)
            keys.append(tuple(tuple(c != bg for c in row) for row in b))
    else:
        score = {"most_cells": lambda b: sum(c != background(g) for row in b for c in row),
                 "fewest_cells": lambda b: -sum(c != background(g) for row in b for c in row),
                 "most_colours": lambda b: len({c for row in b for c in row})}[which]
        ranked = sorted(blocks, key=score, reverse=True)
        return ranked[0] if score(ranked[0]) != score(ranked[1]) else None
    counts = Counter(keys)
    odd = [b for b, k in zip(blocks, keys) if counts[k] == 1]
    return odd[0] if len(odd) == 1 else None


def block_count(g: Grid, colour: int) -> Optional[Grid]:
    parts = partition(g)
    if not parts:
        return None
    return [[colour] * len(parts[0]) for _ in parts]


def block_candidates(task: dict) -> list:
    train = task["train"]
    out = [(f"pick_block:{w}", 1, lambda g, w=w: pick_block(g, w))
           for w in ("unique_colours", "unique_content", "unique_mask", "most_cells", "fewest_cells", "most_colours")]
    colours = {c for p in train for row in p["output"] for c in row}
    if len(colours) == 1:
        c = next(iter(colours))
        out.append((f"block_count:{c}", 1, lambda g, c=c: block_count(g, c)))
    return out


# ------------------------------------------------------------------ small answers: a colour or a class
OPERATIONS.update({
    "pick colour": "a small grid of one colour, the colour chosen from the input (most or least frequent, ...)",
    "classify": "a small answer looked up from one property of the input (its form, symmetry, counts), the "
                "table learned on the examples",
})


def _non_bg_counts(g: Grid) -> Counter:
    bg = background(g)
    return Counter(c for row in g for c in row if c != bg)


def colour_of(g: Grid, which: str) -> Optional[int]:
    counts = _non_bg_counts(g)
    if not counts:
        return None
    ranked = counts.most_common()
    if which == "most":
        return ranked[0][0] if len(ranked) == 1 or ranked[0][1] != ranked[1][1] else None
    if which == "least":
        return ranked[-1][0] if len(ranked) == 1 or ranked[-1][1] != ranked[-2][1] else None
    comps = objects(g, background(g), True, True)
    if which == "largest_object":
        comps.sort(key=len, reverse=True)
        return _colour_of(g, comps[0]) if len(comps) == 1 or len(comps[0]) != len(comps[1]) else None
    if which == "most_objects":
        per = Counter(_colour_of(g, c) for c in comps).most_common()
        return per[0][0] if len(per) == 1 or per[0][1] != per[1][1] else None
    return None


FEATURES = {
    "form": lambda g: _form([(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c != background(g)]),
    "symmetric": lambda g: (g == [r[::-1] for r in g], g == g[::-1]),
    "objects": lambda g: len(objects(g, background(g), True)),
    "colours": lambda g: len(_non_bg_counts(g)),
    "cells": lambda g: sum(_non_bg_counts(g).values()),
    "connected": lambda g: len(objects(g, background(g), False)) == 1,
}


def fit_classify(pairs: list, feature: str) -> Optional[dict]:
    table: dict = {}
    for p in pairs:
        try:
            k = FEATURES[feature](p["input"])
        except (IndexError, ValueError):
            return None
        out = tuple(map(tuple, p["output"]))
        if table.setdefault(k, out) != out:
            return None
    # a table where every example is its own class has learned nothing: ask for one class seen twice at least
    if len(set(table.values())) < 2 or len(table) >= len(pairs):
        return None
    return table


def small_candidates(task: dict) -> list:
    train = task["train"]
    shapes = {shape(p["output"]) for p in train}
    if any(h * w > 9 for h, w in shapes):
        return []
    out = []
    if len(shapes) == 1 and all(len({c for row in p["output"] for c in row}) == 1 for p in train):
        (h, w), = shapes
        for which in ("most", "least", "largest_object", "most_objects"):
            out.append((f"pick_colour:{which}", 1,
                        lambda g, wh=which, h=h, w=w: (lambda c: None if c is None else [[c] * w for _ in range(h)])
                        (colour_of(g, wh))))
    for feature in FEATURES:
        table = fit_classify(train, feature)
        if table:
            out.append((f"classify:{feature}", 1,
                        lambda g, t=table, f=feature: (lambda k: [list(r) for r in t[k]] if k in t else None)
                        (FEATURES[f](g))))
    return out


# ------------------------------------------------------------------ symmetry: repair a grid, complete an object
OPERATIONS.update({
    "repair symmetry": "cells of a hiding colour are filled from their mirror cells, about axes found in the grid "
                       "(not always its centre): left-right, top-bottom, both, or the diagonal",
    "symmetric objects": "every object is completed into a shape symmetric inside its own box",
})


def _mirror_maps(h: int, w: int) -> list:
    """(name, cell -> mirror cell or None) for mirror axes at every position: rows, columns and the diagonal."""
    maps = []
    for s in range(h - 1, 2 * h - 2 + 1):  # row i mirrors to s - i ; s = h - 1 is the centre
        for t in [s] + ([2 * (h - 1) - s] if s != h - 1 else []):
            maps.append((f"rows@{t}", lambda i, j, t=t: (t - i, j) if 0 <= t - i < h else None))
    for s in range(w - 1, 2 * w - 2 + 1):
        for t in [s] + ([2 * (w - 1) - s] if s != w - 1 else []):
            maps.append((f"cols@{t}", lambda i, j, t=t: (i, t - j) if 0 <= t - j < w else None))
    if h == w:
        maps.append(("diagonal", lambda i, j: (j, i)))
        maps.append(("antidiagonal", lambda i, j: (h - 1 - j, w - 1 - i)))
    return maps


def repair_symmetry(g: Grid, hidden: int) -> Optional[Grid]:
    """Fill every ``hidden`` cell from mirror cells, using every mirror that all visible cells agree with (at least
    one mirror per axis family must hold over most of the grid). None if a hidden cell stays unknown."""
    h, w = shape(g)
    if not any(hidden in row for row in g):
        return None
    good = []
    for name, m in _mirror_maps(h, w):
        pairs = agree = 0
        ok = True
        for i in range(h):
            for j in range(w):
                p = m(i, j)
                if p is None:
                    continue
                a, b = g[i][j], g[p[0]][p[1]]
                if a == hidden or b == hidden:
                    continue
                pairs += 1
                if a != b:
                    ok = False
                    break
                agree += 1
            if not ok:
                break
        if ok and pairs >= (h * w) // 2:  # the mirror must cover most of the grid, not a thin strip
            good.append(m)
    if not good:
        return None
    out = [row[:] for row in g]
    changed = True
    while changed:  # mirrors can be chained: a cell filled by one mirror can fill another cell
        changed = False
        for i in range(h):
            for j in range(w):
                if out[i][j] != hidden:
                    continue
                for m in good:
                    p = m(i, j)
                    if p is not None and out[p[0]][p[1]] != hidden:
                        out[i][j] = out[p[0]][p[1]]
                        changed = True
                        break
    if any(hidden in row for row in out):
        return None
    return out


def extract_hidden(g: Grid, hidden: int) -> Optional[Grid]:
    """What the hidden rectangle covers, once the symmetry is repaired."""
    fixed = repair_symmetry(g, hidden)
    if fixed is None:
        return None
    cells = [(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c == hidden]
    i0, i1 = min(i for i, _ in cells), max(i for i, _ in cells)
    j0, j1 = min(j for _, j in cells), max(j for _, j in cells)
    if len(cells) != (i1 - i0 + 1) * (j1 - j0 + 1):
        return None
    return [row[j0:j1 + 1] for row in fixed[i0:i1 + 1]]


def symmetric_objects(g: Grid, mode: str) -> Grid:
    """Each object (8-connected, any colours) is mirrored inside its own box, over the background only."""
    bg = background(g)
    out = [row[:] for row in g]
    for comp in objects(g, bg, True):
        i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
        j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
        for i, j in comp:
            images = []
            if mode in ("h", "both"):
                images.append((i, j0 + j1 - j))
            if mode in ("v", "both"):
                images.append((i0 + i1 - i, j))
            if mode == "both":
                images.append((i0 + i1 - i, j0 + j1 - j))
            for x, y in images:
                if out[x][y] == bg:
                    out[x][y] = g[i][j]
    return out


def symmetry_candidates(task: dict) -> list:
    train = task["train"]
    out = []
    # a hiding colour is in every input and in no output
    in_every = set.intersection(*[{c for row in p["input"] for c in row} for p in train])
    out_colours = {c for p in train for row in p["output"] for c in row}
    same = all(shape(p["input"]) == shape(p["output"]) for p in train)
    for c in sorted(in_every - out_colours):
        if same:
            out.append((f"repair_symmetry:{c}", 1, lambda g, c=c: repair_symmetry(g, c)))
        else:
            out.append((f"extract_hidden:{c}", 1, lambda g, c=c: extract_hidden(g, c)))
    if same:
        for mode in ("h", "v", "both"):
            out.append((f"symmetric_objects:{mode}", 1, lambda g, m=mode: symmetric_objects(g, m)))
    return out


# ------------------------------------------------------------------ stamps and objects recoloured by a property
OPERATIONS.update({
    "stamps": "every cell of a colour paints a fixed pattern of cells around it (learned per colour, radius 2)",
    "recolour by property": "objects take one colour when a property holds (a size, the largest, the smallest, "
                            "touching the border, symmetric) and another when it does not",
})


def fit_stamps(pairs: list, radius: int = 2) -> Optional[dict]:
    """colour -> {(di, dj): colour painted}, the same in every example; None if the examples disagree."""
    if any(shape(p["input"]) != shape(p["output"]) for p in pairs):
        return None
    votes: dict = {}
    for p in pairs:
        a, b = p["input"], p["output"]
        bg = background(a)
        h, w = shape(a)
        for i in range(h):
            for j in range(w):
                c = a[i][j]
                if c == bg:
                    continue
                for di in range(-radius, radius + 1):
                    for dj in range(-radius, radius + 1):
                        x, y = i + di, j + dj
                        if (di or dj) and 0 <= x < h and 0 <= y < w and a[x][y] == bg:
                            votes.setdefault((c, di, dj), []).append(b[x][y])
    # a colour seen only once teaches nothing about what it paints: it may sit next to another colour's stamp
    instances = Counter(c for p in pairs for row in p["input"] for c in row)
    bg_seen = {background(p["input"]) for p in pairs}
    plan: dict = {}
    for (c, di, dj), seen in votes.items():
        # the same colour every time, painted, and seen twice at least: once may be another stamp's cell
        if len(set(seen)) == 1 and seen[0] not in bg_seen and len(seen) >= 2 and instances[c] >= 2:
            plan.setdefault(c, {})[(di, dj)] = seen[0]
    return plan or None


def stamp(g: Grid, plan: dict) -> Optional[Grid]:
    bg = background(g)
    h, w = shape(g)
    out = [row[:] for row in g]
    for i in range(h):
        for j in range(w):
            for (di, dj), c in plan.get(g[i][j], {}).items():
                x, y = i + di, j + dj
                if 0 <= x < h and 0 <= y < w and g[x][y] == bg:
                    if out[x][y] not in (bg, c):
                        return None  # two stamps disagree on a cell
                    out[x][y] = c
    return out


def _object_props(g: Grid, comps: list) -> list:
    """For every object, a dict of yes/no properties and its size."""
    h, w = shape(g)
    sizes = [len(c) for c in comps]
    props = []
    for comp, n in zip(comps, sizes):
        i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
        j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
        cells = set(comp)
        props.append({
            "largest": n == max(sizes) and sizes.count(n) == 1,
            "smallest": n == min(sizes) and sizes.count(n) == 1,
            "border": any(i in (0, h - 1) or j in (0, w - 1) for i, j in comp),
            "symmetric": all((i, j0 + j1 - j) in cells for i, j in comp),
            "rectangle": n == (i1 - i0 + 1) * (j1 - j0 + 1),
            "size": n,
        })
    return props


def _predicates(task: dict) -> list:
    names = ["largest", "smallest", "border", "symmetric", "rectangle"]
    sizes = sorted({len(c) for p in task["train"] for c in objects(p["input"], background(p["input"]), False, True)})
    return [(n, lambda pr, n=n: pr[n]) for n in names] + \
        [(f"size={k}", lambda pr, k=k: pr["size"] == k) for k in sizes[:12]]


def fit_recolour_by(pairs: list, predicate) -> Optional[tuple]:
    """(colour if true, colour if false) that recolours every object of the examples, or None."""
    yes = no = None
    any_change = False
    for p in pairs:
        a, b = p["input"], p["output"]
        if shape(a) != shape(b):
            return None
        bg = background(a)
        comps = objects(a, bg, False, True)
        for comp, pr in zip(comps, _object_props(a, comps)):
            got = {b[i][j] for i, j in comp}
            if len(got) != 1:
                return None
            c = next(iter(got))
            any_change |= c != a[comp[0][0]][comp[0][1]]
            if predicate(pr):
                if yes not in (None, c):
                    return None
                yes = c
            else:
                if no not in (None, c):
                    return None
                no = c
        for i, row in enumerate(a):
            for j, v in enumerate(row):
                if v == bg and b[i][j] != bg:
                    return None
    if yes is None or no is None or yes == no or not any_change:
        return None
    return yes, no


def recolour_by(g: Grid, predicate, yes: int, no: int) -> Grid:
    bg = background(g)
    out = [row[:] for row in g]
    comps = objects(g, bg, False, True)
    for comp, pr in zip(comps, _object_props(g, comps)):
        for i, j in comp:
            out[i][j] = yes if predicate(pr) else no
    return out


def property_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    out = []
    plan = fit_stamps(train)
    if plan:
        label = ";".join(f"{c}:{len(v)}" for c, v in sorted(plan.items()))
        out.append((f"stamps:{label}", 1, lambda g, pl=plan: stamp(g, pl)))
    for name, pred in _predicates(task):
        fit = fit_recolour_by(train, pred)
        if fit:
            out.append((f"recolour_by:{name}:{fit[0]}/{fit[1]}", 1,
                        lambda g, pr=pred, f=fit: recolour_by(g, pr, f[0], f[1])))
    return out


# ------------------------------------------------------------------ tilings with turns, patterns carried on
OPERATIONS.update({
    "tile with turns": "the output is made of copies of the input, each block turned or mirrored its own way",
    "carry on a pattern": "a grid that repeats is carried on to the size of the output",
})


def fit_tile_turns(pairs: list) -> Optional[tuple]:
    """(k, l, [[symmetry name per block]]) the same in every example, or None."""
    from .grids import SYMMETRIES
    ratios = set()
    for p in pairs:
        (h, w), (H, W) = shape(p["input"]), shape(p["output"])
        if H % h or W % w:
            return None
        ratios.add((H // h, W // w))
    if len(ratios) != 1:
        return None
    (k, l), = ratios
    if (k, l) == (1, 1) or k * l > 16:
        return None
    names = ["identity"] + list(SYMMETRIES)
    funcs = {"identity": lambda g: g, **SYMMETRIES}
    plan = []
    for a in range(k):
        row = []
        for b in range(l):
            ok = None
            for n in names:
                if all(_block(p["output"], a, b, shape(p["input"])) == funcs[n](p["input"]) for p in pairs):
                    ok = n
                    break
            if ok is None:
                return None
            row.append(ok)
        plan.append(row)
    return k, l, plan


def _block(g: Grid, a: int, b: int, size: tuple) -> Grid:
    h, w = size
    return [row[b * w:(b + 1) * w] for row in g[a * h:(a + 1) * h]]


def tile_turns(g: Grid, plan: list) -> Optional[Grid]:
    from .grids import SYMMETRIES
    funcs = {"identity": lambda x: x, **SYMMETRIES}
    blocks = [[funcs[n](g) for n in row] for row in plan]
    h = len(blocks[0][0])
    if any(len(bl) != h or len(bl[0]) != len(g[0]) for row in blocks for bl in row):
        return None  # a turned block of a non-square grid does not fit
    return [sum((bl[i] for bl in row), []) for row in blocks for i in range(h)]


def carry_on(g: Grid, H: int, W: int) -> Optional[Grid]:
    """The smallest period (rows, columns) that the whole grid repeats, carried on to H x W."""
    h, w = shape(g)
    p = next(p for p in range(1, h + 1) if all(g[i] == g[i % p] for i in range(h)))
    q = next(q for q in range(1, w + 1) if all(row[j] == row[j % q] for row in g for j in range(w)))
    if (p, q) == (h, w) and (H > h or W > w):
        return None  # nothing repeats: there is no pattern to carry on
    return [[g[i % p][j % q] for j in range(W)] for i in range(H)]


def tiling_candidates(task: dict) -> list:
    train = task["train"]
    out = []
    fit = fit_tile_turns(train)
    if fit:
        k, l, plan = fit
        out.append((f"tile_turns:{k}x{l}:" + "/".join(",".join(r) for r in plan), 1,
                    lambda g, pl=plan: tile_turns(g, pl)))
    shapes = {shape(p["output"]) for p in train}
    if len(shapes) == 1 and any(shape(p["input"]) != shape(p["output"]) for p in train):
        (H, W), = shapes
        out.append((f"carry_on:{H}x{W}", 1, lambda g, H=H, W=W: carry_on(g, H, W)))
    ratios = {(shape(p["output"])[0] / shape(p["input"])[0], shape(p["output"])[1] / shape(p["input"])[1])
              for p in train}
    if len(ratios) == 1:
        (rh, rw), = ratios
        if rh >= 1 and rw >= 1 and (rh, rw) != (1, 1):
            out.append((f"carry_on:x{rh:g},x{rw:g}", 1,
                        lambda g, a=rh, b=rw: carry_on(g, round(len(g) * a), round(len(g[0]) * b))))
    return out


# ------------------------------------------------------------------ boxes
OPERATIONS.update({
    "fill boxes": "the empty cells of each object's box take a colour (fitted), or the box of all the cells of a "
                  "colour is filled with that colour",
})


def fill_object_boxes(g: Grid, colour: Optional[int], diagonal: bool) -> Grid:
    """Background cells inside each object's bounding box take ``colour`` (the object's own colour if None)."""
    bg = background(g)
    out = [row[:] for row in g]
    for comp in objects(g, bg, diagonal):
        i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
        j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
        c = colour if colour is not None else _colour_of(g, comp)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if out[i][j] == bg:
                    out[i][j] = c
    return out


def fill_colour_boxes(g: Grid) -> Optional[Grid]:
    """Each colour fills the box spanned by all of its cells (boxes of two colours must not overlap)."""
    bg = background(g)
    out = [row[:] for row in g]
    for c in sorted({v for row in g for v in row} - {bg}):
        cells = [(i, j) for i, row in enumerate(g) for j, v in enumerate(row) if v == c]
        i0, i1 = min(i for i, _ in cells), max(i for i, _ in cells)
        j0, j1 = min(j for _, j in cells), max(j for _, j in cells)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if out[i][j] not in (bg, c):
                    return None
                out[i][j] = c
    return out


def box_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    out = [("fill_colour_boxes", 1, fill_colour_boxes)]
    for diagonal in (False, True):
        out.append((f"fill_object_boxes:own:{'8' if diagonal else '4'}", 1,
                    lambda g, d=diagonal: fill_object_boxes(g, None, d)))
        for c in sorted({v for p in train for row in p["output"] for v in row}):
            out.append((f"fill_object_boxes:{c}:{'8' if diagonal else '4'}", 1,
                        lambda g, c=c, d=diagonal: fill_object_boxes(g, c, d)))
    return out


def fill_blocks_most(g: Grid, colour: Optional[int], clear: Optional[int]) -> Optional[Grid]:
    """In a grid cut into blocks, the blocks holding the most cells of ``colour`` are filled with it, the others
    are cleared to ``clear``; the dividing lines stay."""
    h, w = shape(g)
    best = None
    for d in {c for row in g for c in row}:
        rows = [i for i in range(h) if all(c == d for c in g[i])]
        cols = [j for j in range(w) if all(g[i][j] == d for i in range(h))]
        if rows or cols:
            if best is None or len(rows) + len(cols) > best[0]:
                best = (len(rows) + len(cols), d, rows, cols)
    if best is None:
        return None
    _, d, rows, cols = best

    def spans(cut, n):
        out, start = [], 0
        for k in cut + [n]:
            if k > start:
                out.append((start, k))
            start = k + 1
        return out
    blocks = [(r, c) for r in spans(rows, h) for c in spans(cols, w)]
    if colour is None:  # the one colour, other than the lines and the background, found inside the blocks
        bg = background(g)
        inside = Counter(g[i][j] for (r0, r1), (c0, c1) in blocks for i in range(r0, r1) for j in range(c0, c1))
        others = [c for c in inside if c not in (d, bg)]
        if len(others) != 1:
            return None
        colour, clear = others[0], bg
    counts = [sum(g[i][j] == colour for i in range(r0, r1) for j in range(c0, c1)) for (r0, r1), (c0, c1) in blocks]
    if len(blocks) < 2 or max(counts) == 0:
        return None
    out = [row[:] for row in g]
    for ((r0, r1), (c0, c1)), n in zip(blocks, counts):
        for i in range(r0, r1):
            for j in range(c0, c1):
                out[i][j] = colour if n == max(counts) else clear
    return out


def block_fill_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    colours = sorted({c for p in train for row in p["input"] for c in row})
    return [("fill_blocks_most:its colour", 1, lambda g: fill_blocks_most(g, None, None))] + \
        [(f"fill_blocks_most:{c}:{z}", 1, lambda g, c=c, z=z: fill_blocks_most(g, c, z))
         for c in colours for z in colours if z != c]


# ------------------------------------------------------------------ what each object becomes
OPERATIONS.update({
    "per object": "each object of the input is changed inside its own box (turned, mirrored, recoloured, removed or "
                  "kept), the change chosen from one property of the object by a table learned on the examples",
})

OBJECT_CHANGES = ("keep", "remove", "flip_h", "flip_v", "rot180", "transpose", "fill_box")


def _change(g: Grid, comp: list, change, bg: int) -> Optional[dict]:
    """The cells (absolute position -> colour) of one object after a change, inside its own box."""
    i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
    j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
    cells = {(i, j): g[i][j] for i, j in comp}
    if change == "keep":
        return cells
    if change == "remove":
        return {}
    if change == "flip_h":
        return {(i, j0 + j1 - j): c for (i, j), c in cells.items()}
    if change == "flip_v":
        return {(i0 + i1 - i, j): c for (i, j), c in cells.items()}
    if change == "rot180":
        return {(i0 + i1 - i, j0 + j1 - j): c for (i, j), c in cells.items()}
    if change == "transpose":
        if i1 - i0 != j1 - j0:
            return None
        return {(i0 + (j - j0), j0 + (i - i0)): c for (i, j), c in cells.items()}
    if change == "fill_box":
        own = _colour_of(g, comp)
        return {(i, j): own for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)}
    if isinstance(change, tuple) and change[0] == "recolour":
        return {p: change[1] for p in cells}
    return None


PER_OBJECT_KEYS = {
    "all": lambda g, comp, comps: "all",
    "colour": lambda g, comp, comps: _colour_of(g, comp),
    "size": lambda g, comp, comps: len(comp),
    "form": lambda g, comp, comps: _form(comp),
    "largest": lambda g, comp, comps: len(comp) == max(len(c) for c in comps),
    "smallest": lambda g, comp, comps: len(comp) == min(len(c) for c in comps),
}


def _box_of(comp: list) -> tuple:
    return (min(i for i, _ in comp), max(i for i, _ in comp), min(j for _, j in comp), max(j for _, j in comp))


def fit_per_object(pairs: list, key: str, by_colour: bool) -> Optional[dict]:
    """key value -> change, the same in every example, such that every object's box in the output is what the
    change paints on the background."""
    colours = sorted({c for p in pairs for row in p["output"] for c in row})
    changes = list(OBJECT_CHANGES) + [("recolour", c) for c in colours]
    table: dict = {}
    for p in pairs:
        a, b = p["input"], p["output"]
        if shape(a) != shape(b):
            return None
        bg = background(a)
        comps = objects(a, bg, True, by_colour)
        if not comps or len(comps) > 30:
            return None
        for comp in comps:
            i0, i1, j0, j1 = _box_of(comp)
            ok = set()
            for ch in changes:
                cells = _change(a, comp, ch, bg)
                if cells is None:
                    continue
                if all(b[i][j] == cells.get((i, j), bg) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)):
                    ok.add(ch)
            k = PER_OBJECT_KEYS[key](a, comp, comps)
            table[k] = table.get(k, set(changes)) & ok
            if not table[k]:
                return None
    plan = {k: sorted(v, key=lambda ch: changes.index(ch))[0] for k, v in table.items()}
    if all(ch == "keep" for ch in plan.values()):
        return None
    return plan


def per_object(g: Grid, key: str, by_colour: bool, plan: dict) -> Optional[Grid]:
    bg = background(g)
    comps = objects(g, bg, True, by_colour)
    h, w = shape(g)
    out = [[bg] * w for _ in range(h)]
    for comp in comps:
        k = PER_OBJECT_KEYS[key](g, comp, comps)
        if k not in plan:
            return None
        cells = _change(g, comp, plan[k], bg)
        if cells is None:
            return None
        for (i, j), c in cells.items():
            if out[i][j] not in (bg, c):
                return None
            out[i][j] = c
    return out


def per_object_candidates(task: dict) -> list:
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return []
    out = []
    for by_colour in (False, True):
        for key in PER_OBJECT_KEYS:
            plan = fit_per_object(train, key, by_colour)
            if plan:
                out.append((f"per_object:{key}:{'colour' if by_colour else 'any'}", 1,
                            lambda g, k=key, b=by_colour, pl=plan: per_object(g, k, b, pl)))
    return out
