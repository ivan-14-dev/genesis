"""Local rules on grids: every output cell is decided by what its input cell can see.

Many ARC tasks keep the grid's shape and change cells by a rule that depends on what surrounds each cell: its own
colour, its neighbours, the first colour met in each direction, the object it belongs to. GENESIS describes each
cell with one of a few innate *views* (declared in ``VIEWS``, from the simplest to the richest) and learns, from
the examples alone, a table from what a cell sees to the colour it becomes. A view is kept only if the table never
contradicts itself on any example (every example cell is explained), and it answers a test grid only if every
test cell shows something the examples already taught. Otherwise it stays silent rather than guess.

This is induction from a handful of examples: nothing is learned before the task, and nothing outside it is read.
"""

from __future__ import annotations

from typing import Callable, Optional

from .grids import Grid, background, objects, shape

DIRS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))
OUT = -1  # outside the grid


def _cell(g: Grid, i: int, j: int) -> int:
    return g[i][j] if 0 <= i < len(g) and 0 <= j < len(g[0]) else OUT


def _ray(g: Grid, i: int, j: int, di: int, dj: int, bg: int) -> int:
    """The first colour other than the background met going from (i, j) in one direction (OUT at the border)."""
    i, j = i + di, j + dj
    while 0 <= i < len(g) and 0 <= j < len(g[0]):
        if g[i][j] != bg:
            return g[i][j]
        i, j = i + di, j + dj
    return OUT


class _Context:
    """What every view may need, computed once per grid."""

    def __init__(self, g: Grid):
        self.g = g
        self.bg = background(g)
        self.h, self.w = shape(g)
        self.size, self.rank = {}, {}
        comps = objects(g, self.bg, diagonal=False, by_colour=True)
        sizes = sorted({len(c) for c in comps})
        for comp in comps:
            for cell in comp:
                self.size[cell] = len(comp)
                self.rank[cell] = (sizes.index(len(comp)), len(sizes) - 1 - sizes.index(len(comp)))

    def n4(self, i, j):
        return tuple(_cell(self.g, i + a, j + b) for a, b in DIRS4)

    def n8(self, i, j):
        return self.n4(i, j) + tuple(_cell(self.g, i + a, j + b) for a, b in DIAG)

    def rays4(self, i, j):
        return tuple(_ray(self.g, i, j, a, b, self.bg) for a, b in DIRS4)

    def rays8(self, i, j):
        return self.rays4(i, j) + tuple(_ray(self.g, i, j, a, b, self.bg) for a, b in DIAG)

    def kind(self, v, c):
        """A neighbour seen abstractly: outside, background, same colour as the cell, or another colour."""
        return "out" if v == OUT else "bg" if v == self.bg else "same" if v == c else "other"

    def n4k(self, i, j):
        c = self.g[i][j]
        return tuple(self.kind(v, c) for v in self.n4(i, j))

    def n8k(self, i, j):
        c = self.g[i][j]
        return tuple(self.kind(v, c) for v in self.n8(i, j))

    def between(self, i, j):
        """Whether the cell lies between two equal colours along its row, its column, or a diagonal."""
        r = self.rays8(i, j)
        return tuple(r[a] if r[a] != OUT and r[a] == r[b] else None for a, b in ((0, 1), (2, 3), (4, 7), (5, 6)))


# Views, from the simplest to the richest: (name, cell -> key). The colour of the cell is always part of the key.
VIEWS: tuple = (
    ("colour", lambda x, i, j: (x.g[i][j],)),
    ("colour+4 neighbours", lambda x, i, j: (x.g[i][j],) + x.n4(i, j)),
    ("colour+rays in 4 directions", lambda x, i, j: (x.g[i][j],) + x.rays4(i, j)),
    ("colour+object size", lambda x, i, j: (x.g[i][j], x.size.get((i, j), 0))),
    ("colour+object size rank", lambda x, i, j: (x.g[i][j], x.rank.get((i, j)))),
    ("colour+8 neighbours", lambda x, i, j: (x.g[i][j],) + x.n8(i, j)),
    ("colour+rays in 8 directions", lambda x, i, j: (x.g[i][j],) + x.rays8(i, j)),
    ("colour+parity of row and column", lambda x, i, j: (x.g[i][j], i % 2, j % 2)),
    ("colour+4 neighbours+rays in 4 directions",
     lambda x, i, j: (x.g[i][j],) + x.n4(i, j) + x.rays4(i, j)),
    ("colour+which rays meet colour", lambda x, i, j: (x.g[i][j],) + tuple(r != OUT for r in x.rays8(i, j))),
    ("colour+kinds of 4 neighbours", lambda x, i, j: (x.g[i][j],) + x.n4k(i, j)),
    ("colour+kinds of 8 neighbours", lambda x, i, j: (x.g[i][j],) + x.n8k(i, j)),
    ("colour+between two equal colours", lambda x, i, j: (x.g[i][j],) + x.between(i, j)),
    ("colour+count of coloured neighbours",
     lambda x, i, j: (x.g[i][j], sum(v not in (OUT, x.bg) for v in x.n8(i, j)))),
)


def _same_shape(task: dict) -> bool:
    return all(shape(p["input"]) == shape(p["output"]) for p in task["train"])


def learn(task: dict, view: Callable) -> Optional[dict]:
    """The table ``key -> output colour`` of one view over every example cell, or None if it contradicts itself."""
    table: dict = {}
    for p in task["train"]:
        x, out = _Context(p["input"]), p["output"]
        for i in range(x.h):
            for j in range(x.w):
                if table.setdefault(view(x, i, j), out[i][j]) != out[i][j]:
                    return None
    return table


def apply(table: dict, view: Callable, g: Grid) -> Optional[Grid]:
    """The grid the table gives for ``g``, or None if some cell shows something no example taught."""
    x = _Context(g)
    rows = []
    for i in range(x.h):
        row = []
        for j in range(x.w):
            v = table.get(view(x, i, j))
            if v is None:
                return None
            row.append(v)
        rows.append(row)
    return rows


def solve(task: dict, max_answers: int = 3) -> list:
    """``[(view name, [grid per test input])]`` for the views whose table explains every example, changes
    something, and covers every test cell; simplest views first."""
    if not _same_shape(task):
        return []
    return _solve_same_shape(task, max_answers)


def _solve_same_shape(task: dict, max_answers: int) -> list:
    tables = []
    for name, view in VIEWS:
        table = learn(task, view)
        if table is not None and not all(k[0] == v for k, v in table.items()):
            tables.append((name, view, table))  # explains every example and changes something
    found = []
    for name, view, table in tables:
        outs = [apply(table, view, case["input"]) for case in task["test"]]
        if all(o is not None for o in outs):
            found.append((name, outs))
        if len(found) >= max_answers:
            return found
    # Back-off, as a language model does: where a view has never seen what a test cell shows, the simplest other
    # consistent view that has seen it decides.
    for name, view, table in tables:
        outs = [backoff(tables, view, table, case["input"]) for case in task["test"]]
        if all(o is not None for o in outs) and all(o not in [f[1][k] for f in found] for k, o in enumerate(outs)):
            found.append((f"{name} with back-off", outs))
        if len(found) >= max_answers:
            break
    return found


def backoff(tables: list, view: Callable, table: dict, g: Grid) -> Optional[Grid]:
    x = _Context(g)
    rows = []
    for i in range(x.h):
        row = []
        for j in range(x.w):
            v = table.get(view(x, i, j))
            if v is None:
                v = next((t.get(w(x, i, j)) for _, w, t in tables if w(x, i, j) in t), None)
            if v is None:
                return None
            row.append(v)
        rows.append(row)
    return rows
