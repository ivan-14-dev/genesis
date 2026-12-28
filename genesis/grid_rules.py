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

    def _dist(self):
        """Distance (in 4-steps over any cell) from every cell to the nearest cell of each non-background colour."""
        if not hasattr(self, "_d"):
            from collections import deque
            self._d = {}
            for colour in {c for row in self.g for c in row} - {self.bg}:
                d = [[None] * self.w for _ in range(self.h)]
                q = deque()
                for a in range(self.h):
                    for b in range(self.w):
                        if self.g[a][b] == colour:
                            d[a][b] = 0
                            q.append((a, b))
                while q:
                    a, b = q.popleft()
                    for da, db in DIRS4:
                        x, y = a + da, b + db
                        if 0 <= x < self.h and 0 <= y < self.w and d[x][y] is None:
                            d[x][y] = d[a][b] + 1
                            q.append((x, y))
                self._d[colour] = d
        return self._d

    def nearest_other(self, i, j):
        """The one other colour nearest to the cell (None when two are equally near)."""
        c = self.g[i][j]
        best = sorted((d[i][j], colour) for colour, d in self._dist().items() if colour != c and d[i][j] is not None)
        if not best or (len(best) > 1 and best[0][0] == best[1][0]):
            return None
        return best[0][1]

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
    ("colour+nearest other colour", lambda x, i, j: (x.g[i][j], x.nearest_other(i, j))),
    ("row or column of one colour, whatever the colour",
     lambda x, i, j: ("any", len(set(x.g[i])) == 1, len({x.g[a][j] for a in range(x.h)}) == 1)),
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


# Views whose key holds only colours (or None): they can also be read without naming the colours.
COLOUR_VIEWS = ("colour+4 neighbours", "colour+rays in 4 directions", "colour+8 neighbours",
                "colour+rays in 8 directions", "colour+4 neighbours+rays in 4 directions",
                "colour+between two equal colours", "colour+nearest other colour")


def _roles(x: "_Context", key: tuple) -> tuple:
    """The key with colours replaced by roles: the cell's own colour, the background, outside, or the first,
    second... other colour met. So a rule learned on red and blue also holds for green and yellow."""
    c = key[0]
    others: list = []
    out = ["bg" if c == x.bg else "fg"]
    for v in key[1:]:
        if v is None or v == OUT:
            out.append(v)
        elif v == x.bg:
            out.append("bg")
        elif v == c:
            out.append("self")
        else:
            if v not in others:
                others.append(v)
            out.append(f"other{others.index(v)}")
    return tuple(out)


def _role_value(x: "_Context", key: tuple, colour: int):
    """The output colour said by role when it can be: keep, background, or the colour of a key's component."""
    if colour == key[0]:
        return "keep"
    if colour == x.bg:
        return "bg"
    for k, v in enumerate(key[1:], start=1):
        if v == colour:
            return ("component", k)
    return ("colour", colour)


def learn_roles(task: dict, view: Callable) -> Optional[dict]:
    table: dict = {}
    for p in task["train"]:
        x, out = _Context(p["input"]), p["output"]
        for i in range(x.h):
            for j in range(x.w):
                key = view(x, i, j)
                if table.setdefault(_roles(x, key), _role_value(x, key, out[i][j])) != _role_value(x, key, out[i][j]):
                    return None
    if all(v == "keep" for v in table.values()):
        return None
    return table


def apply_roles(table: dict, view: Callable, g: Grid) -> Optional[Grid]:
    x = _Context(g)
    rows = []
    for i in range(x.h):
        row = []
        for j in range(x.w):
            key = view(x, i, j)
            v = table.get(_roles(x, key))
            if v is None:
                return None
            row.append(key[0] if v == "keep" else x.bg if v == "bg" else key[v[1]] if v[0] == "component" else v[1])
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
    # The same views read by roles, for tasks whose test shows colours the examples never used together. The
    # background must stay the same colour everywhere: it is what the roles are read against.
    backgrounds = {background(p["input"]) for p in task["train"]} | {background(c["input"]) for c in task["test"]}
    for name, view in VIEWS:
        if name not in COLOUR_VIEWS or len(backgrounds) != 1:
            continue
        table = learn_roles(task, view)
        if table is None:
            continue
        outs = [apply_roles(table, view, case["input"]) for case in task["test"]]
        if all(o is not None for o in outs) and all(o not in [f[1][k] for f in found] for k, o in enumerate(outs)):
            found.append((f"{name} by roles", outs))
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
