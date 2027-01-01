"""Genesis builds its own rule for a grid task: a small decision tree over what each cell sees.

The local rules of ``grid_rules`` look a cell's whole view up in a table, so a test cell whose view the examples
never showed has no answer. Here Genesis builds the rule itself instead, from simple questions about a cell
(``is the cell red?``, ``is there blue above it?``, ``is it enclosed?``) and simple answers (``keep it``, ``the
background``, ``green``, ``the colour met going up``). It asks first the question that explains the most cells,
splits, and goes on until every cell of every example is explained, with as few questions as it can. A question
is always ``feature == value``, so a test cell that shows a value never seen simply takes the ``no`` branch.

The tree is kept only when it explains every example exactly, has few leaves for the number of cells it changes,
and changes something; simpler trees come first.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

from .grid_rules import DIAG, DIRS4, OUT, _Context, _ray
from .grids import Grid, shape

MAX_LEAVES = 8
MAX_DEPTH = 5

# Features whose value is a colour: they can also be an answer ("the colour met going up").
_DIR_NAMES = ("up", "down", "left", "right")
_DIAG_NAMES = ("up-left", "up-right", "down-left", "down-right")


def _enclosed(x: _Context) -> set:
    """Background cells that cannot reach the border through background cells (4 steps)."""
    seen = set()
    q = deque()
    for i in range(x.h):
        for j in range(x.w):
            if (i in (0, x.h - 1) or j in (0, x.w - 1)) and x.g[i][j] == x.bg:
                seen.add((i, j))
                q.append((i, j))
    while q:
        a, b = q.popleft()
        for da, db in DIRS4:
            c = (a + da, b + db)
            if 0 <= c[0] < x.h and 0 <= c[1] < x.w and c not in seen and x.g[c[0]][c[1]] == x.bg:
                seen.add(c)
                q.append(c)
    return {(i, j) for i in range(x.h) for j in range(x.w) if x.g[i][j] == x.bg and (i, j) not in seen}


def _line_colour(cells: list, bg: int):
    s = {c for c in cells if c != bg}
    return s.pop() if len(s) == 1 else (None if not s else "many")


def features(g: Grid) -> tuple:
    """``(names, colour_names, rows)``: for each cell (row by row), its value for every feature."""
    x = _Context(g)
    enc = _enclosed(x)
    rowc = [_line_colour(r, x.bg) for r in g]
    colc = [_line_colour([g[i][j] for i in range(x.h)], x.bg) for j in range(x.w)]
    names, colour_names = [], []

    def add(name, colour=False):
        names.append(name)
        if colour:
            colour_names.append(name)

    add("colour", True)
    add("is background")
    for n in _DIR_NAMES + _DIAG_NAMES:
        add(f"neighbour {n}", True)
    for n in _DIR_NAMES + _DIAG_NAMES:
        add(f"colour met going {n}", True)
    for n in ("row", "column", "diagonal", "other diagonal"):
        add(f"between two equal colours along the {n}", True)
    for n in ("object size", "object size rank from small", "object size rank from large", "enclosed",
              "coloured 4-neighbours", "coloured 8-neighbours", "on the border", "row parity", "column parity"):
        add(n)
    add("nearest other colour", True)
    add("only colour of its row", True)
    add("only colour of its column", True)
    # Questions about the block of a grid cut by full lines, when it is.
    for n in ("is on a line", "block row", "block column", "only colour of its block", "coloured cells in its block",
              "place in its block"):
        add(n, n == "only colour of its block")
    for n in _DIR_NAMES:
        add(f"only colour of the block {n}", True)
    add("between two blocks of the same colour", True)
    add("same place in the first block", True)
    add("same place in the fullest block", True)
    add("same place in the first block is coloured")
    add("same place in the fullest block is coloured")
    blocks = _block_view(g, x.bg)
    rows = []
    for i in range(x.h):
        for j in range(x.w):
            n4 = x.n4(i, j)
            nd = tuple(x.g[i + a][j + b] if 0 <= i + a < x.h and 0 <= j + b < x.w else OUT for a, b in DIAG)
            r8 = x.rays8(i, j)
            between = x.between(i, j)
            rank = x.rank.get((i, j), (None, None))
            v = [g[i][j], g[i][j] == x.bg, *n4, *nd, *r8, *between,
                 x.size.get((i, j), 0), rank[0], rank[1], (i, j) in enc,
                 sum(c not in (OUT, x.bg) for c in n4), sum(c not in (OUT, x.bg) for c in n4 + nd),
                 i in (0, x.h - 1) or j in (0, x.w - 1), i % 2, j % 2,
                 x.nearest_other(i, j), rowc[i], colc[j]]
            v += blocks(i, j)
            rows.append(v)
    return names, colour_names, rows, x.bg


def _block_view(g, bg):
    """For a grid cut by full lines into blocks, what each cell knows of its block and of the blocks around it."""
    from .grid_resize import _split
    sp = _split(g)
    none = [None] * 15
    if not sp:
        return lambda i, j: none
    rs, cs, line = sp

    def where(k, spans):
        return next((n for n, (a, b) in enumerate(spans) if a <= k < b), None)

    only = {}
    count = {}
    for bi, (a, b) in enumerate(rs):
        for bj, (c, d) in enumerate(cs):
            cells = [g[i][j] for i in range(a, b) for j in range(c, d) if g[i][j] not in (bg, line)]
            kinds = set(cells)
            only[bi, bj] = kinds.pop() if len(kinds) == 1 else (None if not cells else "many")
            count[bi, bj] = len(cells)

    first = (0, 0)
    best = max(count.values())
    full = [k for k, v in count.items() if v == best]
    fullest = full[0] if len(full) == 1 and best else None

    def view(i, j):
        bi, bj = where(i, rs), where(j, cs)
        if bi is None or bj is None:
            return [True] + [None] * 14
        around = [only.get((bi - 1, bj)), only.get((bi + 1, bj)), only.get((bi, bj - 1)), only.get((bi, bj + 1))]
        between = None
        for p, q in ((0, 1), (2, 3)):
            k = lambda d: next((only[bi + d * (1 if p == 0 else 0) * t, bj + d * (0 if p == 0 else 1) * t]
                                for t in range(1, 30)
                                if (bi + d * (1 if p == 0 else 0) * t, bj + d * (0 if p == 0 else 1) * t) in only
                                and only[bi + d * (1 if p == 0 else 0) * t, bj + d * (0 if p == 0 else 1) * t]
                                not in (None, "many")), None)
            a, b = k(-1), k(1)
            if a is not None and a == b:
                between = a
        di, dj = i - rs[bi][0], j - cs[bj][0]
        same = []
        for b in (first, fullest):
            if b is None or di >= rs[b[0]][1] - rs[b[0]][0] or dj >= cs[b[1]][1] - cs[b[1]][0]:
                same.append(None)
            else:
                same.append(g[rs[b[0]][0] + di][cs[b[1]][0] + dj])
        return ([False, bi, bj, only[bi, bj], count[bi, bj], (di, dj)] + around + [between] + same
                + [None if c is None else c not in (bg, line) for c in same])

    return view


def _answers(names, colour_names, v, out, bg, out_colours) -> set:
    """Every answer that gives ``out`` for a cell with values ``v``."""
    s = set()
    if out == v[0]:
        s.add(("keep",))
    if out == bg:
        s.add(("background",))
    if out in out_colours:
        s.add(("colour", out))
    for k, n in enumerate(names):
        if n in colour_names and v[k] == out and out != OUT:
            s.add(("feature", k))
    return s


def _value(answer, v, bg):
    if answer[0] == "keep":
        return v[0]
    if answer[0] == "background":
        return bg
    if answer[0] == "colour":
        return answer[1]
    r = v[answer[1]]
    return None if r in (None, OUT, "many") else r


def learn(task: dict) -> Optional[dict]:
    """A tree that explains every example, or None."""
    train = task["train"]
    if not all(shape(p["input"]) == shape(p["output"]) for p in train):
        return None
    out_colours = {c for p in train for r in p["output"] for c in r}
    names, colour_names, cells, outs, bgs = None, None, [], [], []
    for p in train:
        n, cn, rows, bg = features(p["input"])
        names, colour_names = n, cn
        cells += rows
        outs += [c for r in p["output"] for c in r]
        bgs += [bg] * len(rows)
    if all(v[0] == o for v, o in zip(cells, outs)):
        return None  # nothing changes
    return build(names, colour_names, cells, outs, bgs, out_colours)


def build(names, colour_names, cells, outs, bgs, out_colours) -> Optional[dict]:
    """The smallest tree of ``feature == value`` questions, found greedily, whose answers give ``outs`` for
    ``cells``; None when no tree within the limits explains every cell."""
    N = len(cells)
    full = (1 << N) - 1
    # Which cells each answer explains, and which cells each question says yes to.
    ans_bits: dict = {}
    for k, (v, o, bg) in enumerate(zip(cells, outs, bgs)):
        for a in _answers(names, colour_names, v, o, bg, out_colours):
            ans_bits[a] = ans_bits.get(a, 0) | (1 << k)
    q_bits: dict = {}
    for k, v in enumerate(cells):
        for f, val in enumerate(v):
            if val is None:
                continue
            q_bits[(f, val)] = q_bits.get((f, val), 0) | (1 << k)
    q_list = [(q, b) for q, b in q_bits.items() if b != full]

    def best_answer(node):
        n = node.bit_count()
        best, cov = None, -1
        for a, b in ans_bits.items():
            c = (b & node).bit_count()
            if c > cov or (c == cov and _rank(a) < _rank(best)):
                best, cov = a, c
        return best, cov, n

    leaves = [0]

    def grow(node, depth):
        a, cov, n = best_answer(node)
        if cov == n:
            leaves[0] += 1
            return ("leaf", a)
        if depth >= MAX_DEPTH or leaves[0] >= MAX_LEAVES:
            return None
        best, score = None, -1
        for q, b in q_list:
            yes, no = node & b, node & ~b
            if not yes or not no:
                continue
            sy = max((x & yes).bit_count() for x in ans_bits.values())
            sn = max((x & no).bit_count() for x in ans_bits.values())
            if sy + sn > score:
                best, score = (q, yes, no), sy + sn
        if best is None or score <= cov:
            return None
        q, yes, no = best
        t_yes = grow(yes, depth + 1)
        if t_yes is None:
            return None
        t_no = grow(no, depth + 1)
        if t_no is None:
            return None
        return ("ask", q, t_yes, t_no)

    tree = grow(full, 0)
    if tree is None:
        return None
    changed = sum(v[0] != o for v, o in zip(cells, outs))
    if leaves[0] > max(2, changed // 3):
        return None  # a rule hardly smaller than the cells it explains is a list, not a rule
    return {"tree": tree, "names": names, "leaves": leaves[0]}


def _rank(a):
    if a is None:
        return (9,)
    return {"keep": (0,), "background": (1,), "feature": (2,), "colour": (3,)}[a[0]] + tuple(a[1:])


def walk(rule: dict, v: list, bg: int):
    """The colour the tree gives a cell with values ``v`` (None when its answer is a colour the cell lacks)."""
    t = rule["tree"]
    while t[0] == "ask":
        (f, val), yes, no = t[1], t[2], t[3]
        t = yes if v[f] == val else no
    return _value(t[1], v, bg)


def apply(rule: dict, g: Grid) -> Optional[Grid]:
    names, _, rows, bg = features(g)
    h, w = shape(g)
    out = []
    for v in rows:
        c = walk(rule, v, bg)
        if c is None:
            return None
        out.append(c)
    return [out[i * w:(i + 1) * w] for i in range(h)]


def describe(rule: dict) -> str:
    def say(t):
        if t[0] == "leaf":
            a = t[1]
            return {"keep": "keep", "background": "background"}.get(a[0]) or (
                f"colour {a[1]}" if a[0] == "colour" else rule["names"][a[1]])
        (f, val), yes, no = t[1], t[2], t[3]
        return f"if {rule['names'][f]} = {val}: {say(yes)} else {say(no)}"
    return say(rule["tree"])


def solve(task: dict) -> list:
    """``[grid per test input]`` from the tree Genesis built, or [] when it built none that covers every test."""
    rule = learn(task)
    if rule is None:
        return []
    outs = [apply(rule, c["input"]) for c in task["test"]]
    if any(o is None for o in outs):
        return []
    return outs
