"""Genesis builds its own rule for grid tasks whose answer has another size than the question.

The rules of ``grid_tree`` explain a cell from the cell at the same place. When the answer is larger, smaller, or one
part of the question, Genesis first finds where each answer cell comes from, then builds the same kind of small tree
of questions over what it sees there:

- **parts**: the question is cut into equal parts, side by side or one above the other, with or without a line
  between them, and the answer has the size of one part; each answer cell sees the cell at its place in every part
  (so Genesis can learn "red where both halves are coloured");
- **larger**: the answer is the question scaled up or repeated; each answer cell sees the question cell it grows
  from, the cell it repeats, its mirror images, and the question cell that names its block;
- **smaller**: each answer cell stands for a block of the question and sees what the block holds.

Each way is kept only when every example has the size it says, and the tree explains every cell of every example.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from . import grid_tree
from .grids import Grid, background, shape

OUT = -1


def _at(g, i, j):
    return g[i][j] if 0 <= i < len(g) and 0 <= j < len(g[0]) else OUT


# ------------------------------------------------------------------ the ways an answer cell can come from the question
def _parts_way(axis: int, k: int, sep: int):
    def size(h, w):
        n = w if axis else h
        if (n - (k - 1) * sep) % k:
            return None
        part = (n - (k - 1) * sep) // k
        if part < 1:
            return None
        return (h, part) if axis else (part, w)

    def cells(g, H, W):
        bg = background(g)
        names = [f"part {p + 1}" for p in range(k)] + [f"part {p + 1} is coloured" for p in range(k)] + [
            "coloured parts", "colours of the parts agree"]
        rows = []
        for I in range(H):
            for J in range(W):
                vals = [(_at(g, I, J + p * (W + sep)) if axis else _at(g, I + p * (H + sep), J)) for p in range(k)]
                col = [c != bg for c in vals]
                non = {c for c in vals if c != bg}
                rows.append(vals + col + [sum(col), len(non) <= 1])
        return names, names[:k], rows, bg

    return f"{k} parts {'side by side' if axis else 'one above the other'}" + (" with a line" if sep else ""), size, cells


def _larger_way(a: int, b: int):
    def size(h, w):
        return h * a, w * b

    def cells(g, H, W):
        h, w = shape(g)
        bg = background(g)
        names = ["grows from", "repeats", "repeats mirrored left-right", "repeats mirrored up-down",
                 "repeats turned half round", "names its block", "grows from is coloured", "repeats is coloured",
                 "names its block is coloured", "row in its block", "column in its block", "block row",
                 "block column", "repeat row", "repeat column"]
        colour = names[:6]
        rows = []
        for I in range(H):
            for J in range(W):
                gi, gj = I // a, J // b
                ti, tj = I % h, J % w
                bi, bj = I // h, J // w
                grow, rep = g[gi][gj], g[ti][tj]
                block = _at(g, bi, bj)
                rows.append([grow, rep, g[ti][w - 1 - tj], g[h - 1 - ti][tj], g[h - 1 - ti][w - 1 - tj], block,
                             grow != bg, rep != bg, block not in (bg, OUT), I % a, J % b, bi, bj,
                             bi % 2, bj % 2])
        return names, colour, rows, bg

    return f"larger by {a} x {b}", size, cells


def _smaller_way(a: int, b: int):
    def size(h, w):
        if h % a or w % b:
            return None
        return h // a, w // b

    def cells(g, H, W):
        bg = background(g)
        names = ["only colour of its block", "most common colour of its block", "first cell of its block",
                 "coloured cells in its block", "block is coloured", "block is full"]
        colour = names[:3]
        rows = []
        for I in range(H):
            for J in range(W):
                block = [g[I * a + x][J * b + y] for x in range(a) for y in range(b)]
                non = [c for c in block if c != bg]
                kinds = set(non)
                common = Counter(non).most_common()
                most = common[0][0] if common and (len(common) == 1 or common[0][1] > common[1][1]) else None
                rows.append([kinds.pop() if len(kinds) == 1 else None, most, block[0], len(non), bool(non),
                             len(non) == len(block)])
        return names, colour, rows, bg

    return f"smaller by {a} x {b}", size, cells


def _split(g):
    """The blocks of a grid cut by full lines of one colour: (row spans, column spans, line colour) or None."""
    h, w = shape(g)
    bg = background(g)
    rows = [i for i in range(h) if len(set(g[i])) == 1 and g[i][0] != bg]
    cols = [j for j in range(w) if len({g[i][j] for i in range(h)}) == 1 and g[0][j] != bg]
    if not rows and not cols:
        return None

    def spans(cuts, n):
        out, start = [], 0
        for c in cuts + [n]:
            if c > start:
                out.append((start, c))
            start = c + 1
        return out

    rs, cs = spans(rows, h), spans(cols, w)
    if len(rs) * len(cs) < 2:
        return None
    line = g[rows[0]][0] if rows else g[0][cols[0]]
    return rs, cs, line


def _blocks_way():
    """One answer cell for each block of a grid cut by lines: each cell sees what its block holds."""
    def size(h, w, g=None):
        return None

    def cells(g, H, W):
        rs, cs, line = _split(g)
        bg = background(g)
        names = ["only colour of its block", "most common colour of its block", "coloured cells in its block",
                 "block is coloured", "block is full", "block holds the rarest colour", "block row", "block column"]
        colour = names[:2]
        counts = Counter(c for r in g for c in r if c not in (bg, line))
        rare = min(counts, key=counts.get) if counts and list(counts.values()).count(min(counts.values())) == 1 else None
        rows = []
        for a, b in rs:
            for c, d in cs:
                block = [g[i][j] for i in range(a, b) for j in range(c, d)]
                non = [x for x in block if x not in (bg, line)]
                kinds = set(non)
                common = Counter(non).most_common()
                most = common[0][0] if common and (len(common) == 1 or common[0][1] > common[1][1]) else None
                rows.append([kinds.pop() if len(kinds) == 1 else None, most, len(non), bool(non),
                             len(non) == len(block), rare in non, len(rows) // len(cs), len(rows) % len(cs)])
        return names, colour, rows, bg

    return "one cell for each block between the lines", size, cells


def _block_parts_way():
    """The answer has the size of one block of a grid cut by lines: each cell sees its place in every block."""
    def size(h, w, g=None):
        return None

    def cells(g, H, W):
        rs, cs, line = _split(g)
        bg = background(g)
        blocks = [(a, c) for a, b in rs for c, d in cs if b - a == H and d - c == W]
        names = [f"block {k + 1}" for k in range(9)] + ["coloured blocks", "only colour in the blocks",
                                                        "most common colour in the blocks", "rarest colour in the blocks"]
        colour = names[:9] + names[10:]
        rows = []
        for I in range(H):
            for J in range(W):
                vals = [g[a + I][c + J] for a, c in blocks[:9]] + [None] * (9 - min(9, len(blocks)))
                non = [x for x in vals if x not in (None, bg, line)]
                common = Counter(non).most_common()
                most = common[0][0] if common and (len(common) == 1 or common[0][1] > common[1][1]) else None
                rare = common[-1][0] if common and (len(common) == 1 or common[-1][1] < common[-2][1]) else None
                kinds = set(non)
                rows.append(vals + [len(non), kinds.pop() if len(kinds) == 1 else None, most, rare])
        return names, colour, rows, bg

    return "the size of one block between the lines", size, cells


def _ways(task: dict) -> list:
    pairs = [(shape(p["input"]), shape(p["output"])) for p in task["train"]]
    if all(i == o for i, o in pairs):
        return []
    ways = []
    for axis in (1, 0):
        for k in (2, 3, 4):
            for sep in (1, 0):
                ways.append(_parts_way(axis, k, sep))
    ratios = {(H // h, W // w) if H % h == 0 and W % w == 0 else None for (h, w), (H, W) in pairs}
    if len(ratios) == 1 and None not in ratios and ratios != {(1, 1)}:
        ways.append(_larger_way(*ratios.pop()))
    ratios = {(h // H, w // W) if h % H == 0 and w % W == 0 else None for (h, w), (H, W) in pairs}
    if len(ratios) == 1 and None not in ratios and ratios != {(1, 1)}:
        ways.append(_smaller_way(*ratios.pop()))
    return ways


def learn(task: dict) -> Optional[dict]:
    out_colours = {c for p in task["train"] for r in p["output"] for c in r}
    for name, size, cells in _ways(task) + _block_ways(task):
        if any(_size(name, size, p["input"]) != shape(p["output"]) for p in task["train"]):
            continue
        names = colour_names = None
        rows, outs, bgs = [], [], []
        for p in task["train"]:
            H, W = shape(p["output"])
            names, colour_names, r, bg = cells(p["input"], H, W)
            rows += r
            outs += [c for row in p["output"] for c in row]
            bgs += [bg] * len(r)
        rule = grid_tree.build(names, colour_names, rows, outs, bgs, out_colours)
        if rule is None:
            continue
        rule.update(way=name, size=size, cells=cells)
        outs_test = [apply(rule, c["input"]) for c in task["test"]]
        if all(o is not None for o in outs_test):
            rule["test"] = outs_test
            return rule
    return None


def _size(name, size, g):
    """The answer size a way gives for ``g`` (block ways read it from the lines of ``g``)."""
    if name.startswith("one cell for each block"):
        sp = _split(g)
        return (len(sp[0]), len(sp[1])) if sp else None
    if name.startswith("the size of one block"):
        sp = _split(g)
        if not sp:
            return None
        sizes = Counter((b - a, d - c) for a, b in sp[0] for c, d in sp[1])
        (hw, n), = sizes.most_common(1)
        return hw if n >= 2 else None
    return size(*shape(g))


def _block_ways(task: dict) -> list:
    if not all(_split(p["input"]) for p in task["train"]) or not all(_split(c["input"]) for c in task["test"]):
        return []
    if all(shape(p["input"]) == shape(p["output"]) for p in task["train"]):
        return []
    return [_blocks_way(), _block_parts_way()]


def apply(rule: dict, g: Grid) -> Optional[Grid]:
    s = _size(rule["way"], rule["size"], g)
    if s is None:
        return None
    H, W = s
    _, _, rows, bg = rule["cells"](g, H, W)
    out = []
    for v in rows:
        c = grid_tree.walk(rule, v, bg)
        if c is None:
            return None
        out.append(c)
    return [out[i * W:(i + 1) * W] for i in range(H)]


def describe(rule: dict) -> str:
    return f"{rule['way']}: " + grid_tree.describe(rule)


def solve(task: dict) -> list:
    """``[grid per test input]`` from the rule Genesis built, or []."""
    rule = learn(task)
    return rule["test"] if rule else []
