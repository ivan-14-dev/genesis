"""Abstraction on coloured grids (ARC-style tasks): find a program that maps every example input to its output.

A task gives two to five input/output grid pairs. GENESIS searches, as it does for sequences, a space of programs
composed from a few innate grid operations, keeps only those that reproduce *every* example exactly, prefers the
shortest (Occam), and answers the test input with up to three distinct candidates (the official ARC scoring
allows three attempts). Some operations have parameters fitted on the examples themselves (a colour mapping, a
fill colour, a scale factor); a program is still kept only if it then explains all of them.

The operations are designer-provided and declared in ``OPERATIONS``. They contain no task: what a task means is
found by the search, from its own examples. When no program fits, GENESIS gives no answer rather than a guess.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Callable, Optional

Grid = list  # list of rows of ints 0..9

OPERATIONS = {
    "identity": "the grid unchanged",
    "rotate/flip/transpose": "the seven other symmetries of a rectangle",
    "crop": "the bounding box of everything that is not background",
    "object": "the bounding box of the largest, smallest, or single-coloured odd-one-out object",
    "scale": "each cell becomes a k x k block (or blocks shrink back to cells)",
    "tile": "the grid repeated n x m times, plainly or mirrored",
    "mirror": "the grid joined with its mirror image, beside it or below it",
    "gravity": "every non-background cell falls as far as it can in one direction",
    "fill holes": "background regions enclosed by colour are filled with a colour fitted on the examples",
    "halves": "two halves of the grid (split equally or by a separator line) combined cell by cell with and/or/xor",
    "symmetrize": "the grid made symmetric by copying each colour cell onto its mirror cell",
    "self tile": "each coloured (or each empty) cell becomes a copy of the whole grid",
    "keep largest": "only the largest object stays in place",
    "one colour": "only one colour kept, or one colour removed",
    "hollow": "objects keep only their outline",
    "dedupe": "repeated consecutive rows and columns collapse to one",
    "recolor": "a colour-to-colour mapping fitted on the examples, applied after any of the above",
    "local rules": "each cell's new colour learned from what it sees (see genesis.grid_rules.VIEWS)",
    "objects, lines and patterns": "moves, copies, counts, lines, periodic patterns, blocks and small answers "
                                   "(see genesis.grid_objects.OPERATIONS)",
}
MAX_ATTEMPTS = 3


# ------------------------------------------------------------------ helpers
def shape(g: Grid) -> tuple:
    return (len(g), len(g[0]) if g else 0)


_BG_CACHE: dict = {}  # id(grid) -> (grid, background): the same grid is asked for its background many times


def background(g: Grid) -> int:
    hit = _BG_CACHE.get(id(g))
    if hit is not None and hit[0] is g:
        return hit[1]
    counts = Counter(c for row in g for c in row)
    bg = 0 if counts.get(0, 0) * 3 >= sum(counts.values()) or not counts else counts.most_common(1)[0][0]
    if len(_BG_CACHE) > 4096:
        _BG_CACHE.clear()
    _BG_CACHE[id(g)] = (g, bg)  # keeping the grid itself makes a reused id impossible while the entry lives
    return bg


def _rot(g: Grid) -> Grid:
    return [list(r) for r in zip(*g[::-1])]


SYMMETRIES = {
    "rot90": _rot,
    "rot180": lambda g: [r[::-1] for r in g[::-1]],
    "rot270": lambda g: [list(r) for r in zip(*g)][::-1],
    "flip_h": lambda g: [r[::-1] for r in g],
    "flip_v": lambda g: [list(r) for r in g[::-1]],
    "transpose": lambda g: [list(r) for r in zip(*g)],
    "anti_transpose": lambda g: [list(r)[::-1] for r in zip(*g)][::-1],
}


def crop(g: Grid, bg: Optional[int] = None) -> Optional[Grid]:
    bg = background(g) if bg is None else bg
    cells = [(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c != bg]
    if not cells:
        return None
    i0, i1 = min(i for i, _ in cells), max(i for i, _ in cells)
    j0, j1 = min(j for _, j in cells), max(j for _, j in cells)
    return [row[j0:j1 + 1] for row in g[i0:i1 + 1]]


def objects(g: Grid, bg: int, diagonal: bool = True, by_colour: bool = False) -> list:
    """Connected components of non-background cells, as lists of (i, j)."""
    h, w = shape(g)
    seen, out = set(), []
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diagonal else [])
    for i in range(h):
        for j in range(w):
            if g[i][j] == bg or (i, j) in seen:
                continue
            comp, todo = [], [(i, j)]
            seen.add((i, j))
            while todo:
                a, b = todo.pop()
                comp.append((a, b))
                for da, db in steps:
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and (x, y) not in seen and g[x][y] != bg \
                            and (not by_colour or g[x][y] == g[i][j]):
                        seen.add((x, y))
                        todo.append((x, y))
            out.append(comp)
    return out


def _box(g: Grid, comp: list) -> Grid:
    i0, i1 = min(i for i, _ in comp), max(i for i, _ in comp)
    j0, j1 = min(j for _, j in comp), max(j for _, j in comp)
    return [row[j0:j1 + 1] for row in g[i0:i1 + 1]]


def object_box(g: Grid, which: str, by_colour: bool) -> Optional[Grid]:
    bg = background(g)
    comps = objects(g, bg, True, by_colour)
    if not comps:
        return None
    if which == "largest":
        sizes = sorted(len(c) for c in comps)
        if len(sizes) > 1 and sizes[-1] == sizes[-2]:
            return None
        return _box(g, max(comps, key=len))
    if which == "smallest":
        sizes = sorted(len(c) for c in comps)
        if len(sizes) > 1 and sizes[0] == sizes[1]:
            return None
        return _box(g, min(comps, key=len))
    if which == "odd_colour":  # the only object whose colour appears in no other object
        colours = [Counter(g[i][j] for i, j in c).most_common(1)[0][0] for c in comps]
        counts = Counter(colours)
        odd = [c for c, col in zip(comps, colours) if counts[col] == 1]
        return _box(g, odd[0]) if len(odd) == 1 and len(comps) > 1 else None
    return None


def upscale(g: Grid, k: int, l: int) -> Grid:
    return [[c for c in row for _ in range(l)] for row in g for _ in range(k)]


def downscale(g: Grid, k: int, l: int) -> Optional[Grid]:
    h, w = shape(g)
    if h % k or w % l:
        return None
    out = []
    for i in range(0, h, k):
        row = []
        for j in range(0, w, l):
            block = {g[a][b] for a in range(i, i + k) for b in range(j, j + l)}
            if len(block) != 1:
                return None
            row.append(block.pop())
        out.append(row)
    return out


def tile(g: Grid, n: int, m: int, mirrored: bool) -> Grid:
    rows = []
    for a in range(n):
        band = []
        for b in range(m):
            t = g
            if mirrored and b % 2:
                t = SYMMETRIES["flip_h"](t)
            if mirrored and a % 2:
                t = SYMMETRIES["flip_v"](t)
            band.append(t)
        for r in range(len(g)):
            rows.append([c for t in band for c in t[r]])
    return rows


def gravity(g: Grid, direction: str) -> Grid:
    bg = background(g)
    turn = {"down": 0, "left": 1, "up": 2, "right": 3}[direction]
    t = g
    for _ in range(turn):
        t = _rot(t)
    h, w = shape(t)
    cols = []
    for j in range(w):
        col = [t[i][j] for i in range(h) if t[i][j] != bg]
        cols.append([bg] * (h - len(col)) + col)
    t = [[cols[j][i] for j in range(w)] for i in range(h)]
    for _ in range((4 - turn) % 4):
        t = _rot(t)
    return t


def fill_holes(g: Grid, colour: int) -> Grid:
    """Background cells that cannot reach the border through background become ``colour``."""
    bg = background(g)
    h, w = shape(g)
    out = [list(r) for r in g]
    reach = set()
    todo = [(i, j) for i in range(h) for j in range(w) if (i in (0, h - 1) or j in (0, w - 1)) and g[i][j] == bg]
    reach.update(todo)
    while todo:
        a, b = todo.pop()
        for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= x < h and 0 <= y < w and g[x][y] == bg and (x, y) not in reach:
                reach.add((x, y))
                todo.append((x, y))
    for i in range(h):
        for j in range(w):
            if g[i][j] == bg and (i, j) not in reach:
                out[i][j] = colour
    return out


def halves(g: Grid) -> list:
    """Ways to cut the grid in two equal parts: (top, bottom) or (left, right), with or without a separator."""
    h, w = shape(g)
    out = []
    for sep in (0, 1):
        if (h - sep) % 2 == 0 and h > sep:
            k = (h - sep) // 2
            if not sep or len(set(g[k])) == 1:
                out.append((g[:k], g[k + sep:]))
        if (w - sep) % 2 == 0 and w > sep:
            k = (w - sep) // 2
            if not sep or len({row[k] for row in g}) == 1:
                out.append(([r[:k] for r in g], [r[k + sep:] for r in g]))
    return out


def combine(a: Grid, b: Grid, op: str, colour: int, bg: int = 0) -> Grid:
    fn = {"and": lambda x, y: x and y, "or": lambda x, y: x or y, "xor": lambda x, y: x != y,
          "nor": lambda x, y: not (x or y), "left_only": lambda x, y: x and not y}[op]
    return [[colour if fn(p != bg, q != bg) else bg for p, q in zip(ra, rb)] for ra, rb in zip(a, b)]


def symmetrize(g: Grid, mode: str) -> Grid:
    bg = background(g)
    out = [list(r) for r in g]
    h, w = shape(g)
    for i in range(h):
        for j in range(w):
            if out[i][j] != bg:
                continue
            for x, y in ((i, w - 1 - j), (h - 1 - i, j), (h - 1 - i, w - 1 - j)) if mode == "both" else \
                    (((i, w - 1 - j),) if mode == "h" else ((h - 1 - i, j),)):
                if g[x][y] != bg:
                    out[i][j] = g[x][y]
                    break
    return out


def self_tile(g: Grid, inverse: bool, zero: bool = False) -> Grid:
    """Each cell becomes a copy of the whole grid if it is coloured (or if it is background, ``inverse``). With
    ``zero``, black is the background even where another colour covers more cells."""
    bg = 0 if zero else background(g)
    h, w = shape(g)
    blank = [[bg] * w for _ in range(h)]
    rows = []
    for i in range(h):
        for r in range(h):
            row = []
            for j in range(w):
                on = (g[i][j] != bg) != inverse
                row += (g[r] if on else blank[r])
            rows.append(row)
    return rows


def keep_largest(g: Grid) -> Optional[Grid]:
    """Only the largest object stays, in place; the rest becomes background."""
    bg = background(g)
    comps = objects(g, bg, True, False)
    if len(comps) < 2:
        return None
    keep = set(max(comps, key=len))
    return [[c if (i, j) in keep else bg for j, c in enumerate(row)] for i, row in enumerate(g)]


def only_colour(g: Grid, colour: int, keep: bool) -> Grid:
    bg = background(g)
    return [[c if (c == colour) == keep else bg for c in row] for row in g]


def hollow(g: Grid) -> Grid:
    """Cells whose four neighbours all share their colour become background: objects keep their outline."""
    bg = background(g)
    h, w = shape(g)
    out = [list(r) for r in g]
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            c = g[i][j]
            if c != bg and g[i - 1][j] == g[i + 1][j] == g[i][j - 1] == g[i][j + 1] == c:
                out[i][j] = bg
    return out


def part_of(g: Grid, part: str) -> Optional[Grid]:
    """A half or the top-left quarter of the grid (the middle row or column goes with the first half)."""
    h, w = shape(g)
    hh, hw = (h + 1) // 2, (w + 1) // 2
    if part == "top":
        return g[:hh] if h > 1 else None
    if part == "bottom":
        return g[h - hh:] if h > 1 else None
    if part == "left":
        return [r[:hw] for r in g] if w > 1 else None
    if part == "right":
        return [r[w - hw:] for r in g] if w > 1 else None
    return [r[:hw] for r in g[:hh]] if h > 1 and w > 1 else None


def dedupe(g: Grid) -> Grid:
    """Consecutive repeated rows, then columns, collapse to one."""
    rows = [r for k, r in enumerate(g) if k == 0 or r != g[k - 1]]
    cols = list(zip(*rows))
    cols = [c for k, c in enumerate(cols) if k == 0 or c != cols[k - 1]]
    return [list(r) for r in zip(*cols)]


# ------------------------------------------------------------------ the search
def _candidates(task: dict, compose: bool = True) -> list:
    """(name, size, function) for every parameter-free or shape-derived program of size 1, then size 2."""
    train = task["train"]
    ratios = {(len(p["output"]) / len(p["input"]), len(p["output"][0]) / len(p["input"][0])) for p in train}
    base: list = [("identity", 1, lambda g: g)]
    base += [(n, 1, f) for n, f in SYMMETRIES.items()]
    base.append(("crop", 1, crop))
    for which, by_colour in itertools.product(("largest", "smallest", "odd_colour"), (False, True)):
        base.append((f"object:{which}:{'colour' if by_colour else 'any'}", 1,
                     lambda g, w=which, c=by_colour: object_box(g, w, c)))
    if len(ratios) == 1:
        (rh, rw), = ratios
        if rh >= 1 and rw >= 1 and rh == int(rh) and rw == int(rw) and (rh, rw) != (1, 1):
            k, l = int(rh), int(rw)
            base.append((f"scale:{k}x{l}", 1, lambda g, k=k, l=l: upscale(g, k, l)))
            for mirrored in (False, True):
                base.append((f"tile:{k}x{l}:{'mirror' if mirrored else 'plain'}", 1,
                             lambda g, k=k, l=l, m=mirrored: tile(g, k, l, m)))
            if (k, l) in ((1, 2), (2, 1)):
                for name, f in SYMMETRIES.items():
                    if k == 1:
                        base.append((f"mirror_beside:{name}", 1, lambda g, f=f: [a + b for a, b in zip(g, f(g))]))
                    else:
                        base.append((f"mirror_below:{name}", 1, lambda g, f=f: g + f(g)))
        if 0 < rh < 1 and 0 < rw < 1 and (1 / rh) == int(1 / rh) and (1 / rw) == int(1 / rw):
            k, l = int(round(1 / rh)), int(round(1 / rw))
            base.append((f"downscale:{k}x{l}", 1, lambda g, k=k, l=l: downscale(g, k, l)))
    for d in ("down", "up", "left", "right"):
        base.append((f"gravity:{d}", 1, lambda g, d=d: gravity(g, d)))
    if len(ratios) == 1 and all(shape(p["output"]) == (len(p["input"]) ** 2, len(p["input"][0]) ** 2)
                                for p in train):
        base.append(("self_tile", 1, lambda g: self_tile(g, False)))
        base.append(("self_tile:inverse", 1, lambda g: self_tile(g, True)))
        base.append(("self_tile:zero", 1, lambda g: self_tile(g, False, True)))
    base.append(("keep_largest", 1, keep_largest))
    base.append(("hollow", 1, hollow))
    base.append(("dedupe", 1, dedupe))
    for part in ("top", "bottom", "left", "right", "top_left"):
        base.append((f"part:{part}", 1, lambda g, p=part: part_of(g, p)))
    in_colours = sorted({c for p in train for row in p["input"] for c in row})
    for c in in_colours:
        base.append((f"only_colour:{c}", 1, lambda g, c=c: only_colour(g, c, True)))
        base.append((f"without_colour:{c}", 1, lambda g, c=c: only_colour(g, c, False)))
    for mode in ("h", "v", "both"):
        base.append((f"symmetrize:{mode}", 1, lambda g, m=mode: symmetrize(g, m)))
    # fitted parameters: the fill colour and the halves' colour come from the first example's output
    out_colours = sorted({c for p in train for row in p["output"] for c in row})
    for c in out_colours:
        base.append((f"fill_holes:{c}", 1, lambda g, c=c: fill_holes(g, c)))
        for op in ("and", "or", "xor", "nor", "left_only"):
            for k in range(4):
                base.append((f"halves:{k}:{op}:{c}", 1,
                             lambda g, k=k, op=op, c=c: (lambda hs: combine(hs[k][0], hs[k][1], op, c)
                                                         if len(hs) > k else None)(halves(g))))
    # Size 2: an operation applied after one that selects or cleans (a crop, an object, one colour).
    first = [(n, f) for n, _, f in base
             if n.startswith(("crop", "object:", "keep_largest", "dedupe", "only_colour:", "without_colour:"))
             or n in SYMMETRIES]
    second = [(f"{n2}∘{n1}", 2, lambda g, f1=f1, f2=f2: (lambda x: f2(x) if x is not None else None)(f1(g)))
              for n1, f1 in first for n2, _, f2 in base if n2 != "identity" and n2 != n1]
    from . import grid_objects  # objects moved, copied, counted or picked as a whole: innate, size 1
    if not compose:
        return base + grid_objects.candidates(task)
    return base + grid_objects.candidates(task) + second


def _fits(f: Callable, pairs: list) -> Optional[tuple]:
    """(True, None) if a program reproduces every example, (False, mapping) if it does after a recolouring."""
    outs = [_apply(f, p["input"]) for p in pairs]
    if all(o is not None and o == p["output"] for o, p in zip(outs, pairs)):
        return True, None
    mapping = _fit_recolor(list(zip(outs, [p["output"] for p in pairs])))
    if mapping and any(a != b for a, b in mapping.items()):
        return False, mapping
    return None


def _with_tools(task: dict, tools: list) -> list:
    """Programs that use one of Genesis's own tools (see ``genesis.grid_tools``): the tool alone, the tool then one
    step fitted on what the tool produced, or one step then the tool. Tried only when nothing in one step fits."""
    from . import grid_tools
    train = task["train"]
    single = _candidates(task, compose=False)
    by_name = {n: f for n, _, f in single}
    if any(not all(step in by_name for step in chain) for chain in tools):  # steps that came from the C search
        from . import grid_search
        for op, p in grid_search.operations(task):
            name, f = grid_search._python_op(op, p)
            by_name.setdefault(name, f)
    found = []
    firsts = []  # each first step's results on the examples, computed once for every tool
    if tools:
        for n1, _, f1 in single:
            if n1 != "identity":
                outs1 = [_apply(f1, p["input"]) for p in train]
                if all(o is not None for o in outs1):
                    firsts.append((n1, f1, outs1))
    for chain in tools:
        tool = grid_tools.build(chain, by_name)
        if tool is None:
            continue
        label = "tool[" + "∘".join(reversed(chain)) + "]"
        fit = _fits(tool, train)
        if fit:
            found.append((2 if fit[0] else 3, label if fit[0] else f"recolor∘{label}", tool, fit[1]))
            continue
        outs = [_apply(tool, p["input"]) for p in train]
        if all(o is not None for o in outs):
            inter = {"train": [{"input": o, "output": p["output"]} for o, p in zip(outs, train)]}
            for n2, _, f2 in _candidates(inter, compose=False):
                fit = _fits(f2, inter["train"]) if n2 != "identity" else None
                if fit:
                    g = (lambda x, t=tool, f2=f2: (lambda y: f2(y) if y is not None else None)(_apply(t, x)))
                    found.append((3 if fit[0] else 4, f"{n2}∘{label}" if fit[0] else f"recolor∘{n2}∘{label}", g,
                                  fit[1]))
        for n1, f1, outs1 in firsts:
            produced = [_apply(tool, o) for o in outs1]
            pairs = list(zip(produced, [p["output"] for p in train]))
            if all(a is not None and a == b for a, b in pairs):
                exact, mapping = True, None
            else:
                mapping = _fit_recolor(pairs)
                if not mapping or all(a == b for a, b in mapping.items()):
                    continue
                exact = False
            g = (lambda x, t=tool, f1=f1: (lambda y: t(y) if y is not None else None)(_apply(f1, x)))
            found.append((3 if exact else 4, f"{label}∘{n1}" if exact else f"recolor∘{label}∘{n1}", g, mapping))
    return found


def _apply(f: Callable, g: Grid) -> Optional[Grid]:
    try:
        out = f(g)
    except (IndexError, ValueError, ZeroDivisionError, KeyError):
        return None
    if not out or not out[0] or any(len(r) != len(out[0]) for r in out) or len(out) > 30 or len(out[0]) > 30:
        return None
    return out


def _fit_recolor(pairs: list) -> Optional[dict]:
    """A colour-to-colour mapping consistent with every (produced, expected) pair of equal shape, or None."""
    mapping: dict = {}
    for got, want in pairs:
        if got is None or shape(got) != shape(want):
            return None
        for rg, rw in zip(got, want):
            for a, b in zip(rg, rw):
                if mapping.setdefault(a, b) != b:
                    return None
    return mapping


def _distinct_answers(task: dict, found: list, rules: list) -> set:
    """The distinct answers to the first test input that the programs and rules found so far give."""
    if not task["test"]:
        return set()
    case = task["test"][0]
    outs = set()
    for size, name, f, mapping in found:
        out = _apply(f, case["input"])
        if out is None:
            continue
        if mapping is not None:
            if any(c not in mapping for row in out for c in row):
                continue
            out = [[mapping[c] for c in row] for row in out]
        outs.add(str(out))
    for name, grids_out in rules:
        outs.add(str(grids_out[0]))
    return outs


def solve(task: dict, max_attempts: int = MAX_ATTEMPTS, tools: Optional[list] = None) -> list:
    """Up to ``max_attempts`` distinct answers for each test input: ``[[grid, ...] per test input]``, each from a
    program that reproduces every example; shortest programs first. Also returns nothing for an input when no
    program fits."""
    train = task["train"]
    found = []
    for name, size, f in _candidates(task):
        outs = [_apply(f, p["input"]) for p in train]
        if all(o is not None and o == p["output"] for o, p in zip(outs, train)):
            found.append((size, name, f, None))
            continue
        mapping = _fit_recolor(list(zip(outs, [p["output"] for p in train])))
        if mapping and any(a != b for a, b in mapping.items()):
            found.append((size + 1, f"recolor∘{name}", f, mapping))
    from . import grid_rules, grid_tools
    rules = grid_rules.solve(task, max_attempts)
    found.sort(key=lambda t: (t[0], t[1]))
    # When the programs and rules found so far give fewer distinct answers than the attempts allowed, Genesis's own
    # tools, then chains searched in C, are tried too: their programs rank after the programs and rules already found.
    later = []
    if len(_distinct_answers(task, found, rules)) < max_attempts:
        later = _with_tools(task, grid_tools.load() if tools is None else tools)
        later.sort(key=lambda t: (t[0], t[1]))
    if len(_distinct_answers(task, found + later, rules)) < max_attempts:
        from . import grid_search
        extra = []
        for steps in grid_search.search(task):
            f = grid_search.chain(steps)
            fit = _fits(f, train)
            if fit:
                name = grid_search.label(steps)
                extra.append((len(steps) + (0 if fit[0] else 1), name if fit[0] else f"recolor∘{name}", f, fit[1]))
        extra.sort(key=lambda t: (t[0], t[1]))
        later += extra
    if len(_distinct_answers(task, found + later, rules)) < max_attempts:
        from . import grid_tree  # a rule Genesis builds itself: a small tree of questions about each cell
        built = grid_tree.solve(task)
        if built:
            rules = rules + [("built rule", built)]
        else:
            from . import grid_resize  # the answer has another size: a rule built over where each cell comes from
            built = grid_resize.solve(task)
            if built:
                rules = rules + [("built rule, new size", built)]
    learned = []
    if len(_distinct_answers(task, found + later, rules)) < max_attempts:
        from . import grid_learner  # last: a network trained on this task's examples alone
        learned = grid_learner.solve(task)
    answers = []
    for t_index, case in enumerate(task["test"]):
        seen, outs = [], []
        for size, name, f, mapping in found:
            out = _apply(f, case["input"])
            if out is None:
                continue
            if mapping is not None:
                if any(c not in mapping for row in out for c in row):
                    continue
                out = [[mapping[c] for c in row] for row in out]
            if out not in seen:
                seen.append(out)
                outs.append({"grid": out, "program": name})
            if len(outs) >= max_attempts:
                break
        for name, grids_out in rules:  # local rules after the programs: they are larger hypotheses
            out = grids_out[t_index]
            if len(outs) < max_attempts and out not in seen:
                seen.append(out)
                outs.append({"grid": out, "program": f"rule:{name}"})
        for size, name, f, mapping in later:  # then tools and chains searched in C, for the attempts left
            if len(outs) >= max_attempts:
                break
            out = _apply(f, case["input"])
            if out is None:
                continue
            if mapping is not None:
                if any(c not in mapping for row in out for c in row):
                    continue
                out = [[mapping[c] for c in row] for row in out]
            if out not in seen:
                seen.append(out)
                outs.append({"grid": out, "program": name})
        if learned and len(outs) < max_attempts and learned[t_index] not in seen:
            seen.append(learned[t_index])
            outs.append({"grid": learned[t_index], "program": "learned:network"})
        answers.append(outs)
    return answers
