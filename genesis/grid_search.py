"""Deeper programs on grids: chains of operations on whole grids and on their objects, searched in C.

``grids.solve`` tries every program of one step, a few of two steps and Genesis's own tools. Tasks that need three
or four steps (crop, then turn, then scale, then recolour...) are out of its reach in Python within the time
allowed. This module hands the search to a C kernel (``_grid_search.c``): a breadth-first search over the states
that chains of operations produce on every example input and test input at once, with states already seen
skipped. The kernel only proposes programs. Each one is run again here, with the same operations written in
Python, and kept only if it reproduces every example (exactly, or after one consistent recolouring), so a
difference between the two versions can lose a program but never give a wrong one.
"""

from __future__ import annotations

import ctypes
import os
import time
from typing import Optional

from . import grids, native

KERNEL_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grid_search.c")
MAXLEN = 6  # as in the kernel
MAX_DEPTH = 3         # exhaustive search first: every chain of up to three steps
MAX_SECONDS = 8.0     # in all, per task
GUIDED_DEPTH = 1000   # then a guided search, as deep as the time left allows
BEAM = 500            # states kept at every depth of the guided search
PATIENCE = 12         # depths without getting closer before the guided search gives up
MAX_STATES = 400_000
ARENA_BYTES = 256 * 2**20

_c: dict = {"tried": False, "fn": None, "failure": None}

SYM_NAMES = ("rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose")
GRAVITY = ("down", "left", "up", "right")
PARTS = ("top", "bottom", "left", "right", "top_left")
TILES = ((1, 2), (2, 1), (2, 2))
SYMMETRIZE = ("h", "v", "both")
EXTRACT = ("unique_shape", "unique_colour", "most_cells", "fewest_cells", "most_colours")
SLIDE = ("down", "up", "left", "right")


def _python_op(op: int, p: int):
    """(name, function) of a kernel operation, written with genesis.grids."""
    g = grids
    if op == 0:
        return SYM_NAMES[p], g.SYMMETRIES[SYM_NAMES[p]]
    if op == 1:
        return "crop", g.crop
    if op == 2:
        return f"gravity:{GRAVITY[p]}", lambda x: g.gravity(x, GRAVITY[p])
    if op == 3:
        return f"only_colour:{p}", lambda x: g.only_colour(x, p, True)
    if op == 4:
        return f"without_colour:{p}", lambda x: g.only_colour(x, p, False)
    if op == 5:
        return f"scale:{p}x{p}", lambda x: g.upscale(x, p, p) if len(x) * p <= 30 and len(x[0]) * p <= 30 else None
    if op == 6:
        return f"part:{PARTS[p]}", lambda x: g.part_of(x, PARTS[p])
    if op == 7:
        return "dedupe", g.dedupe
    if op == 8:
        if p:
            return "mirror_below", lambda x: x + g.SYMMETRIES["flip_v"](x) if len(x) * 2 <= 30 else None
        return "mirror_beside", lambda x: [a + b for a, b in zip(x, g.SYMMETRIES["flip_h"](x))] \
            if len(x[0]) * 2 <= 30 else None
    if op == 9:
        return "keep_largest", g.keep_largest
    if op == 10:
        return "hollow", g.hollow
    if op == 11:
        return f"fill_holes:{p}", lambda x: g.fill_holes(x, p)
    if op == 12:
        return "object:largest:any", lambda x: g.object_box(x, "largest", False)
    if op == 13:
        k, m = TILES[p]
        return f"tile:{k}x{m}", lambda x: g.tile(x, k, m, False) if len(x) * k <= 30 and len(x[0]) * m <= 30 \
            else None
    if op == 14:
        return f"symmetrize:{SYMMETRIZE[p]}", lambda x: g.symmetrize(x, SYMMETRIZE[p])
    from . import grid_objects as o
    if op == 15:
        return f"extract:{EXTRACT[p]}", lambda x: o.extract(x, EXTRACT[p])
    if op == 16:
        return f"slide:{SLIDE[p]}", lambda x: o.slide(x, SLIDE[p])
    if op == 17:
        return f"connect:{8 if p else 4}", lambda x: o.connect(x, bool(p))
    if op == 18:
        return f"symmetric_objects:{SYMMETRIZE[p]}", lambda x: o.symmetric_objects(x, SYMMETRIZE[p])
    if op == 19:
        return f"fill_object_boxes:{8 if p else 4}", lambda x: o.fill_object_boxes(x, None, bool(p))
    raise ValueError(op)


def operations(task: dict) -> list:
    """(op, parameter) pairs for this task: every fixed operation, and the colour ones for its colours."""
    train = task["train"]
    in_colours = sorted({c for p in train for row in p["input"] for c in row})
    out_colours = sorted({c for p in train for row in p["output"] for c in row})
    ops = [(0, k) for k in range(7)] + [(1, 0)] + [(2, k) for k in range(4)]
    ops += [(3, c) for c in in_colours] + [(4, c) for c in in_colours]
    ops += [(5, 2), (5, 3)] + [(6, k) for k in range(5)] + [(7, 0), (8, 0), (8, 1), (9, 0), (10, 0)]
    ops += [(11, c) for c in out_colours] + [(12, 0)] + [(13, k) for k in range(3)] + [(14, k) for k in range(3)]
    ops += [(15, k) for k in range(5)] + [(16, k) for k in range(4)] + [(17, 0), (17, 1)]  # objects
    ops += [(18, k) for k in range(3)] + [(19, 0), (19, 1)]
    return ops


def _setup(lib):
    fn = lib.gs_search
    I, P = ctypes.c_int, ctypes.POINTER
    fn.argtypes = [I, I, ctypes.c_char_p, ctypes.c_char_p, I, P(I), I, ctypes.c_double, ctypes.c_long,
                   ctypes.c_long, I, P(I), P(I), P(I), P(ctypes.c_long)]
    fn.restype = I
    beam = lib.gs_beam
    beam.argtypes = [I, I, ctypes.c_char_p, ctypes.c_char_p, I, P(I), I, I, I, ctypes.c_double, I, P(I), P(I),
                     P(I), P(ctypes.c_long), P(I)]
    beam.restype = I
    return fn, beam


def available() -> bool:
    if not _c["tried"]:
        _c["tried"] = True
        info = native.load(KERNEL_SOURCE, "gn_grid_search", _setup)
        handles = info["handle"] or (None, None)
        _c.update(fn=handles[0], beam=handles[1], failure=info["failure"])
    return _c["fn"] is not None


def _pack(gs: list) -> bytes:
    out = bytearray()
    for g in gs:
        out += bytes([len(g), len(g[0])]) + bytes(c for row in g for c in row)
    return bytes(out)


LAST: dict = {}  # what the last search did: states explored, depth reached, whether the guided search ran


def search(task: dict, max_depth: int = MAX_DEPTH, max_seconds: float = MAX_SECONDS, max_out: int = 8,
           guided_depth: int = GUIDED_DEPTH) -> list:
    """Programs found by the kernel, as lists of (name, function), shortest first: every chain of up to
    ``max_depth`` steps first, then, if none fits, a guided search of up to ``guided_depth`` steps in the time left.
    Empty if the kernel is missing, the task has too many grids, or a grid is larger than 30 x 30."""
    t0 = time.monotonic()
    train, tests = task["train"], task["test"]
    inputs = [p["input"] for p in train] + [c["input"] for c in tests]
    if not available() or len(inputs) > 16 or any(not g or not g[0] or len(g) > 30 or len(g[0]) > 30
                                                   for g in inputs + [p["output"] for p in train]):
        return []
    ops = operations(task)
    flat = (ctypes.c_int * (2 * len(ops)))(*[v for o in ops for v in o])
    found_ops = (ctypes.c_int * (max_out * MAXLEN))()
    found_len = (ctypes.c_int * max_out)()
    found_exact = (ctypes.c_int * max_out)()
    explored = ctypes.c_long()
    n = _c["fn"](len(inputs), len(train), _pack(inputs), _pack([p["output"] for p in train]), len(ops), flat,
                 max_depth, max_seconds, MAX_STATES, ARENA_BYTES, max_out, found_ops, found_len, found_exact,
                 ctypes.byref(explored))
    programs = []
    for k in range(max(n, 0)):
        steps = [ops[found_ops[k * MAXLEN + s]] for s in range(found_len[k])]
        programs.append([_python_op(op, p) for op, p in steps])
    LAST["explored"], LAST["depth"], LAST["guided"] = explored.value, max_depth, False
    if programs or guided_depth <= max_depth:
        return programs
    left = max_seconds - (time.monotonic() - t0)
    if left <= 0.2:
        return programs
    found_ops = (ctypes.c_int * (max_out * guided_depth))()
    reached = ctypes.c_int()
    n = _c["beam"](len(inputs), len(train), _pack(inputs), _pack([p["output"] for p in train]), len(ops), flat,
                   guided_depth, BEAM, PATIENCE, left, max_out, found_ops, found_len, found_exact,
                   ctypes.byref(explored), ctypes.byref(reached))
    LAST["explored"], LAST["depth"], LAST["guided"] = LAST["explored"] + explored.value, reached.value, True
    for k in range(max(n, 0)):
        steps = [ops[found_ops[k * guided_depth + s]] for s in range(found_len[k])]
        programs.append([_python_op(op, p) for op, p in steps])
    return programs


def chain(steps: list):
    """One function for a list of (name, function), first step first."""
    def run(g, fs=[f for _, f in steps]):
        for f in fs:
            if g is None:
                return None
            g = f(g)
        return g
    return run


def label(steps: list) -> str:
    return "deep[" + "∘".join(name for name, _ in reversed(steps)) + "]"
