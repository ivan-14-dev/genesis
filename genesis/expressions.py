"""Symbolic expressions built from innate primitives, and their enumeration.

An expression is a candidate *model* of how one observed variable depends on
others. The agent never receives expressions from outside: it constructs them
by composing innate primitives and keeps the ones the data supports.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from . import rs
from .innate import ARITHMETIC_PRIMITIVES

# Beliefs (prediction, scoring, replay) use exact integers: a validated x*2 stays right past 10^18. The search
# kernels keep the bounded innate semantics (|v| <= VALUE_LIMIT, as in the C kernel). Exact values are capped
# in length so a rule applied to its own output (x*x, rollouts) cannot blow up memory.
EXACT_BITS = 4096


def _exact(op: str, a: int, b: int) -> Optional[int]:
    if op == "mod":
        return a % b if b > 0 else None
    if op == "mul":
        if a.bit_length() + b.bit_length() > EXACT_BITS + 1:
            return None
        v = a * b
    else:
        v = a + b if op == "add" else a - b
    return v if v.bit_length() <= EXACT_BITS else None


@dataclass(frozen=True, slots=True)
class Expr:
    op: str  # "var" | "const" | primitive name | "if_eq"
    args: tuple = ()
    value: object = None
    size: int = 1
    # Compiled form for the optional Rust kernels (genesis.rs), filled on first use; not part of the value.
    native: object = field(default=None, compare=False, hash=False, repr=False)
    # str(self), computed once (rules are keyed by their text in pools, dedupe sets and memory).
    text: object = field(default=None, compare=False, hash=False, repr=False)

    def evaluate(self, env: dict, exact: bool = False) -> Optional[int]:
        """Bounded innate arithmetic by default (search semantics); ``exact=True`` for beliefs."""
        if self.op == "var":
            return env.get(self.value)
        if self.op == "const":
            return self.value
        if self.op == "if_eq":
            q, c, e1, e2 = self.args
            qv = q.evaluate(env, exact)
            if qv is None:
                return None
            return e1.evaluate(env, exact) if qv == c.value else e2.evaluate(env, exact)
        a = self.args[0].evaluate(env, exact)
        b = self.args[1].evaluate(env, exact)
        if a is None or b is None:
            return None
        if exact:
            return _exact(self.op, a, b)
        return ARITHMETIC_PRIMITIVES[self.op].fn(a, b)

    def __str__(self) -> str:
        text = self.text
        if text is None:
            if self.op == "var" or self.op == "const":
                text = str(self.value)
            elif self.op == "if_eq":
                q, c, e1, e2 = self.args
                text = f"if {q} == {c} then {e1} else {e2}"
            else:
                text = f"({self.args[0]} {ARITHMETIC_PRIMITIVES[self.op].symbol} {self.args[1]})"
            object.__setattr__(self, "text", text)
        return text

    def shape(self) -> str:
        """Structure with variables/constants abstracted (used by procedural memory)."""
        if self.op == "var":
            return "V"
        if self.op == "const":
            return "C"
        return f"{self.op}({','.join(a.shape() for a in self.args)})"

    def variables(self) -> set:
        if self.op == "var":
            return {self.value}
        out: set = set()
        for a in self.args:
            out |= a.variables()
        return out

    def condition_variable(self) -> Optional[str]:
        return self.args[0].value if self.op == "if_eq" else None

    def to_json(self):
        if self.op in ("var", "const"):
            return [self.op, self.value]
        return [self.op, [a.to_json() for a in self.args]]

    @staticmethod
    def from_json(obj) -> "Expr":
        op, payload = obj
        if op == "var":
            return var(payload)
        if op == "const":
            return const(payload)
        return app(op, *[Expr.from_json(a) for a in payload])


def var(name: str) -> Expr:
    return Expr("var", (), name, 1)


def const(c: int) -> Expr:
    return Expr("const", (), c, 1)


def app(op: str, *args: Expr) -> Expr:
    size = 1
    for a in args:
        size += a.size
    return Expr(op, args, None, size)


def if_eq(q: str, c: int, e1: Expr, e2: Expr) -> Expr:
    return app("if_eq", var(q), const(c), e1, e2)


def parse_shape(shape: str):
    """Parse a procedural-memory shape such as ``add(mul(V,V),C)`` into a nested tuple."""
    pos = 0

    def node():
        nonlocal pos
        if shape[pos] in "VC":
            pos += 1
            return shape[pos - 1]
        j = shape.index("(", pos)
        op = shape[pos:j]
        pos = j + 1
        args = [node()]
        while shape[pos] == ",":
            pos += 1
            args.append(node())
        pos += 1  # ")"
        return (op, tuple(args))

    tree = node()
    if pos != len(shape):
        raise ValueError(f"bad shape {shape!r}")
    return tree


def shape_slots(tree) -> tuple:
    """(#variable slots, #constant slots)."""
    if tree == "V":
        return 1, 0
    if tree == "C":
        return 0, 1
    nv = nc = 0
    for a in tree[1]:
        v, c = shape_slots(a)
        nv, nc = nv + v, nc + c
    return nv, nc


def count_mismatches(e: Expr, rows, exact: bool = False, limit: Optional[int] = None) -> int:
    """Number of ``(inputs, y)`` rows on which ``e`` disagrees with ``y`` (``None`` counts as a mismatch).

    With ``limit``, counting stops at the first mismatch past it: the result is exact while it is at most
    ``limit`` and only known to exceed it otherwise, which is all a caller that keeps ``bad <= limit`` needs."""
    bad = 0
    ev = e.evaluate
    if limit is None:
        for d, y in rows:
            if ev(d, exact) != y:
                bad += 1
        return bad
    for d, y in rows:
        if ev(d, exact) != y:
            bad += 1
            if bad > limit:
                break
    return bad


def _program(mod, e: Expr):
    prog = e.native
    if prog is None:
        prog = mod.compile(e)
        object.__setattr__(e, "native", prog)
    return prog


def _layout(rows) -> list:
    names: dict = {}
    for d, _ in rows:
        for k in d:
            names.setdefault(k, None)
    return list(names)


def count_mismatches_many(exprs, rows, exact: bool = False, limits=None) -> list:
    """``[count_mismatches(e, rows, exact, limit) ...]`` for each expression (``limits``: one limit, or one per
    expression). Runs in the Rust kernels when they are available and the rows are plain integers, else in
    Python; both stop at the same place, so they return the same list."""
    exprs = list(exprs)
    rows = list(rows)
    per = limits if isinstance(limits, (list, tuple)) else [limits] * len(exprs)
    mod = rs.module() if exprs and rows else None
    if mod is not None:
        try:
            names = _layout(rows)
            return mod.mismatches([_program(mod, e) for e in exprs], names,
                                  [[d.get(n) for n in names] for d, _ in rows], [y for _, y in rows], exact,
                                  [None if lim is None else int(lim) for lim in per])
        except (TypeError, ValueError, OverflowError):
            pass  # non-integer data or an operator the kernels do not know: the Python reference decides
    return [count_mismatches(e, rows, exact, lim) for e, lim in zip(exprs, per)]


def evaluate_many(exprs, env: dict, exact: bool = False) -> list:
    """``[e.evaluate(env, exact) for e in exprs]``, in the Rust kernels when available."""
    exprs = list(exprs)
    mod = rs.module() if exprs else None
    if mod is not None:
        try:
            names = list(env)
            return mod.evaluate([_program(mod, e) for e in exprs], names, [env[n] for n in names], exact)
        except (TypeError, ValueError, OverflowError):
            pass
    return [e.evaluate(env, exact) for e in exprs]


def evaluate_rows(e: Expr, layout: tuple, exact: bool = False) -> list:
    """``[e.evaluate(d, exact) for d in rows]`` where ``layout = row_layout(rows)``, in the Rust kernels when
    available. Building the layout once lets a caller evaluate many expressions on the same rows cheaply."""
    rows, names, matrix = layout
    mod = rs.module() if rows else None
    if mod is not None and matrix is not None:
        try:
            return mod.evaluate_rows(_program(mod, e), names, matrix, exact)
        except (TypeError, ValueError, OverflowError):
            pass
    return [e.evaluate(d, exact) for d in rows]


def row_layout(rows) -> tuple:
    """``(rows, names, matrix)`` for :func:`evaluate_rows` (matrix None when a row is not a dict)."""
    rows = list(rows)
    try:
        names = _layout([(d, None) for d in rows])
        matrix = [[d.get(n) for n in names] for d in rows]
    except AttributeError:
        names, matrix = [], None
    return rows, names, matrix


def fill_shape(tree, vs: Iterable[str], cs: Iterable[int]) -> Optional[Expr]:
    """Instantiate a shape with concrete variables/constants (in left-to-right slot order)."""
    vs, cs = iter(vs), iter(cs)

    def build(t):
        if t == "V":
            return var(next(vs))
        if t == "C":
            return const(next(cs))
        op, args = t
        return app(op, *[build(a) for a in args])

    e = build(tree)
    if e.op == "if_eq" and (e.args[0].op != "var" or e.args[1].op != "const"):
        return None
    return e


@dataclass
class Enumeration:
    candidates: list  # list[(Expr, signature tuple)] ordered by size
    counts: dict  # size -> number of syntactically constructed expressions
    evaluated: int
    truncated: bool
    seconds: float = 0.0
    by_size: dict = field(default_factory=dict)


def _trivial(op: str, a: Expr, b: Expr) -> bool:
    if a.op == "const" and b.op == "const":
        return True
    if op in ("add", "sub") and b.op == "const" and b.value == 0:
        return True
    if op == "add" and a.op == "const" and a.value == 0:
        return True
    if op == "mul" and ((a.op == "const" and a.value in (0, 1)) or (b.op == "const" and b.value in (0, 1))):
        return True
    if op == "sub" and a == b:
        return True
    if op == "mod" and not (b.op == "const" and b.value > 1):
        return True
    return False


def enumerate_programs(
    inputs: list[dict],
    var_names: Iterable[str],
    constants: Iterable[int],
    max_size: int,
    max_candidates: int,
    max_seconds: float,
    ops: Iterable[str] = ("add", "sub", "mul", "mod"),
    keep_all_upto: int = 3,
) -> Enumeration:
    """Bottom-up enumeration with observational-equivalence pruning.

    Expressions of size <= ``keep_all_upto`` are all kept (so equivalent-on-data
    alternatives survive and curiosity can discriminate them). Larger ones are
    deduplicated by their output signature on ``inputs``.
    """
    t0 = time.perf_counter()
    n = len(inputs)
    counts: dict[int, int] = {}
    by_size: dict[int, list] = {}
    seen: set = set()
    candidates: list = []
    evaluated = 0
    truncated = False

    leaves = []
    for v in var_names:
        sig = tuple(inp.get(v) for inp in inputs)
        if None not in sig:
            leaves.append((var(v), sig))
    for c in sorted(set(constants)):
        leaves.append((const(c), (c,) * n))
    counts[1] = len(leaves)
    by_size[1] = leaves
    for e, sig in leaves:
        candidates.append((e, sig))
        seen.add(sig)

    prims = [ARITHMETIC_PRIMITIVES[o] for o in ops]
    for size in range(3, max_size + 1, 2):
        level = []
        constructed = 0
        for ls in range(1, size - 1, 2):
            rs = size - 1 - ls
            if ls not in by_size or rs not in by_size:
                continue
            left, right = by_size[ls], by_size[rs]
            for p in prims:
                fn = p.fn
                for i, (ea, sa) in enumerate(left):
                    for j, (eb, sb) in enumerate(right):
                        if p.commutative and (ls > rs or (ls == rs and j < i)):
                            continue
                        if _trivial(p.name, ea, eb):
                            continue
                        constructed += 1
                        evaluated += 1
                        sig = tuple(fn(x, y) for x, y in zip(sa, sb))
                        if None in sig:
                            continue
                        if size > keep_all_upto and sig in seen:
                            continue
                        seen.add(sig)
                        e = Expr(p.name, (ea, eb), None, size)
                        level.append((e, sig))
                        if len(candidates) + len(level) >= max_candidates or time.perf_counter() - t0 > max_seconds:
                            truncated = True
                            break
                    if truncated:
                        break
                if truncated:
                    break
            if truncated:
                break
        counts[size] = max(constructed, 1)
        by_size[size] = level
        candidates.extend(level)
        if truncated:
            break
    return Enumeration(candidates, counts, evaluated, truncated, time.perf_counter() - t0, by_size)
