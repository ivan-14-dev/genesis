"""The optional Rust kernels (genesis._rs) agree with the Python reference; without them nothing changes."""
import random

import pytest

from genesis import rs
from genesis.expressions import (app, const, count_mismatches, count_mismatches_many, evaluate_many, if_eq,
                                 var)

VALUES = (0, 1, -1, 2, 3, -5, 7, 10**18, -10**18, 10**18 + 3, 2**64, -2**64 - 1, 2**127 - 1, 2**127, -2**127 - 1,
          7**200, -(3**500), 2**4095, None)


def _expr(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        return var(rng.choice("xyz")) if rng.random() < 0.6 else const(rng.choice([0, 1, 2, 3, 5, -2, 10**18]))
    if rng.random() < 0.15:
        return if_eq(rng.choice("xyz"), rng.choice([0, 1, 2, 3]), _expr(rng, depth - 1), _expr(rng, depth - 1))
    return app(rng.choice(["add", "sub", "mul", "mod"]), _expr(rng, depth - 1), _expr(rng, depth - 1))


def _rows(rng, n):
    rows = []
    for _ in range(n):
        d = {k: rng.choice(VALUES) if rng.random() < 0.4 else rng.randint(-20, 20) for k in "xyz"}
        if rng.random() < 0.15:
            del d[rng.choice("xyz")]
        rows.append((d, rng.choice(VALUES) if rng.random() < 0.3 else rng.randint(-40, 40)))
    return rows


def _fresh(exprs):
    return [type(e)(e.op, e.args, e.value, e.size) for e in exprs]  # no cached program


@pytest.fixture
def rust():
    rs.set_backend(None)
    rs._reset_for_tests()
    if rs.module() is None:
        pytest.skip(f"Rust kernels not built: {rs.backend_info()['failure']}")
    yield
    rs.set_backend(None)


def test_rust_matches_python_on_random_rules_and_rows(rust):
    rng = random.Random(3)
    for _ in range(300):
        exprs = [_expr(rng, rng.randint(0, 5)) for _ in range(8)]
        rows = _rows(rng, rng.randint(1, 10))
        for exact in (False, True):
            limits = [rng.choice([None, 0, 1, 3]) for _ in exprs]
            got = count_mismatches_many(exprs, rows, exact, limits)
            want = [count_mismatches(e, rows, exact, lim) for e, lim in zip(exprs, limits)]
            assert got == want
            env = rows[0][0]
            assert evaluate_many(exprs, env, exact) == [e.evaluate(env, exact) for e in exprs]


def test_programs_are_cached_on_the_expression(rust):
    e = app("mul", var("x"), const(3))
    assert e.native is None
    assert evaluate_many([e], {"x": 4}, True) == [12]
    prog = e.native
    assert prog is not None and evaluate_many([e], {"x": 5}, True) == [15] and e.native is prog
    assert e == app("mul", var("x"), const(3)) and hash(e) == hash(app("mul", var("x"), const(3)))


def test_non_integer_data_falls_back_to_python(rust):
    e = app("add", var("x"), const(1))
    assert evaluate_many([e], {"x": 2.5}, False) == [3.5]
    assert count_mismatches_many([e], [({"x": 2.5}, 3.5)], False) == [0]


def test_python_backend_is_used_when_requested():
    rs.set_backend("python")
    try:
        assert rs.module() is None and rs.backend_info()["name"] == "python"
        exprs = _fresh([app("mod", var("x"), const(3)), if_eq("x", 1, const(9), var("x"))])
        assert evaluate_many(exprs, {"x": 1}, True) == [1, 9]
        assert all(e.native is None for e in exprs)
    finally:
        rs.set_backend(None)


def test_rust_backend_reports_a_missing_module(monkeypatch):
    rs.set_backend("rust")
    rs._reset_for_tests()
    import sys

    import genesis

    monkeypatch.setitem(sys.modules, "genesis._rs", None)  # the import fails
    monkeypatch.delattr(genesis, "_rs", raising=False)
    try:
        with pytest.raises(RuntimeError, match="unusable"):
            rs.module()
    finally:
        rs.set_backend(None)
        rs._reset_for_tests()


# ------------------------------------------------------------- shape instances
SHAPES = ["V", "C", "add(V,C)", "mul(V,V)", "add(mul(V,V),C)", "mod(add(V,C),C)", "sub(V,mul(V,C))",
          "if_eq(V,C,C,V)", "if_eq(V,C,V,V)", "if_eq(V,C,add(V,V),V)", "if_eq(V,C,add(V,C),V)",
          "if_eq(add(V,C),C,V,C)", "if_eq(V,V,C,V)", "add(if_eq(V,C,V,C),C)", "mul(if_eq(V,C,V,V),V)"]


def _reference(tree, var_names, inputs, ys, consts, tol, fit_bias):
    """The loop of RuleLearner._library_search, without dedupe and filters (applied after, in both paths)."""
    import itertools
    from collections import Counter

    from genesis.expressions import fill_shape, shape_slots

    nv, nc = shape_slots(tree)
    hits, evaluated = [], 0
    for vi in itertools.product(range(len(var_names)), repeat=nv):
        for ci in itertools.product(range(len(consts)), repeat=nc):
            vs, cs = [var_names[i] for i in vi], [consts[i] for i in ci]
            e = fill_shape(tree, vs, cs)
            if fit_bias:
                if e is None:
                    continue
                sig = [e.evaluate(d) for d in inputs]
                if None in sig:
                    continue
                r = Counter(y - v for y, v in zip(ys, sig)).most_common(1)[0][0]
                e = app("add", e, const(r))
            evaluated += 1
            if e is None:
                continue
            bad = count_mismatches(e, zip(inputs, ys), False, tol)
            if bad <= tol:
                hits.append((list(vi), list(ci), r if fit_bias else None, bad))
    return hits, evaluated


def test_shape_instances_match_the_python_loop(rust):
    from genesis.expressions import parse_shape

    mod = rs.module()
    rng = random.Random(11)
    names = ["x", "y", "t"]
    for _ in range(250):
        tree = parse_shape(rng.choice(SHAPES))
        n = rng.randint(1, 9)
        base = rng.choice([1, 3, 10**17, 10**18, 2**70])
        inputs = [{k: rng.choice([rng.randint(-4, 4), base, -base, None if rng.random() < 0.05 else 2])
                   for k in names} for _ in range(n)]
        ys = [rng.choice([rng.randint(-8, 8), base, 2 * base]) for _ in range(n)]
        consts = sorted(rng.sample([0, 1, 2, 3, 5, -1, 7], rng.randint(1, 4)))
        tol = rng.randint(0, 3)
        for fit_bias in (False, True):
            want = _reference(tree, names, inputs, ys, consts, tol, fit_bias)
            rows = [[d.get(v) for v in names] for d in inputs]
            got = mod.shape_instances(tree, len(names), rows, ys, consts, tol, fit_bias)
            assert (got[0], got[1]) == want, (tree, fit_bias)


def test_thread_count_does_not_change_results(rust):
    from genesis.expressions import parse_shape

    mod = rs.module()
    rng = random.Random(21)
    exprs = [_expr(rng, 4) for _ in range(400)]
    rows = _rows(rng, 80)  # 400 x 80 evaluations: above the threshold for threads
    names = ["x", "y", "t"]
    inputs = [{k: rng.randint(-6, 6) for k in names} for _ in range(60)]
    ys = [rng.randint(-12, 12) for _ in range(60)]
    shape = parse_shape("if_eq(V,C,add(mul(V,V),C),V)")
    outs = []
    for n in (1, 2, 4):
        rs.set_threads(n)
        assert mod.threads() == n
        outs.append((count_mismatches_many(_fresh(exprs), rows, True, 3),
                     mod.shape_instances(shape, 3, [[d[k] for k in names] for d in inputs], ys, [0, 1, 2, 3], 40,
                                         False)))
    rs.set_threads(4)
    assert outs[0] == outs[1] == outs[2]
    assert outs[0][0] == [count_mismatches(e, rows, True, 3) for e in exprs]
