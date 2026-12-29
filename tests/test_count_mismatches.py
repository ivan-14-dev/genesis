"""count_mismatches: the early exit never changes a verdict ``bad <= limit`` nor a count within the limit."""
import random

from genesis.expressions import app, const, count_mismatches, if_eq, var


def _rows(rng, n):
    return [({"x": rng.randint(-5, 5), "y": rng.choice([None, rng.randint(-5, 5)])}, rng.randint(-10, 10))
            for _ in range(n)]


def test_early_exit_matches_full_count():
    rng = random.Random(7)
    exprs = [var("x"), app("add", var("x"), const(2)), app("mul", var("x"), var("y")),
             app("mod", var("x"), const(3)), if_eq("x", 1, var("y"), app("sub", var("x"), const(1)))]
    for _ in range(200):
        rows = _rows(rng, rng.randint(0, 12))
        for e in exprs:
            for exact in (False, True):
                full = sum(e.evaluate(d, exact) != y for d, y in rows)
                assert count_mismatches(e, rows, exact) == full
                for limit in range(-1, 14):
                    got = count_mismatches(e, rows, exact, limit)
                    assert (got <= limit) == (full <= limit)
                    if full <= limit:
                        assert got == full


def test_accepts_an_iterator_of_rows():
    rows = [({"x": 1}, 1), ({"x": 2}, 3), ({"x": 3}, 3)]
    assert count_mismatches(var("x"), iter(rows), limit=0) == 1
    assert count_mismatches(var("x"), zip([d for d, _ in rows], [y for _, y in rows])) == 1
