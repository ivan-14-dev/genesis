"""Optional Rust kernels (crate ``native/``, extension module ``genesis._rs``).

The Rust module is an accelerator, never a dependency: every function it offers has a pure-Python reference in
this package, which remains the specification. On first use the module is self-tested against those references
on random rows (small, negative, beyond 64 and 128 bits, missing variables); any difference, import error or
version mismatch disables it, and callers run the Python reference. The reason is kept in :func:`backend_info`.

Selection: env ``GENESIS_EXPR_BACKEND`` in {``auto`` (default), ``python``, ``rust``} or :func:`set_backend`.
``rust`` reports a failure instead of falling back silently. Build it in a checkout with
``python native/build.py`` (needs cargo); release wheels ship it.

Large calls are spread over worker threads (env ``GENESIS_RS_THREADS``, default the CPU count capped at 4, or
:func:`set_threads`; 1 disables them). Items are independent and gathered in order, so results never depend on
the thread count.
"""

from __future__ import annotations

import os
import random

ABI = 4
_BACKENDS = ("auto", "python", "rust")
_requested: str | None = None
_state: dict = {"tried": False, "module": None, "failure": None}


def set_backend(name: str | None) -> None:
    """Force ``"python"``/``"rust"``/``"auto"`` (None: back to ``GENESIS_EXPR_BACKEND``)."""
    global _requested
    if name is not None and name not in _BACKENDS:
        raise ValueError(f"unknown expression backend {name!r}")
    _requested = name


def requested() -> str:
    req = _requested or (os.environ.get("GENESIS_EXPR_BACKEND", "auto").strip().lower() or "auto")
    return req if req in _BACKENDS else "auto"


def module():
    """The self-tested Rust module, or None (Python reference)."""
    if requested() == "python":
        return None
    if not _state["tried"]:
        _state["tried"] = True
        try:
            from . import _rs  # noqa: PLC0415  (optional, built separately)

            if getattr(_rs, "ABI", None) != ABI:
                raise ImportError(f"genesis._rs ABI {getattr(_rs, 'ABI', None)} != {ABI}: rebuild native/")
            _self_test(_rs)
            _self_test_vision(_rs)
            _state["module"] = _rs
        except Exception as exc:  # any failure means "Rust unavailable"; reported in backend_info
            _state["failure"] = f"{type(exc).__name__}: {exc}"
    if _state["module"] is None and requested() == "rust":
        raise RuntimeError(f"GENESIS_EXPR_BACKEND=rust but the Rust module is unusable: {_state['failure']}")
    return _state["module"]


def backend_info() -> dict:
    mod = module() if requested() != "rust" else _state["module"]
    return {"name": "rust" if mod is not None else "python", "requested": requested(),
            "library": getattr(mod, "__file__", None), "failure": _state["failure"],
            "threads": mod.threads() if mod is not None else 1}


def set_threads(n: int) -> None:
    """Worker threads of the Rust kernels (1 = none); no effect on results, nor without the kernels."""
    mod = module()
    if mod is not None:
        mod.set_threads(max(1, int(n)))


def _reset_for_tests() -> None:
    _state.update(tried=False, module=None, failure=None)


# ------------------------------------------------------------------ self-test
_SAMPLES = (0, 1, -1, 2, 3, -7, 10**18, -10**18, 10**18 + 1, 2**63 - 1, -2**63, 2**64 + 5, 2**127 - 1, -2**127,
            2**127, 3**90, -(5**60), 2**2047, None)


def _random_expr(rng: random.Random, names, depth: int):
    from .expressions import app, const, if_eq, var  # noqa: PLC0415  (avoid an import cycle)

    if depth == 0 or rng.random() < 0.25:
        return var(rng.choice(names)) if rng.random() < 0.6 else const(rng.choice([0, 1, 2, 3, -1, 7, 10**18]))
    if rng.random() < 0.15:
        return if_eq(rng.choice(names), rng.choice([0, 1, 2, 3]), _random_expr(rng, names, depth - 1),
                     _random_expr(rng, names, depth - 1))
    return app(rng.choice(["add", "sub", "mul", "mod"]), _random_expr(rng, names, depth - 1),
               _random_expr(rng, names, depth - 1))


def _self_test_vision(rs) -> None:
    """Squared errors are summed like this interpreter's sum() and squared with its float pow."""
    import sys  # noqa: PLC0415
    from array import array  # noqa: PLC0415

    rng = random.Random(5)
    for _ in range(200):
        p = rng.randint(1, 9)
        x = array("d", [rng.random() for _ in range(p)])
        proto = [rng.random() for _ in range(p)]
        want = sum((x[j] - proto[j]) ** 2 for j in range(p))
        if rs.patch_errors(x.tobytes(), p, [0], proto, sys.version_info >= (3, 12))[0] != want:
            raise RuntimeError("self-test: patch errors differ from Python's sum")


def _self_test(rs) -> None:
    """Compare compile/evaluate/mismatches with Expr.evaluate on random expressions and rows; raises on any
    difference so the module is never used when it disagrees with the reference."""
    rng = random.Random(20261225)
    names = ["a", "b", "c"]
    for _ in range(150):
        e = _random_expr(rng, names, 4)
        prog = rs.compile(e)
        rows = []
        for _ in range(6):
            d = {n: rng.choice(_SAMPLES) if rng.random() < 0.5 else rng.randint(-9, 9) for n in names}
            if rng.random() < 0.2:
                d.pop(rng.choice(names))
            rows.append(d)
        layout = ["b", "c", "a", "z"]
        for exact in (False, True):
            want = [e.evaluate(d, exact) for d in rows]
            got = [rs.evaluate([prog], layout, [d.get(n) for n in layout], exact)[0] for d in rows]
            if got != want:
                raise RuntimeError(f"self-test: {e} gave {got}, Python {want}")
            ys = [w if rng.random() < 0.5 else rng.choice(_SAMPLES) for w in want]
            full = sum(w != y for w, y in zip(want, ys))
            for limit in (None, 0, 1, 2):
                got_bad = rs.mismatches([prog], layout, [[d.get(n) for n in layout] for d in rows], ys, exact,
                                        [limit])[0]
                ok = got_bad == full if limit is None or full <= limit else got_bad > limit
                if not ok:
                    raise RuntimeError(f"self-test: mismatches of {e} = {got_bad}, Python {full} (limit {limit})")
