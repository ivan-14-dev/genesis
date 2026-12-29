"""The sequence analyst: exact hypotheses that explain every term shown, tried from the simplest.

The rule learner (``genesis.induction``) reads a sequence term by term, the way the agent meets any world. Some
sequences need structure it does not have: a recurrence whose coefficients depend on ``n`` (factorials, Catalan
numbers, binomials), two sequences interleaved, a pattern that repeats, a classic arithmetic function of ``n``
(primes, divisors, digits). The analyst looks at the whole prefix at once and tries a few innate families of
hypotheses, declared in ``FAMILIES``, in increasing number of parameters. All arithmetic is exact (fractions). A
hypothesis is fitted on part of the terms and kept only if it reproduces **every** term shown, with at least
``MARGIN`` terms more than it has parameters: a rule that only just fits is not trusted. The first one kept
predicts the next terms; when none is kept, the analyst says nothing.
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Callable, Optional

MARGIN = 4  # terms explained beyond the number of fitted parameters

FAMILIES = {
    "periodic": "the terms repeat with a period of 1 to 8, possibly after 1 or 2 terms that stand apart",
    "polynomial": "a(n) is a polynomial in n of degree 0 to 4, with rational coefficients",
    "linear recurrence": "a(n) = c1 a(n-1) + ... + ck a(n-k) + c0, k <= 4, rational coefficients",
    "holonomic": "p0(n) a(n) = p1(n) a(n-1) [+ p2(n) a(n-2)] [+ q(n)], with polynomials of degree <= 2 in n",
    "interleaved": "even and odd terms each follow one of the rules above",
    "arithmetic function": "a(n) = u F(n + s) + v for an innate function F of n (primes, divisors, digits, gcd "
                           "and remainders, prime factors, partitions...)",
    "transformed": "the differences or the partial sums of the terms follow one of the rules above",
    "triangle": "a triangle read by rows: binomial(r, k) a^(r-k) b^k, a polynomial of degree 2 in r and k, or k^r",
}


# ---------------------------------------------------------------- exact linear algebra
def _solve(rows: list) -> Optional[list]:
    """A solution of the square or over-determined system ``rows`` = [[a1..ak, b], ...] (exact), or None."""
    m = [[Fraction(x) for x in r] for r in rows]
    k = len(m[0]) - 1
    piv_row = 0
    cols = []
    for c in range(k):
        p = next((r for r in range(piv_row, len(m)) if m[r][c] != 0), None)
        if p is None:
            continue
        m[piv_row], m[p] = m[p], m[piv_row]
        inv = 1 / m[piv_row][c]
        m[piv_row] = [x * inv for x in m[piv_row]]
        for r in range(len(m)):
            if r != piv_row and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[piv_row])]
        cols.append(c)
        piv_row += 1
        if piv_row == len(m):
            break
    if any(all(x == 0 for x in r[:-1]) and r[-1] != 0 for r in m):
        return None  # inconsistent
    if len(cols) < k:
        return None  # not determined
    sol = [Fraction(0)] * k
    for r, c in enumerate(cols):
        sol[c] = m[r][-1]
    return sol


def _nullvector(rows: list) -> Optional[list]:
    """A non-zero vector x with rows @ x = 0 when the null space has dimension exactly 1, else None."""
    m = [[Fraction(x) for x in r] for r in rows]
    k = len(m[0])
    piv = []
    r0 = 0
    for c in range(k):
        p = next((r for r in range(r0, len(m)) if m[r][c] != 0), None)
        if p is None:
            continue
        m[r0], m[p] = m[p], m[r0]
        inv = 1 / m[r0][c]
        m[r0] = [x * inv for x in m[r0]]
        for r in range(len(m)):
            if r != r0 and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[r0])]
        piv.append(c)
        r0 += 1
        if r0 == len(m):
            break
    free = [c for c in range(k) if c not in piv]
    if len(free) != 1:
        return None
    f = free[0]
    x = [Fraction(0)] * k
    x[f] = Fraction(1)
    for r, c in enumerate(piv):
        x[c] = -m[r][f]
    return x


# ---------------------------------------------------------------- hypotheses
class Hypothesis:
    """``params`` fitted numbers; ``next(prefix, n)`` gives a(n) from the earlier terms (n counts from 0)."""

    def __init__(self, family: str, describe: str, params: int, step: Callable, in_start: bool = False):
        self.family, self.describe, self.params, self.step = family, describe, params, step
        self.in_start = in_start  # the fitted numbers are the first terms themselves (a pattern that repeats)

    def extend(self, terms: list, k: int) -> Optional[list]:
        seq = list(terms)
        for _ in range(k):
            v = self.step(seq, len(seq))
            if v is None or v.denominator != 1:
                return None
            seq.append(int(v))
        return seq[len(terms):]

    def explains(self, terms: list, start: int) -> bool:
        for n in range(start, len(terms)):
            v = self.step(terms[:n], n)
            if v is None or v != terms[n]:
                return False
        return True


def _periodic(terms):
    for pre in range(0, 3):  # the first terms may stand apart (a continued fraction's integer part, say)
        for p in range(1, 9):
            h = Hypothesis("periodic", f"period {p}" + (f" after {pre} terms" if pre else ""), p + pre,
                           lambda s, n, p=p, pre=pre: Fraction(s[n - p]) if n - p >= pre else None, in_start=True)
            yield h, pre + p


def _triangle_index(n: int, base: int) -> tuple:
    """Row and column of the n-th term of a triangle read by rows (rows start at ``base``, columns at 0)."""
    r = 0
    while (r + 1) * (r + 2) // 2 <= n:
        r += 1
    return r + base, n - r * (r + 1) // 2


def _triangle(terms):
    """T(r, k), 0 <= k <= r, read by rows: weighted binomials, polynomials of degree 2, powers k^r."""
    from math import comb
    for base in (0, 1):
        idx = [_triangle_index(n, base) for n in range(len(terms) + 40)]
        for a, b in itertools.product(range(-4, 5), range(-4, 5)):
            if a == 0 and b == 0:
                continue
            vals = [comb(r, k) * a ** (r - k) * b ** k for r, k in idx[:len(terms)]]
            if vals == terms:
                yield Hypothesis("triangle", f"binomial(r,k)*{a}^(r-k)*{b}^k, rows from {base}", 2,
                                 lambda s, n, a=a, b=b, idx=idx: Fraction(comb(idx[n][0], idx[n][1])
                                                                          * a ** (idx[n][0] - idx[n][1])
                                                                          * b ** idx[n][1])), 0
        mono = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 0), (0, 2, 0)]  # 1, r, k, r^2, rk, k^2
        def feats(r, k):
            return [Fraction(1), Fraction(r), Fraction(k), Fraction(r * r), Fraction(r * k), Fraction(k * k)]
        sol = _solve([feats(*idx[n]) + [terms[n]] for n in range(min(len(terms), 10))])
        if sol is not None:
            yield Hypothesis("triangle", f"polynomial of degree 2 in row and column, rows from {base}", len(mono),
                             lambda s, n, c=sol, idx=idx: sum(x * y for x, y in zip(c, feats(*idx[n])))), 0
        for kshift, rshift in itertools.product((0, 1), (-1, 0, 1)):
            vals = [(k + kshift) ** (r + rshift) if r + rshift >= 0 else None for r, k in idx[:len(terms)]]
            if vals == terms:
                yield Hypothesis("triangle", f"(k{kshift:+d})^(r{rshift:+d}), rows from {base}", 2,
                                 lambda s, n, ks=kshift, rs=rshift, idx=idx:
                                 Fraction((idx[n][1] + ks) ** (idx[n][0] + rs))), 0


def _polynomial(terms):
    for d in range(0, min(5, len(terms))):
        sol = _solve([[Fraction(n) ** e for e in range(d + 1)] + [terms[n]] for n in range(d + 1)])
        if sol is None:
            continue
        h = Hypothesis("polynomial", f"degree {d}: " + " + ".join(f"{c}*n^{e}" for e, c in enumerate(sol)),
                       d + 1, lambda s, n, c=sol: sum(ci * Fraction(n) ** e for e, ci in enumerate(c)))
        yield h, 0


def _linear(terms):
    for k in range(1, 5):
        for const in (False, True):
            unknown = k + int(const)
            if k + unknown > len(terms):
                continue
            rows = [[terms[n - i] for i in range(1, k + 1)] + ([1] if const else []) + [terms[n]]
                    for n in range(k, k + unknown)]
            sol = _solve(rows)
            if sol is None:
                continue

            def step(s, n, c=sol, k=k, const=const):
                v = sum(c[i - 1] * s[n - i] for i in range(1, k + 1))
                return v + (c[k] if const else 0)
            yield Hypothesis("linear recurrence", f"order {k}{' with constant' if const else ''}: {sol}",
                             unknown, step), k


def _holonomic(terms):
    """p0(n) a(n) = p1(n) a(n-1) + ... ; unknown polynomial coefficients found as the null space of a system."""
    for order, deg, inhom in ((1, 1, False), (1, 2, False), (1, 1, True), (2, 1, False), (2, 2, False),
                              (2, 1, True)):
        npoly = (order + 1) + int(inhom)
        unknown = npoly * (deg + 1)
        first = order
        need = unknown - 1  # one unknown is fixed by scale
        if first + need + MARGIN > len(terms):
            continue
        rows = []
        for n in range(first, first + need):
            row = []
            for lag in range(0, order + 1):
                a = terms[n - lag]
                sign = 1 if lag == 0 else -1
                row += [sign * a * n ** e for e in range(deg + 1)]
            if inhom:
                row += [-(n ** e) for e in range(deg + 1)]
            rows.append(row)
        x = _nullvector(rows)
        if x is None:
            continue
        polys = [x[i * (deg + 1):(i + 1) * (deg + 1)] for i in range(npoly)]

        def step(s, n, P=polys, order=order, inhom=inhom):
            ev = [sum(c * n ** e for e, c in enumerate(p)) for p in P]
            if ev[0] == 0:
                return None
            v = sum(ev[lag] * s[n - lag] for lag in range(1, order + 1)) + (ev[order + 1] if inhom else 0)
            return v / ev[0]
        yield Hypothesis("holonomic", f"order {order}, degree {deg}{' + inhomogeneous' if inhom else ''}",
                         unknown - 1, step), first


# Innate arithmetic functions of n (n >= 0).
def _primes(limit: int) -> list:
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    return [i for i in range(limit + 1) if sieve[i]]


_PRIMES = _primes(20000)
_PRIME_SET = frozenset(_PRIMES)


def _divisors(n: int) -> list:
    return [d for d in range(1, n + 1) if n % d == 0] if n > 0 else []


def _phi(n: int) -> int:
    return sum(1 for k in range(1, n + 1) if _gcd(k, n) == 1) if n > 0 else 0


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


FUNCTIONS = {
    "prime(n)": lambda n: _PRIMES[n - 1] if 1 <= n <= len(_PRIMES) else None,
    "number of divisors": lambda n: len(_divisors(n)) if n > 0 else None,
    "sum of divisors": lambda n: sum(_divisors(n)) if n > 0 else None,
    "Euler phi": lambda n: _phi(n) if n > 0 else None,
    "number of primes <= n": lambda n: sum(1 for p in _PRIMES if p <= n) if n <= _PRIMES[-1] else None,
    "is prime": lambda n: int(n in _PRIME_SET),
    "digit sum": lambda n: sum(int(c) for c in str(n)),
    "number of 1 bits": lambda n: bin(n).count("1"),
    "digits reversed": lambda n: int(str(n)[::-1]),
    "number of digits": lambda n: len(str(n)),
    "largest prime factor": lambda n: max((p for p in _PRIMES if p <= n and n % p == 0), default=None) if n > 1
    else None,
    "triangular number": lambda n: n * (n + 1) // 2,
    "square": lambda n: n * n,
    "Fibonacci": lambda n: _fib(n),
    "factorial": lambda n: _fact(n),
    "2^n": lambda n: 2 ** n,
    "3^n": lambda n: 3 ** n,
    "cube": lambda n: n ** 3,
    "floor(sqrt(n))": lambda n: _isqrt(n),
    "number of distinct prime factors": lambda n: len(_factor(n)) if n > 0 else None,
    "number of prime factors with multiplicity": lambda n: sum(_factor(n).values()) if n > 0 else None,
    "smallest prime factor": lambda n: min(_factor(n)) if n > 1 else None,
    "Moebius": lambda n: _moebius(n) if n > 0 else None,
    "number of 0 bits": lambda n: bin(n)[2:].count("0") if n > 0 else None,
    "n in binary, read in base 10": lambda n: int(bin(n)[2:]),
    "Catalan": lambda n: _fact(2 * n) // (_fact(n) * _fact(n + 1)) if n <= 60 else None,
    "product of digits": lambda n: _digit_product(n),
    "largest digit": lambda n: max(int(c) for c in str(n)),
    "number of partitions": lambda n: _partitions(n) if n <= 200 else None,
}
for _k in range(2, 13):
    FUNCTIONS[f"gcd(n,{_k})"] = (lambda k: lambda n: _gcd(n, k))(_k)
    FUNCTIONS[f"n mod {_k}"] = (lambda k: lambda n: n % k)(_k)
    FUNCTIONS[f"floor(n/{_k})"] = (lambda k: lambda n: n // k)(_k)


def _isqrt(n):
    if n < 0:
        return None
    import math
    return math.isqrt(n)


def _factor(n: int) -> dict:
    out, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def _moebius(n: int) -> int:
    f = _factor(n)
    return 0 if any(e > 1 for e in f.values()) else (-1) ** len(f)


def _digit_product(n: int) -> int:
    r = 1
    for c in str(abs(n)):
        r *= int(c)
    return r


_PARTS = [1]


def _partitions(n: int) -> int:
    while len(_PARTS) <= n:
        m, total, k = len(_PARTS), 0, 1
        while True:
            for g in (k * (3 * k - 1) // 2, k * (3 * k + 1) // 2):
                if g > m:
                    break
                total += (-1) ** (k + 1) * _PARTS[m - g]
            if k * (3 * k - 1) // 2 > m:
                break
            k += 1
        _PARTS.append(total)
    return _PARTS[n]


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _fact(n):
    r = 1
    for k in range(2, n + 1):
        r *= k
    return r


def _arith(terms):
    for (name, F), shift in itertools.product(FUNCTIONS.items(), range(-1, 3)):
        vals = []
        for n in range(len(terms)):
            v = F(n + shift) if n + shift >= 0 else None
            if v is None:
                break
            vals.append(v)
        if len(vals) < len(terms):
            continue
        sol = None
        for i, j in itertools.combinations(range(len(terms)), 2):
            if vals[i] != vals[j]:
                sol = _solve([[vals[i], 1, terms[i]], [vals[j], 1, terms[j]]])
                break
        if sol is None or sol[0] == 0 or sol[0].denominator != 1 or sol[1].denominator != 1:
            continue  # whole coefficients only: a fraction of an innate function fits sparse terms by chance
        u, v = sol

        def step(s, n, F=F, shift=shift, u=u, v=v):
            x = F(n + shift) if n + shift >= 0 else None
            return None if x is None else u * x + v
        yield Hypothesis("arithmetic function", f"{u}*{name}(n{shift:+d}) + {v}", 2, step), 0


def _values(F, shift: int, count: int) -> Optional[list]:
    vals = []
    for n in range(count):
        v = F(n + shift) if n + shift >= 0 else None
        if v is None:
            return None
        vals.append(v)
    return vals


BASIC = (_periodic, _polynomial, _linear, _holonomic, _arith, _triangle)


def _fits(terms: list) -> list:
    """Every basic hypothesis that explains all the terms with the margin, simplest first."""
    out = []
    for family in BASIC:
        for h, start in family(terms):
            # a pattern that repeats is fitted by its first terms: they are not counted twice, but most of the
            # pattern must be seen again
            seen_again = len(terms) - start
            need = max(MARGIN, min(h.params, 6)) if h.in_start else MARGIN + h.params
            if seen_again >= need and h.explains(terms, start):
                out.append(h)
    return sorted(out, key=lambda h: h.params)


def _plus(a, b):
    return None if a is None or b is None else a + b


def analyse(terms: list) -> Optional[Hypothesis]:
    """The simplest hypothesis that explains every term, or None. ``terms`` are integers."""
    terms = [int(t) for t in terms]
    if len(terms) < 5:
        return None
    fits = _fits(terms)
    if fits:
        return fits[0]
    best = []
    # interleaved: even and odd positions, each with its own rule
    ev, od = terms[0::2], terms[1::2]
    if len(od) >= 5:
        he, ho = _fits(ev), _fits(od)
        if he and ho:
            a, b = he[0], ho[0]

            def step(s, n, a=a, b=b):
                sub = s[n % 2::2]
                return (a if n % 2 == 0 else b).step(sub, len(sub))
            best.append(Hypothesis("interleaved", f"even: {a.describe}; odd: {b.describe}", a.params + b.params,
                                   step))
    # differences
    d = [y - x for x, y in zip(terms, terms[1:])]
    hd = _fits(d)
    if hd:
        h = hd[0]
        best.append(Hypothesis("transformed", f"differences: {h.describe}", h.params + 1,
                               lambda s, n, h=h: _plus(s[n - 1], h.step([y - x for x, y in zip(s, s[1:])], n - 1))))
    # partial sums
    p = list(itertools.accumulate(terms))
    hp = _fits(p)
    if hp:
        h = hp[0]
        best.append(Hypothesis("transformed", f"partial sums: {h.describe}", h.params + 1,
                               lambda s, n, h=h: _plus(h.step(list(itertools.accumulate(s)), n), -sum(s))))
    best = [h for h in best if h.explains(terms, 6)]
    return min(best, key=lambda h: h.params) if best else None


def predict(terms: list, k: int) -> Optional[tuple]:
    """``(next k terms, hypothesis)`` or None."""
    h = analyse(terms)
    if h is None:
        return None
    nxt = h.extend([int(t) for t in terms], k)
    return (nxt, h) if nxt is not None else None
