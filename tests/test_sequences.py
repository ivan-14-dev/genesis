from math import comb, factorial

from genesis import sequences


def _check(full, family=None):
    found = sequences.predict(full[:14], 5)
    assert found is not None and found[0] == full[14:19]
    if family:
        assert found[1].family == family
    return found[1]


def test_recurrences_whose_coefficients_depend_on_n():
    _check([comb(2 * n, n) // (n + 1) for n in range(19)], "arithmetic function")  # Catalan, an innate function
    _check([comb(2 * n, n) for n in range(19)], "holonomic")


def test_interleaved_periodic_triangles_and_functions_of_n():
    _check([x for p in zip(range(1, 11), [2 ** k for k in range(10)]) for x in p][:19], "interleaved")
    _check([30] + [1, 2, 3, 4] * 5, "periodic")
    _check([comb(r, k) * 4 ** (r - k) * 3 ** k for r in range(8) for k in range(r + 1)][:19], "triangle")
    _check([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67], "arithmetic function")
    _check([factorial(n) for n in range(19)])


def test_it_says_nothing_rather_than_guess():
    assert sequences.predict([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7], 5) is None
    assert sequences.predict([1, 2, 3], 2) is None  # too short to trust any rule


def test_a_period_is_not_counted_twice_and_new_functions_fit():
    from genesis import sequences as s
    nxt, h = s.predict([8, 1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1], 5)  # gcd(n, 8): period 8, seen 1.75 times
    assert nxt == [2, 1, 8, 1, 2]
    nxt, h = s.predict([1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, 56, 77, 101], 3)  # partitions of n
    assert nxt == [135, 176, 231] and h.family == "arithmetic function"
