from genesis import grid_growing as G


def _task(pairs, test):
    return {"train": [{"input": a, "output": b} for a, b in pairs], "test": [{"input": t} for t in test]}


def test_it_grows_to_carry_a_colour_across_the_grid():
    # one coloured cell somewhere; the output is the whole grid in that colour: a cell has to hear from far away
    def make(i, j, c, n=4):
        a = [[0] * n for _ in range(n)]
        a[i][j] = c
        return a, [[c] * n for _ in range(n)]
    pairs = [make(0, 0, 3), make(3, 2, 5), make(1, 3, 3), make(2, 1, 5), make(3, 3, 3)]
    a, want = make(1, 2, 5)
    old = (G.SECONDS, G.START)
    G.SECONDS, G.START = 90.0, 1
    try:
        rep = {}
        out = G.solve(_task(pairs, [a]), rep)
    finally:
        G.SECONDS, G.START = old
    assert rep.get("layers", 0) >= 2, rep  # one layer sees two cells away at most: it had to grow
    assert out == [want]


def test_a_new_layer_changes_nothing_at_first():
    import random
    net = G.Net(random.Random(0))
    net.add_layer(live=True)
    g = [[1, 0, 2], [0, 3, 0]]
    before = list(net.logits(g, {}).data)
    net.add_layer(live=False)
    assert list(net.logits(g, {}).data) == before


def test_abstains_when_sizes_change():
    assert G.solve(_task([([[1]], [[1, 1]])], [[[2]]])) == []
