"""A neural network that learns one grid task from its own examples, at the moment it meets the task.

The other grid solvers of Genesis search among operations written in advance. This one writes nothing in advance:
for a task whose outputs have the size of their inputs, it trains a small network of Genesis's own engine
(``genesis.nn``) to predict the colour of every output cell from the 5 x 5 window of input cells around it. Three or
four examples are few, so the examples are also shown turned and mirrored (the eight symmetries of a square); every
cell of every example is one training sample. The network is trained from scratch on that task alone, in seconds,
and forgotten afterwards: nothing is borrowed from other tasks or from any outside model.

Its answer is offered only if the trained network reproduces every example output exactly; otherwise it abstains.
At the test input, its predictions under the eight symmetries are averaged before each cell takes its colour.

The network grows when the task asks for it: it starts small, and while it cannot yet reproduce the examples it
adds a residual layer (which changes nothing at first) and trains on, as long as the time and memory the machine
gives this task allow (``GROW``). There is no fixed size: the machine sets the ceiling.
"""

from __future__ import annotations

import random
from array import array
from typing import Optional

from . import grids

RADIUS = 2          # a 5 x 5 window around each cell
HIDDEN = 96
STEPS = 400
BATCH = 128
LR = 3e-3
MAX_CELLS = 4000    # training cells kept per task (after the symmetries), sampled when there are more
COLOUR_PERMS = 0      # swapping colours (tried: fewer right answers) is off
CHECK_HELD_OUT = True  # with three examples or more, one is held out: the network must predict it unseen
GROW = {"layers": 0, "steps": 300, "seconds": 0.0, "memory_share": 0.25}  # 0 layers: no growth
SYMS = ("id", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose")
INV = {"id": "id", "rot90": "rot270", "rot270": "rot90", "rot180": "rot180", "flip_h": "flip_h",
       "flip_v": "flip_v", "transpose": "transpose", "anti_transpose": "anti_transpose"}
N_IN = (2 * RADIUS + 1) ** 2 * 11


def _sym(name: str, g: list) -> list:
    return [row[:] for row in g] if name == "id" else grids.SYMMETRIES[name](g)


def _window(g: list, i: int, j: int) -> list:
    """Indices of the active inputs: one of 11 values (10 colours, or outside the grid) per window cell."""
    h, w = len(g), len(g[0])
    out, k = [], 0
    for a in range(i - RADIUS, i + RADIUS + 1):
        for b in range(j - RADIUS, j + RADIUS + 1):
            v = g[a][b] if 0 <= a < h and 0 <= b < w else 10
            out.append(k * 11 + v)
            k += 1
    return out


def _recolour(g: list, perm: dict) -> list:
    return [[perm.get(c, c) for c in row] for row in g]


def _samples(task: dict, rng: random.Random) -> list:
    out = []
    perms = [{}]
    if COLOUR_PERMS:
        colours = sorted({c for p in task["train"] for row in p["input"] + p["output"] for c in row} - {0})
        for _ in range(COLOUR_PERMS):
            shuffled = colours[:]
            rng.shuffle(shuffled)
            perms.append(dict(zip(colours, shuffled)))
    for p in task["train"]:
        for s, perm in [(s, perm) for s in SYMS for perm in perms]:
            a, b = _sym(s, _recolour(p["input"], perm)), _sym(s, _recolour(p["output"], perm))
            for i in range(len(a)):
                for j in range(len(a[0])):
                    out.append((_window(a, i, j), b[i][j]))
    if len(out) > MAX_CELLS:
        out = rng.sample(out, MAX_CELLS)
    return out


def _dense(idx_rows: list) -> array:
    x = array("d", [0.0]) * (len(idx_rows) * N_IN)
    for r, idx in enumerate(idx_rows):
        base = r * N_IN
        for k in idx:
            x[base + k] = 1.0
    return x


class _Net:
    def __init__(self, rng: random.Random):
        from .nn import tensor as T
        self.T, self.rng = T, rng
        self.w1 = T.randn((N_IN, HIDDEN), rng, (2.0 / 25) ** 0.5, requires_grad=True)
        self.b1 = T.zeros((HIDDEN,), requires_grad=True)
        self.w2 = T.randn((HIDDEN, 10), rng, (1.0 / HIDDEN) ** 0.5, requires_grad=True)
        self.b2 = T.zeros((10,), requires_grad=True)
        self.blocks = []  # residual layers added while learning: h + relu(h W + b) V

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2] + [t for blk in self.blocks for t in blk]

    def deepen(self) -> None:
        """One more residual layer whose output weights are zero: the predictions do not change."""
        T = self.T
        self.blocks.append((T.randn((HIDDEN, HIDDEN), self.rng, (2.0 / HIDDEN) ** 0.5, requires_grad=True),
                            T.zeros((HIDDEN,), requires_grad=True), T.zeros((HIDDEN, HIDDEN), requires_grad=True)))

    def logits(self, idx_rows: list):
        T = self.T
        x = T.Tensor(_dense(idx_rows), (len(idx_rows), N_IN))
        h = T.relu(T.add(T.matmul(x, self.w1), self.b1))
        for w, b, v in self.blocks:
            h = T.add(h, T.matmul(T.relu(T.add(T.matmul(h, w), b)), v))
        return T.add(T.matmul(h, self.w2), self.b2)


def _fits(net, task) -> bool:
    return all(predict(net, p["input"]) == p["output"] for p in task["train"])


def _room_for_a_layer(n_samples: int) -> bool:
    """Whether the machine has memory for one more layer's training (weights, moments and activations)."""
    try:
        from .resource_agent import ResourceAgent
        free = ResourceAgent(disk_paths=()).reading()["mem_free"]
    except Exception:
        return True
    need = 8 * (4 * HIDDEN * HIDDEN * (1 + 1) + 6 * BATCH * HIDDEN)
    return free is None or need < GROW["memory_share"] * free


def train(task: dict, seed: int = 0) -> Optional[_Net]:
    import time
    from .nn.optim import AdamW
    rng = random.Random(seed)
    samples = _samples(task, rng)
    if not samples:
        return None
    net = _Net(rng)
    t0 = time.monotonic()

    def fit(net, steps):
        opt = AdamW(net.params(), lr=LR, weight_decay=0.0)
        for _ in range(steps):
            batch = [samples[rng.randrange(len(samples))] for _ in range(BATCH)]
            loss = net.T.cross_entropy(net.logits([x for x, _ in batch]), [y for _, y in batch])
            opt.zero_grad()
            loss.backward()
            opt.step()

    fit(net, STEPS)
    while GROW["layers"] and len(net.blocks) < GROW["layers"] and not _fits(net, task):
        if GROW["seconds"] and time.monotonic() - t0 > GROW["seconds"]:
            break  # the time this task may take is spent
        if not _room_for_a_layer(len(samples)):
            break
        net.deepen()
        fit(net, GROW["steps"])
    return net


def predict(net: _Net, g: list) -> list:
    """The output grid for ``g``: each cell's colour from the logits averaged over the eight symmetries."""
    from .nn.tensor import no_grad
    h, w = len(g), len(g[0])
    total = [[[0.0] * 10 for _ in range(w)] for _ in range(h)]
    with no_grad():
        for s in SYMS:
            a = _sym(s, g)
            rows = [_window(a, i, j) for i in range(len(a)) for j in range(len(a[0]))]
            out = net.logits(rows).data
            grid = [[out[(i * len(a[0]) + j) * 10:(i * len(a[0]) + j + 1) * 10] for j in range(len(a[0]))]
                    for i in range(len(a))]
            back = _sym(INV[s], grid) if s != "id" else grid
            for i in range(h):
                for j in range(w):
                    for c in range(10):
                        total[i][j][c] += back[i][j][c]
    return [[max(range(10), key=lambda c: cell[c]) for cell in row] for row in total]


def solve(task: dict) -> list:
    """One answer per test input from a network trained on this task alone, or [] when it abstains."""
    train_pairs = task["train"]
    if not train_pairs or any(len(p["input"]) != len(p["output"]) or len(p["input"][0]) != len(p["output"][0])
                              for p in train_pairs):
        return []
    if all(p["input"] == p["output"] for p in train_pairs):
        return []
    if len(train_pairs) >= 3 and CHECK_HELD_OUT:  # first, learn without one example and predict it
        held = {"train": train_pairs[:-1], "test": []}
        net = train(held)
        if net is None or predict(net, train_pairs[-1]["input"]) != train_pairs[-1]["output"]:
            return []
    net = train(task)
    if net is None or any(predict(net, p["input"]) != p["output"] for p in train_pairs):
        return []  # it does not even reproduce the examples: no answer
    return [predict(net, c["input"]) for c in task["test"]]
