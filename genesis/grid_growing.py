"""A network that sees farther with every layer it adds, learned from one grid task's own examples.

Each cell of the grid starts from what it sees in its 3 x 3 neighbourhood. Every layer then lets each cell look at
its four neighbours' states and update its own: after L layers, a cell has heard from cells L steps away, so the
network can follow lines, fill regions and carry a colour across the grid, which a fixed window cannot. The same
layer weights apply to every cell, so the network fits any grid size.

It grows by need: it starts with ``START`` layers, and while it cannot reproduce the task's examples it adds one
(a residual layer that changes nothing at first) and trains on, until the examples are reproduced, the time this
task may take is spent, or the machine's memory says stop. Nothing is fixed in advance but those limits.

Like ``genesis.grid_learner``, it learns from scratch on the task alone, sees the examples under the eight
symmetries of a square, must predict an example held out, and answers only if it reproduces every example.
"""

from __future__ import annotations

import random
import time
from array import array
from typing import Optional

from . import grids
from .grid_learner import INV, SYMS, _sym

HIDDEN = 64
START = 2
MAX_LAYERS = 0        # 0: no fixed ceiling, only the time and the memory
STEPS = 300           # training steps for the first network
GROW_STEPS = 200      # training steps after each new layer
LR = 3e-3
SECONDS = 40.0        # time one task's training may take
N_IN = 9 * 11


def _features(g: list) -> array:
    h, w = len(g), len(g[0])
    x = array("d", bytes(8 * h * w * N_IN))
    for i in range(h):
        for j in range(w):
            base, k = (i * w + j) * N_IN, 0
            for a in (i - 1, i, i + 1):
                for b in (j - 1, j, j + 1):
                    v = g[a][b] if 0 <= a < h and 0 <= b < w else 10
                    x[base + k * 11 + v] = 1.0
                    k += 1
    return x


def _adjacency(h: int, w: int) -> array:
    """Each cell's mean over its 4 neighbours (missing neighbours count as zero)."""
    n = h * w
    a = array("d", bytes(8 * n * n))
    for i in range(h):
        for j in range(w):
            r = i * w + j
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = i + di, j + dj
                if 0 <= p < h and 0 <= q < w:
                    a[r * n + p * w + q] = 0.25
    return a


class Net:
    def __init__(self, rng: random.Random):
        from .nn import tensor as T
        self.T, self.rng = T, rng
        self.w_in = T.randn((N_IN, HIDDEN), rng, (2.0 / 9) ** 0.5, requires_grad=True)
        self.b_in = T.zeros((HIDDEN,), requires_grad=True)
        self.w_out = T.randn((HIDDEN, 10), rng, (1.0 / HIDDEN) ** 0.5, requires_grad=True)
        self.b_out = T.zeros((10,), requires_grad=True)
        self.layers = []

    def params(self):
        return [self.w_in, self.b_in, self.w_out, self.b_out] + [t for lay in self.layers for t in lay]

    def add_layer(self, live: bool = True) -> None:
        """A residual layer; with ``live`` false its output weights are zero, so nothing changes at first."""
        T = self.T
        s = (2.0 / HIDDEN) ** 0.5
        v = T.randn((HIDDEN, HIDDEN), self.rng, 0.1 * s, requires_grad=True) if live else \
            T.zeros((HIDDEN, HIDDEN), requires_grad=True)
        self.layers.append((T.randn((HIDDEN, HIDDEN), self.rng, s, requires_grad=True),
                            T.randn((HIDDEN, HIDDEN), self.rng, s, requires_grad=True),
                            T.zeros((HIDDEN,), requires_grad=True), v))

    def logits(self, g: list, cache: dict):
        T = self.T
        h, w = len(g), len(g[0])
        key = (h, w)
        if key not in cache:
            cache[key] = T.Tensor(_adjacency(h, w), (h * w, h * w))
        adj = cache[key]
        x = T.Tensor(_features(g), (h * w, N_IN))
        s = T.relu(T.add(T.matmul(x, self.w_in), self.b_in))
        for w_self, w_near, b, v in self.layers:
            near = T.matmul(adj, s)
            z = T.relu(T.add(T.add(T.matmul(s, w_self), T.matmul(near, w_near)), b))
            s = T.add(s, T.matmul(z, v))
        return T.add(T.matmul(s, self.w_out), self.b_out)


def _pairs(task: dict) -> list:
    return [(_sym(sy, p["input"]), _sym(sy, p["output"])) for p in task["train"] for sy in SYMS]


def predict(net: Net, g: list, cache: Optional[dict] = None) -> list:
    from .nn.tensor import no_grad
    cache = {} if cache is None else cache
    h, w = len(g), len(g[0])
    total = [[[0.0] * 10 for _ in range(w)] for _ in range(h)]
    with no_grad():
        for sy in SYMS:
            a = _sym(sy, g)
            out = net.logits(a, cache).data
            W = len(a[0])
            grid = [[out[(i * W + j) * 10:(i * W + j + 1) * 10] for j in range(W)] for i in range(len(a))]
            back = _sym(INV[sy], grid) if sy != "id" else grid
            for i in range(h):
                for j in range(w):
                    for c in range(10):
                        total[i][j][c] += back[i][j][c]
    return [[max(range(10), key=lambda c: cell[c]) for cell in row] for row in total]


def _fits(net, task, cache) -> bool:
    return all(predict(net, p["input"], cache) == p["output"] for p in task["train"])


def _room(n_cells: int) -> bool:
    try:
        from .resource_agent import ResourceAgent
        free = ResourceAgent(disk_paths=()).reading()["mem_free"]
    except Exception:
        return True
    need = 8 * (n_cells * n_cells + 12 * n_cells * HIDDEN * 8 + 4 * 3 * HIDDEN * HIDDEN)
    return free is None or need < 0.25 * free


def train(task: dict, seed: int = 0, report: Optional[dict] = None) -> Optional[Net]:
    from .nn.optim import AdamW
    rng = random.Random(seed)
    pairs = _pairs(task)
    if not pairs:
        return None
    biggest = max(len(a) * len(a[0]) for a, _ in pairs)
    cache = {}
    net = Net(rng)
    for _ in range(START):
        net.add_layer(live=True)
    t0 = time.monotonic()

    def fit(steps):
        opt = AdamW(net.params(), lr=LR, weight_decay=0.0)
        for _ in range(steps):
            a, b = pairs[rng.randrange(len(pairs))]
            y = [c for row in b for c in row]
            loss = net.T.cross_entropy(net.logits(a, cache), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    fit(STEPS)
    while not _fits(net, task, cache):
        if MAX_LAYERS and len(net.layers) >= MAX_LAYERS:
            break
        if time.monotonic() - t0 > SECONDS or not _room(biggest):
            break
        net.add_layer(live=False)
        fit(GROW_STEPS)
    if report is not None:
        report.update(layers=len(net.layers), seconds=round(time.monotonic() - t0, 1))
    net.cache = cache
    return net


def solve(task: dict, report: Optional[dict] = None) -> list:
    train_pairs = task["train"]
    if not train_pairs or any(len(p["input"]) != len(p["output"]) or len(p["input"][0]) != len(p["output"][0])
                              for p in train_pairs):
        return []
    if all(p["input"] == p["output"] for p in train_pairs):
        return []
    if len(train_pairs) >= 3:
        held = {"train": train_pairs[:-1], "test": []}
        net = train(held)
        if net is None or predict(net, train_pairs[-1]["input"], net.cache) != train_pairs[-1]["output"]:
            return []
    net = train(task, report=report)
    if net is None or not _fits(net, task, net.cache):
        return []
    return [predict(net, c["input"], net.cache) for c in task["test"]]
