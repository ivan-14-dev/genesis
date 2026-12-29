"""A network that grows while it learns, without forgetting, and only as far as the machine allows.

Two function-preserving moves on ``TinyGPT``: ``deepen`` adds Transformer blocks whose two residual branches start
at zero (the new block is the identity until it learns), and ``widen_mlp`` adds hidden units to every MLP whose
output weights start at zero. After either move the model gives exactly the same predictions, so training goes on
from where it was instead of starting over.

``Resources`` decides whether a move fits: it estimates the memory the grown model would need for training
(weights, gradients and the two AdamW moments, plus activations) and refuses a move that would take more than a set
share of the memory this machine has free right now, or that would make one training step slower than allowed.
"""

from __future__ import annotations

import math
import os
import random
import time
from typing import Optional

from .tensor import Tensor

BLOCK_KEYS = ("ln1_gamma", "ln1_beta", "attn_w_qkv", "attn_b_qkv", "attn_w_o", "attn_b_o",
              "ln2_gamma", "ln2_beta", "mlp_w_fc", "mlp_b_fc", "mlp_w_proj", "mlp_b_proj")


def _param(values, shape) -> Tensor:
    t = Tensor(list(values), tuple(shape), requires_grad=True)
    return t


def _gauss(rng: random.Random, n: int, std: float) -> list:
    return [rng.gauss(0.0, std) for _ in range(n)]


def n_params(cfg: dict) -> int:
    V, T, D, L = cfg["vocab_size"], cfg["block_size"], cfg["dim"], cfg["n_layers"]
    F = cfg.get("mlp_hidden") or cfg["mlp_mult"] * D
    per_block = 4 * D + D * 3 * D + 3 * D + D * D + D + D * F + F + F * D + D
    return V * D + T * D + L * per_block + 2 * D


def _register(model, name: str, t: Tensor) -> None:
    """Put ``t`` under its dotted name in the model's ordered parameters (replace, or add before the final norm)."""
    dotted = name.replace("blocks_", "blocks.", 1)
    i, k = dotted[len("blocks."):].split("_", 1)
    dotted = f"blocks.{i}.{k.replace('_', '.', 1)}"
    setattr(model, name, t)
    for n, (pname, _) in enumerate(model._params):
        if pname == dotted:
            model._params[n] = (dotted, t)
            return
    at = next(n for n, (pname, _) in enumerate(model._params) if pname.startswith("ln_f."))
    model._params.insert(at, (dotted, t))


def deepen(model, n_new: int = 1, seed: int = 0) -> None:
    """Append ``n_new`` blocks that are the identity at first (their two output projections are zero)."""
    cfg = model.config
    D = cfg["dim"]
    F = len(model.blocks[0]["mlp_b_fc"].data)
    rng = random.Random(seed * 7919 + cfg["n_layers"])
    for _ in range(n_new):
        i = cfg["n_layers"]
        init = {"ln1_gamma": ([1.0] * D, (D,)), "ln1_beta": ([0.0] * D, (D,)),
                "attn_w_qkv": (_gauss(rng, D * 3 * D, 0.02), (D, 3 * D)), "attn_b_qkv": ([0.0] * 3 * D, (3 * D,)),
                "attn_w_o": ([0.0] * D * D, (D, D)), "attn_b_o": ([0.0] * D, (D,)),
                "ln2_gamma": ([1.0] * D, (D,)), "ln2_beta": ([0.0] * D, (D,)),
                "mlp_w_fc": (_gauss(rng, D * F, 0.02), (D, F)), "mlp_b_fc": ([0.0] * F, (F,)),
                "mlp_w_proj": ([0.0] * F * D, (F, D)), "mlp_b_proj": ([0.0] * D, (D,))}
        block = {}
        for k in BLOCK_KEYS:
            t = _param(*init[k])
            _register(model, f"blocks_{i}_{k}", t)
            block[k] = t
        model.blocks.append(block)
        cfg["n_layers"] = i + 1


def widen_mlp(model, extra: int, seed: int = 0) -> None:
    """Give every MLP ``extra`` more hidden units; their output rows are zero, so nothing changes at first."""
    cfg = model.config
    D = cfg["dim"]
    rng = random.Random(seed * 104729 + extra)
    for i, b in enumerate(model.blocks):
        F = len(b["mlp_b_fc"].data)
        w = b["mlp_w_fc"].data
        new_fc = []
        for r in range(D):  # rows of [D, F] grow to [D, F + extra]
            new_fc += list(w[r * F:(r + 1) * F]) + _gauss(rng, extra, 0.02)
        t_fc = _param(new_fc, (D, F + extra))
        t_bfc = _param(list(b["mlp_b_fc"].data) + [0.0] * extra, (F + extra,))
        t_proj = _param(list(b["mlp_w_proj"].data) + [0.0] * (extra * D), (F + extra, D))
        for k, t in (("mlp_w_fc", t_fc), ("mlp_b_fc", t_bfc), ("mlp_w_proj", t_proj)):
            _register(model, f"blocks_{i}_{k}", t)
            b[k] = t
    cfg["mlp_hidden"] = len(model.blocks[0]["mlp_b_fc"].data)


def _available_memory() -> Optional[int]:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


class Resources:
    """Keeps a growing model inside what the machine can give it.

    ``memory_share``: the largest part of the memory free now that training may take.
    ``max_step_seconds``: the slowest training step allowed; the step time is assumed to grow with the parameters.
    ``max_params``: a hard ceiling, if any.
    ``time_budget``: the seconds the whole training may take; a move is refused when the steps left, at the
    slower pace of the grown model, would not fit in the time left.

    There is no fixed number of layers: on a larger machine the same rules let the network grow much deeper.
    """

    def __init__(self, memory_share: float = 0.5, max_step_seconds: Optional[float] = None,
                 max_params: Optional[int] = None, bytes_per_value: int = 8, time_budget: Optional[float] = None):
        self.memory_share = memory_share
        self.max_step_seconds = max_step_seconds
        self.max_params = max_params
        self.time_budget = time_budget  # seconds the whole training may take, if the machine is lent for a while
        self.started = time.time()
        self.bytes_per_value = bytes_per_value  # Genesis's tensors hold Python floats in arrays of doubles

    def training_bytes(self, cfg: dict, batch: int = 1) -> int:
        P = n_params(cfg)
        T, D, L = cfg["block_size"], cfg["dim"], cfg["n_layers"]
        F = cfg.get("mlp_hidden", cfg["mlp_mult"] * D)
        acts = batch * L * T * (12 * D + 2 * F + 2 * T * cfg["n_heads"])
        return (4 * P + acts) * self.bytes_per_value

    def allows(self, cfg_now: dict, cfg_next: dict, step_seconds: Optional[float] = None, batch: int = 1,
               steps_left: Optional[int] = None) -> tuple:
        """``(True, why)`` if growing from ``cfg_now`` to ``cfg_next`` fits, else ``(False, why)``."""
        need = self.training_bytes(cfg_next, batch)
        free = _available_memory()
        if free is not None:
            # memory already held by the current model is given back to the grown one
            budget = self.memory_share * (free + self.training_bytes(cfg_now, batch))
            if need > budget:
                return False, f"memory: needs {need >> 20} MiB, {int(budget) >> 20} MiB allowed"
        p_now, p_next = n_params(cfg_now), n_params(cfg_next)
        if self.max_params and p_next > self.max_params:
            return False, f"parameters: {p_next} above the ceiling {self.max_params}"
        if self.max_step_seconds and step_seconds:
            expected = step_seconds * p_next / p_now
            if expected > self.max_step_seconds:
                return False, f"time: a step would take about {expected:.2f} s, {self.max_step_seconds} s allowed"
        if self.time_budget and step_seconds and steps_left:
            left = self.time_budget - (time.time() - self.started)
            expected = steps_left * step_seconds * p_next / p_now
            if expected > left:
                return False, f"time: the {steps_left} steps left would take about {expected / 60:.0f} min, " \
                              f"{max(0, left) / 60:.0f} min left"
        return True, f"fits: {p_next} parameters, about {need >> 20} MiB for training"


def grow_plan(cfg: dict, kind: str, amount: int) -> dict:
    nxt = dict(cfg)
    if kind == "depth":
        nxt["n_layers"] = cfg["n_layers"] + amount
    else:
        nxt["mlp_hidden"] = cfg.get("mlp_hidden", cfg["mlp_mult"] * cfg["dim"]) + amount
    return nxt


def _carry_moments(opt, model, before: dict) -> None:
    """Give the optimizer the grown parameter list, keeping what it learned about the old weights.

    Unchanged tensors keep their moments. A widened tensor keeps the moments of its old values. A new value starts
    with no momentum and with the mean squared-gradient estimate of the tensor it extends or copies, so its first
    steps are as cautious as those of its neighbours (zeros there would make them very large)."""
    from array import array
    old = {id(p): (m, v) for p, m, v in zip(opt.params, opt.m, opt.v)}
    by_name = {name: old.get(id(t)) for name, t in before.items()}
    params, ms, vs = [], [], []
    for name, p in model.named_parameters():
        n = len(p.data)
        if id(p) in old:
            m, v = old[id(p)]
        else:
            src = by_name.get(name)
            if src is None:  # a new block: borrow the moments' scale from the same tensor of the last old block
                i, rest = name[len("blocks."):].split(".", 1)
                src = by_name.get(f"blocks.{int(i) - 1}.{rest}") or next(
                    (by_name[k] for k in by_name if k.endswith("." + rest) and by_name[k]), None)
                fill = (sum(src[1]) / len(src[1])) if src and len(src[1]) else 0.0
                m, v = array("d", [0.0]) * n, array("d", [fill]) * n
            else:  # widened: old values first (fc rows interleave, see widen_mlp)
                m0, v0 = src
                fill = sum(v0) / len(v0) if len(v0) else 0.0
                m, v = array("d", [0.0]) * n, array("d", [fill]) * n
                old_shape, new_shape = before[name].shape, p.shape
                if len(new_shape) == 2 and new_shape[0] == old_shape[0]:  # [D, F] -> [D, F + e]
                    F, G = old_shape[1], new_shape[1]
                    for r in range(old_shape[0]):
                        m[r * G:r * G + F] = m0[r * F:(r + 1) * F]
                        v[r * G:r * G + F] = v0[r * F:(r + 1) * F]
                else:  # [F] -> [F + e] or [F, D] -> [F + e, D]: the old values are a prefix
                    m[:len(m0)] = m0
                    v[:len(v0)] = v0
        params.append(p); ms.append(m); vs.append(v)
    opt.params, opt.m, opt.v = params, ms, vs


def shallow(model, n: int) -> None:
    """Remove the last ``n`` blocks (used to give memory back when the machine runs short)."""
    for _ in range(n):
        i = model.config["n_layers"] - 1
        prefix = f"blocks.{i}."
        model._params = [(name, t) for name, t in model._params if not name.startswith(prefix)]
        for k in BLOCK_KEYS:
            delattr(model, f"blocks_{i}_{k}")
        model.blocks.pop()
        model.config["n_layers"] = i


def _restore(model, opt, ckpt, rng) -> tuple:
    """Bring ``model`` and ``opt`` back to the restart point; returns ``(step, extra)``."""
    from .guard import rng_from_json
    saved, meta, moments = ckpt.load()
    if saved.config["n_layers"] > model.config["n_layers"]:
        deepen(model, saved.config["n_layers"] - model.config["n_layers"])
    elif saved.config["n_layers"] < model.config["n_layers"]:
        shallow(model, model.config["n_layers"] - saved.config["n_layers"])
    for (name, p), (sname, sp) in zip(model.named_parameters(), saved.named_parameters()):
        if name != sname or p.shape != sp.shape:
            raise ValueError("restart point does not match the model")
        p.data[:] = sp.data
    opt.params = model.parameters()
    opt.m, opt.v = [m for m, _ in moments], [v for _, v in moments]
    opt.t = meta["t"]
    rng.setstate(rng_from_json(meta["rng"]))
    return meta["step"], meta.get("extra", {})


def train_lm_growing(model, ids, steps: int, batch_size: int = 4, lr: float = 3e-3, seed: int = 0,
                     valid_ids=None, check_every: int = 1500, min_gain: float = 0.03, grow_layers: int = 2,
                     max_layers: Optional[int] = None, resources: Optional[Resources] = None, warmup: int = 0,
                     clip: float = 1.0, log=None, guard=None, checkpoint=None, save_every: int = 1000) -> dict:
    """Train like ``train_lm``, and let the network decide when to grow, while it looks after the machine.

    Every ``check_every`` steps the loss on ``valid_ids`` is measured. When it fell by less than ``min_gain``
    (relative) since the previous check, the model has stopped making good use of its size: it adds
    ``grow_layers`` identity blocks, if ``resources`` says the machine can hold and run the larger model. There is
    no fixed depth unless ``max_layers`` is given: the machine sets the ceiling.

    ``guard`` (a ``genesis.nn.guard.Guard``) reads the machine all through training and makes the batch smaller,
    uses fewer threads, pauses, or gives back the layers added last, so that the machine never runs out.
    ``checkpoint`` (a ``genesis.nn.guard.Checkpoint``) is written every ``save_every`` steps and when memory runs
    short; when one exists, training starts again from it. Growth and the guard's decisions are recorded in
    ``hist["growth"]`` and ``hist["guard"]``. The learning-rate schedule runs over the whole of ``steps``.
    """
    from . import backend
    from .optim import AdamW, clip_grad_norm, cosine_lr
    from .tensor import scale
    from .train import evaluate_lm
    ids = list(ids)
    resources = resources or Resources()
    win = min(model.config["block_size"], len(ids) - 1)
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr)
    hist = {"train_loss": [], "valid": [], "growth": [], "guard": [], "resumed_at": None}
    start_layers = model.config["n_layers"]
    state = {"batch": batch_size, "max_batch": batch_size, "threads": backend.set_threads(None),
             "max_threads": backend.set_threads(None)}
    last, t_step, first = None, None, 0
    if checkpoint is not None and checkpoint.exists():
        first, extra = _restore(model, opt, checkpoint, rng)
        last = extra.get("last")
        hist["resumed_at"] = first

    def save(step):
        if checkpoint is not None and (guard is None or guard.disk_ok()):
            checkpoint.save(model, opt, step, rng, {"last": last})

    def give_back():
        if model.config["n_layers"] - grow_layers < start_layers:
            return False
        before = dict(model.named_parameters())
        shallow(model, grow_layers)
        _carry_moments(opt, model, before)
        return True

    for step in range(first, steps):
        if guard is not None and guard.due():
            r = guard.watch(state, save=lambda: save(step), shrink=give_back)
            if r["actions"]:
                backend.set_threads(state["threads"])
                ev = {"step": step, "level": r["level"], "actions": r["actions"],
                      "mem_free_mib": None if r.get("mem_free") is None else r["mem_free"] >> 20,
                      "load": r.get("load")}
                hist["guard"].append(ev)
                if log is not None:
                    log({"step": step, "guard": ev, "n_layers": model.config["n_layers"]})
        t0 = time.time()
        opt.lr = cosine_lr(step, steps, lr, warmup)
        opt.zero_grad()
        total, B = 0.0, state["batch"]
        for _ in range(B):
            s = rng.randrange(len(ids) - win)
            loss = model.loss(ids[s:s + win], ids[s + 1:s + win + 1])
            scale(loss, 1.0 / B).backward()
            total += loss.item()
        clip_grad_norm(model.parameters(), clip)
        opt.step()
        dt = (time.time() - t0) * batch_size / B  # the time a full batch would take
        t_step = dt if t_step is None else 0.98 * t_step + 0.02 * dt
        rec = {"step": step + 1, "loss": total / B, "n_layers": model.config["n_layers"]}
        hist["train_loss"].append(rec["loss"])
        if valid_ids is not None and ((step + 1) % check_every == 0 or step + 1 == steps):
            nll = evaluate_lm(model, valid_ids)["nll"]
            hist["valid"].append({"step": step + 1, "nll": nll, "n_layers": model.config["n_layers"]})
            rec["valid_nll"] = nll
            slow = last is not None and (last - nll) / last < min_gain
            if slow and step + 1 < steps and (max_layers is None or model.config["n_layers"] < max_layers):
                nxt = grow_plan(model.config, "depth", grow_layers)
                ok, why = resources.allows(model.config, nxt, t_step, batch_size, steps - step - 1)
                event = {"step": step + 1, "from_layers": model.config["n_layers"], "allowed": ok, "why": why}
                if ok:
                    before = dict(model.named_parameters())
                    deepen(model, grow_layers, seed)
                    _carry_moments(opt, model, before)
                    event["to_layers"] = model.config["n_layers"]
                    event["params"] = model.n_params()
                hist["growth"].append(event)
                rec["growth"] = event
            last = nll
        if checkpoint is not None and (step + 1) % save_every == 0:
            save(step + 1)
        if log is not None:
            log(rec)
    return hist
