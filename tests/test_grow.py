import random

from genesis.nn import grow, serialize
from genesis.nn.models import TinyGPT


def _model():
    return TinyGPT(30, 16, 16, 2, 2, seed=3)


def test_deepen_and_widen_keep_the_predictions():
    m = _model()
    ids = [1, 4, 9, 2, 7]
    before = m.next_logits(ids)
    grow.deepen(m, 2)
    grow.widen_mlp(m, 8)
    after = m.next_logits(ids)
    assert max(abs(a - b) for a, b in zip(before, after)) < 1e-12
    assert m.config["n_layers"] == 4 and m.config["mlp_hidden"] == 72
    assert m.n_params() == grow.n_params(m.config)
    names = [n for n, _ in m.named_parameters()]
    assert names[-2:] == ["ln_f.gamma", "ln_f.beta"] and "blocks.3.mlp.w_proj" in names


def test_grown_model_saves_and_loads():
    m = _model()
    grow.deepen(m, 1)
    grow.widen_mlp(m, 4)
    m2 = serialize.loads(serialize.dumps(m))
    ids = [3, 3, 5]
    assert m2.next_logits(ids) == m.next_logits(ids)


def test_resources_refuse_what_does_not_fit():
    m = _model()
    big = grow.grow_plan(m.config, "depth", 10_000_000)
    ok, why = grow.Resources(memory_share=0.5).allows(m.config, big)
    assert not ok and why.startswith("memory")
    ok, why = grow.Resources(max_params=10).allows(m.config, grow.grow_plan(m.config, "depth", 1))
    assert not ok and why.startswith("parameters")
    ok, _ = grow.Resources(max_step_seconds=1.0).allows(m.config, grow.grow_plan(m.config, "depth", 1), 0.9)
    assert not ok
    ok, _ = grow.Resources().allows(m.config, grow.grow_plan(m.config, "depth", 1))
    assert ok


def test_training_grows_when_learning_slows_and_keeps_learning():
    rng = random.Random(0)
    ids = [rng.randrange(30) for _ in range(2000)]
    m = _model()
    h = grow.train_lm_growing(m, ids[:1600], 120, 2, 3e-3, valid_ids=ids[1600:], check_every=40, min_gain=10.0,
                              grow_layers=1, max_layers=3)
    assert [g["to_layers"] for g in h["growth"]] == [3]
    assert m.config["n_layers"] == 3
    assert all(x == x for x in h["train_loss"])  # no NaN after growing


def test_time_budget_stops_growth():
    m = _model()
    r = grow.Resources(time_budget=60.0)
    ok, why = r.allows(m.config, grow.grow_plan(m.config, "depth", 2), step_seconds=0.5, steps_left=1000)
    assert not ok and why.startswith("time")
    ok, _ = r.allows(m.config, grow.grow_plan(m.config, "depth", 2), step_seconds=0.001, steps_left=1000)
    assert ok
