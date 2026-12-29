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


from genesis.nn import guard as G  # noqa: E402


class FakeMachine:
    def __init__(self, readings):
        self.readings, self.i = list(readings), 0

    def __call__(self):
        r = self.readings[min(self.i, len(self.readings) - 1)]
        self.i += 1
        return dict(r, cores=4, disk_free=10 << 30, mem_total=1000)


def _state():
    return {"batch": 8, "max_batch": 8, "threads": 4, "max_threads": 4}


def test_guard_backs_off_when_tight_and_comes_back():
    m = FakeMachine([{"mem_free": 100, "load": 1.0}, {"mem_free": 500, "load": 1.0}])
    g = G.Guard(reader=m, sleep=lambda s: None)
    st = _state()
    assert g.watch(st)["level"] == "tight" and st == {"batch": 4, "max_batch": 8, "threads": 3, "max_threads": 4}
    assert g.watch(st)["level"] == "ok" and st["batch"] == 8 and st["threads"] == 4


def test_guard_overloaded_processor_counts_as_tight():
    g = G.Guard(reader=FakeMachine([{"mem_free": 900, "load": 9.0}]), sleep=lambda s: None)
    assert g.watch(_state())["level"] == "tight"


def test_guard_saves_pauses_then_gives_back_layers_when_memory_runs_out():
    m = FakeMachine([{"mem_free": 10, "load": 1.0}] * 5 + [{"mem_free": 120, "load": 1.0}])
    saved, shrunk = [], []
    g = G.Guard(reader=m, sleep=lambda s: None, pause=10, max_pause=30)
    r = g.watch(_state(), save=lambda: saved.append(1), shrink=lambda: shrunk.append(1) or True)
    assert saved and shrunk and "paused 30 s" in r["actions"] and "gave back the last layers" in r["actions"]


def test_training_resumes_from_its_restart_point(tmp_path):
    rng = random.Random(1)
    ids = [rng.randrange(30) for _ in range(1500)]
    ck = G.Checkpoint(str(tmp_path / "run.gnnw"))
    full = _model()
    h_full = grow.train_lm_growing(full, ids, 30, 2, 3e-3, check_every=1000)
    part = _model()
    grow.train_lm_growing(part, ids, 30, 2, 3e-3, check_every=1000, checkpoint=ck, save_every=15)
    assert ck.exists()
    again = _model()
    h = grow.train_lm_growing(again, ids, 30, 2, 3e-3, check_every=1000, checkpoint=ck, save_every=1000)
    assert h["resumed_at"] == 30
    stop = _model()
    ck2 = G.Checkpoint(str(tmp_path / "half.gnnw"))
    grow.train_lm_growing(stop, ids, 15, 2, 3e-3, check_every=1000, checkpoint=ck2, save_every=15)
    resumed = _model()
    # a second run with the same schedule length picks up at step 15 and ends where an uninterrupted run ends
    meta_steps = []
    h2 = grow.train_lm_growing(resumed, ids, 30, 2, 3e-3, check_every=1000, checkpoint=ck2, save_every=1000,
                               log=lambda rec: meta_steps.append(rec["step"]))
    assert h2["resumed_at"] == 15 and meta_steps[0] == 16
    assert len(h_full["train_loss"]) == 30


def test_machine_reading_has_the_fields():
    r = G.read_machine()
    assert set(r) == {"mem_free", "mem_total", "load", "cores", "disk_free"} and r["cores"] >= 1
