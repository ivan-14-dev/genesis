import random
from array import array

import pytest

from genesis.nn import backend, devices as D, grow
from genesis.nn.models import TinyGPT
from genesis.resource_agent import ResourceAgent


def _mats(m, k, n, seed=0):
    rng = random.Random(seed)
    return array("d", [rng.gauss(0, 1) for _ in range(m * k)]), array("d", [rng.gauss(0, 1) for _ in range(k * n)])


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
def test_split_over_devices_is_bit_identical(ta, tb):
    a, b = _mats(64, 40, 30)
    ref = backend._cpu_ops().matmul(a, b, 64, 40, 30, ta, tb, None, False)
    plan = D.Plan([D.SimulatedGpu("card 0", speed=2), D.SimulatedGpu("card 1", speed=3)], min_flops=0)
    assert list(plan.matmul(a, b, 64, 40, 30, ta, tb)) == list(ref)
    acc = array("d", [0.5] * (64 * 30))
    ref2 = backend._cpu_ops().matmul(a, b, 64, 40, 30, ta, tb, array("d", acc), True)
    assert list(plan.matmul(a, b, 64, 40, 30, ta, tb, array("d", acc), True)) == list(ref2)
    assert all(v > 0 for v in plan.stats.values())


def test_full_or_failing_card_falls_back_to_the_processor():
    a, b = _mats(64, 40, 30, 1)
    ref = backend._cpu_ops().matmul(a, b, 64, 40, 30, False, False, None, False)
    tiny = D.SimulatedGpu("tiny card", memory_bytes=1000)
    broken = D.SimulatedGpu("broken card", fail_after=0)
    plan = D.Plan([tiny, broken], min_flops=0)
    assert list(plan.matmul(a, b, 64, 40, 30)) == list(ref)
    assert {e["device"] for e in plan.events} == {"tiny card", "broken card"}
    assert {e["error"] for e in plan.events} == {"DeviceFull", "RuntimeError"}
    assert plan._active() == [(plan.devices[0], plan.weights[0])]  # both set aside for a while


def test_training_through_cpu_and_two_cards_gives_the_same_weights():
    rng = random.Random(2)
    ids = [rng.randrange(30) for _ in range(800)]

    def train():
        m = TinyGPT(30, 16, 16, 2, 2, seed=5)
        grow.train_lm_growing(m, ids, 8, 2, 3e-3, check_every=1000)
        return [list(p.data) for p in m.parameters()]

    cpu = train()
    plan = D.Plan([D.SimulatedGpu("card 0"), D.SimulatedGpu("card 1")], min_flops=0)
    D.use(plan)
    try:
        assert backend.ops().matmul == plan.matmul
        split = train()
    finally:
        D.use(None)
    assert backend.ops() is backend._cpu_ops()
    assert split == cpu and sum(plan.stats.values()) > 0 and plan.stats["card 0"] > 0


def test_the_agent_picks_the_devices(tmp_path):
    a = ResourceAgent(root=str(tmp_path), run=lambda args: None, disk_paths=())
    plan, rep = a.compute_plan("auto", gpus=[])
    assert [d.name for d in plan.devices] == ["processor"] and "no graphics card" in rep["using"]
    cards = [D.SimulatedGpu("card 0"), D.SimulatedGpu("card 1")]
    plan, rep = a.compute_plan("cpu+gpu", gpus=cards, bench_n=32)
    assert [d.name for d in plan.devices] == ["processor", "card 0", "card 1"] and len(rep["speed_vs_processor"]) == 3
    plan, rep = a.compute_plan("gpu", gpus=cards, bench_n=32)
    assert rep["speed_vs_processor"][0] == 0.0
    a2, b2 = _mats(128, 128, 128, 3)  # large enough to be worth sending to a card
    assert list(plan.matmul(a2, b2, 128, 128, 128)) == list(backend._cpu_ops().matmul(a2, b2, 128, 128, 128))
    assert plan.stats["processor"] == 0  # the cards did all of it
    plan, rep = a.compute_plan("cpu", gpus=cards)
    assert [d.name for d in plan.devices] == ["processor"]


def test_no_real_card_here_is_reported_honestly():
    assert isinstance(D.find_gpus(), list)
