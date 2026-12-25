"""Exact sources: sequences that are the world's own values (typed by a person, published), never corrupted."""

import os

from genesis.agent import Genesis
from genesis.chat import UserSequenceAdapter


class NoisyUserSequence(UserSequenceAdapter):
    exact_source = False


def _learn(tmp_path, terms, adapter=UserSequenceAdapter, k=5):
    os.makedirs(tmp_path, exist_ok=True)
    agent = Genesis(os.path.join(str(tmp_path), "m.db"))
    try:
        agent.live(adapter(agent, "b", "b/s", terms), len(terms), "curiosity", stop_when_idle=False)
        lr = agent.learners["b/s"]
        top = lr.best()[0]
        return lr.status(), str(top.expr) if top else None, agent.rollout_sequence("b/s", k), lr
    finally:
        agent.close()


def test_a_rule_that_misses_a_late_term_is_not_validated_on_an_exact_source(tmp_path):
    late = [1] * 10 + [2] + [1] * 3
    status, rule, _, _ = _learn(tmp_path / "exact", late)
    assert rule == "1" and status == "candidate"
    # Where observations may be corrupted, the same miss is read as noise, as before.
    assert _learn(tmp_path / "noisy", late, NoisyUserSequence)[0] == "validated"


def test_a_few_irregular_first_terms_do_not_block_validation(tmp_path):
    status, rule, future, _ = _learn(tmp_path, [7, 3] + [2 * i + 1 for i in range(2, 14)])
    assert status == "validated" and rule == "(x[t-1] + 2)"
    assert future == [29, 31, 33, 35, 37]


def test_longer_and_larger_linear_recurrences_on_an_exact_source(tmp_path):
    a = [1] * 5
    while len(a) < 19:
        a.append(a[-1] + a[-5])
    _, rule, future, _ = _learn(tmp_path / "lag5", a[:14])
    assert rule == "(x[t-1] + x[t-5])" and future == a[14:]
    b = [0, 5]  # 10^n - 5^n
    while len(b) < 19:
        b.append(15 * b[-1] - 50 * b[-2])
    status, _, future, _ = _learn(tmp_path / "coef", b[:14])
    assert status == "validated" and future == b[14:]


def test_exactness_survives_a_restart(tmp_path):
    db = os.path.join(str(tmp_path), "m.db")
    agent = Genesis(db)
    agent.live(UserSequenceAdapter(agent, "b", "b/s", [3 * i for i in range(10)]), 10, "curiosity",
               stop_when_idle=False)
    assert agent.learners["b/s"].cfg.exact_source
    agent.close()
    again = Genesis(db)
    try:
        cfg = again.learners["b/s"].cfg
        assert cfg.exact_source and "x[t-5]" in cfg.linear_extra_vars
    finally:
        again.close()
