import json

from genesis import word_problems as W
from genesis.bench import gsm8k


def test_reads_numbers_and_number_words():
    qs, qwords = W.read("Tom has 3 dozen eggs and gives half of them away. How many eggs does he keep?")
    values = [q.value for q in qs if q.kind != "const"]
    assert 3 in values and 12 in values and 2 in values
    assert "eggs" in qwords


def test_gold_answer():
    assert W.gold_answer("He has 4+3=<<4+3=7>>7 apples.\n#### 7") == 7
    assert W.gold_answer("#### 1,200") == 1200


def test_learns_a_two_step_calculation_from_worked_solutions():
    train = []
    for a, b, c in [(3, 4, 2), (5, 6, 3), (2, 9, 4), (7, 3, 5), (8, 2, 6), (4, 7, 3)] * 3:
        train.append({"question": f"Ann buys {a} boxes with {b} pens in each box. She loses {c} pens. "
                                  "How many pens does she have?",
                      "answer": f"{a}*{b}=<<{a}*{b}={a * b}>>{a * b} pens. {a * b}-{c}=<<{a * b}-{c}={a * b - c}>>"
                                f"{a * b - c}\n#### {a * b - c}"})
    w = W.train(train, epochs=3)
    r = W.solve("Bob buys 6 boxes with 5 pens in each box. He loses 4 pens. How many pens does he have?", w)
    assert r is not None and r["answer"] == 26
    assert len(r["steps"]) == 2


def test_shipped_weights_solve_a_problem():
    r = W.solve("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                "How many clips did Natalia sell altogether in April and May?")
    assert r is not None and r["answer"] == 72


def test_bench_runs_on_a_tiny_split(tmp_path):
    d = tmp_path / "grade_school_math" / "data"
    d.mkdir(parents=True)
    rows = [{"question": "Sam has 2 apples and buys 3 more apples. How many apples does Sam have?",
             "answer": "2+3=<<2+3=5>>5\n#### 5"}]
    (d / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = gsm8k.run(str(tmp_path))
    assert res["summary"]["genesis"]["of"] == 1
    assert res["summary"]["baselines"]["sum_of_numbers"]["solved"] == 1
