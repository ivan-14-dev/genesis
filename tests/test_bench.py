import json
import os
import time

from genesis.__main__ import main
from genesis.bench import arc, babi, oeis
from genesis.bench.common import run_isolated

SEQ = """%I A000045 M0692 N0256
%S A000045 0,1,1,2,3,5,8,13,21,34,55,89,144,233,377,610,987,1597,2584,4181,6765,10946,
%T A000045 17711,28657,46368
%N A000045 Fibonacci numbers.
%K A000045 nonn,core,nice,easy
"""


def _write_seq(root, seq_id, terms, keywords="nonn"):
    d = os.path.join(root, "seq", seq_id[:4])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, seq_id + ".seq"), "w") as fh:
        fh.write(f"%S {seq_id} {','.join(map(str, terms))}\n%K {seq_id} {keywords}\n")


def test_seq_file_is_parsed_terms_and_keywords_only():
    s = oeis.parse_seq(SEQ)
    assert s["id"] == "A000045"
    assert s["terms"][:8] == [0, 1, 1, 2, 3, 5, 8, 13] and s["terms"][-1] == 46368
    assert s["keywords"] == ["nonn", "core", "nice", "easy"]
    assert oeis.parse_seq("%S A000001 -3,-1,1\n")["terms"] == [-3, -1, 1]
    assert oeis.parse_seq("%N A000001 no terms here\n") is None


def test_sample_is_fixed_by_the_seed_and_nested():
    ids = [f"seq/A{i // 1000:03d}/A{i:06d}.seq" for i in range(2000)]
    a, b = oeis.sample_ids(ids, 50, 7), oeis.sample_ids(list(reversed(ids)), 50, 7)
    assert a == b and len(a) == 50
    assert set(oeis.sample_ids(ids, 20, 7)) <= set(a)
    assert oeis.sample_ids(ids, 50, 8) != a


def test_baselines_continue_what_they_claim():
    squares = [i * i for i in range(14)]
    assert oeis.baseline_differences(squares, 3) == [196, 225, 256]
    fib = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
    assert oeis.baseline_linear_recurrence(fib, 2) == [377, 610]
    affine = [3]
    while len(affine) < 14:
        affine.append(3 * affine[-1] - 2)
    assert oeis.baseline_linear_recurrence(affine, 1) == [3 * affine[-1] - 2]
    assert oeis.baseline_repeat_last([1, 2, 7], 2) == [7, 7]
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    assert oeis.baseline_linear_recurrence(primes, 1) != [47]


def test_genesis_solves_an_easy_sequence_from_its_prefix():
    item = {"id": "A005408", "terms": [2 * i + 1 for i in range(19)], "keywords": ["easy"]}
    res = oeis.solve_with_genesis(item)
    assert res["solved"] and res["predicted"] == [29, 31, 33, 35, 37]


def test_oeis_suite_reports_genesis_and_baselines(tmp_path):
    root = str(tmp_path)
    _write_seq(root, "A000001", [3 * i + 2 for i in range(20)], "nonn,easy")
    _write_seq(root, "A000002", [7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5, 2, 3, 5, 3, 6], "cons")
    _write_seq(root, "A000003", [1, 2, 3], "nonn")  # too short: skipped
    rep = oeis.run(root, n=10, timeout=60, workers=2)
    assert rep["skipped_too_short"] == 1
    s = rep["summary"]
    assert s["genesis"]["of"] == 2 and s["genesis"]["solved"] >= 1
    assert s["baselines"]["differences"]["solved"] == 1
    assert s["genesis_on_easy"] == {"solved": 1, "of": 1, "rate": 1.0}


def _slow(x):
    time.sleep(x)
    return {"status": "done", "x": x}


def _boom(x):
    raise ValueError("bad item")


def test_isolated_runner_stops_slow_items_and_reports_errors():
    out = run_isolated(_slow, [0, 5, 0], timeout=1.0, workers=2)
    assert out[0]["status"] == "done" and out[2]["status"] == "done"
    assert out[1]["status"] == "timeout"
    err = run_isolated(_boom, [1], timeout=5)
    assert err[0]["status"] == "error" and "bad item" in err[0]["error"]


def _arc_dir(tmp_path):
    d = tmp_path / "data" / "evaluation"
    d.mkdir(parents=True)
    task = {"train": [{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]},
                      {"input": [[5, 0, 0]], "output": [[0, 0, 5]]}],
            "test": [{"input": [[7, 8, 9]], "output": [[9, 8, 7]]}]}
    (d / "abcd1234.json").write_text(json.dumps(task))
    return str(tmp_path)


def test_arc_suite_scores_genesis_grid_programs_and_baselines(tmp_path):
    rep = arc.run(_arc_dir(tmp_path))
    assert rep["summary"]["genesis"] == {"solved": 1, "of": 1, "rate": 1.0, "status": "attempted", "answered": 1}
    assert rep["items"][0]["genesis"]["status"] == "answered"
    assert rep["summary"]["baselines"]["symmetry"]["solved"] == 1
    assert rep["summary"]["baselines"]["identity"]["solved"] == 0


STORY = """1 Nala is a cat.
2 All cats are animals.
3 Is Nala an animal?\tyes\t1 2
1 Mary moved to the bathroom.
2 Where is Mary? \tbathroom\t1
"""


def test_babi_stories_are_parsed_and_scored_strictly():
    stories = babi.parse(STORY)
    assert len(stories) == 2
    assert stories[0]["lines"][2] == ("q", "Is Nala an animal?", "yes")
    assert babi.answer_from_reply({"intent": "semantic-query", "status": "supported"}) == "yes"
    assert babi.answer_from_reply({"intent": "semantic-query", "status": "unknown"}) is None
    assert babi.answer_from_reply({"intent": "unknown-topic"}) is None
    first = babi.read_story_with_genesis(stories[0])["answers"]
    assert first == [{"question": "Is Nala an animal?", "expected": "yes", "answer": "yes", "correct": True}]
    second = babi.read_story_with_genesis(stories[1])["answers"]  # read by the story reader
    assert second[0]["answer"] == "bathroom" and second[0]["correct"]
    assert babi.read_story_with_genesis({"lines": [("s", "The moon whispered to the sea.", None),
                                                   ("q", "Where is the moon?", "sea")]})["answers"][0]["answer"] is None


def test_babi_suite_and_cli_write_one_report(tmp_path):
    en = tmp_path / "babi" / "tasks_1-20_v1-2" / "en"
    en.mkdir(parents=True)
    (en / "qa6_yes-no-questions_test.txt").write_text(STORY)
    (en / "qa6_yes-no-questions_train.txt").write_text("1 Bob is here.\n2 Is Bob here?\tyes\t1\n")
    rep = babi.run(str(en.parent), questions_per_task=10, workers=2)
    t = rep["tasks"][0]
    assert t["task"] == 6 and t["questions"] == 2
    assert t["genesis"] == {"correct": 2, "answered": 2}
    assert t["majority_baseline"] == {"answer": "yes", "correct": 1}
    _arc_dir(tmp_path / "ARC-AGI")
    out = tmp_path / "report.json"
    assert main(["eval", "run", "--data", str(tmp_path), "--suite", "arc", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["suites"]["arc"]["summary"]["genesis"]["solved"] == 1
    assert "genesis_commit" in report["environment"]
