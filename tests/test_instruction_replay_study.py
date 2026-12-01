from tools import evaluate_instruction_replay as study


def test_retention_reports_replaced_success_as_lost_even_when_totals_match():
    r = study.outcomes({"before": {"value": {1, 5}}, "after": {"value": {3, 5}}}, "before")
    assert r["after"]["value"] == {"correct": 2, "kept": 1, "lost": [1], "gained": [3]}


def test_crossed_wording_changes_only_one_input_at_a_time():
    groups = study.read_reserve(study.STUDY / "reserve.json", study.DATA)
    cases = {(kind, group, variant): (q, doc, gold)
             for _, kind, group, variant, q, doc, gold in study.fresh_cases(groups)}
    for i, data in enumerate(groups):
        for variant in (0, 1):
            q, doc, gold = cases["cause_familiar", i, variant]
            alt, text, target = cases["cause_both", i, variant]
            assert alt != q and doc != text and target == gold
            assert cases["cause_question", i, variant] == (alt, doc, gold)
            assert cases["cause_document", i, variant] == (q, text, gold)
            assert text.count(gold) == 1
            before, after = cases["code_familiar", i, variant], cases["code_new", i, variant]
            assert before[0] != after[0] and before[1:] == after[1:]
            assert after[1] == data["name"]
        assert cases["cause_both", i, 0][2] != cases["cause_both", i, 1][2]
