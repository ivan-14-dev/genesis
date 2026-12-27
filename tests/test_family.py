import json

from genesis import family
from genesis.agent import Genesis
from genesis.chat import ChatEngine


def test_every_reply_names_the_module_that_produced_it(tmp_path):
    agent = Genesis(str(tmp_path / "m.db"))
    try:
        chat = ChatEngine(agent)
        cid = chat.new_conversation("en")["id"]
        assert chat.send(cid, "3, 7, 11, 15, 19, 23", "en")["reply"]["meta"]["module"] == "induction 1.1.0"
        assert chat.send(cid, "Mary moved to the bathroom.", "en")["reply"]["meta"]["module"] == "reader 1.0.0"
        assert chat.send(cid, "Zog is a dax", "en")["reply"]["meta"]["module"] == "logic 1.0.0"
        assert chat.send(cid, "hello", "en")["reply"]["meta"]["module"] == "language 1.0.0"
    finally:
        agent.close()
    assert family.module_for("discourse") == "orchestrator"
    assert family.module_for("object-select") == "grounding"
    assert family.module_for("refused") == "governance"


def test_a_changed_module_is_logged_never_silent(tmp_path):
    db = str(tmp_path / "m.db")
    agent = Genesis(db)
    assert agent.ltm.get_meta("family") == family.manifest()
    stored = agent.ltm.get_meta("family")
    stored["reader"] = {**stored["reader"], "version": "0.9.0", "digest": "old"}
    agent.ltm.set_meta("family", stored)
    agent.ltm.commit()
    agent.close()
    again = Genesis(db)
    try:
        history = again.ltm.get_meta("family_history")
        assert history[-1]["changes"] == [{"module": "reader", "from": "0.9.0", "to": "1.0.0", "digest_from": "old",
                                           "digest_to": family.digest(family.BY_NAME["reader"])}]
        assert again.ltm.get_meta("family") == family.manifest()
    finally:
        again.close()


def _report(solved, shown=14, when="2026-12-26T00:00:00Z"):
    return {"environment": {"measured_at": when, "genesis_commit": "abc"},
            "suites": {"oeis": {"shown": shown, "summary": {"genesis": {"solved": solved, "of": 100,
                                                                        "rate": solved / 100}}},
                       "babi": {"status": "missing"}}}


def test_compare_refuses_a_regression_and_scorecard_keeps_the_reference_test(tmp_path):
    assert family.compare(_report(30), _report(32))["ok"]
    worse = family.compare(_report(30), _report(29))
    assert not worse["ok"] and worse["regressions"] == ["induction"]
    assert family.compare(_report(30), _report(10, shown=25))["modules"]["induction"]["note"] == "not comparable"
    paths = []
    for i, rep in enumerate([_report(30), _report(12, shown=25, when="2026-12-27T00:00:00Z")]):
        p = tmp_path / f"r{i}.json"
        p.write_text(json.dumps(rep))
        paths.append(str(p))
    card = family.scorecard(paths)
    assert card["induction"]["solved"] == 30 and card["induction"]["report"] == "r0.json"
