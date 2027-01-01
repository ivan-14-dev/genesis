import json
import os
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from genesis import assistant

QDIR = os.environ.get("GENESIS_QWEN_DIR")


def test_each_message_goes_to_the_part_that_fits():
    k = assistant.Brain.kind
    assert k("1, 1, 2, 5, 14, 42") == "sequence"
    assert k('{"train": [], "test": []}') == "grid"
    assert k("Tom has 3 apples and buys 5 more each day for 4 days. How many apples does he have?") == "word problem"
    assert k("Bonjour, qui es-tu ?") == "conversation"


def test_sequences_and_grids_are_answered_by_genesis():
    brain = assistant.Brain(qwen_dir="/nonexistent")
    r = brain.answer("2, 4, 6, 8, 10, 12")
    assert "14" in r["answer"] and r["by"].startswith("Genesis")
    task = {"train": [{"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
                      {"input": [[0, 0], [2, 0]], "output": [[0, 0], [0, 2]]}],
            "test": [{"input": [[3, 0], [0, 0]]}]}
    r = brain.answer(json.dumps(task))
    assert "3" in r["answer"] and r["by"] == "Genesis, grilles"


def test_without_qwen_genesis_says_what_it_can_do():
    brain = assistant.Brain(qwen_dir="/nonexistent")
    if brain.qwen_available():
        pytest.skip("Qwen is installed in the default place")
    r = brain.answer("Raconte-moi une histoire.")
    assert "suite" in r["answer"] and r["details"] == {"qwen": False}


def _serve(brain):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
    srv.RequestHandlerClass = assistant.make_handler(brain, assistant.allowed_hosts("127.0.0.1", srv.server_port))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _post(port, body, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ask", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_the_page_and_the_api():
    srv = _serve(assistant.Brain(qwen_dir="/nonexistent"))
    port = srv.server_port
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert r.status == 200 and "Content-Security-Policy" in r.headers and b"Genesis" in r.read()
        code, body = _post(port, {"text": "1, 2, 4, 8, 16, 32"})
        last = json.loads(body.strip().splitlines()[-1])
        assert code == 200 and last["done"] and "64" in last["answer"]
        assert _post(port, {"text": "1, 2, 4, 8, 16"}, {"Origin": "http://evil.example"})[0] == 403
        assert _post(port, {"text": ""})[0] == 400
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/info", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 421
    finally:
        srv.shutdown()


@pytest.mark.skipif(not QDIR, reason="Qwen's weights are not downloaded")
def test_qwen_answers_a_question_word_by_word():
    brain = assistant.Brain(qwen_dir=QDIR)
    pieces = []
    r = brain.answer("What is the capital of France? Answer in one word.", pieces.append)
    assert "Paris" in r["answer"] and pieces and r["by"].startswith("Qwen3")
