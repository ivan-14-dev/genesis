import json
import threading
from http.server import HTTPServer

import pytest

from genesis import chat_server, hardware
from genesis.agent import Genesis
from genesis.chat import ChatEngine
from tests.test_security import _http


@pytest.fixture
def port(tmp_path):
    ready, box = threading.Event(), {}

    def run():
        a = Genesis(str(tmp_path / "api.db"))
        srv = HTTPServer(("127.0.0.1", 0), chat_server.make_handler(ChatEngine(a), (), None))
        box.update(srv=srv, port=srv.server_port)
        ready.set()
        try:
            srv.serve_forever(poll_interval=0.05)
        finally:
            srv.server_close()
            a.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(10)
    yield box["port"]
    box["srv"].shutdown()
    t.join(10)


def test_sequence_skill_answers_and_refuses_to_guess(port):
    st, body, _ = _http(port, "POST", "/api/v1/sequence", {"terms": [1, 1, 2, 5, 14, 42, 132, 429, 1430], "k": 3})
    assert st == 200 and body["next"] == [4862, 16796, 58786] and body["rule"]["family"] in ("holonomic", "arithmetic function")
    st, body, _ = _http(port, "POST", "/api/v1/sequence", {"terms": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]})
    assert st == 200 and body["next"] is None
    assert _http(port, "POST", "/api/v1/sequence", {"terms": [1, 2]})[0] == 400
    assert _http(port, "POST", "/api/v1/sequence", {"terms": [1, 2, 3, 4, "x"]})[0] == 400


def test_grid_skill_validates_its_input(port):
    task = {"train": [{"input": [[1, 2]], "output": [[2, 1]]}, {"input": [[3, 4]], "output": [[4, 3]]}],
            "test": [{"input": [[5, 6]]}]}
    st, body, _ = _http(port, "POST", "/api/v1/grid", task)
    assert st == 200 and [[6, 5]] in [a["grid"] for a in body["answers"][0]]
    bad = {"train": [{"input": [[10]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    assert _http(port, "POST", "/api/v1/grid", bad)[0] == 400


def test_hardware_report(port):
    st, body, _ = _http(port, "GET", "/api/v1/hardware")
    assert st == 200 and body["cores"] >= 1 and body["plan"]["profile"] in hardware.PROFILES
    assert body["gpu"]["used"] is False


def test_profiles_fit_the_machine():
    small = {"cores": 1, "memory_gb": 0.5}
    big = {"cores": 16, "memory_gb": 64}
    assert hardware.profile(small) == "device" and hardware.plan(small)["threads"] == 1
    assert hardware.profile(big) == "server" and hardware.plan(big)["threads"] == 8
    assert hardware.profile({"cores": 4, "memory_gb": 8}) == "desktop"
    json.dumps(hardware.detect())
