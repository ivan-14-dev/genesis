"""Offline smoke test on a moved, fresh kit. Only connects to its own loopback server."""
import argparse
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request


QUESTION = "Qu’est-ce qui a retardé le carénage ?"
DOCUMENT = "Au chantier, un treuil grippé retarde le levage ; le carénage attendra à cause de la marée haute."


def check(bundle):
    if (bundle / "state").exists():
        raise ValueError("use a fresh kit, never an initialized memory")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        kit = root / "removable drive"
        shutil.copytree(bundle, kit)
        host_home = root / "empty-home"
        host_home.mkdir()
        env = {**os.environ, "HOME": str(host_home)}
        cmd = [sys.executable, "-IS", str(kit / "launch.py")]
        def run(*args):
            return subprocess.check_output([*cmd, *args], env=env, cwd=root, text=True, timeout=60)

        identity = json.loads(run("init", "--json"))
        assert Path(identity["db"]).parent == kit / "state"
        cli = json.loads(run("pilot", "cause", "--instruction", QUESTION, "--text", DOCUMENT, "--event", "carénage"))
        assert cli["meta"]["status"] == "extract" and "la marée haute" in cli["text"]
        with subprocess.Popen([*cmd, "start", "--port", "0"], env=env, cwd=root, stdout=subprocess.PIPE,
                              bufsize=0) as server:
            try:
                # Read binary/unbuffered so select also observes the second startup line.
                with selectors.DefaultSelector() as selector:
                    selector.register(server.stdout, selectors.EVENT_READ)
                    for _ in range(12):  # the sign-in line, the hardware report, then the URL
                        if not selector.select(timeout=45):
                            raise RuntimeError("portable server startup timeout")
                        line = server.stdout.readline().decode()
                        match = re.search(r" on (http://127\.0\.0\.1:\d+/)", line)
                        if match:
                            break
                    else:
                        raise RuntimeError("portable server did not announce a loopback URL")
                base = match[1]
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                def request(route, payload=None):
                    req = urllib.request.Request(base + route, None if payload is None else json.dumps(payload).encode(),
                                                 headers={"Content-Type": "application/json",
                                                          "Authorization": "Bearer " + identity["password"]})
                    with opener.open(req, timeout=45) as res:
                        return res.read()
                assert b'id="compose-form"' in request("")
                cid = json.loads(request("api/conversations", {"lang": "fr"}))["id"]
                conv = f"api/conversations/{cid}"
                reply = json.loads(request(conv + "/messages", {"mode": "cause", "text": QUESTION,
                                   "document": DOCUMENT, "event": "carénage"}))["reply"]
                assert cli == {"text": reply["text"], "meta": reply["meta"]}
                assert json.loads(request(conv))["messages"][-1]["text"] == cli["text"]
            finally:
                if server.poll() is None:
                    server.send_signal(signal.SIGINT)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
                        raise
        assert server.returncode == 0
        assert not list(host_home.iterdir())
        assert not list((kit / "state").glob("kernels-*"))
        assert (kit / "state/admin.key").stat().st_mode & 0o077 == 0
        assert not json.loads(run("init", "--json"))["created"]
    print("Portable CLI, web UI, authenticated API, persistent private state: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    check(parser.parse_args().bundle)
