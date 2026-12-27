"""Plug GENESIS behind any chatbot: a tiny webhook that relays each user message to GENESIS and returns its reply.

Messaging platforms (a website widget, Telegram, WhatsApp Business, Slack...) all send a user's message to a web
address you give them and expect the reply back. This bridge is that address. It keeps one GENESIS conversation per
chat user, so GENESIS remembers what each person taught it. Standard library only.

    genesis start                                                   # GENESIS on 127.0.0.1:8766
    GENESIS_TOKEN=... python examples/chatbot_bridge.py             # the bridge on 127.0.0.1:8780
    curl -s localhost:8780/message -H 'Content-Type: application/json' \\
         -d '{"user": "ivan", "text": "1, 1, 2, 5, 14, 42, 132, 429"}'

Adapt ``handle`` to the platform's message format; put the platform's own secret check in ``authorised``. The
GENESIS token stays on this machine and is never sent to the platform.
"""

import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GENESIS = os.environ.get("GENESIS_URL", "http://127.0.0.1:8766")
TOKEN = os.environ.get("GENESIS_TOKEN", "")
BRIDGE_SECRET = os.environ.get("BRIDGE_SECRET", "")  # the secret your platform sends with each call, if any
conversations: dict = {}  # chat user -> GENESIS conversation id


def call(path: str, body: dict) -> dict:
    req = urllib.request.Request(GENESIS + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def reply_to(user: str, text: str, lang: str = "fr") -> str:
    if user not in conversations:
        conversations[user] = call("/api/conversations", {"lang": lang})["id"]
    answer = call(f"/api/conversations/{conversations[user]}/messages", {"text": text, "lang": lang})
    return answer["reply"]["text"]


def authorised(headers) -> bool:
    return not BRIDGE_SECRET or headers.get("X-Bridge-Secret") == BRIDGE_SECRET


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/message" or not authorised(self.headers):
            self.send_error(404 if self.path != "/message" else 403)
            return
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= 16 * 1024:
            self.send_error(413)
            return
        try:
            msg = json.loads(self.rfile.read(n))
            out = {"reply": reply_to(str(msg["user"])[:64], str(msg["text"])[:2000], msg.get("lang", "fr"))}
            code = 200
        except (KeyError, ValueError):
            out, code = {"error": "expected {\"user\": ..., \"text\": ...}"}, 400
        except OSError as exc:
            out, code = {"error": f"GENESIS unreachable: {exc}"}, 502
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("BRIDGE_PORT", "8780"))), Handler).serve_forever()
