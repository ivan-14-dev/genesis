"""ChatGPT-style web entry point to GENESIS (stdlib only).

``python -m genesis chat --db runs/demo.db`` serves a single page and a small JSON API:

    GET  /api/status                         stage and memory counts
    GET  /api/whoami                         identity, role and permissions under the admin policy
    POST /api/login                          {"user": "...", "password": "..."} -> session cookie
    POST /api/logout                         clears the session cookie
    GET  /api/conversations                  the caller's conversations (most recent first)
    POST /api/conversations                  {"lang": "fr"|"en"} -> new conversation
    GET  /api/conversations/<id>             messages of one of the caller's conversations
    POST /api/conversations/<id>/messages    {"text": "...", "lang": "fr"|"en"} -> agent reply

Unlike the read-only dashboard, this interface *does* let the agent act and learn, so it holds one
``Genesis`` instance for the life of the server; requests are served on threads but the engine is used by one
at a time. Defences, in the order a request meets them:

* **Host allowlist** (127.0.0.1 / localhost / [::1] on the bound port, plus ``--allow-host``): defeats DNS
  rebinding, where a hostile page re-points its own name at 127.0.0.1.
* **Same-origin writes**: POSTs must be JSON, and Origin / Sec-Fetch-Site must not be cross-site.
* **Identity** from the admin policy (``governance.py``): a bearer token (``Authorization`` header, or
  ``/?token=…`` once, which sets an HttpOnly SameSite=Strict cookie), or the login form (user name + password,
  the password being that user's token; ``genesis init`` generates one for the administrator). Without a token
  the policy's default role applies, unless the policy requires authentication, in which case the page shows
  the login form. Login attempts are rate-limited per client address and audited.
* **Rate limit** per identity, bounded body size and socket timeouts, a per-message time budget in the engine.
* **Policy guard** inside the engine: default deny, every refusal and write in the audit chain.
* Responses carry a strict CSP (hash-pinned inline script/style), no-store and anti-framing headers; internal
  errors return an opaque id, details go to the server log only.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterable, Optional
from urllib.parse import parse_qs, urlparse

from . import governance
from .agent import Genesis
from .chat import ChatEngine, InvalidChatInput
from .metacognition import Metacognition

MAX_BODY = 16 * 1024
SOCKET_TIMEOUT = 10
COOKIE = "genesis_token"
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,128}")
LOGINS_PER_MINUTE = 10


def _cookie(token: str) -> str:
    return f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/" + ("" if token else "; Max-Age=0")


def status(engine: ChatEngine) -> dict:
    a = engine.agent
    st = Metacognition.current_stage(a.assessments())
    return {"stage": st["stage"], "stage_name": st["name"], "interactions": a.interactions,
            "knowledge": a.ltm.count("knowledge"),
            "validated": len(a.ltm.knowledge(status="validated")), "episodes": a.ltm.count("episodes"),
            "session": a.session}


def _hash_source(tag: str) -> str:
    body = PAGE.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
    return "'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"


def allowed_hosts(server_address, extra: Iterable[str] = ()) -> set:
    host, port = server_address[0], server_address[1]
    names = {"127.0.0.1", "localhost", "[::1]"}
    if host not in ("", "0.0.0.0", "::"):
        names.add(f"[{host}]" if ":" in host else host)
    out = set()
    for n in names | {h.lower() for h in extra}:
        if re.fullmatch(r"(\[[0-9a-f:]+\]|[^:\[\]]+):\d+", n):
            out.add(n)
            continue
        out.add(f"{n}:{port}")
        if port == 80:
            out.add(n)
    return out


class PolicyCache:
    """Re-verifies the signed policy only when it changes in memory (an admin may install one while serving)."""

    def __init__(self, ltm, expected_pub: Optional[bytes] = None):
        self.ltm, self.expected_pub, self.raw, self.policy = ltm, expected_pub, object(), None

    def get(self) -> governance.Policy:
        raw = (self.ltm.db.execute("SELECT value FROM meta WHERE key='policy'").fetchone() or [None])[0], \
            self.ltm.get_meta("admin_pubkey")
        if raw != self.raw:
            self.policy = governance.load_policy(self.ltm, self.expected_pub)  # raises if tampered
            self.raw = raw
        return self.policy


class RateLimiter:
    def __init__(self):
        self.hits, self.lock = {}, threading.Lock()

    def allow(self, who: str, per_minute: int) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits.setdefault(who, deque())
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= per_minute:
                return False
            q.append(now)
            return True


def make_handler(engine: ChatEngine, allow_hosts: Iterable[str] = (), expected_pub: Optional[bytes] = None):
    lock = threading.RLock()
    policies = PolicyCache(engine.ltm, expected_pub)
    limiter = RateLimiter()
    extra_hosts = tuple(allow_hosts)
    csp = ("default-src 'none'; script-src " + _hash_source("script") + "; style-src " + _hash_source("style")
           + "; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
           "frame-ancestors 'none'")

    class Handler(BaseHTTPRequestHandler):
        timeout = SOCKET_TIMEOUT
        server_version = "GENESIS"
        sys_version = ""

        def log_message(self, *a):
            pass

        def _send(self, code: int, data, ctype: str = "application/json", headers: Optional[dict] = None):
            body = data if isinstance(data, bytes) else json.dumps(data, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy", csp)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _fail(self, exc: BaseException):
            ref = secrets.token_hex(4)
            print(f"[genesis chat] error {ref}: " + "".join(traceback.format_exception(exc)), file=sys.stderr,
                  flush=True)
            return self._send(500, {"error": f"internal error (ref {ref})"})

        # ------------------------------------------------------------ checks
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host in allowed_hosts(self.server.server_address, extra_hosts):
                return True
            self._send(421, {"error": "unrecognised Host header"})
            return False

        def _token(self) -> Optional[str]:
            auth = self.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                return auth[7:].strip() or None
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE and v:
                    return v
            return None

        def _identify(self):
            """Returns a Guard for the caller, or sends the error response and returns None."""
            try:
                with lock:
                    policy = policies.get()
                    actor, role = policy.identify(self._token())
            except governance.PolicyIntegrityError as exc:
                print(f"[genesis chat] policy integrity failure: {exc}", file=sys.stderr, flush=True)
                self._send(503, {"error": "policy integrity check failed; refusing to serve"})
                return None
            except governance.AuthError as exc:
                self._send(401, {"error": str(exc)}, headers={"WWW-Authenticate": "Bearer"})
                return None
            if not limiter.allow(actor, policy.limit("requests_per_minute")):
                self._send(429, {"error": "too many requests"}, headers={"Retry-After": "60"})
                return None
            return governance.Guard(policy, engine.ltm, actor, role)

        def _call(self, guard, fn, *args, **kwargs):
            with lock:
                engine.guard = guard
                return fn(*args, **kwargs)

        # -------------------------------------------------------------- GET
        def do_GET(self):
            if not self._host_ok():
                return
            url = urlparse(self.path)
            path, query = url.path, parse_qs(url.query)
            if path in ("/", "/index.html"):
                token = (query.get("token") or [None])[0]
                if token:  # move the token out of the URL (history, logs) into an HttpOnly cookie
                    if not TOKEN_RE.fullmatch(token):
                        return self._send(401, {"error": "unknown token"})
                    try:
                        with lock:
                            policies.get().identify(token)
                    except (governance.AuthError, governance.PolicyIntegrityError):
                        return self._send(401, {"error": "unknown token"})
                    return self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": _cookie(token)})
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if not path.startswith("/api/"):
                return self._send(404, {"error": "not found"})
            guard = self._identify()
            if guard is None:
                return

            def checked_status():
                guard.require("chat.read")
                return status(engine)
            try:
                if path == "/api/status":
                    return self._send(200, self._call(guard, checked_status))
                if path == "/api/whoami":
                    p = guard.policy
                    return self._send(200, {"user": guard.actor, "role": guard.role, "policy": p.doc["name"],
                                            "serial": p.serial, "signed": p.signed,
                                            "permissions": sorted(a for a in governance.ACTIONS if guard.allowed(a))})
                if path == "/api/conversations":
                    return self._send(200, self._call(guard, engine.conversations))
                m = re.fullmatch(r"/api/conversations/(\d{1,12})", path)
                if m:
                    def read():
                        conv = engine.conversation(int(m.group(1)))
                        return conv and {"conversation": conv, "messages": engine.messages(conv["id"])}
                    data = self._call(guard, read)
                    return self._send(200, data) if data else self._send(404, {"error": "not found"})
            except governance.PolicyDenied as exc:
                return self._send(403, {"error": str(exc)})
            except Exception as exc:
                return self._fail(exc)
            self._send(404, {"error": "not found"})

        # ------------------------------------------------------------- POST
        def _body(self) -> Optional[dict]:
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._send(415, {"error": "JSON required"})
                return None
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
                self._send(403, {"error": "cross-origin request refused"})
                return None
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                self._send(403, {"error": "cross-site request refused"})
                return None
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                self._send(400, {"error": "invalid Content-Length"})
                return None
            if n > MAX_BODY:
                self._send(413, {"error": "message too large"})
                return None
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, OSError):
                self._send(400, {"error": "invalid JSON"})
                return None
            if not isinstance(data, dict):
                self._send(400, {"error": "JSON object required"})
                return None
            return data

        def _login(self, data: dict):
            if not limiter.allow("login:" + self.client_address[0], LOGINS_PER_MINUTE):
                return self._send(429, {"error": "too many login attempts"}, headers={"Retry-After": "60"})
            name, password = data.get("user"), data.get("password")
            try:
                with lock:
                    try:
                        if not (isinstance(name, str) and isinstance(password, str) and len(name) <= 64
                                and TOKEN_RE.fullmatch(password)):
                            raise governance.AuthError("invalid user name or password")
                        actor, role = policies.get().authenticate(name.strip(), password)
                    except governance.AuthError as exc:
                        engine.ltm.append_audit("auth.login", "deny", "anonymous", None, None,
                                                {"reason": "invalid credentials"})
                        engine.ltm.commit()
                        return self._send(401, {"error": str(exc)})
                    engine.ltm.append_audit("auth.login", "allow", actor, role)
                    engine.ltm.commit()
            except governance.PolicyIntegrityError as exc:
                print(f"[genesis chat] policy integrity failure: {exc}", file=sys.stderr, flush=True)
                return self._send(503, {"error": "policy integrity check failed; refusing to serve"})
            return self._send(200, {"user": actor, "role": role}, headers={"Set-Cookie": _cookie(password)})

        def do_POST(self):
            if not self._host_ok():
                return
            url = urlparse(self.path)
            data = self._body()
            if data is None:
                return
            if url.path == "/api/login":
                return self._login(data)
            if url.path == "/api/logout":
                return self._send(200, {"ok": True}, headers={"Set-Cookie": _cookie("")})
            guard = self._identify()
            if guard is None:
                return
            path = url.path
            try:
                if path == "/api/conversations":
                    return self._send(200, self._call(guard, engine.new_conversation, data.get("lang")))
                m = re.fullmatch(r"/api/conversations/(\d{1,12})/messages", path)
                if m:
                    text = data.get("text")
                    if not isinstance(text, str) or not text.strip():
                        return self._send(400, {"error": "text required"})
                    try:
                        result = self._call(guard, engine.send, int(m.group(1)), text, data.get("lang"),
                                            mode=data.get("mode", "chat"), document=data.get("document", ""),
                                            event=data.get("event", ""))
                    except InvalidChatInput as exc:
                        return self._send(400, {"error": str(exc)})
                    return self._send(200, result)
            except KeyError:
                return self._send(404, {"error": "conversation not found"})
            except governance.PolicyDenied as exc:
                return self._send(403, {"error": str(exc)})
            except Exception as exc:  # report, never crash the server, never leak internals
                return self._fail(exc)
            self._send(404, {"error": "not found"})

    return Handler


def serve(db_path: str, host: str = "127.0.0.1", port: int = 8766,
          world_factory: Optional[Callable] = None, object_factory: Optional[Callable] = None,
          allow_hosts: Iterable[str] = (), expected_pub: Optional[bytes] = None,
          on_ready: Optional[Callable[[str], None]] = None) -> None:
    agent = Genesis(db_path, check_same_thread=False)  # used by one request thread at a time (engine lock)
    try:
        governance.load_policy(agent.ltm, expected_pub)  # refuse to start under a tampered policy
        engine = ChatEngine(agent, world_factory, object_factory)
        srv = ThreadingHTTPServer((host, port), make_handler(engine, allow_hosts, expected_pub))
    except BaseException:
        agent.close()
        raise
    srv.daemon_threads = True
    shown = "127.0.0.1" if host in ("", "0.0.0.0", "::") else f"[{host}]" if ":" in host else host
    url = f"http://{shown}:{srv.server_port}/"
    print(f"GENESIS chat for {db_path} on {url}  (session {agent.session}; Ctrl+C to stop)", flush=True)
    if on_ready is not None:
        on_ready(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        agent.close()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>GENESIS · Chat</title>
<style>
:root{color-scheme:light;--page:#faf9f6;--rail:#f1efe9;--surface:#fffefa;--tint:#ebe7de;--ink:#302d29;--muted:#665f56;
 --border:#d8d2c8;--accent:#964d34;--ring:#bba18d;--action:#34312e;--on-action:#fffefa;--error:#a03030;--shadow:#362b2015}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#252422;--rail:#201f1d;--surface:#2d2c29;--tint:#393632;--ink:#eeeae2;--muted:#beb6aa;
 --border:#49453f;--accent:#e5a181;--ring:#896d5b;--action:#e9e5dd;--on-action:#292725;--error:#ffaca0;--shadow:#0003}}
*{box-sizing:border-box}[hidden]{display:none!important}
html,body{height:100%;margin:0}body{height:100dvh}
body{display:flex;background:var(--page);color:var(--ink);font:16px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#side{width:260px;flex:none;background:var(--rail);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:12px;transition:margin .2s}
#side.hidden{margin-left:-260px}
.side-top{display:flex;align-items:center;justify-content:space-between;padding:6px 6px 10px}
.icon-btn{background:none;border:0;border-radius:8px;padding:6px;display:flex;color:var(--muted)}
.icon-btn:hover,#new:hover{background:var(--tint);color:var(--ink)}
#new{display:flex;align-items:center;gap:10px;width:100%;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:9px 12px;font-size:14px;text-align:left}
.logo{width:28px;height:28px;border-radius:50%;flex:none;display:grid;place-items:center;font:600 16px Georgia,serif;color:var(--accent);border:1px solid var(--ring);background:var(--surface)}
.wordmark,.eyebrow{font:600 11px/1.5 ui-monospace,monospace;letter-spacing:.15em;text-transform:uppercase;color:var(--accent)}
.wordmark{display:flex;align-items:center;gap:10px}.hist-label{font-size:12px;color:var(--muted);padding:20px 10px 6px;font-weight:600}
#convs{flex:1;overflow-y:auto}
.conv{display:block;width:100%;background:none;border:0;border-radius:8px;padding:8px 10px;font-size:14px;text-align:left;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink)}
.conv:hover,.conv.active{background:var(--tint)}.conv.active{font-weight:600}
#status{border-top:1px solid var(--border);padding:12px 10px 6px;font-size:12px;color:var(--muted)}
#status b{color:var(--ink);font-weight:600}
.badge{display:inline-block;margin-top:6px;padding:2px 8px;border:1px solid var(--border);border-radius:999px;font-size:11px;color:var(--muted)}
#main{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
header{min-height:60px;flex:none;display:flex;align-items:center;gap:10px;padding:8px clamp(12px,3vw,40px);border-bottom:1px solid var(--border)}
.model{font:650 16px/1.2 ui-monospace,monospace;letter-spacing:.12em}
.model span{display:block;color:var(--muted);font:11px/1.5 system-ui;letter-spacing:.04em}
#signal{margin-left:auto;display:flex;align-items:center;gap:10px;color:var(--muted);font:13px system-ui}
.core{--size:32px;display:inline-grid;place-items:center;width:var(--size);height:var(--size);flex:none;position:relative;border-radius:50%;color:var(--accent);
 background:radial-gradient(circle,var(--surface) 3%,var(--accent) 10%,var(--ring) 17%,transparent 25%),repeating-radial-gradient(circle,transparent 0 16%,var(--ring) 18%,transparent 20% 27%)}
.core::before,.core::after{content:"";position:absolute;inset:5%;border-radius:50%;border:2px solid currentColor;border-left-color:transparent;border-bottom-style:dotted;transform:rotate(-25deg)}
.core::after{inset:19%;transform:rotate(46deg);border-width:1px;border-right-color:transparent}
.hero-core{--size:clamp(60px,10vh,90px)}
[data-state="working"] #signal{color:var(--accent)}
[data-state="working"] .core::before,[data-state="working"] .core::after{animation:orbit 2.4s linear infinite}
[data-state="working"] .core::after{animation-direction:reverse;animation-duration:1.6s}
[data-state="error"] #signal,[data-state="error"] #signal .core{color:var(--error)}
@keyframes orbit{to{transform:rotate(335deg)}}
#thread{flex:1;min-height:0;overflow-y:auto;overscroll-behavior:contain}
.col{max-width:48rem;margin:0 auto;padding:0 24px}
.msg{padding:14px 0}
.msg.user{display:flex;justify-content:flex-end}
.bubble{background:var(--tint);border-radius:20px 20px 5px 20px;padding:10px 17px;max-width:80%;white-space:pre-wrap;overflow-wrap:anywhere}
.msg.genesis{display:flex;gap:16px;align-items:flex-start}
.msg.genesis .body{flex:1;min-width:0;padding-top:1px;overflow-wrap:anywhere}
.pilot-text{white-space:pre-wrap}.pilot-tag{font:600 12px/1.5 system-ui;color:var(--accent);margin:0 0 7px}
.receipt{color:var(--muted);font:13px/1.55 system-ui;margin:0 0 10px}
.receipt summary{cursor:pointer;width:fit-content;padding:3px 0}
.receipt summary:hover,.receipt[open] summary{color:var(--ink)}
.receipt dl{display:grid;grid-template-columns:fit-content(40%) 1fr;gap:4px 12px;margin:6px 0;padding:4px 12px;border-left:2px solid var(--ring)}
.receipt dt{font-weight:600}.receipt dd{margin:0;white-space:pre-wrap}
.revealing .actions,.revealing .choices{display:none}
.body p{margin:0 0 12px}.body p:last-child{margin-bottom:0}
.body ul{margin:4px 0 12px;padding-left:22px}.body li{margin:2px 0}
.body code{background:var(--tint);border-radius:6px;padding:2px 6px;font:14px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.body em{color:var(--muted);font-size:14px}
.body a.kid{color:var(--accent);text-decoration:underline;cursor:pointer}
.actions{display:flex;gap:4px;margin-top:6px;align-items:center;opacity:.0;transition:opacity .15s}
.msg.genesis:hover .actions,.msg.genesis:focus-within .actions,.msg.genesis:last-child .actions{opacity:1}
.choices{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.choice{background:transparent;color:var(--ink);border:1px solid var(--border);border-radius:999px;padding:6px 14px;font-size:14px;cursor:pointer}
.choice:hover{background:var(--tint)}
.chip{font-size:11px;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:1px 8px;margin-left:4px}
.processing{display:flex;align-items:center;gap:14px;color:var(--accent);font:14px system-ui}
.processing .core{--size:52px}
.processing small{display:block;color:var(--muted);margin-top:3px}
#empty{min-height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:24px;text-align:center}
#empty h1{font:normal clamp(30px,4vw,44px)/1.15 Georgia,serif;letter-spacing:-.035em;margin:0}
#empty p{color:var(--muted);margin:0 0 12px;max-width:34rem;font-size:15px}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;max-width:40rem;width:100%}
.card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:12px 14px;text-align:left;font-size:14px}
.card:hover{border-color:var(--ring)}.card small{display:block;color:var(--muted)}
#composer{flex:none;max-height:58%;overflow:auto;padding:8px 0 max(10px,env(safe-area-inset-bottom));background:var(--page)}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px;padding:0 2px 6px;font-size:13px}
.controls select,.controls button,#pilot-fields input,#document{font:inherit;color:var(--ink);border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:4px 8px}
.controls button{color:var(--accent);background:transparent;margin-left:auto}
#pilot-fields{font-size:13px;color:var(--muted);margin-bottom:6px}#pilot-fields label{display:block}
#document{display:block;width:100%;resize:vertical;min-height:2.4em;max-height:12vh}
#event-row{margin-top:4px}#event{max-width:100%}
.box{display:flex;align-items:flex-end;gap:8px;background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:8px 10px 8px 18px;box-shadow:0 3px 14px var(--shadow)}
.box:focus-within{border-color:var(--accent)}
textarea{flex:1;resize:none;border:0;outline:0;background:none;color:var(--ink);font:inherit;max-height:200px;padding:6px 0;line-height:1.5}
textarea::placeholder{color:var(--muted)}
#send{width:36px;height:36px;border-radius:50%;border:0;background:var(--action);color:var(--on-action);display:grid;place-items:center;flex:none}
#send:disabled{background:var(--tint);color:var(--muted);cursor:default}
.note{font-size:12px;color:var(--muted);text-align:center;padding-top:8px}
#me{padding:2px 10px 8px;font-size:12px;color:var(--muted);display:flex;align-items:center;justify-content:space-between;gap:8px}
#me b{color:var(--ink)}
#me button{background:none;border:1px solid var(--border);border-radius:999px;padding:2px 10px;font-size:12px;color:var(--muted)}
#me button:hover{background:var(--tint);color:var(--ink)}
#login{position:fixed;inset:0;z-index:10;background:var(--page);display:flex;align-items:center;justify-content:center;padding:24px}
#login[hidden]{display:none}
#login form{width:100%;max-width:24rem;display:flex;flex-direction:column;gap:12px;text-align:center}
#login .logo{width:48px;height:48px;font-size:22px;margin:0 auto 4px}
#login h1{font-size:24px;font-weight:600;margin:0}
#login p{color:var(--muted);font-size:14px;margin:0}
#login label{display:flex;flex-direction:column;gap:4px;text-align:left;font-size:13px;color:var(--muted)}
#login input{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;color:var(--ink);font:inherit}
#login input:focus{border-color:var(--accent)}
#login button{background:var(--action);color:var(--on-action);border:0;border-radius:999px;padding:10px;font-weight:600;margin-top:4px}
#login button:disabled{background:var(--tint);color:var(--muted)}
#login-err{color:var(--error);font-size:14px;min-height:1.2em}
#login .hint{font-size:12px;color:var(--muted);line-height:1.5}
#login code{background:var(--tint);border-radius:6px;padding:1px 5px;font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (max-width:768px){#side{position:fixed;z-index:5;height:100%;box-shadow:8px 0 30px var(--shadow)}#side.hidden{margin-left:-260px;box-shadow:none}.cards{grid-template-columns:1fr}.bubble{max-width:90%}.col{padding:0 13px}.msg.genesis{gap:9px}#empty{padding:18px}.note{font-size:11px}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body data-state="ready">
<nav id="side">
  <div class="side-top"><div class="wordmark"><span class="logo" aria-hidden="true">G</span> Genesis</div>
    <button class="icon-btn" id="close" title="Close sidebar"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg></button></div>
  <button id="new"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg><span data-i="new"></span></button>
  <div class="hist-label" data-i="history"></div>
  <div id="convs"></div>
  <div id="status"></div>
  <div id="me" hidden></div>
</nav>
<main id="main">
  <header><button class="icon-btn" id="menu" hidden aria-controls="side" title="Menu"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg></button>
    <div class="model">GENESIS<span data-i="model"></span></div>
    <div id="signal"><span class="core" aria-hidden="true"></span><span id="state" role="status" data-i="ready"></span></div></header>
  <div id="thread"><div id="empty"><span class="core hero-core" aria-hidden="true"></span>
    <span class="eyebrow" data-i="console"></span><h1 data-i="hello"></h1><p id="intro" data-i="sub"></p><div class="cards" id="cards"></div></div>
    <div class="col" id="msgs" role="log" aria-live="polite"></div></div>
  <div id="composer"><div class="col">
    <div class="controls"><label for="mode" data-i="engine"></label><select id="mode" disabled>
      <option value="chat" data-i="chat"></option><option value="write" data-i="write" disabled></option>
      <option value="cause" data-i="cause" disabled></option><option value="reason" data-i="reason" disabled></option>
      <option value="notes" data-i="notes" disabled></option></select><button id="example" hidden data-i="example"></button>
      <button id="skip" hidden data-i="skip"></button></div>
    <div id="pilot-fields" hidden><label for="document" id="doc-label"></label><textarea rows="2" id="document" maxlength="2000"></textarea>
      <label id="event-row" hidden><span data-i="event"></span> <input id="event" maxlength="80"></label></div>
    <div class="box"><textarea id="input" rows="1" maxlength="2000"></textarea>
      <button id="send" disabled title="Send"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg></button></div>
    <div class="note" data-i="note"></div></div></div>
</main>
<div id="login" hidden><form id="login-form" autocomplete="on">
  <div class="logo">G</div>
  <h1 data-i="loginTitle"></h1>
  <p data-i="loginSub"></p>
  <label><span data-i="userLabel"></span><input id="login-user" name="username" autocomplete="username" autocapitalize="none" spellcheck="false" required></label>
  <label><span data-i="passLabel"></span><input id="login-pass" name="password" type="password" autocomplete="current-password" required></label>
  <div id="login-err" role="alert"></div>
  <button type="submit" id="login-btn" data-i="loginBtn"></button>
  <p class="hint" id="login-hint"></p>
</form></div>
<script>
const FR = (navigator.language||'').toLowerCase().startsWith('fr');
const LANG = FR ? 'fr' : 'en';
document.documentElement.lang = LANG;
const T = FR ? {
  new:'Nouvelle discussion', history:'Conversations', model:'Assistant local', hello:'Sur quoi travaillons-nous ?',
  sub:'Pose une question, enseigne un fait ou choisis un moteur pour travailler sur ton texte.',
  placeholder:'Enseigne un fait, pose une question ou envoie une suite…',
  note:'Traitement local · Les brouillons et les extraits proposés ne sont pas des faits vérifiés.',
  console:'Interface cognitive', engine:'Moteur', chat:'Conversation', write:'Rédiger', cause:'Extraire une cause',
  reason:'Raisonner', notes:'Lire une note structurée', ready:'Prêt', working:'En cours…', errorState:'Attention',
  example:'Charger un exemple', doc:'Document source', optional:'facultatif', event:'Mot cible (facultatif)',
  task:'Consigne ou question…', pilot:'Expérimental', send:'Envoyer', close:'Fermer l’historique', open:'Ouvrir l’historique',
  stage:'Stade', beliefs:'croyances', validated:'validées', episodes:'épisodes', copy:'Copier', copied:'Copié',
  untitled:'Nouvelle discussion', error:'Erreur : ', explain:'explique ',
  cards:[['3, 7, 11, 15, 19, 23, 27','une suite arithmétique'],['atelier objets','apprendre des mots à partir des objets'],
         ['Nala est un chat; Les chats sont des animaux','enseigner deux faits, sans les précharger'],['Nala est-elle un animal ?','déduire à partir des enseignements']],
  status:{validated:'validée',candidate:'candidate',unpredictable:'imprévisible',unknown:'inconnue'},
  learnedWord:'mots appris',
  intents:{clarify:'vérification',vocabulary:'vocabulaire','teach-request':'apprentissage de mots','yes-no':'oui/non',thanks:'merci',continue:'apprentissage','too-short':'trop court',sequence:'apprentissage',explain:'preuves',knowledge:'mémoire',explore:'exploration',stage:'stade',limitations:'limites',questions:'curiosité',predict:'prédiction','not-understood':'non compris',help:'aide',intro:'présentation',refused:'refusé',define:'définition',languages:'langues',smalltalk:'conversation',bye:'au revoir',declined:'refus','unknown-topic':'hors de mes connaissances'}
} : {
  new:'New chat', history:'Conversations', model:'Local assistant', hello:'What shall we work on?',
  sub:'Ask a question, teach a fact, or choose an engine to work with your text.',
  placeholder:'Teach a fact, ask a question or send a sequence…',
  note:'Processed locally · Drafts and proposed extracts are not verified facts.',
  console:'Cognitive interface', engine:'Engine', chat:'Conversation', write:'Draft', cause:'Extract a cause',
  reason:'Reason', notes:'Read a structured note', ready:'Ready', working:'Working…', errorState:'Attention',
  example:'Load example', doc:'Source document', optional:'optional', event:'Target word (optional)',
  task:'Instruction or question…', pilot:'Experimental', send:'Send', close:'Close history', open:'Open history',
  stage:'Stage', beliefs:'beliefs', validated:'validated', episodes:'episodes', copy:'Copy', copied:'Copied',
  untitled:'New chat', error:'Error: ', explain:'explain ',
  cards:[['3, 7, 11, 15, 19, 23, 27','an arithmetic sequence'],['object workshop','learn words from objects'],
         ['Nala is a cat; All cats are animals','teach two facts, not preloaded'],['Is Nala an animal?','deduce from teachings']],
  learnedWord:'learned words',
  intents:{clarify:'check',vocabulary:'vocabulary','teach-request':'word learning','yes-no':'yes/no',thanks:'thanks',continue:'learning','too-short':'too short',sequence:'learning',explain:'evidence',knowledge:'memory',explore:'exploration',stage:'stage',limitations:'limitations',questions:'curiosity',predict:'prediction','not-understood':'not understood',help:'help',intro:'intro',refused:'refused',define:'definition',languages:'languages',smalltalk:'small talk',bye:'goodbye',declined:'declined','unknown-topic':'outside my knowledge'}
};
Object.assign(T, FR ? {
  writing:'Écriture à l’écran…', skip:'Tout afficher', details:'Comment cette réponse a été obtenue',
  action:'Action reconnue', completion:'Complétion locale',
  pending:{chat:'En attente de la réponse du moteur de conversation.', write:'Demande : rédiger un brouillon à partir de la consigne.',
    notes:'Demande : repérer les entrées de la note.', reason:'Demande : examiner les liens entre les faits du récit.',
    cause:'Demande : chercher un passage qui explique l’événement.'},
  method:'Méthode', basis:'Appui', rule:'Règle testée', predictions:'Prédictions justes avant observation',
  cited:'Faits reliés, dans l’ordre', source:'Passages du document (fin exclue)', premises:'Prémisses utilisées',
  tokens:'Jetons de texte produits', wording:'Consigne', rephrased:'Reformulée à partir des exemples locaux',
  reasonForStop:'Limite rencontrée', turn:'tour', hypothetical:'hypothèse', corrected:'correction',
  noAnchor:'Pas de mention unique de l’événement.', noCandidate:'Aucun passage candidat.', weak:'Aucun passage ne se distingue assez nettement.',
  noTrace:'Aucun élément de preuve détaillé fourni pour cette réponse.', draftBasis:'Le modèle a produit un brouillon ; son contenu n’a pas été vérifié.',
  loginTitle:'Connexion à GENESIS', loginSub:"Cette mémoire est protégée. Connecte-toi avec les identifiants créés à l'installation.",
  userLabel:"Nom d'utilisateur", passLabel:'Mot de passe', loginBtn:'Se connecter',
  loginHint:"Ils ont été affichés par l'installateur et enregistrés dans <code>credentials.txt</code>, dans le dossier de GENESIS (par défaut <code>~/.genesis</code>). Perdus ? <code>genesis init --reset-password</code>",
  badLogin:"Nom d'utilisateur ou mot de passe incorrect.", tooMany:'Trop de tentatives : réessaie dans une minute.',
  signedIn:'Connecté :', logout:'Se déconnecter'
} : {
  writing:'Displaying reply…', skip:'Show full reply', details:'How this answer was obtained',
  action:'Recognized action', completion:'Local completion',
  pending:{chat:'Waiting for the local conversation engine.', write:'Requested: draft a response to the instruction.',
    notes:'Requested: locate the entries in the note.', reason:'Requested: examine links between the facts in the story.',
    cause:'Requested: find a passage that explains the event.'},
  method:'Method', basis:'Basis', rule:'Rule tested', predictions:'Correct predictions before observation',
  cited:'Facts linked, in order', source:'Document characters [start:end)', premises:'Premises used',
  tokens:'Output text tokens', wording:'Instruction', rephrased:'Rephrased using local examples',
  reasonForStop:'Limitation', turn:'turn', hypothetical:'hypothesis', corrected:'correction',
  noAnchor:'No unique mention of the event.', noCandidate:'No candidate passage.', weak:'No passage stands out clearly enough.',
  noTrace:'No detailed evidence was returned for this reply.', draftBasis:'The model produced a draft; its contents were not verified.',
  loginTitle:'Sign in to GENESIS', loginSub:'This memory is protected. Sign in with the credentials created at installation.',
  userLabel:'User name', passLabel:'Password', loginBtn:'Sign in',
  loginHint:'The installer printed them and saved them in <code>credentials.txt</code>, in the GENESIS folder (<code>~/.genesis</code> by default). Lost them? <code>genesis init --reset-password</code>',
  badLogin:'Wrong user name or password.', tooMany:'Too many attempts: try again in a minute.',
  signedIn:'Signed in:', logout:'Sign out'
});
Object.assign(T.intents, FR ? {
  'policy-denied':'refusé par la politique', 'lm-generate':'texte généré (non vérifié)'
} : {
  'policy-denied':'refused by policy', 'lm-generate':'generated text (unverified)'
});
Object.assign(T.intents, FR ? {
  'semantic-teach':'enseignement', 'semantic-query':'raisonnement', 'semantic-clarify':'précision',
  'semantic-explain':'prémisses', 'semantic-recall':'rappel', 'semantic-retract':'rétractation'
} : {
  'semantic-teach':'teaching', 'semantic-query':'reasoning', 'semantic-clarify':'clarification',
  'semantic-explain':'premises', 'semantic-recall':'recall', 'semantic-retract':'retraction'
});
Object.assign(T.intents, FR ? {
  'object-workshop':'atelier objets', 'object-explore':'expériences', 'object-observe':'objet observé',
  'object-test':'manipulation', 'object-select':'référence composée', 'object-word-teach':'sens appris',
  'object-word-query':'interprétation', 'object-word-explain':'origine du sens',
  'construction-teach':'construction apprise', 'construction-uncertain':'construction incertaine'
} : {
  'object-workshop':'object workshop', 'object-explore':'experiments', 'object-observe':'observed object',
  'object-test':'manipulation', 'object-select':'composed reference', 'object-word-teach':'learned meaning',
  'object-word-query':'interpretation', 'object-word-explain':'meaning evidence',
  'construction-teach':'learned construction', 'construction-uncertain':'uncertain construction'
});
document.querySelectorAll('[data-i]').forEach(e => e.textContent = T[e.dataset.i]);
const $ = id => document.getElementById(id);
const input = $('input'), send = $('send'), msgs = $('msgs'), thread = $('thread');
const mode = $('mode'), doc = $('document'), target = $('event');
const pilots = {
  write:[FR?'Demande un brouillon ; le petit modèle peut se tromper ou reformuler ta consigne.':'Ask for a draft. The small French model can make mistakes or rephrase the instruction.',
         'Écris en Python la fonction indiquée qui double x.', 'quartz'],
  cause:[FR?'Fournis une note et demande pourquoi un événement a eu lieu. Le lecteur cite un passage ou s’abstient.':'Provide a French note and ask why an event happened. The reader quotes a passage or abstains.',
         'Qu’est-ce qui a retardé le carénage ?', 'Au chantier, un treuil grippé retarde le levage ; le carénage attendra à cause de la marée haute.'],
  reason:[FR?'Donne quelques faits et une question. Dans le même fil, essaie ensuite « et si [1] : … » ou « oublie ».':'Supply a few French facts and a question. In this thread you can then try “et si [1] : …” or “oublie”.',
          'De quoi est rempli le pli qui aboutit chez Lise ?', 'Lise reçoit le pli de Varo. Le pli de Varo contient du jade.'],
  notes:[FR?'Donne une note structurée et précise quelles entrées lire. Le résultat reste un brouillon.':'Supply a structured French note and name the entries to read. The result is a draft.',
         'Liste Écho puis Miroir.', 'Miroir : sable gris. Écho : lune pâle.']
};
let current = null, busy = false, loading = false, navigation = 0, canPilot = false;
function signal(state) {
  document.body.dataset.state = state;
  $('state').textContent = state === 'error' ? T.errorState : T[state];
}
function setMode(value, clear = true) {
  mode.value = canPilot && pilots[value] ? value : 'chat';
  const info = pilots[mode.value];
  if (clear) { doc.value = ''; target.value = ''; }
  $('pilot-fields').hidden = $('example').hidden = !info;
  $('event-row').hidden = mode.value !== 'cause';
  $('cards').hidden = !!info;
  doc.required = mode.value === 'cause' || mode.value === 'notes';
  $('doc-label').textContent = T.doc + (doc.required ? '' : ' (' + T.optional + ')');
  $('intro').textContent = info ? info[0] : T.sub;
  mode.title = info ? info[0] : T.chat;
  input.placeholder = info ? T.task : T.placeholder;
  input.setAttribute('aria-label', input.placeholder);
  resize();
}
mode.onchange = () => setMode(mode.value, false);
$('example').onclick = () => {
  const [,q,d] = pilots[mode.value];
  input.value = q; doc.value = d; target.value = ''; resize(); input.focus();
};
$('close').title = T.close; $('menu').title = T.open; send.title = T.send;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const d = await r.json();
  if (!r.ok) {
    if (r.status === 401 && path !== '/api/login') showLogin();
    const err = new Error(d.error || r.status); err.status = r.status; throw err;
  }
  return d;
}
function showLogin() {
  if (!$('login').hidden) return;
  $('login').hidden = false;
  $('login-user').focus();
}
$('login-hint').innerHTML = T.loginHint;
$('login-form').addEventListener('submit', async e => {
  e.preventDefault();
  const btn = $('login-btn');
  btn.disabled = true; $('login-err').textContent = '';
  try {
    await api('/api/login', {user: $('login-user').value.trim(), password: $('login-pass').value.trim()});
    location.reload();
  } catch (err) {
    $('login-err').textContent = err.status === 429 ? T.tooMany : T.badLogin;
    $('login-pass').value = ''; $('login-pass').focus();
  }
  btn.disabled = false;
});
function showMe(me) {
  const box = $('me');
  box.innerHTML = '<span>' + esc(T.signedIn) + ' <b>' + esc(me.user) + '</b></span>';
  const b = document.createElement('button'); b.textContent = T.logout;
  b.onclick = async () => { try { await api('/api/logout', {}); } catch (e) {} location.reload(); };
  box.appendChild(b); box.hidden = false;
}
const esc = s => s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return '\u0000' + (codes.length - 1) + '\u0000'; });
  return esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|\s)_([^_]+)_(?=\s|$|[.,;:])/g, '$1<em>$2</em>')
    .replace(/(^|[^&\w])#(\d+)/g, '$1<a class="kid" data-k="$2">#$2</a>')
    .replace(/\u0000(\d+)\u0000/g, (_, i) => '<code>' + esc(codes[+i]) + '</code>');
}
function md(text) {
  let html = '', list = null;
  const flush = () => { if (list) { html += '<ul>' + list.join('') + '</ul>'; list = null; } };
  for (const block of text.split(/\n{2,}/)) {
    flush();
    let para = [];
    for (const line of block.split('\n')) {
      const m = line.match(/^\s*- (.*)$/);
      if (m) { if (para.length) { html += '<p>' + para.join('<br>') + '</p>'; para = []; } (list = list || []).push('<li>' + inline(m[1]) + '</li>'); }
      else { flush(); const it = line.match(/^_(.+)_$/); para.push(it ? '<em>' + inline(it[1]) + '</em>' : inline(line)); }
    }
    flush();
    if (para.length) html += '<p>' + para.join('<br>') + '</p>';
  }
  return html;
}
function scrollDown() { thread.scrollTop = thread.scrollHeight; }
function nearBottom() { return thread.scrollHeight - thread.scrollTop - thread.clientHeight < 48; }
function replyDetails(meta) {
  if (!meta.intent || meta.intent === 'policy-denied' || meta.withheld || meta.active === false || meta.error ||
      ['withheld','unavailable','invalid_input','rejected'].includes(meta.status)) return null;
  const methods = {write:'TinyGPT · GI-04R', notes:'GI-02 · ' + T.notes, reason:'R-02 / GC-02 · ' + T.reason, cause:'GI-05 · ' + T.cause};
  const rows = [[T.method, methods[meta.mode] || (meta.intent === 'lm-generate' ? T.completion : T.chat)]];
  if (!methods[meta.mode] && T.intents[meta.intent]) rows.push([T.action,T.intents[meta.intent]]);
  const headerRows = rows.length;
  if (meta.intent === 'sequence') {
    if (meta.rule) rows.push([T.rule, meta.rule]);
    if (Number.isInteger(meta.predicted_before_seeing)) rows.push([T.predictions, meta.correct_before_seeing + ' / ' + meta.predicted_before_seeing]);
  }
  if (meta.intent === 'semantic-query' && meta.premises?.length) {
    rows.push([T.premises, meta.premises.map((p,i) => '#' + meta.knowledge_ids[i] + ' · ' + p).join('\n')]);
  }
  if (meta.mode === 'reason' && meta.source_ids?.length) {
    const refs = meta.proof_refs?.map(r => '[' + r.fact + '] (' + T.turn + ' ' + r.turn +
      (r.origin === 'hypothesis' ? ', ' + T.hypothetical : r.origin === 'correction' ? ', ' + T.corrected : '') + ')');
    rows.push([T.cited, (refs || meta.source_ids.map(id => '[' + id + ']')).join(' → ')]);
  }
  const spans = meta.span ? [meta.span] : meta.source_spans;
  if (spans?.length) rows.push([T.source, spans.map(([a,b]) => a + ':' + b).join(' · ')]);
  const stop = {no_unique_anchor:T.noAnchor, no_candidate:T.noCandidate, weak_or_competing_passage:T.weak}[meta.abstention];
  if (stop) rows.push([T.reasonForStop, stop]);
  if (meta.rephrased) rows.push([T.wording,T.rephrased]);
  if (Number.isInteger(meta.output_tokens)) rows.push([T.tokens,meta.output_tokens], [T.basis,T.draftBasis]);
  if (rows.length === headerRows) rows.push([T.basis,T.noTrace]);
  const details = document.createElement('details'), summary = document.createElement('summary'), dl = document.createElement('dl');
  details.className = 'receipt'; summary.textContent = T.details;
  for (const [label,value] of rows) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label; dd.textContent = value; dl.append(dt,dd);
  }
  details.append(summary,dl);
  return details;
}
function addMsg(m, follow = true) {
  $('empty').hidden = true;
  msgs.querySelectorAll('.choices').forEach(e => e.remove());
  const div = document.createElement('div');
  div.className = 'msg ' + m.role;
  if (m.role === 'user') {
    div.innerHTML = '<div class="bubble"></div>';
    div.firstChild.textContent = m.text;
  } else {
    const meta = m.meta || {}, intent = T.intents[meta.intent] || meta.intent || '';
    const st = meta.status ? ' · ' + ((T.status||{})[meta.status] || meta.status) : '';
    const pilot = Object.hasOwn(pilots, meta.mode);
    div.innerHTML = '<div class="logo" aria-hidden="true">G</div><div class="body">' +
      (pilot ? '<div class="pilot-tag">' + esc(T[meta.mode] + ' · ' + T.pilot) + '</div>' : '') +
      (pilot ? '<div class="reply-text pilot-text">' + esc(m.text) : '<div class="reply-text">' + md(m.text)) + '</div>' +
      '<div class="actions"><button class="icon-btn copy" title="' + T.copy + '"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg></button>' +
      (intent ? '<span class="chip">' + esc((pilot ? T[meta.mode] : intent) + st) + '</span>' : '') +
      (meta.learned_word || meta.interpreted ? '<span class="chip">' + esc(T.learnedWord) + '</span>' : '') + '</div></div>';
    const details = replyDetails(meta);
    if (details) div.querySelector('.reply-text').before(details);
    if (Array.isArray(meta.choices) && meta.choices.length) {
      const box = document.createElement('div'); box.className = 'choices';
      for (const c of meta.choices) {
        const b = document.createElement('button'); b.className = 'choice'; b.textContent = c;
        b.onclick = () => submit(c, 'chat'); box.appendChild(b);
      }
      div.querySelector('.body').insertBefore(box, div.querySelector('.actions'));
    }
    div.querySelector('.copy').onclick = e => { navigator.clipboard && navigator.clipboard.writeText(m.text); e.currentTarget.title = T.copied; };
  }
  msgs.appendChild(div);
  if (follow) scrollDown();
  return div;
}
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
// Move the already formatted nodes into view in reading order; never parse fragments of Markdown or HTML.
function* revealPieces(parent) {
  const children = [...parent.childNodes];
  parent.replaceChildren();
  for (const child of children) {
    if (child.nodeType === Node.TEXT_NODE) {
      const text = child.data;
      child.data = ''; parent.append(child);
      if (text) yield {node:child,text};
    } else {
      parent.append(child);
      yield* revealPieces(child);
    }
  }
}
function revealReply(row) {
  const content = row.querySelector('.reply-text'), length = content.textContent.length;
  if (!length || reducedMotion.matches || document.hidden) return;
  signal('writing'); row.classList.add('revealing');
  const skip = $('skip'); skip.hidden = false;
  const pieces = revealPieces(content), start = performance.now(), duration = Math.min(4200, Math.max(220, length * 15));
  let piece = pieces.next().value, offset = 0, shown = 0, frame;
  return new Promise(resolve => {
    function advance(target) {
      while (piece && shown < target) {
        let end = Math.min(piece.text.length, offset + target - shown);
        if (end < piece.text.length && /[\uD800-\uDBFF]/.test(piece.text[end-1])) end++;
        piece.node.appendData(piece.text.slice(offset,end)); shown += end - offset; offset = end;
        if (offset === piece.text.length) { piece = pieces.next().value; offset = 0; }
      }
    }
    function finish() {
      cancelAnimationFrame(frame);
      const follow = nearBottom();
      advance(length); row.classList.remove('revealing'); skip.hidden = true;
      skip.removeEventListener('click',finish); reducedMotion.removeEventListener('change',finish);
      document.removeEventListener('visibilitychange',finish);
      if (follow) scrollDown();
      resolve();
    }
    function tick(now) {
      const follow = nearBottom();
      advance(Math.max(1,Math.floor(length * Math.min(1,(now-start)/duration))));
      if (follow) scrollDown();
      if (!piece) finish(); else frame = requestAnimationFrame(tick);
    }
    skip.addEventListener('click',finish); reducedMotion.addEventListener('change',finish);
    document.addEventListener('visibilitychange',finish);
    frame = requestAnimationFrame(tick);
  });
}
function typing(selected) {
  const div = document.createElement('div');
  div.className = 'msg processing';
  div.innerHTML = '<span class="core" aria-hidden="true"></span><span>' + esc(T[selected] + ' · ' + T.working) +
    '<small>' + esc(T.pending[selected]) + '</small></span>';
  msgs.appendChild(div); scrollDown();
  return div;
}
function showEmpty() {
  msgs.innerHTML = '';
  $('empty').hidden = false;
}
async function loadConvs() {
  const list = await api('/api/conversations');
  const box = $('convs'); box.innerHTML = '';
  for (const c of list) {
    const b = document.createElement('button');
    b.className = 'conv' + (c.id === current ? ' active' : '');
    b.textContent = c.title || T.untitled;
    b.onclick = () => openConv(c.id).catch(showError);
    box.appendChild(b);
  }
}
async function loadStatus() {
  try {
    const s = await api('/api/status');
    $('status').innerHTML = '<b>' + T.stage + ' ' + s.stage + '</b> — ' + esc(s.stage_name) + '<br>' +
      s.knowledge + ' ' + T.beliefs + ' (' + s.validated + ' ' + T.validated + ') · ' + s.episodes + ' ' + T.episodes +
      '<br><span class="badge">GENESIS · local</span>';
  } catch (e) {}
}
async function openConv(id) {
  if (busy) return;
  const nav = ++navigation;
  loading = true; resize();
  try {
    const d = await api('/api/conversations/' + id);
    if (nav !== navigation) return;
    current = id; location.hash = 'c=' + id;
    input.value = ''; showEmpty();
    d.messages.forEach(m => addMsg(m, false)); scrollDown();
    const last = d.messages[d.messages.length - 1];
    setMode(last?.meta?.mode); signal('ready');
    await loadConvs();
    if (mobile.matches) setSide(false);
  } finally { if (nav === navigation) { loading = false; resize(); } }
}
function newChat() {
  if (busy) return;
  ++navigation; loading = false; current = null; history.replaceState(null, '', location.pathname);
  input.value = ''; setMode('chat'); showEmpty(); signal('ready'); loadConvs().catch(showError); input.focus();
  if (mobile.matches) setSide(false);
}
function showError(e) {
  signal('error'); addMsg({role:'genesis', text:T.error + e.message, meta:{}});
}
async function submit(text, selected = mode.value) {
  text = (text ?? input.value).trim();
  const source = selected === 'chat' ? '' : doc.value, event = selected === 'cause' ? target.value.trim() : '';
  if (!text || busy || loading || ((selected === 'cause' || selected === 'notes') && !source.trim())) return;
  const payload = {text, lang:LANG, mode:selected, document:source, event};
  busy = true; signal('working'); $('new').disabled = mode.disabled = $('example').disabled = true;
  input.readOnly = doc.readOnly = target.readOnly = true; resize();
  const optimistic = addMsg({role:'user', text:text + (source ? '\n\n' + source : '') + (event ? '\n[' + event + ']' : '')});
  const t = typing(selected);
  try {
    if (current === null) { const c = await api('/api/conversations', {lang: LANG}); current = c.id; location.hash = 'c=' + current; }
    const r = await api('/api/conversations/' + current + '/messages', payload);
    const follow = nearBottom();
    t.remove(); optimistic.firstChild.textContent = r.user.text;
    input.value = doc.value = target.value = '';
    const m = r.reply.meta;
    const isError = m.intent === 'policy-denied' || m.withheld || ['unavailable','invalid_input','withheld','rejected'].includes(m.status);
    msgs.setAttribute('aria-busy','true');
    const row = addMsg(r.reply, follow);
    if (!isError) await revealReply(row);
    signal(isError ? 'error' : 'ready');
    loadConvs().catch(showError); loadStatus();
  } catch (e) {
    t.remove(); optimistic.remove(); showError(e);
  } finally {
    msgs.removeAttribute('aria-busy');
    busy = false; $('new').disabled = $('example').disabled = false; mode.disabled = !canPilot;
    input.readOnly = doc.readOnly = target.readOnly = false; resize();
    if ($('login').hidden && !msgs.contains(document.activeElement)) input.focus({preventScroll:true});
  }
}
function resize() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 200) + 'px'; send.disabled = busy || loading || !input.value.trim() || (doc.required && !doc.value.trim()); }
input.addEventListener('input', resize);
doc.addEventListener('input', resize);
input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } });
send.onclick = () => submit();
$('new').onclick = newChat;
function setSide(open) {
  $('side').classList.toggle('hidden', !open); $('side').inert = !open; $('menu').hidden = open;
}
const mobile = matchMedia('(max-width:768px)');
$('close').onclick = () => { setSide(false); $('menu').focus(); };
$('menu').onclick = () => { setSide(true); $('close').focus(); };
mobile.addEventListener('change', () => setSide(!mobile.matches));
$('side').addEventListener('keydown', e => { if (e.key === 'Escape') $('close').click(); });
msgs.addEventListener('click', e => { const a = e.target.closest('a.kid'); if (a) submit(T.explain + a.dataset.k, 'chat'); });
for (const [q, sub] of T.cards) {
  const b = document.createElement('button'); b.className = 'card';
  b.innerHTML = esc(q) + '<small>' + esc(sub) + '</small>';
  b.onclick = () => submit(q);
  $('cards').appendChild(b);
}
setSide(!mobile.matches); setMode('chat');
async function boot() {
  let me;
  try { me = await api('/api/whoami'); } catch (e) { if (e.status !== 401) showError(e); return; }
  canPilot = ['chat.read','lm.generate','lm.pilot'].every(p => me.permissions.includes(p));
  for (const opt of mode.options) opt.disabled = opt.value !== 'chat' && !canPilot;
  mode.disabled = !canPilot;
  if (me.user !== 'local') showMe(me);
  const m = location.hash.match(/c=(\d+)/);
  loadStatus();
  if (m) openConv(+m[1]).catch(e => { if (e.status === 404) newChat(); else showError(e); }); else newChat();
  input.focus();
}
boot();
</script>
</body></html>
"""
