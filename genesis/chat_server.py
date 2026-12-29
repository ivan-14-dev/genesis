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

Stateless skills, for an application that calls GENESIS as a service (nothing is written to memory):

    GET  /api/v1/hardware                    what the machine offers and what GENESIS uses (genesis.hardware)
    POST /api/v1/sequence                    {"terms": [1, 1, 2, 5, 14, ...], "k": 5} -> next terms and the rule
    POST /api/v1/grid                        {"train": [{"input", "output"}...], "test": [{"input"}...]}
                                             -> up to three answers per test grid, each with its program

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
MAX_GRID_BODY = 256 * 1024  # an ARC-style task: up to ten 30 x 30 pairs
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


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def skill_sequence(engine: ChatEngine, guard, data: dict) -> dict:
    """Next terms of a sequence by the sequence analyst (stateless: nothing is stored)."""
    terms, k = data.get("terms"), data.get("k", 5)
    cap = guard.limit("max_terms_per_message")
    if not isinstance(terms, list) or not 5 <= len(terms) <= cap or not all(_is_int(t) and abs(t) < 10 ** 30
                                                                           for t in terms):
        return {"error": f"terms: a list of 5 to {cap} integers"}
    if not _is_int(k) or not 1 <= k <= 20:
        return {"error": "k: an integer from 1 to 20"}
    found = engine.agent.analyse_sequence(terms, k)
    if found is None:
        return {"next": None, "rule": None, "note": "no hypothesis explains every term; GENESIS does not guess"}
    nxt, h = found
    return {"next": nxt, "rule": {"family": h.family, "description": h.describe, "parameters": h.params},
            "note": "a hypothesis that explains every term given, not validated knowledge"}


def _grid_ok(g) -> bool:
    return isinstance(g, list) and 1 <= len(g) <= 30 and all(
        isinstance(r, list) and len(r) == len(g[0]) and 1 <= len(r) <= 30 and all(_is_int(c) and 0 <= c <= 9
                                                                                 for c in r) for r in g)


def skill_grid(engine: ChatEngine, guard, data: dict) -> dict:
    """Answers for an ARC-style task (stateless): programs and local rules that explain every example."""
    from . import grids
    train, test = data.get("train"), data.get("test")
    if not isinstance(train, list) or not 1 <= len(train) <= 10 or not all(
            isinstance(p, dict) and _grid_ok(p.get("input")) and _grid_ok(p.get("output")) for p in train):
        return {"error": "train: 1 to 10 pairs {input, output} of grids (lists of rows of 0-9, at most 30 x 30)"}
    if not isinstance(test, list) or not 1 <= len(test) <= 5 or not all(
            isinstance(c, dict) and _grid_ok(c.get("input")) for c in test):
        return {"error": "test: 1 to 5 objects {input} with a grid"}
    task = {"train": [{"input": p["input"], "output": p["output"]} for p in train],
            "test": [{"input": c["input"]} for c in test]}
    answers = grids.solve(task)
    return {"answers": answers, "note": "empty when no program explains every example; GENESIS does not guess"}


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
                if path == "/api/v1/hardware":
                    guard.require("chat.read")
                    from . import hardware
                    return self._send(200, hardware.apply())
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
        def _body(self, limit: int = MAX_BODY) -> Optional[dict]:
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
            if n > limit:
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
            data = self._body(MAX_GRID_BODY if url.path == "/api/v1/grid" else MAX_BODY)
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
                if path in ("/api/v1/sequence", "/api/v1/grid"):
                    guard.require("chat.read")
                    fn = skill_sequence if path.endswith("sequence") else skill_grid
                    res = self._call(guard, fn, engine, guard, data)
                    return self._send(400 if "error" in res else 200, res)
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
    from . import hardware
    hw = hardware.apply()  # threads and budgets that fit this machine
    print(hardware.describe(hw), flush=True)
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
:root[data-scheme="dark"]{color-scheme:dark;--page:#252422;--rail:#201f1d;--surface:#2d2c29;--tint:#393632;--ink:#eeeae2;--muted:#beb6aa;
 --border:#49453f;--accent:#e5a181;--ring:#896d5b;--action:#e9e5dd;--on-action:#292725;--error:#ffaca0;--shadow:#0003}
*{box-sizing:border-box}[hidden]{display:none!important}
html,body{height:100%;margin:0}body{height:100dvh}
body{display:flex;background:var(--page);color:var(--ink);font:16px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#side{width:17rem;flex:none;background:var(--rail);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:12px 10px 8px;overflow:hidden}
.side-top{display:flex;align-items:center;justify-content:space-between;min-height:44px;margin:0 4px 16px}
.icon-btn{background:none;border:0;border-radius:8px;padding:6px;display:flex;color:var(--muted)}
.icon-btn:hover,.nav-action:hover,#open-settings:hover{background:var(--tint);color:var(--ink)}
.nav-action,#open-settings{display:flex;align-items:center;gap:12px;width:100%;background:none;border:0;border-radius:10px;padding:9px 10px;font-size:14px;text-align:left}
.nav-action svg,#open-settings svg{width:20px;height:20px;flex:none}
#new{font-weight:600}#new svg{background:var(--accent);color:var(--page);border-radius:50%;padding:3px}
#search-box{padding:4px}#conv-search{width:100%;padding:7px 9px;border-radius:8px;border:1px solid var(--border);font:inherit;font-size:14px;background:var(--surface);color:var(--ink)}
.logo{width:28px;height:28px;border-radius:50%;flex:none;display:grid;place-items:center;font:600 16px Georgia,serif;color:var(--accent);border:1px solid var(--ring);background:var(--surface)}
.eyebrow{font:600 11px/1.5 ui-monospace,monospace;letter-spacing:.15em;text-transform:uppercase;color:var(--accent)}
.wordmark{font:26px/1.2 Georgia,serif;letter-spacing:-.05em;color:var(--ink)}
#history-list{flex:1;min-height:0;display:flex;flex-direction:column}
.hist-label{font-size:12px;color:var(--muted);padding:24px 10px 6px;font-weight:600}
#convs{overflow-y:auto;overscroll-behavior:contain}
#history-note{font-size:13px;color:var(--muted);margin:8px 10px}
.conv{display:block;width:100%;background:none;border:0;border-radius:8px;padding:8px 10px;font-size:14px;text-align:left;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink)}
.conv:hover,.conv.active{background:var(--tint)}.conv.active{font-weight:600}
.side-foot{margin-top:auto;border-top:1px solid var(--border);padding:8px 0 0}
.avatar{width:32px;height:32px;flex:none;display:grid;place-items:center;border-radius:50%;background:var(--tint);color:var(--accent);font:600 15px Georgia,serif}
.profile{display:grid;min-width:0;line-height:1.35}.profile strong{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600}
.profile small{color:var(--muted)}#open-settings svg{margin-left:auto;color:var(--muted);width:16px}
@media (min-width:769px){#side.collapsed{width:60px}#side.collapsed :is(.wordmark,.nav-label,#history-list,.profile,#open-settings svg){display:none}
 #side.collapsed .side-top,#side.collapsed .nav-action,#side.collapsed #open-settings{justify-content:center;padding-inline:0;margin-inline:0}}
#main{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
header{min-height:60px;flex:none;display:flex;align-items:center;gap:10px;padding:8px clamp(12px,3vw,40px);border-bottom:1px solid var(--border)}
.model{font:650 16px/1.2 ui-monospace,monospace;letter-spacing:.12em}
.model span{display:block;color:var(--muted);font:11px/1.5 system-ui;letter-spacing:.04em}
#signal{margin-left:auto;display:flex;align-items:center;gap:10px;color:var(--muted);font:13px system-ui}
.core{--size:32px;display:inline-grid;place-items:center;width:var(--size);height:var(--size);flex:none;position:relative;border-radius:50%;color:var(--accent);background:var(--surface)}
.core b{display:grid;place-items:center;width:53%;height:53%;border-radius:50%;font:600 calc(var(--size) * .46)/1 Georgia,serif}
.core::before,.core::after{content:"";position:absolute;inset:2%;border-radius:50%;border:2px solid currentColor;border-left-color:transparent;border-bottom-style:dotted;transform:rotate(-25deg)}
.core::after{inset:15%;border:1px solid var(--ring);border-right-color:transparent;transform:rotate(40deg)}
.hero-core{--size:clamp(60px,10vh,90px)}
[data-state="working"] #signal{color:var(--accent)}
[data-state="working"] :is(#signal,.processing) .core::before{animation:core-orbit 1.8s linear infinite}
[data-state="working"] :is(#signal,.processing) .core::after{animation:core-orbit 1.25s linear infinite reverse}
[data-state="working"] :is(#signal,.processing) .core b{animation:core-beat 1.3s ease-in-out infinite}
[data-state="writing"] :is(#signal,.revealing) .core b{animation:core-ink 1.6s ease-in-out infinite}
[data-state="error"] #signal,[data-state="error"] #signal .core{color:var(--error)}
@keyframes core-orbit{from{rotate:0deg}to{rotate:360deg}}
@keyframes core-beat{0%,100%{transform:scale(.9)}50%{transform:scale(1.12)}}
@keyframes core-ink{0%,100%{opacity:1}50%{opacity:.55}}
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
.processing{display:flex;align-items:flex-start;gap:16px;color:var(--accent);font:14px system-ui}
.msg .core{--size:36px}
.processing small{display:block;color:var(--muted);margin-top:3px}
#workspace{flex:1;min-height:0;display:flex;flex-direction:column;overflow:auto}
#empty{flex:none;margin-top:auto;display:flex;flex-direction:column;align-items:center;gap:9px;padding:20px 20px 8px;text-align:center}
#empty:not([hidden]) ~ #thread,#empty[hidden] ~ #composer .cards{display:none}
#empty:not([hidden]) ~ #composer{margin-bottom:auto}
#empty h1{font:normal clamp(30px,4vw,44px)/1.15 Georgia,serif;letter-spacing:-.035em;margin:0}
#empty p{color:var(--muted);margin:0 0 12px;max-width:34rem;font-size:15px}
.cards{display:flex;justify-content:center;flex-wrap:wrap;gap:6px;margin:12px auto 0}
.card{background:transparent;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:5px 11px;font-size:13px}
.card:hover{border-color:var(--ring);color:var(--ink)}
#composer{flex:none;padding:8px 0 max(10px,env(safe-area-inset-bottom));background:var(--page)}
#compose-form{background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:13px 12px 10px;box-shadow:0 4px 16px var(--shadow)}
#compose-form:focus-within{border-color:var(--ring)}
#input{display:block;width:100%;min-height:3.2em;max-height:min(10rem,21dvh);resize:none;border:0;outline:0;background:none;color:var(--ink);
 font:inherit;line-height:1.5;padding:2px 5px 6px}
textarea::placeholder{color:var(--muted)}
.controls{display:flex;align-items:center;justify-content:space-between;gap:8px;padding-top:6px;font-size:13px}
.tool-group,.send-group{display:flex;align-items:center;gap:5px;min-width:0}
.controls button,.controls select,#example{font:inherit;color:var(--muted);background:none;border:0;border-radius:9px;min-height:36px;cursor:pointer}
.controls button:not(:disabled):hover,.controls select:not(:disabled):hover,#example:hover{background:var(--tint);color:var(--ink)}
#mode{min-width:0;max-width:min(42vw,14rem);text-overflow:ellipsis;padding:3px 4px;color:var(--ink)}
#tools-toggle{display:grid;place-items:center;width:36px;flex:none;border:1px solid var(--border)}
#tools-toggle[aria-expanded="true"]{background:var(--tint)}#tools-toggle[aria-expanded="true"] svg{transform:rotate(45deg)}
#source-chip{max-width:25vw;text-overflow:ellipsis;overflow:hidden;white-space:nowrap;font-size:12px}
#compose-tools{margin:4px 0;padding:8px 10px;max-height:24dvh;overflow:auto;border:1px solid var(--border);border-radius:12px;font-size:13px;color:var(--muted)}
#pilot-fields label{display:block}#doc-label{font-weight:600}
#pilot-fields input,#document{font:inherit;color:var(--ink);border:1px solid var(--border);background:var(--page);border-radius:7px;padding:4px 8px}
#document{display:block;width:100%;resize:vertical;min-height:2.4em;max-height:10dvh}
#event-row{margin-top:5px}#event{max-width:100%}
#example,#skip{color:var(--accent);padding:3px 8px}#example{min-height:30px}
.controls #send{width:38px;height:38px;border-radius:12px;border:0;background:var(--accent);color:var(--page);display:grid;place-items:center;flex:none}
.controls #send:not(:disabled):hover{background:var(--action);color:var(--on-action)}
#send:disabled{background:var(--tint);color:var(--muted);cursor:default}
#skip:not([hidden]) + #send{display:none}
.note{font-size:12px;color:var(--muted);text-align:center;padding-top:8px}
#settings{width:min(44rem,calc(100% - 24px));max-height:calc(100dvh - 32px);padding:0;border:1px solid var(--border);border-radius:18px;background:var(--page);color:var(--ink);box-shadow:0 18px 70px #0003}
#settings::backdrop,#shade{background:#211c1859}#shade{position:fixed;inset:0;z-index:4;border:0}
.settings-head{display:flex;align-items:center;justify-content:space-between;padding:18px 22px 14px;border-bottom:1px solid var(--border)}
.settings-head h2{margin:0;font:26px/1.2 Georgia,serif}
.settings-layout{display:grid;grid-template-columns:10.5rem minmax(0,1fr);min-height:18rem}
.settings-nav{padding:14px 8px;background:var(--rail)}.settings-nav button{width:100%;border:0;border-radius:7px;background:none;text-align:left;padding:8px 10px;font-size:14px}
.settings-nav button[aria-current="page"],.settings-nav button:hover{background:var(--tint)}
.settings-pane{min-width:0;padding:20px 24px}.settings-pane h3{margin:0 0 16px;font:22px/1.2 Georgia,serif}
.pref-row{display:flex;align-items:center;justify-content:space-between;gap:14px;padding:13px 0;border-top:1px solid var(--border);font-size:14px}
.pref-row small,.settings-hint{display:block;color:var(--muted);font-size:12px;line-height:1.5}
.theme-group{border:0;padding:0;margin:0 0 15px}.theme-group legend{padding:0 0 8px;font-size:14px}
.theme-choices{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.theme-choices label{position:relative;cursor:pointer}
.theme-choices input{position:absolute;opacity:0}.theme-card{display:grid;gap:6px;padding:7px;border:1px solid var(--border);border-radius:9px;font-size:12px}
.theme-choices input:checked + .theme-card{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}
.theme-choices input:focus-visible + .theme-card{outline:2px solid var(--accent);outline-offset:2px}
.swatch{height:28px;border-radius:4px;background:linear-gradient(90deg,#e1ddd5 23%,#faf9f6 23%)}
.swatch.dark{background:linear-gradient(90deg,#201f1d 23%,#36332f 23%)}.swatch.system{background:linear-gradient(115deg,#ece9e2 50%,#34312e 50%)}
#logout{background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:8px;padding:6px 8px;font:inherit}
.pref-row input{accent-color:var(--accent);width:18px;height:18px;flex:none}
#account-id{overflow-wrap:anywhere}#status{font-size:14px}#settings-error{color:var(--error);font-size:13px;margin:6px 0}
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
@media (max-width:768px){#side{position:fixed;inset:0 auto 0 0;z-index:5;width:min(18rem,88vw);box-shadow:8px 0 30px var(--shadow)}#side.collapsed{visibility:hidden;transform:translateX(-100%)}.bubble{max-width:90%}.col{padding:0 13px}.msg.genesis{gap:9px}#empty{padding:18px 14px 5px}.note{font-size:11px}}
@media (max-width:540px){.settings-layout{grid-template-columns:1fr;min-height:0}.settings-nav{display:flex;gap:4px;padding:6px 12px}.settings-nav button{width:auto}.settings-pane{padding:16px}.settings-head{padding:14px 16px}.pref-row{flex-wrap:wrap}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body data-state="ready">
<nav id="side">
  <div class="side-top"><div class="wordmark">Genesis</div>
    <button class="icon-btn" id="close" aria-controls="history-list" title="Close sidebar"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg></button></div>
  <button id="new" class="nav-action"><svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 4v16M4 12h16"/></svg><span class="nav-label" data-i="new"></span></button>
  <button id="find" class="nav-action" aria-expanded="false" aria-controls="search-box"><svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg><span class="nav-label" data-i="search"></span></button>
  <div id="search-box" hidden><input type="search" id="conv-search" autocomplete="off"></div>
  <div id="history-list"><div class="hist-label" data-i="recent"></div>
    <div id="convs"></div><p id="history-note" role="status" hidden></p></div>
  <div class="side-foot"><button id="open-settings" aria-haspopup="dialog" aria-controls="settings" disabled>
    <span id="avatar" class="avatar" aria-hidden="true">G</span><span class="profile"><strong id="profile-name"></strong><small data-i="settings"></small></span>
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m8 10 4-4 4 4m-8 4 4 4 4-4"/></svg></button></div>
</nav>
<button id="shade" hidden tabindex="-1"></button>
<main id="main">
  <header><button class="icon-btn" id="menu" hidden aria-controls="side" title="Menu"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg></button>
    <div class="model">GENESIS<span data-i="model"></span></div>
    <div id="signal"><span class="core" aria-hidden="true"><b>G</b></span><span id="state" role="status" data-i="ready"></span></div></header>
  <div id="workspace">
  <div id="empty"><span class="core hero-core" aria-hidden="true"><b>G</b></span>
    <span class="eyebrow" data-i="console"></span><h1 data-i="hello"></h1><p id="intro" data-i="sub"></p></div>
  <div id="thread"><div class="col" id="msgs" role="log" aria-live="polite"></div></div>
  <div id="composer"><div class="col">
    <form id="compose-form">
      <textarea id="input" rows="2" maxlength="2000" required></textarea>
      <div id="compose-tools" hidden>
        <div id="pilot-fields" hidden><label for="document" id="doc-label"></label><textarea rows="2" id="document" maxlength="2000"></textarea>
          <label id="event-row" hidden><span data-i="event"></span> <input id="event" maxlength="80"></label></div>
        <button type="button" id="example" data-i="example"></button>
      </div>
      <div class="controls"><div class="tool-group">
        <button type="button" id="tools-toggle" aria-expanded="false" aria-controls="compose-tools"><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14M12 5v14"/></svg></button>
        <button type="button" id="source-chip" aria-controls="compose-tools" hidden></button></div>
        <div class="send-group"><select id="mode" disabled>
          <option value="chat" data-i="chat"></option><option value="write" data-i="write" disabled></option>
          <option value="cause" data-i="cause" disabled></option><option value="reason" data-i="reason" disabled></option>
          <option value="notes" data-i="notes" disabled></option></select>
          <button type="button" id="skip" hidden data-i="skip"></button>
          <button type="submit" id="send" disabled><svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5m-6 6 6-6 6 6"/></svg></button>
        </div></div>
    </form>
    <div class="note" data-i="note"></div><div class="cards" id="cards"></div>
  </div></div></div>
</main>
<dialog id="settings" aria-labelledby="settings-title">
  <div class="settings-head"><h2 id="settings-title" data-i="settings"></h2>
    <button id="settings-close" class="icon-btn"><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m6 6 12 12M18 6 6 18"/></svg></button></div>
  <div class="settings-layout">
    <div class="settings-nav"><button id="show-general" aria-controls="general-pane" aria-current="page" data-i="general"></button>
      <button id="show-account" aria-controls="account-pane" data-i="accountMemory"></button></div>
    <section class="settings-pane" id="general-pane"><h3 data-i="general"></h3>
      <form id="display-prefs"><fieldset class="theme-group"><legend data-i="appearance"></legend><div class="theme-choices">
        <label><input type="radio" name="theme" value="system" checked><span class="theme-card"><span class="swatch system" aria-hidden="true"></span><span data-i="themeSystem"></span></span></label>
        <label><input type="radio" name="theme" value="light"><span class="theme-card"><span class="swatch" aria-hidden="true"></span><span data-i="themeLight"></span></span></label>
        <label><input type="radio" name="theme" value="dark"><span class="theme-card"><span class="swatch dark" aria-hidden="true"></span><span data-i="themeDark"></span></span></label>
      </div></fieldset>
      <label class="pref-row"><span><span data-i="animate"></span><small data-i="motionHint"></small></span><input id="animate" type="checkbox" checked></label>
      </form><p class="settings-hint" id="pref-hint" data-i="localPrefs"></p></section>
    <section class="settings-pane" id="account-pane" hidden><h3 data-i="accountMemory"></h3>
      <div class="pref-row"><span data-i="identity"></span><strong id="account-id"></strong></div>
      <div class="pref-row"><span data-i="role"></span><span id="account-role"></span></div>
      <div class="pref-row"><div id="status" data-i="loadingMemory"></div></div>
      <button id="logout" data-i="logout" hidden></button><p id="settings-error" role="alert" hidden></p></section>
  </div>
</dialog>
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
  placeholder:'Écris à Genesis…', tools:'Options du message', sourceAdded:'Source ajoutée', sourceNeeded:'Source requise',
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
  placeholder:'Message Genesis…', tools:'Message options', sourceAdded:'Source added', sourceNeeded:'Source required',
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
  recent:'Discussions récentes', search:'Rechercher', searchTitle:'Rechercher dans les titres',
  noMatches:'Aucune discussion ne correspond.', noHistory:'Tes discussions apparaîtront ici.',
  settings:'Paramètres', closeSettings:'Fermer les paramètres', general:'Général', accountMemory:'Compte et mémoire',
  appearance:'Apparence', themeSystem:'Système', themeLight:'Clair', themeDark:'Sombre', animate:'Écriture progressive',
  motionHint:'Si le système réduit les animations, le texte s’affiche immédiatement.',
  localPrefs:'Ces préférences sont enregistrées dans ce navigateur uniquement.',
  unsaved:'Le navigateur ne permet pas de conserver ces préférences. Elles restent actives sur cette page.',
  invalidPrefs:'Préférence enregistrée non reconnue. Les valeurs par défaut sont utilisées.',
  localSpace:'Espace local', identity:'Compte', role:'Rôle', loadingMemory:'Lecture de la mémoire…', memoryError:'État de la mémoire indisponible.',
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
  recent:'Recent chats', search:'Search', searchTitle:'Search conversation titles',
  noMatches:'No matching conversations.', noHistory:'Your conversations will appear here.',
  settings:'Settings', closeSettings:'Close settings', general:'General', accountMemory:'Account & memory',
  appearance:'Appearance', themeSystem:'System', themeLight:'Light', themeDark:'Dark', animate:'Progressive replies',
  motionHint:'Replies appear immediately if your system requests reduced motion.',
  localPrefs:'These preferences are saved only in this browser.',
  unsaved:'This browser cannot save preferences. They still apply to this page.',
  invalidPrefs:'Saved preference not recognized. Using the defaults.',
  localSpace:'Local workspace', identity:'Account', role:'Role', loadingMemory:'Reading memory…', memoryError:'Memory status unavailable.',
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
const form = $('compose-form'), tray = $('compose-tools'), tools = $('tools-toggle'), sourceChip = $('source-chip');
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
let current = null, busy = false, loading = false, navigation = 0, canPilot = false, finishReveal = null;
function signal(state) {
  document.body.dataset.state = state;
  $('state').textContent = state === 'error' ? T.errorState : T[state];
}
function setTools(open) {
  tray.hidden = !open; tools.setAttribute('aria-expanded',String(open)); updateComposer();
}
tools.onclick = () => {
  const open = tray.hidden;
  setTools(open);
  if (open) (mode.value === 'chat' ? $('example') : doc).focus();
};
sourceChip.onclick = () => { setTools(true); doc.focus(); };
tray.addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); setTools(false); tools.focus(); }
});
function setMode(value, clear = true) {
  mode.value = canPilot && pilots[value] ? value : 'chat';
  const info = pilots[mode.value];
  if (clear) { doc.value = ''; target.value = ''; }
  $('pilot-fields').hidden = !info;
  $('event-row').hidden = mode.value !== 'cause';
  $('cards').hidden = !!info;
  doc.required = mode.value === 'cause' || mode.value === 'notes';
  $('doc-label').textContent = T.doc + (doc.required ? '' : ' (' + T.optional + ')');
  $('intro').textContent = info ? info[0] : T.sub;
  mode.title = info ? info[0] : T.chat;
  input.placeholder = info ? T.task : T.placeholder;
  input.setAttribute('aria-label', input.placeholder);
  setTools(!!info); resize();
}
mode.onchange = () => setMode(mode.value, false);
$('example').onclick = () => {
  const info = pilots[mode.value];
  input.value = info ? info[1] : T.cards[0][0]; doc.value = info ? info[2] : ''; target.value = '';
  setTools(!!info); resize(); input.focus();
};
$('side').setAttribute('aria-label', T.history);
for (const [id,label] of [['new',T.new],['find',T.searchTitle],['open-settings',T.settings],['menu',T.open],
                           ['shade',T.close],['settings-close',T.closeSettings]]) {
  $(id).title = label; $(id).setAttribute('aria-label',label);
}
$('conv-search').placeholder = T.searchTitle; $('conv-search').setAttribute('aria-label',T.searchTitle);
form.setAttribute('aria-label',T.placeholder); mode.setAttribute('aria-label',T.engine);
tools.title = T.tools; tools.setAttribute('aria-label',T.tools);
send.title = T.send; send.setAttribute('aria-label',T.send);

const systemDark = matchMedia('(prefers-color-scheme:dark)'), settings = $('settings'), preferencesKey = 'genesis.chat.display.v1';
const themeChoice = $('display-prefs').elements.namedItem('theme');
function applyAppearance() {
  const choice = themeChoice.value;
  document.documentElement.dataset.scheme = choice === 'system' ? (systemDark.matches ? 'dark' : 'light') : choice;
}
function readPreferences() {
  let saved;
  try { saved = localStorage.getItem(preferencesKey); }
  catch (e) { if (e.name !== 'SecurityError') throw e; $('pref-hint').textContent = T.unsaved; return; }
  if (saved === null) return;
  const match = /^(system|light|dark):(progressive|instant)$/.exec(saved);
  if (!match) { $('pref-hint').textContent = T.invalidPrefs; return; }
  themeChoice.value = match[1]; $('animate').checked = match[2] === 'progressive';
}
function savePreferences() {
  applyAppearance();
  if (!$('animate').checked) finishReveal?.();
  try {
    localStorage.setItem(preferencesKey,themeChoice.value + ':' + ($('animate').checked ? 'progressive' : 'instant'));
    $('pref-hint').textContent = T.localPrefs;
  } catch (e) {
    if (!['SecurityError','QuotaExceededError'].includes(e.name)) throw e;
    $('pref-hint').textContent = T.unsaved;
  }
}
readPreferences(); applyAppearance();
systemDark.addEventListener('change',applyAppearance);
$('display-prefs').onchange = savePreferences;
function settingsPane(account) {
  $('general-pane').hidden = account; $('account-pane').hidden = !account;
  $('show-' + (account ? 'account' : 'general')).setAttribute('aria-current','page');
  $('show-' + (account ? 'general' : 'account')).removeAttribute('aria-current');
  if (account) loadStatus();
}
$('show-general').onclick = () => settingsPane(false);
$('show-account').onclick = () => settingsPane(true);
$('open-settings').onclick = () => { settingsPane(false); settings.showModal(); $('show-general').focus(); };
$('settings-close').onclick = () => settings.close();
settings.addEventListener('click', e => {
  if (e.target !== settings) return;
  const r = settings.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) settings.close();
});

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
  if (settings.open) settings.close();
  $('side').inert = $('main').inert = true; $('shade').hidden = true;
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
  const local = me.user === 'local';
  $('profile-name').textContent = $('account-id').textContent = local ? T.localSpace : me.user;
  $('account-role').textContent = me.role; $('avatar').textContent = local ? 'G' : me.user[0].toLocaleUpperCase(LANG);
  $('open-settings').disabled = false; $('logout').hidden = local;
}
$('logout').onclick = async () => {
  $('logout').disabled = true; $('settings-error').hidden = true;
  try { await api('/api/logout',{}); location.reload(); }
  catch (e) {
    $('settings-error').textContent = T.error + e.message; $('settings-error').hidden = false; $('logout').disabled = false;
  }
};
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
const genesisMark = $('signal').querySelector('.core');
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
    div.innerHTML = '<div class="body">' +
      (pilot ? '<div class="pilot-tag">' + esc(T[meta.mode] + ' · ' + T.pilot) + '</div>' : '') +
      (pilot ? '<div class="reply-text pilot-text">' + esc(m.text) : '<div class="reply-text">' + md(m.text)) + '</div>' +
      '<div class="actions"><button class="icon-btn copy" title="' + T.copy + '"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg></button>' +
      (intent ? '<span class="chip">' + esc((pilot ? T[meta.mode] : intent) + st) + '</span>' : '') +
      (meta.learned_word || meta.interpreted ? '<span class="chip">' + esc(T.learnedWord) + '</span>' : '') + '</div></div>';
    div.prepend(genesisMark.cloneNode(true));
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
  if (!length || !$('animate').checked || reducedMotion.matches || document.hidden) return;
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
      finishReveal = null;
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
    finishReveal = finish;
    skip.addEventListener('click',finish); reducedMotion.addEventListener('change',finish);
    document.addEventListener('visibilitychange',finish);
    frame = requestAnimationFrame(tick);
  });
}
function typing(selected) {
  const div = document.createElement('div');
  div.className = 'msg processing';
  div.innerHTML = '<span>' + esc(T[selected] + ' · ' + T.working) +
    '<small>' + esc(T.pending[selected]) + '</small></span>';
  div.prepend(genesisMark.cloneNode(true));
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
    if (c.id === current) b.setAttribute('aria-current','page');
    b.title = b.textContent = c.title || T.untitled;
    b.onclick = () => openConv(c.id).catch(showError);
    box.appendChild(b);
  }
  filterHistory();
}
function filterHistory() {
  const fold = s => s.normalize('NFD').replace(/\p{M}/gu,'').toLocaleLowerCase(LANG);
  const query = fold($('conv-search').value.trim()), buttons = $('convs').children;
  let visible = 0;
  for (const b of buttons) {
    b.hidden = !fold(b.textContent).includes(query);
    if (!b.hidden) visible++;
  }
  $('history-note').textContent = buttons.length ? T.noMatches : T.noHistory;
  $('history-note').hidden = visible !== 0;
}
function searchHistory(open) {
  $('search-box').hidden = !open; $('find').setAttribute('aria-expanded',String(open));
  if (open) $('conv-search').focus();
  else { $('conv-search').value = ''; filterHistory(); }
}
$('conv-search').oninput = filterHistory;
$('find').onclick = () => { setSide(true); searchHistory($('search-box').hidden); };
async function loadStatus() {
  try {
    const s = await api('/api/status');
    $('status').innerHTML = '<b>' + T.stage + ' ' + s.stage + '</b> — ' + esc(s.stage_name) + '<br>' +
      s.knowledge + ' ' + T.beliefs + ' (' + s.validated + ' ' + T.validated + ') · ' + s.episodes + ' ' + T.episodes;
  } catch (e) { $('status').textContent = T.memoryError + ' ' + e.message; }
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
    if (mobile.matches && !settings.open) { setSide(false); input.focus(); }
  } finally { if (nav === navigation) { loading = false; resize(); } }
}
function newChat() {
  if (busy) return;
  ++navigation; loading = false; current = null; history.replaceState(null, '', location.pathname);
  input.value = ''; setMode('chat'); showEmpty(); signal('ready'); searchHistory(false); loadConvs().catch(showError);
  if (mobile.matches) setSide(false);
  input.focus();
}
function showError(e) {
  signal('error'); addMsg({role:'genesis', text:T.error + e.message, meta:{}});
}
async function submit(text, selected = mode.value) {
  text = (text ?? input.value).trim();
  const source = selected === 'chat' ? '' : doc.value, event = selected === 'cause' ? target.value.trim() : '';
  if (!text || busy || loading || ((selected === 'cause' || selected === 'notes') && !source.trim())) return;
  const payload = {text, lang:LANG, mode:selected, document:source, event};
  busy = true; signal('working'); $('new').disabled = mode.disabled = $('example').disabled = tools.disabled = true;
  setTools(false);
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
    loadConvs().catch(showError);
    if (settings.open && !$('account-pane').hidden) loadStatus();
  } catch (e) {
    t.remove(); optimistic.remove(); setTools(mode.value !== 'chat'); showError(e);
  } finally {
    msgs.removeAttribute('aria-busy');
    busy = false; $('new').disabled = $('example').disabled = tools.disabled = false; mode.disabled = !canPilot;
    input.readOnly = doc.readOnly = target.readOnly = false; resize();
    if ($('login').hidden && !settings.open && !$('side').contains(document.activeElement) &&
        !msgs.contains(document.activeElement)) input.focus({preventScroll:true});
  }
}
function updateComposer() {
  const hasSource = !!doc.value.trim(), needsSource = doc.required && !hasSource;
  sourceChip.hidden = busy || !tray.hidden || mode.value === 'chat' || (!hasSource && !needsSource);
  sourceChip.textContent = hasSource ? T.sourceAdded : T.sourceNeeded;
  send.disabled = busy || loading || !input.value.trim() || needsSource;
}
function resize() { input.style.height = 'auto'; input.style.height = input.scrollHeight + 'px'; updateComposer(); }
input.addEventListener('input', resize);
doc.addEventListener('input', updateComposer);
window.addEventListener('resize',resize);
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!send.disabled) form.requestSubmit(); }
});
form.addEventListener('submit', e => { e.preventDefault(); submit(); });
$('new').onclick = newChat;
function setSide(open) {
  const narrow = mobile.matches, login = !$('login').hidden;
  $('side').classList.toggle('collapsed',!open); $('side').inert = login || (narrow && !open);
  $('main').inert = login || (narrow && open); $('shade').hidden = login || !narrow || !open;
  $('menu').hidden = !narrow || open; $('menu').setAttribute('aria-expanded',String(open));
  $('close').title = open ? T.close : T.open; $('close').setAttribute('aria-label',$('close').title);
  $('close').setAttribute('aria-expanded',String(open));
  if (!open && !$('search-box').hidden) searchHistory(false);
}
const mobile = matchMedia('(max-width:768px)');
$('close').onclick = () => {
  setSide($('side').classList.contains('collapsed'));
  if (!$('menu').hidden) $('menu').focus();
};
$('menu').onclick = () => { setSide(true); $('close').focus(); };
$('shade').onclick = () => { setSide(false); $('menu').focus(); };
mobile.addEventListener('change', () => setSide(!mobile.matches));
$('side').addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (!$('search-box').hidden) { searchHistory(false); $('find').focus(); }
  else if (!$('side').classList.contains('collapsed')) $('close').click();
});
msgs.addEventListener('click', e => { const a = e.target.closest('a.kid'); if (a) submit(T.explain + a.dataset.k, 'chat'); });
for (const [q, sub] of T.cards) {
  const b = document.createElement('button'); b.className = 'card';
  b.textContent = sub; b.title = q;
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
  showMe(me);
  const m = location.hash.match(/c=(\d+)/);
  if (m) openConv(+m[1]).catch(e => { if (e.status === 404) newChat(); else showError(e); }); else newChat();
  input.focus();
}
boot();
</script>
</body></html>
"""
