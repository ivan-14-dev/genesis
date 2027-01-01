"""Genesis as an everyday assistant: one calm chat page and one JSON API, served from this machine (stdlib only).

``python -m genesis assistant`` opens a chat where each message goes to whichever part of Genesis fits it best:

- a list of numbers (``1, 1, 2, 5, 14, 42``) goes to the sequence analyst, which gives the next terms and its rule;
- an ARC-style task (JSON with ``train`` and ``test``) goes to the grid solver;
- a word problem goes to Qwen3 when its weights are downloaded (Genesis checks its arithmetic after it answers),
  and to Genesis's own word-problem solver otherwise, or as a second opinion;
- anything else goes to Qwen3 when it is there; without it, Genesis says what it can do instead of guessing.

Every answer says which part of Genesis gave it. Qwen's words arrive as they are written.

API (for an application, a chatbot, a device):

    GET  /api/info      what this Genesis can do on this machine (skills, Qwen present or not)
    POST /api/ask       {"text": "..."} -> lines of JSON: {"token": "..."} as Qwen writes, then
                        {"done": true, "answer": "...", "by": "...", "details": {...}}

Defences: it listens on 127.0.0.1 unless told otherwise, checks the Host header against the names it serves
(against DNS rebinding), accepts only same-origin JSON writes, bounds the body size, answers one message at a time,
and sends a strict content security policy with a hash-pinned inline script and style.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse

MAX_BODY = 256 * 1024
MAX_TOKENS = 384
SYSTEM = ("You are Genesis, an AI assistant created by BAYIGA BOGMIS Ivan. Answer in the language of the question, "
          "clearly and briefly. If you do not know, say so. For calculations, write each step as `a * b = c`.")

_NUMBERS = re.compile(r"^\s*-?\d+(?:\s*[,; ]\s*-?\d+){4,}\s*[,;]?\s*(?:\.\.\.|…)?\s*$")
_WORD_PROBLEM = re.compile(r"\d")


# ------------------------------------------------------------------ the brain: which part of Genesis answers
class Brain:
    def __init__(self, qwen_dir: Optional[str] = None):
        self.lock = threading.Lock()
        self.qwen_dir = qwen_dir
        self._qwen = None
        self._qwen_error = None

    # Qwen is optional: only in the repository that carries genesis.external, and only once its weights are fetched.
    def qwen_available(self) -> bool:
        try:
            from .external import qwen  # noqa: F401
        except ImportError:
            return False
        folder = self.qwen_dir or qwen.DEFAULT_DIR
        return os.path.exists(os.path.join(folder, "model.safetensors"))

    def qwen(self):
        if self._qwen is None and self._qwen_error is None and self.qwen_available():
            from .external import qwen
            try:
                self._qwen = qwen.Qwen3(self.qwen_dir or qwen.DEFAULT_DIR)
            except Exception as exc:  # a broken download: say so, fall back to Genesis alone
                self._qwen_error = str(exc)
        return self._qwen

    def info(self) -> dict:
        return {"name": "Genesis", "skills": ["sequences", "grids", "word problems", "conversation"],
                "qwen": self.qwen_available(),
                "note": None if self.qwen_available() else
                "Qwen3 is not downloaded here: conversation and word problems use Genesis alone "
                "(python -m genesis qwen fetch, in the genesis repository)."}

    @staticmethod
    def kind(text: str) -> str:
        t = text.strip()
        if t.startswith("{"):
            try:
                data = json.loads(t)
                if isinstance(data, dict) and "train" in data and "test" in data:
                    return "grid"
            except ValueError:
                pass
        if _NUMBERS.match(t):
            return "sequence"
        if len(_WORD_PROBLEM.findall(t)) >= 2 and len(t.split()) >= 8:
            return "word problem"
        return "conversation"

    def answer(self, text: str, on_token: Optional[Callable[[str], None]] = None) -> dict:
        with self.lock:  # one message at a time: the engines are not shared between threads
            kind = self.kind(text)
            if kind == "grid":
                return self._grid(text)
            if kind == "sequence":
                return self._sequence(text)
            if kind == "word problem":
                return self._word_problem(text, on_token)
            return self._conversation(text, on_token)

    def _sequence(self, text: str) -> dict:
        from . import sequences
        terms = [int(x) for x in re.findall(r"-?\d+", text)]
        if len(terms) < 6:
            return {"answer": "Donne-moi au moins 6 nombres : Genesis garde toujours le dernier pour vérifier sa règle.",
                    "by": "Genesis, analyste des suites", "details": {"terms": terms}}
        found = sequences.predict(terms, 5)
        if found is None:
            return {"answer": "Je ne trouve aucune règle qui explique tous ces nombres, donc je ne devine pas.",
                    "by": "Genesis, analyste des suites", "details": {"terms": terms}}
        nxt, h = found
        return {"answer": f"Les prochains termes : {', '.join(str(n) for n in nxt)}.\nRègle trouvée : {h.describe}.",
                "by": "Genesis, analyste des suites", "details": {"next": nxt, "family": h.family}}

    def _grid(self, text: str) -> dict:
        from . import grids
        task = json.loads(text)
        try:
            answers = grids.solve({"train": task["train"], "test": task["test"]})
        except Exception:
            return {"answer": "Cette tâche n'a pas la forme attendue : des paires de grilles de 0 à 9.",
                    "by": "Genesis, grilles", "details": {}}
        if not answers or not answers[0]:
            return {"answer": "Aucun programme n'explique tous les exemples, donc je ne devine pas.",
                    "by": "Genesis, grilles", "details": {}}
        first = answers[0][0]
        rows = "\n".join(" ".join(str(c) for c in r) for r in first["grid"])
        return {"answer": f"Ma réponse pour la première grille de test :\n```\n{rows}\n```\nProgramme : {first['program']}",
                "by": "Genesis, grilles", "details": {"answers": answers}}

    def _word_problem(self, text: str, on_token) -> dict:
        from . import word_problems as W
        own = W.solve(text)
        own_answer = None if own is None else W._fmt(own["answer"])
        model = self.qwen()
        if model is None:
            if own is None:
                return {"answer": "Je n'ai pas trouvé de calcul qui mène à une réponse sûre.",
                        "by": "Genesis, problèmes écrits", "details": {}}
            steps = "\n".join(own["steps"])
            return {"answer": f"{steps}\nRéponse : {own_answer}", "by": "Genesis, problèmes écrits",
                    "details": {"steps": own["steps"]}}
        text_out = self._stream(model, text, on_token)
        from .external import check
        checked = check.answer(text, text_out)
        note = ""
        if checked["wrong"]:
            note += f"\n\nGenesis a refait les calculs : {len(checked['wrong'])} corrigé(s), réponse {checked['answer']}."
        if own_answer is not None and checked["answer"] is not None and str(checked["answer"]) != own_answer:
            note += f"\n\nLe solveur de Genesis trouve {own_answer} : vérifie avant de t'y fier."
        return {"answer": text_out + note, "by": "Qwen3, calculs vérifiés par Genesis",
                "details": {"checked": str(checked["answer"]), "genesis": own_answer, "wrong": checked["wrong"]}}

    def _conversation(self, text: str, on_token) -> dict:
        model = self.qwen()
        if model is None:
            return {"answer": "Sans Qwen3 sur cette machine, je sais trouver la suite d'une liste de nombres, résoudre "
                              "une grille ARC (en JSON) ou un problème de calcul écrit. Essaie par exemple : "
                              "1, 1, 2, 5, 14, 42",
                    "by": "Genesis", "details": {"qwen": False}}
        return {"answer": self._stream(model, text, on_token), "by": "Qwen3, dans le moteur de Genesis",
                "details": {}}

    @staticmethod
    def _stream(model, text: str, on_token) -> str:
        prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids: list = []
        shown = [""]

        def tok(t):
            ids.append(t)
            now = model.tok.decode(ids)
            if on_token and not now.endswith("\ufffd"):  # wait for a whole character
                on_token(now[len(shown[0]):])
                shown[0] = now

        out = model.generate(prompt, MAX_TOKENS, on_token=tok)
        return out.strip()


# ------------------------------------------------------------------ HTTP
def _csp_hash(tag: str) -> str:
    body = PAGE.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
    return "'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"


def allowed_hosts(host: str, port: int, extra: Iterable[str] = ()) -> set:
    names = {"127.0.0.1", "localhost", "[::1]"} | {h.lower() for h in extra}
    if host not in ("", "0.0.0.0", "::"):
        names.add(f"[{host}]" if ":" in host else host)
    return {n if re.search(r":\d+$", n) else f"{n}:{port}" for n in names}


def make_handler(brain: Brain, hosts: set):
    csp = ("default-src 'none'; connect-src 'self'; img-src 'self' data:; "
           f"script-src {_csp_hash('script')}; style-src {_csp_hash('style')}; base-uri 'none'; "
           "form-action 'none'; frame-ancestors 'none'")

    class Handler(BaseHTTPRequestHandler):
        server_version = "Genesis"
        sys_version = ""

        def log_message(self, *a):
            pass

        def _headers(self, code: int, ctype: str, length: Optional[int] = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy", csp)
            self.end_headers()

        def _json(self, code: int, data: dict):
            body = json.dumps(data, ensure_ascii=False).encode()
            self._headers(code, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def _host_ok(self) -> bool:
            if (self.headers.get("Host") or "").lower() in hosts:
                return True
            self._json(421, {"error": "unknown host"})
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = PAGE.encode()
                self._headers(200, "text/html; charset=utf-8", len(body))
                return self.wfile.write(body)
            if path == "/api/info":
                return self._json(200, brain.info())
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            if urlparse(self.path).path != "/api/ask":
                return self._json(404, {"error": "not found"})
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json(415, {"error": "JSON only"})
            if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
                return self._json(403, {"error": "cross-site request"})
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() not in hosts:
                return self._json(403, {"error": "cross-site request"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 < n <= MAX_BODY:
                return self._json(413, {"error": f"body: 1 to {MAX_BODY} bytes"})
            try:
                data = json.loads(self.rfile.read(n))
            except ValueError:
                return self._json(400, {"error": "invalid JSON"})
            text = data.get("text") if isinstance(data, dict) else None
            if not isinstance(text, str) or not text.strip():
                return self._json(400, {"error": "text required"})
            self._headers(200, "application/x-ndjson; charset=utf-8")
            self.close_connection = True

            def send(obj):
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            try:
                result = brain.answer(text, lambda piece: send({"token": piece}))
                send({"done": True, **result})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:  # never crash the server, never leak internals
                send({"done": True, "answer": "Une erreur interne m'a empêché de répondre.", "by": "Genesis",
                      "details": {}})

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8770, qwen_dir: Optional[str] = None,
          allow_hosts: Iterable[str] = (), on_ready: Optional[Callable[[str], None]] = None) -> None:
    brain = Brain(qwen_dir)
    srv = ThreadingHTTPServer((host, port), None)
    srv.RequestHandlerClass = make_handler(brain, allowed_hosts(host, srv.server_port, allow_hosts))
    srv.daemon_threads = True
    shown = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    url = f"http://{shown}:{srv.server_port}/"
    print(f"Genesis assistant on {url}  (Qwen3: {'yes' if brain.qwen_available() else 'no'}; Ctrl+C to stop)",
          flush=True)
    if on_ready:
        on_ready(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def add_parser(sub) -> None:
    a = sub.add_parser("assistant", help="a calm chat page and a JSON API over every part of Genesis")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8770)
    a.add_argument("--qwen-dir", default=None, help="where Qwen3's files are (default: ~/.genesis/models)")
    a.add_argument("--allow-host", action="append", default=[], help="another Host name to accept")
    a.add_argument("--open", action="store_true", help="open the page in the browser")


def main(args) -> int:
    def ready(url):
        if args.open:
            import webbrowser
            webbrowser.open(url)
    try:
        serve(args.host, args.port, args.qwen_dir, args.allow_host, ready)
    except OSError as exc:
        print(f"cannot serve on {args.host}:{args.port}: {exc}")
        return 1
    return 0


PAGE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Genesis</title>
<style>
:root{--bg:#f7f6f2;--panel:#ffffff;--ink:#23211d;--muted:#75716a;--line:#e6e3dc;--accent:#3f6b5c;--me:#ecebe5}
@media (prefers-color-scheme:dark){:root{--bg:#1d1c1a;--panel:#262522;--ink:#ecebe6;--muted:#a19d95;--line:#35332f;
--accent:#86b6a3;--me:#302e2b}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
display:flex;flex-direction:column;height:100dvh}
header{display:flex;align-items:center;gap:.6rem;padding:.9rem 1.2rem;border-bottom:1px solid var(--line)}
header b{font:600 1.05rem/1 Georgia,"Times New Roman",serif;letter-spacing:.01em}
header span{color:var(--muted);font-size:.85rem}
.dot{width:.6rem;height:.6rem;border-radius:50%;background:var(--accent)}
main{flex:1;overflow-y:auto;padding:1.5rem 1rem 1rem}
.col{max-width:46rem;margin:0 auto}
.hello{text-align:center;margin:12vh auto 2rem;color:var(--muted)}
.hello h1{font:400 2rem/1.2 Georgia,"Times New Roman",serif;color:var(--ink);margin:0 0 .5rem}
.chips{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;margin-top:1.2rem}
.chip{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:999px;padding:.45rem .9rem;
font:inherit;font-size:.9rem;cursor:pointer}
.chip:hover{border-color:var(--accent)}
.msg{margin:0 0 1.4rem}
.me{display:flex;justify-content:flex-end}
.me div{background:var(--me);border-radius:1.1rem;padding:.6rem 1rem;max-width:85%;white-space:pre-wrap}
.bot div{white-space:pre-wrap}
.by{color:var(--muted);font-size:.78rem;margin-top:.35rem}
pre{background:var(--panel);border:1px solid var(--line);border-radius:.6rem;padding:.7rem;overflow-x:auto;
font:.9rem/1.35 ui-monospace,Menlo,Consolas,monospace}
footer{padding:.8rem 1rem 1.1rem}
form{max-width:46rem;margin:0 auto;display:flex;gap:.5rem;align-items:flex-end;background:var(--panel);
border:1px solid var(--line);border-radius:1.2rem;padding:.5rem .5rem .5rem 1rem;box-shadow:0 1px 6px rgba(0,0,0,.05)}
textarea{flex:1;border:0;outline:0;resize:none;background:transparent;color:var(--ink);font:inherit;max-height:12rem;
padding:.35rem 0}
button.send{border:0;background:var(--accent);color:#fff;width:2.3rem;height:2.3rem;border-radius:50%;font-size:1.1rem;
cursor:pointer}
button.send:disabled{opacity:.4;cursor:default}
.note{max-width:46rem;margin:.5rem auto 0;color:var(--muted);font-size:.75rem;text-align:center}
</style></head><body>
<header><i class="dot"></i><b>Genesis</b><span id="state"></span></header>
<main id="log"><div class="col" id="col">
<div class="hello" id="hello"><h1>Bonjour, que veux-tu faire ?</h1>
<div>Suites de nombres, grilles ARC, problèmes de calcul, ou une simple question.</div>
<div class="chips"><button class="chip" data-q="1, 1, 2, 5, 14, 42">Trouver la suite : 1, 1, 2, 5, 14, 42</button>
<button class="chip" data-q="Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?">Un problème de calcul</button>
<button class="chip" data-q="Explique simplement ce qu'est un réseau de neurones.">Une question</button></div></div>
</div></main>
<footer><form id="f"><textarea id="t" rows="1" placeholder="Écris à Genesis…" aria-label="Message"></textarea>
<button class="send" id="b" type="submit" aria-label="Envoyer">↑</button></form>
<div class="note">Genesis peut se tromper. Chaque réponse dit quelle partie de Genesis l'a donnée.</div></footer>
<script>
const log = document.getElementById('log'), col = document.getElementById('col'), t = document.getElementById('t'),
  b = document.getElementById('b'), state = document.getElementById('state');
fetch('/api/info').then(r => r.json()).then(i => { state.textContent = i.qwen ? '· avec Qwen3' : '· sans modèle externe'; });
function bubble(cls, text) {
  const h = document.getElementById('hello'); if (h) h.remove();
  const m = document.createElement('div'); m.className = 'msg ' + cls;
  const d = document.createElement('div'); d.textContent = text; m.appendChild(d);
  col.appendChild(m); log.scrollTop = log.scrollHeight; return m;
}
function render(el, text) {
  el.textContent = '';
  text.split(/```/).forEach((part, k) => {
    if (k % 2) { const p = document.createElement('pre'); p.textContent = part.replace(/^\n/, ''); el.appendChild(p); }
    else el.appendChild(document.createTextNode(part));
  });
}
async function ask(text) {
  bubble('me', text); b.disabled = true;
  const m = bubble('bot', '…'), d = m.firstChild; let shown = '';
  try {
    const r = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})});
    if (!r.ok) { const e = await r.json(); d.textContent = e.error || 'Erreur'; return; }
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream: true}); let k;
      while ((k = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, k); buf = buf.slice(k + 1); if (!line) continue;
        const o = JSON.parse(line);
        if (o.token !== undefined) { shown += o.token; d.textContent = shown; }
        if (o.done) { render(d, o.answer); const by = document.createElement('div'); by.className = 'by';
          by.textContent = o.by; m.appendChild(by); }
        log.scrollTop = log.scrollHeight;
      }
    }
  } catch (e) { d.textContent = 'Genesis ne répond pas.'; }
  finally { b.disabled = false; t.focus(); }
}
document.getElementById('f').addEventListener('submit', e => { e.preventDefault();
  const v = t.value.trim(); if (!v || b.disabled) return; t.value = ''; t.style.height = ''; ask(v); });
t.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault();
  document.getElementById('f').requestSubmit(); } });
t.addEventListener('input', () => { t.style.height = ''; t.style.height = t.scrollHeight + 'px'; });
document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => ask(c.dataset.q)));
</script>
</body></html>
"""
