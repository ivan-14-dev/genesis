import json
import os
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import HTTPServer

import pytest

from genesis.agent import Genesis
from genesis.chat import ChatEngine, detect_lang
from genesis.chat_server import make_handler
from genesis.environments import ObjectWorld, SequenceWorld, sandboxed


@pytest.fixture
def engine(tmp_path):
    agent = Genesis(str(tmp_path / "chat.db"))
    yield ChatEngine(agent, lambda s: sandboxed(SequenceWorld(s), 1000))
    agent.close()


def _say(engine, cid, text, lang="en"):
    return engine.send(cid, text, lang)["reply"]


def test_sequence_is_learned_through_the_cognitive_cycle(engine):
    cid = engine.new_conversation("en")["id"]
    r = _say(engine, cid, "3, 7, 11, 15, 19, 23, 27, 31")
    assert r["meta"]["intent"] == "sequence"
    assert r["meta"]["status"] == "validated"
    assert "(x[t-1] + 4)" in r["text"]
    assert "35, 39, 43" in r["text"]
    rows = engine.ltm.db.execute("SELECT provenance FROM episodes").fetchall()
    assert rows and {p for (p,) in rows} == {"user-provided"}


def test_continuing_a_sequence_accumulates_evidence(engine):
    cid = engine.new_conversation("en")["id"]
    r = _say(engine, cid, "1 1 2 3 5 8")
    assert r["meta"]["status"] != "validated"  # too little evidence yet
    r = _say(engine, cid, "continue 13 21 34 55 89 144")
    assert r["meta"]["status"] == "validated"
    assert "x[t-1] + x[t-2]" in r["text"] or "x[t-2] + x[t-1]" in r["text"]


def test_noise_is_reported_unpredictable_not_invented(engine):
    cid = engine.new_conversation("en")["id"]
    r = _say(engine, cid, "5 9 1 7 3 8 2 6 4 0 5 1 9 3")
    assert r["meta"]["status"] == "unpredictable"


def test_explain_cites_supporting_episodes(engine):
    cid = engine.new_conversation("fr")["id"]
    r = _say(engine, cid, "2 4 8 16 32 64 128 256", "fr")
    kid = r["meta"]["knowledge_id"]
    for q in (f"explique {kid}", "pourquoi ?"):
        e = _say(engine, cid, q, "fr")
        assert e["meta"]["intent"] == "explain"
        assert f"#{kid}" in e["text"] and "épisode" in e["text"]
    assert "aucune connaissance #9999" in _say(engine, cid, "explique 9999", "fr")["text"]


def test_unknown_text_is_answered_honestly(engine):
    cid = engine.new_conversation("en")["id"]
    r = _say(engine, cid, "what is the capital of France")
    assert r["meta"]["intent"] == "unknown-topic"
    assert "capital" in r["text"] and "cannot answer" in r["text"]
    r = _say(engine, cid, "blorp zingle")
    assert r["meta"]["intent"] == "not-understood"
    assert "unknown to me" in r["text"]


def test_limits_and_language_detection(engine):
    cid = engine.new_conversation("en")["id"]
    before = engine.ltm.count("episodes")
    assert "refused" in _say(engine, cid, "1 2 3 99999999999 5")["text"]
    assert "refused" in _say(engine, cid, " ".join(["1"] * 201))["text"]
    assert engine.ltm.count("episodes") == before
    assert detect_lang("bonjour, que sais-tu ?") == "fr"
    assert detect_lang("hello, what do you know?") == "en"
    assert detect_lang("1 2 3", "fr") == "fr"


def test_explore_and_self_knowledge(engine):
    cid = engine.new_conversation("en")["id"]
    r = _say(engine, cid, "explore 60")
    assert r["meta"]["intent"] == "explore"
    for q, intent in (("what do you know?", "knowledge"), ("stage", "stage"),
                      ("limitations", "limitations"), ("help", "help")):
        assert _say(engine, cid, q)["meta"]["intent"] == intent


def test_conversations_persist_across_sessions(tmp_path):
    db = str(tmp_path / "p.db")
    a = Genesis(db)
    e = ChatEngine(a)
    cid = e.new_conversation("en")["id"]
    e.send(cid, "4 9 14 19 24 29 34", "en")
    a.close()
    a = Genesis(db)
    e = ChatEngine(a)
    assert [c["id"] for c in e.conversations()] == [cid]
    msgs = e.messages(cid)
    assert [m["role"] for m in msgs] == ["user", "genesis"]
    assert e.conversations()[0]["title"].startswith("4 9 14")
    a.close()


# ------------------------------------------------------------------- HTTP API
@pytest.fixture
def server(tmp_path):
    ready, box = threading.Event(), {}

    def run():  # the SQLite connection must live on the serving thread
        agent = Genesis(str(tmp_path / "http.db"))
        engine = ChatEngine(agent, object_factory=lambda s: sandboxed(ObjectWorld(s), 1000))
        srv = HTTPServer(("127.0.0.1", 0), make_handler(engine))
        box["srv"], box["url"] = srv, f"http://127.0.0.1:{srv.server_port}"
        ready.set()
        try:
            srv.serve_forever(poll_interval=0.05)
        finally:
            srv.server_close()
            agent.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(10)
    yield box["url"]
    box["srv"].shutdown()
    t.join(10)


def _req(url, data=None, headers=None):
    body = None if data is None else (data if isinstance(data, bytes) else json.dumps(data).encode())
    h = {"Content-Type": "application/json"} if data is not None else {}
    h.update(headers or {})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, h), timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_api_round_trip_and_guards(server):
    code, page = _req(server + "/")
    assert code == 200 and b"GENESIS" in page
    code, body = _req(server + "/api/conversations", {"lang": "en"})
    cid = json.loads(body)["id"]
    code, body = _req(f"{server}/api/conversations/{cid}/messages", {"text": "10 20 30 40 50 60 70"})
    assert code == 200 and json.loads(body)["reply"]["meta"]["intent"] == "sequence"
    code, body = _req(f"{server}/api/conversations/{cid}")
    assert len(json.loads(body)["messages"]) == 2
    assert json.loads(_req(server + "/api/status")[1])["knowledge"] >= 1

    url = f"{server}/api/conversations/{cid}/messages"
    assert _req(url, b"text=hi", {"Content-Type": "application/x-www-form-urlencoded"})[0] == 415
    assert _req(url, {"text": "hi"}, {"Origin": "http://evil.example"})[0] == 403
    assert _req(url, {"text": ""})[0] == 400
    assert _req(url, {"text": "x" * 20000})[0] == 413
    assert _req(f"{server}/api/conversations/999/messages", {"text": "hi"})[0] == 404


def test_http_semantic_learning_and_correction(server):
    _, body = _req(server + "/api/conversations", {"lang": "en"})
    cid = json.loads(body)["id"]
    url = f"{server}/api/conversations/{cid}/messages"

    def say(text):
        code, body = _req(url, {"text": text})
        assert code == 200
        return json.loads(body)["reply"]

    say("Nala is a cat; All cats are animals")
    r = say("Is Nala an animal?")
    assert r["meta"]["status"] == "supported"
    assert len(r["meta"]["knowledge_ids"]) == 2
    kid = r["meta"]["knowledge_ids"][0]
    assert say(f"explain {kid}")["meta"]["found"]
    say("correction: Nala is not a cat")
    assert say("Is Nala an animal?")["meta"]["status"] == "unknown"


def test_http_native_pilots_and_saved_evidence(server):
    cid = json.loads(_req(server + "/api/conversations", {"lang": "fr"})[1])["id"]
    conv = f"{server}/api/conversations/{cid}"

    def say(mode, text, doc="", **fields):
        code, raw = _req(conv + "/messages", {"mode": mode, "text": text, "document": doc, **fields})
        assert code == 200
        reply = json.loads(raw)["reply"]
        assert reply["meta"]["mode"] == mode and reply["meta"]["verified"] is False
        return reply

    note = "Au chantier, un treuil grippé retarde le levage ; le carénage attendra à cause de la marée haute."
    question = "Qu’est-ce qui a retardé le carénage ?"
    r = say("cause", question, note, event="carénage")
    assert r["meta"]["status"] == "extract" and "la marée haute" in r["text"]
    user, saved = json.loads(_req(conv)[1])["messages"]
    doc = user["text"][slice(*user["meta"]["document_span"])]
    assert doc == note and doc[slice(*saved["meta"]["span"])] == "la marée haute"
    missing = say("cause", question, "Le dossier reste ouvert.")["meta"]
    assert missing["status"] == "insufficient" and missing["abstention"] == "no_unique_anchor"
    draft = say("write", "Écris en Python la fonction indiquée qui double x.", "quartz")
    assert "def quartz(x):\n    return x * 2" in draft["text"] and draft["meta"]["output_tokens"] > 0
    note = "Miroir : sable gris. Écho : lune pâle."
    listing = say("notes", "Liste Écho puis Miroir.", note)
    assert "Écho : lune pâle" in listing["text"]
    assert [note[a:b] for a, b in listing["meta"]["source_spans"]] == ["lune pâle", "sable gris"]
    assert _req(conv + "/messages", {"text": "read", "mode": "cause"})[0] == 400
    assert _req(conv + "/messages", {"text": "read", "mode": ["cause"]})[0] == 400
    assert _req(conv + "/messages", {"text": "read", "mode": "cause", "document": 123})[0] == 400


def test_reason_scene_is_private_to_one_conversation(engine):
    first, other = (engine.new_conversation("fr")["id"] for _ in range(2))
    question = "De quoi est rempli le pli qui aboutit chez Lise ?"
    facts = "Lise reçoit le pli de Varo. Le pli de Varo contient du jade. Le pli de Tima contient du mica."
    def reason(cid, text):
        return engine.send(cid, text, mode="reason")["reply"]
    assert reason(first, "contexte : " + facts)["meta"]["status"] == "stored"
    assert reason(other, question)["meta"]["status"] == "no_context"
    assert reason(first, question)["meta"]["source_ids"] == [1, 2]
    hypothetical = reason(first, "Et si [1] : Lise reçoit le pli de Tima ?")["meta"]
    assert hypothetical["proof_refs"] == [{"fact": 1, "turn": 3, "origin": "hypothesis"},
                                           {"fact": 3, "turn": 1, "origin": "story"}]
    assert reason(first, question)["meta"]["source_ids"] == [1, 2]
    assert reason(first, "oublie")["meta"]["status"] == "cleared"
    assert reason(first, question)["meta"]["status"] == "no_context"


def test_http_object_workshop(server):
    _, body = _req(server + "/api/conversations", {"lang": "fr"})
    cid = json.loads(body)["id"]
    url = f"{server}/api/conversations/{cid}/messages"

    def say(text):
        code, body = _req(url, {"text": text})
        assert code == 200
        return json.loads(body)["reply"]

    assert say("atelier objets")["meta"]["intent"] == "object-workshop"
    assert say("observe specimen-0")["meta"]["effects"] == {}
    assert say("teste a0")["meta"]["effect"] in (0, 1)
    observed = say("observe specimen-0")["meta"]
    assert "a0" in observed["effects"] and observed["experiment_episodes"]
    taught = say("cet objet est dax")["meta"]
    assert taught["intent"] == "object-word-teach" and not taught["validated"]
    assert "agreement" in say(f"explain {taught['knowledge_id']}")["text"]
    assert say("show an object unknown")["meta"]["objects"] == []


@contextmanager
def _browser(reduced=False):
    if not os.getenv("GENESIS_TEST_WEBDRIVER_PORT"):
        pytest.skip("requires a local Firefox WebDriver")
    driver = "http://127.0.0.1:" + str(int(os.environ["GENESIS_TEST_WEBDRIVER_PORT"]))

    def command(path, data=None, method=None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(driver + path, body, {"Content-Type": "application/json"}, method=method)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)["value"]

    opts = {"args": ["-headless"], "prefs": {"intl.accept_languages": "fr-FR,fr", "ui.prefersReducedMotion": int(reduced),
            "layout.css.prefers-color-scheme.content-override": int(not reduced)}}
    if "GENESIS_TEST_FIREFOX" in os.environ:
        opts["binary"] = os.environ["GENESIS_TEST_FIREFOX"]
    session = command("/session", {"capabilities": {"alwaysMatch": {"browserName": "firefox", "moz:firefoxOptions": opts}}})
    base = "/session/" + session["sessionId"]

    def js(script, *args):
        return command(base + "/execute/sync", {"script": script, "args": args})

    def wait(expr):
        until = time.monotonic() + 12
        while time.monotonic() < until:
            if js("return " + expr):
                return
            time.sleep(.04)
        pytest.fail("browser condition not reached: " + expr)

    try:
        yield lambda path, data: command(base + path, data), js, wait
    finally:
        command(base, method="DELETE")


@pytest.mark.parametrize("reduced", [False, True])
def test_browser_reply_presentation(server, reduced):
    with _browser(reduced) as (command, js, wait):
        command("/url", {"url": server})
        wait("!document.querySelector('#mode').disabled")
        scheme = js("return getComputedStyle(document.documentElement).colorScheme")
        assert scheme == ("dark" if reduced else "light")
        js("""window.wrote=false; window.prefix='';
            window.motion=sel=>document.querySelector(sel).getAnimations({subtree:true}).map(a=>a.animationName);
            new MutationObserver(() => {
              if (document.body.dataset.state !== 'writing') return;
              window.wrote=true;
              window.ink=motion('.revealing .core');
              const s=document.querySelector('.reply-text')?.textContent;
              if (s && !window.prefix) window.prefix=s;
            }).observe(document.querySelector('body'), {subtree:true,attributes:true,characterData:true,childList:true});
            const q=document.querySelector('#input'); q.value='3, 7, 11, 15, 19, 23, 27, 31';
            q.dispatchEvent(new Event('input')); document.querySelector('#send').click();
            window.pendingLabel=document.querySelector('.processing small').textContent;
            window.waitMark=motion('.processing .core'); window.headerMark=motion('#signal .core');""")
        assert "En attente" in js("return window.pendingLabel")
        for animations in js("return [window.waitMark,window.headerMark]"):
            assert set(animations) == (set() if reduced else {"core-orbit", "core-beat"})
        if not reduced:
            wait("window.prefix && !document.querySelector('#skip').hidden")
            js("document.querySelector('#skip').click()")
        wait("document.querySelector('.reply-text code') && document.body.dataset.state==='ready'")
        full = js("return document.querySelector('.reply-text').textContent")
        assert js("return window.wrote") == (not reduced)
        if not reduced:
            prefix = js("return window.prefix")
            assert full.startswith(prefix) and len(prefix) < len(full)
            assert js("return window.ink") == ["core-ink"]
        assert js("return motion('.msg.genesis .core').length + motion('#signal .core').length") == 0
        js("document.querySelector('.receipt summary').click()")
        detail = js("return document.querySelector('.receipt[open]').innerText")
        assert "Prédictions justes avant observation" in detail and "(x[t-1] + 4)" in detail
        command("/refresh", {})
        wait("document.querySelector('.reply-text code') && document.querySelector('#skip').hidden")
        assert js("return document.querySelector('.reply-text').textContent") == full
        if not reduced:
            js("""const mode=document.querySelector('#mode'); mode.value='reason'; mode.dispatchEvent(new Event('change'));
                document.querySelector('#example').click(); document.querySelector('#send').click();
                window.oldMotion=document.querySelector('.msg.genesis .core').getAnimations({subtree:true}).length;""")
            assert js("return window.oldMotion") == 0
            wait("document.body.dataset.state==='ready' && document.querySelector('.pilot-text')?.textContent.includes('jade')")
            assert "[1] (tour 1) → [2] (tour 1)" in js("return document.querySelector('.msg:last-child .receipt dl').textContent")


def test_browser_sidebar_search_and_settings(server):
    chats = server + "/api/conversations"
    for title in ("Résumé du jour", "Autre sujet"):
        cid = json.loads(_req(chats, {"lang": "fr"})[1])["id"]
        assert _req(f"{chats}/{cid}/messages", {"text": title})[0] == 200
    with _browser() as (command, js, wait):
        def click(selector):
            js("const button=document.querySelector(arguments[0]); button.focus(); button.click();", selector)

        def escape():
            command("/actions", {"actions": [{"type": "key", "id": "kbd", "actions": [
                {"type": "keyDown", "value": "\ue00c"}, {"type": "keyUp", "value": "\ue00c"}]}]})

        command("/window/rect", {"width": 1080, "height": 780})
        command("/url", {"url": server})
        wait("document.querySelectorAll('.conv').length===2")
        click("#close")
        assert js("return document.querySelector('#side').offsetWidth < 80 && !document.querySelector('#side').inert")
        click("#find")
        assert js("return document.activeElement.id === 'conv-search'")
        js("const q=document.activeElement; q.value='resume'; q.dispatchEvent(new Event('input'))")
        assert js("return [...document.querySelectorAll('.conv:not([hidden])')].map(b=>b.textContent)") == ["Résumé du jour"]
        js("const q=document.activeElement; q.value='absent'; q.dispatchEvent(new Event('input'))")
        assert js("return !document.querySelector('#history-note').hidden")
        escape()
        assert js("return document.activeElement.id==='find' && document.querySelectorAll('.conv:not([hidden])').length===2")
        click("#open-settings")
        assert js("return document.querySelector('#settings').matches(':modal')")
        click("input[name=theme][value=dark]")
        click("#animate")
        assert js("return getComputedStyle(document.documentElement).colorScheme==='dark' && !document.querySelector('#animate').checked")
        click("#show-account")
        wait("document.querySelector('#status').textContent.includes('0 épisodes')")
        assert js("return document.querySelector('#account-id').textContent==='Espace local' && document.querySelector('#logout').hidden")
        escape()
        assert js("return !document.querySelector('#settings').open && document.activeElement.id==='open-settings'")
        command("/refresh", {})
        wait("!document.querySelector('#open-settings').disabled")
        assert js("return getComputedStyle(document.documentElement).colorScheme==='dark' && !document.querySelector('#animate').checked")
        js("""window.wrote=false;new MutationObserver(()=>{if(document.body.dataset.state==='writing') window.wrote=true})
            .observe(document.body,{attributes:true});document.querySelector('.card').click()""")
        wait("document.querySelector('.reply-text') && document.body.dataset.state==='ready'")
        assert not js("return window.wrote")
        command("/window/rect", {"width": 420, "height": 740})
        wait("document.querySelector('#side').inert")
        click("#menu")
        assert js("return document.querySelector('#main').inert && !document.querySelector('#shade').hidden")
        click("#open-settings")
        assert js("return document.querySelector('#settings').getBoundingClientRect().width <= innerWidth")
        escape()
        click("#shade")
        assert js("return document.querySelector('#side').inert && !document.querySelector('#main').inert && document.activeElement.id==='menu'")


def test_browser_composer_keeps_one_draft_and_its_source(server):
    with _browser(reduced=True) as (command, js, wait):
        command("/window/rect", {"width": 1080, "height": 780})
        command("/url", {"url": server})
        wait("!document.querySelector('#mode').disabled")
        js("window.rect = sel => document.querySelector(sel).getBoundingClientRect()")
        assert js("return rect('#input').bottom <= rect('.controls').top && rect('#compose-form').bottom < innerHeight-80")
        js("""const mode=document.querySelector('#mode'); mode.value='cause'; mode.dispatchEvent(new Event('change'));
            document.querySelector('#tools-toggle').click();""")
        assert js("return !document.querySelector('#source-chip').hidden && document.querySelector('#send').disabled")
        js("document.querySelector('#source-chip').click()")
        assert js("return document.activeElement.id==='document'")
        js("""document.querySelector('#example').click(); document.querySelector('#tools-toggle').click();
            window.note=document.querySelector('#document').value; window.question=document.querySelector('#input').value;""")
        command("/window/rect", {"width": 390, "height": 700})
        wait("matchMedia('(max-width:540px)').matches")
        assert js("""return document.querySelector('#compose-tools').hidden && !document.querySelector('#send').disabled &&
            rect('#send').right<=innerWidth && rect('#source-chip').right<=rect('#mode').left""")
        js("const q=document.querySelector('#input'); q.focus(); q.setSelectionRange(q.value.length,q.value.length)")

        def keys(actions):
            command("/actions", {"actions": [{"type": "key", "id": "composer-kbd", "actions": [
                {"type": kind, "value": key} for kind, key in actions]}]})

        keys([("keyDown", "\ue008"), ("keyDown", "\ue007"), ("keyUp", "\ue007"), ("keyUp", "\ue008")])
        assert js("return document.querySelector('#input').value===window.question+'\\n' && !document.querySelector('.msg')")
        keys([("keyDown", "\ue007"), ("keyUp", "\ue007")])
        wait("document.querySelector('.pilot-text')?.textContent.includes('la marée haute') && document.body.dataset.state==='ready'")
        assert js("""return document.querySelector('.bubble').textContent.includes(window.note) &&
            document.querySelectorAll('#compose-form').length===1 && innerHeight-rect('#compose-form').bottom<90""")
