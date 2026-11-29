"""GC-02: bounded terminal working memory. No transcript, persistence or shared session."""
from __future__ import annotations

from copy import deepcopy
import re

from . import grounded_reply as gr, relation_reader as rr


HELP = ("Une histoire et sa question, ou « contexte : » suivi des faits. Puis une question, "
        "« et si [1] : fait. », « corrige [1] : fait. » ou « oublie ». Ctrl+D pour quitter.")
_EDIT = re.compile(r"\s*(et\s+si|corrige)\s*\[(\d{1,2})\]\s*:\s*", re.I)
_CONTEXT = re.compile(r"\s*contexte\s*:\s*", re.I)
_ERRORS = {
    "format": HELP,
    "no_context": "Je n'ai pas de faits en mémoire pour répondre.",
    "no_question": "Pose d'abord la question à réexaminer.",
    "unknown_id": "Ce numéro de fait n'existe pas dans le contexte.",
    "unsupported_fact": "Je ne sais pas interpréter ce fait.",
    "unsupported_question": "Je ne sais pas interpréter cette question.",
    "limit": "Le contexte dépasse la limite autorisée.",
}


class Session:
    def __init__(self, model):
        self.model = model
        self.edges, self.last = (), None
        self.turn = self.revision = 0

    def _meta(self, event, **fields):
        return {"event": event, "turn": self.turn, "revision": self.revision, **fields}

    def _refuse(self, reason):
        return self._meta("refused", status=reason, answer=None, proof=[])

    def _fact(self, clause, number, offset, origin):
        triple = self.model.reader.extract(rr.tokens(clause["text"][:-1]))
        if triple is None:
            return None
        source = {**clause, "id": number, "start": clause["start"]+offset, "end": clause["end"]+offset,
                  "turn": self.turn, "origin": origin}
        return {"triple": list(triple), "source": source}

    def _reply(self, edges, question, event, **fields):
        question_text, question_turn, plan = question
        # A caller editing its receipt must not be able to edit our working scene.
        pred = deepcopy(rr.follow(edges, *plan))
        return self._meta(event, question=question_text, question_turn=question_turn, **fields, **pred,
                          generation=self.model.speaker.utterance(pred, self.model.style))

    def _edit(self, text, cmd):
        hypo = cmd[1].casefold() != "corrige"
        n = int(cmd[2])
        if not self.edges:
            return self._refuse("no_context")
        if not 1 <= n <= len(self.edges):
            return self._refuse("unknown_id")
        if hypo and self.last is None:
            return self._refuse("no_question")
        clauses = rr.split_clauses(text[cmd.end():])
        if not clauses or len(clauses) != 1 or clauses[0]["text"][-1] not in (".;?" if hypo else ".;"):
            return self._refuse("format")
        replacement = self._fact(clauses[0], n, cmd.end(), "hypothesis" if hypo else "correction")
        if replacement is None:
            return self._refuse("unsupported_fact")
        edges = (*self.edges[:n-1], replacement, *self.edges[n:])
        if sum(len(e["source"]["text"])+1 for e in edges)-1 > rr.MAX_CHARS:
            return self._refuse("limit")
        if hypo:
            return self._reply(edges, self.last, "hypothesis", changed=n)
        self.edges = edges
        self.revision += 1
        if self.last is None:
            return self._meta("corrected", status="stored", changed=n)
        return self._reply(edges, self.last, "corrected", changed=n)

    def answer(self, text):
        self.turn += 1
        if not isinstance(text, str) or not text.strip() or len(text) > rr.MAX_CHARS:
            return self._refuse("format")
        if text.strip().casefold() in ("oublie", "oublie."):
            self.edges, self.last = (), None
            self.revision += 1
            return self._meta("cleared", status="cleared")
        edit = _EDIT.match(text)
        if edit is not None:
            return self._edit(text, edit)
        context = _CONTEXT.match(text)
        start = context.end() if context else 0
        clauses = rr.split_clauses(text[start:])
        if not clauses:
            return self._refuse("format")
        has_question = clauses[-1]["text"][-1] == "?"
        if (context and has_question) or (not context and not has_question):
            return self._refuse("format")
        facts = clauses[:-1] if has_question else clauses
        if len(facts) > rr.MAX_FACTS or any(c["text"][-1] not in ".;" for c in facts):
            return self._refuse("format")
        edges = tuple(self._fact(c, i, start, "story") for i, c in enumerate(facts, 1))
        if any(e is None for e in edges):
            return self._refuse("unsupported_fact")
        if not has_question:
            self.edges, self.last = edges, None
            self.revision += 1
            return self._meta("context", status="stored", facts=len(edges))
        if not edges and not self.edges:
            return self._refuse("no_context")
        q = clauses[-1]["text"]
        plan = self.model.reader.query(rr.tokens(q[:-1]))
        if plan is None:
            return self._refuse("unsupported_question")
        if edges:
            self.edges = edges
            self.revision += 1
        self.last = (q, self.turn, plan)
        return self._reply(self.edges, self.last, "answer")


def render(reply):
    event = reply["event"]
    if event == "refused":
        return _ERRORS[reply["status"]] + " Contexte inchangé."
    if event == "cleared":
        return "Les faits et la question précédente ont été oubliés."
    if event == "context":
        return f'Nouveau contexte : {reply["facts"]} fait(s).'
    intro = ""
    if event == "hypothesis":
        intro = f'Hypothèse sur [{reply["changed"]}] ; le contexte reste inchangé.'
    elif event == "corrected":
        intro = f'Correction appliquée au fait [{reply["changed"]}].'
    return "\n".join(s for s in (intro, gr.render(reply) if "generation" in reply else "") if s)
