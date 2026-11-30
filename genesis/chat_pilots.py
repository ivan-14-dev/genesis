"""Release-pinned inference in chat. Never accept model paths, train weights, or select a registry model."""
from collections import OrderedDict
from functools import lru_cache
import hashlib
from importlib.metadata import distribution
import logging
from pathlib import Path
import time

from . import corpus
from .lm import cause_reader, grounded_reply, instruction, instruction_wording
from .lm import relation_lessons, relation_reader, span_instruction, working_dialogue


MODES = ("write", "cause", "reason", "notes")
_FILES = {
    "writer": ("instruction-gi04/models/revision", "instruction.json", "2b466a55b58ff54fbc80d41e7e6c86cefffe82c634b68ab3f5e61905595c9fd3"),
    "cause": ("lecture-gi05/model", "reader.json", "088cd31be5147fab05b5e7f1b0e1a3b2b496aad5e824ad1f0570803c6c03882a"),
    "notes": ("instruction-gi02/model", "spans.json", "a8242c650ae1a2ebdc86dbbc94bddffb6bceaa5fb17774353af04dddcc586d39"),
    "relations": ("relations-r02/reader", "reader.json", "fa852bb6bd211a9b29e2eccb93257fc68426ce26df19b499d35739528c94dd4d"),
    "speaker": ("generation-gc01/generator", "generator.json", "a42e3e7edfcdf96152bdcfe144d2a003662650b8da80fbf8ea76ed4814865ac1"),
}
_GUIDE_HASH = "9f8566e11e3c48a33307c9ce970844e4f7647ed02070efe709ed51f77a58de53"


class Unavailable(RuntimeError):
    pass


def _directory(name):
    project = Path(__file__).resolve().parents[1]
    source, filename, expected = _FILES[name]
    if (project / "pyproject.toml").is_file() and (project / "docs/science" / source).is_dir():
        path = project / "docs/science" / source
    elif (project / "share/genesis/pilots").is_dir():
        path = project / "share/genesis/pilots" / name
    else:
        suffix = Path("share/genesis/pilots") / name / filename
        record = next((f for f in distribution("genesis-cognitive").files or () if f.parts[-5:] == suffix.parts), None)
        if record is None:
            raise FileNotFoundError(filename)
        path = record.locate().parent
    if hashlib.sha256(instruction._read(path / filename, 256 * 1024)).hexdigest() != expected:
        raise ValueError(f"{name}: wrong bundled manifest")
    return path


@lru_cache(maxsize=len(MODES))
def _load(mode):
    try:
        if mode == "cause":
            return cause_reader.load(_directory("cause"))
        if mode == "notes":
            return span_instruction.load(_directory("notes"))
        if mode == "reason":
            lesson, speaker = grounded_reply.load(_directory("speaker"))
            return relation_lessons.extend(relation_reader.load_bundle(_directory("relations")), lesson), speaker.model
        path = _directory("writer")
        model, codec = instruction.load(path)
        guide_path = path / "varie.jsonl"
        if not guide_path.exists():
            guide_path = path.parent.parent / "data/varie.jsonl"
        guide = instruction_wording.Wording.load(guide_path, codec, model.config["block_size"])
        if guide.source_hash != _GUIDE_HASH:
            raise ValueError("wrong bundled wording examples")
        return model, codec, guide
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        logging.getLogger(__name__).error("Bundled %s pilot could not be loaded: %s", mode, exc)
        raise Unavailable(mode) from exc


class _Budget:
    def __init__(self, guard):
        self.deadline = time.monotonic() + guard.limit("max_seconds_per_message")
        self.tokens = guard.limit("max_generate_tokens")

    def check(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("time budget")

    def model(self, base):
        return _Metered(base, self)


class _Metered:
    def __init__(self, base, budget):
        self.base, self.config, self.budget = base, base.config, budget

    def next_logits(self, ids):
        self.budget.check()
        if self.budget.tokens <= 0:
            raise TimeoutError("token budget")
        self.budget.tokens -= 1
        return self.base.next_logits(ids)

    def predict(self, ids):
        self.budget.check()
        return self.base.predict(ids)

    def predict_proba(self, ids):
        self.budget.check()
        return self.base.predict_proba(ids)


class Pilots:
    def __init__(self):
        self.scenes = OrderedDict()

    def respond(self, mode, text, doc, event, lang, guard, cid):
        def tr(fr, en):
            return fr if lang == "fr" else en

        meta = {"intent": "pilot-" + mode, "mode": mode, "verified": False}
        budget = _Budget(guard)
        session = None
        key = (guard.actor, cid)
        try:
            resource = _load(mode)
            budget.check()
            if mode == "reason":
                reader, model = resource
                speaker = grounded_reply.Speaker(budget.model(model))
                session = working_dialogue.Session(grounded_reply.GroundedReader(reader, speaker, "explique"))
                if key in self.scenes:
                    session.edges, session.last, session.turn, session.revision = self.scenes[key]
                result = session.answer(doc.rstrip() + "\n" + text if doc else text)
                reply = working_dialogue.render(result)
                meta.update(status=result["status"], source_ids=[e["source"]["id"] for e in result.get("proof", ())])
                if result.get("generation", {}).get("status") == "rejected":
                    meta["status"] = "rejected"
            elif mode == "cause":
                reader = cause_reader.Reader(budget.model(resource.model), resource.vocab, resource.syntax)
                result = reader.read(text, doc, event=event or None)
                meta["status"] = result["status"]
                if result["status"] == "extract":
                    start, end = result["evidence"]["span"]
                    meta["span"] = [start, end]
                    reply = tr(f"Extrait proposé [{start}:{end}] : ", f"Proposed extract [{start}:{end}]: ") + result["text"]
                elif result["reason"] == "no_unique_anchor":
                    reply = tr("Événement non identifié. Précise un mot de ta question qui apparaît une seule fois dans la note.",
                               "No unique event. Specify a word from your question that appears once in the note.")
                else:
                    reply = tr("Je ne peux pas isoler un passage suffisamment certain.",
                               "I cannot identify a sufficiently clear passage.")
            else:
                limit = min(instruction.MAX_NEW, budget.tokens)
                if mode == "notes":
                    reader = span_instruction.Writer(budget.model(resource.reader), resource.vocab,
                                                     budget.model(resource.model), resource.codec)
                    result = reader.draft(text, doc, limit)
                else:
                    model, codec, guide = resource
                    result = guide.draft(budget.model(model), codec, text, doc, limit)
                meta["status"] = result["status"]
                if result["status"] in ("draft", "limit"):
                    head = (tr("Brouillon non vérifié", "Unverified draft") if result["status"] == "draft"
                            else tr("Brouillon incomplet (limite atteinte)", "Incomplete draft (limit reached)"))
                    reply = head + " :\n\n" + result["text"]
                elif result["status"] == "insufficient":
                    reply = tr("Je ne peux pas isoler un passage unique dans cette note.",
                               "I cannot identify a unique source passage in this note.")
                else:
                    reply = tr("Le modèle n’a pas produit de réponse exploitable.",
                               "The model did not produce a usable answer.")
                route = result.get("wording", {})
                if route.get("status") == "rephrased":
                    reply = tr("Consigne reformulée : ", "Rephrased instruction: ") + route["instruction_used"] + "\n\n" + reply
            budget.check()
        except Unavailable:
            return tr("Ce moteur local est absent ou son intégrité n’est pas confirmée.",
                      "This local engine is missing or its integrity could not be confirmed."), {**meta, "status": "unavailable"}
        except TimeoutError:
            return tr("Budget de calcul atteint.", "Inference budget reached."), {**meta, "status": "limit"}
        except ValueError as exc:
            return tr("Entrée refusée : ", "Input refused: ") + str(exc), {**meta, "status": "invalid_input"}
        reply, redactions = corpus.redact(reply)
        if guard.policy.blocked(reply):
            return tr("Réponse masquée par la politique.", "Response withheld by policy."), {**meta, "status": "withheld"}
        if redactions:
            meta["redactions"] = redactions
        if mode == "reason" and result["status"] == "answered" and meta["status"] != "rejected":
            meta["proof_refs"] = [{"fact": edge["source"]["id"], "turn": edge["source"]["turn"],
                                   "origin": edge["source"]["origin"]} for edge in result["proof"]]
        if mode == "cause" and result["status"] == "insufficient":
            meta["abstention"] = result["reason"]
        if mode in ("notes", "write") and result["status"] in ("draft", "limit"):
            meta["output_tokens"] = len(result["tokens"])
            if mode == "notes":
                meta["source_spans"] = [entry["value_span"] for entry in result["evidence"]]
            elif result["wording"]["status"] == "rephrased":
                meta["rephrased"] = True
        if session is not None:
            if not session.edges:
                self.scenes.pop(key, None)
            else:
                self.scenes[key] = (session.edges, session.last, session.turn, session.revision)
                self.scenes.move_to_end(key)
                if len(self.scenes) > 32:
                    self.scenes.popitem(last=False)
        return reply, meta
