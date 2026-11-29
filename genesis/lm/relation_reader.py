"""R-02: extract directed facts, then answer only from the current French story."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import unicodedata

from ..nn.models import MLPClassifier
from ..nn.serialize import digest, loads


MAX_CHARS, MAX_FACTS = 4096, 12
_WORD = r"[^\W\d_]+"
_TOKEN = re.compile(rf"{_WORD}(?:[-']{_WORD})*|[^\s]")
_RESERVED = frozenset("le la les un une des du de il elle ils elles lui on en y qui que quoi "
                      "son sa ses ce ça ceci cela se ne ni non pas rien personne aucun aucune "
                      "tout toute tous toutes et ou soit sauf mais seulement".split())


def tokens(text):
    return tuple(_TOKEN.findall(unicodedata.normalize("NFC", text).replace("’", "'").casefold()))


def atom(word):
    return 0 < len(word) <= 48 and word.isalpha() and word not in _RESERVED


def slot_type(parts):
    if len(parts) == 1 and atom(parts[0]):
        return "@atom"
    if (len(parts) == 4 and parts[0] in ("le", "la") and atom(parts[1])
            and parts[2] == "de" and atom(parts[3])):
        return "@owned"
    return None


def bindings(frame, parts):
    result, i = [], 0
    for token in frame.split():
        if token.startswith("@"):
            kind = "@owned" if token == "@owned" else "@atom"
            group = parts[i:i + (4 if kind == "@owned" else 1)]
            if slot_type(group) != kind:
                return None
            result.append(" ".join(group))
            i += len(group)
        elif i < len(parts) and token == parts[i]:
            i += 1
        else:
            return None
    return result if i == len(parts) else None


def features(frame):
    return [f"{i}:{token}" for i, token in enumerate(frame.split())]


def _validate_frames(facts, questions):
    for frames in (facts, questions):
        if not isinstance(frames, dict) or not 1 <= len(frames) <= 64:
            raise ValueError("invalid number of R-02 frames")
        for frame in frames:
            parts = frame.split()
            if (not 2 <= len(parts) <= 30 or frame != " ".join(parts) or
                    any(len(t) > 48 or not t.startswith("@") and tokens(t) != (t,) for t in parts)):
                raise ValueError("invalid R-02 surface frame")
    for frame, label in facts.items():
        slots = [t for t in frame.split() if t.startswith("@")]
        if (len(slots) != 2 or not set(slots) <= {"@atom", "@owned"}
                or not isinstance(label, str) or not re.fullmatch(r"[a-z_]{1,32}:[01]", label)):
            raise ValueError("invalid R-02 role frame")
    relations = {label.split(":")[0] for label in facts.values()}
    for frame, q in questions.items():
        slots = sorted(t for t in frame.split() if t.startswith("@"))
        if (not isinstance(q, list) or len(q) != 2 or not isinstance(q[0], list)
                or not 1 <= len(q[0]) <= 3 or not all(isinstance(r, str) and r in relations for r in q[0])
                or type(q[1]) is not int or not -1 <= q[1] < len(q[0])
                or slots != (["@start"] if q[1] < 0 else ["@kind", "@start"])):
            raise ValueError("invalid R-02 question plan")


def architecture(facts):
    vocab = {f: i for i, f in enumerate(sorted({f for frame in facts for f in features(frame)}))}
    labels = sorted(set(facts.values()))
    return vocab, labels, dict(vocab_size=len(vocab), n_classes=len(labels), dim=12, hidden=24, seed=29)


def _read(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds R-02 size limit")
    return data


@dataclass(frozen=True)
class Reader:
    roles: dict[str, str]
    questions: dict[str, list]

    @classmethod
    def from_model(cls, facts, questions, model):
        vocab, labels, config = architecture(facts)
        if type(model) is not MLPClassifier or model.config != config:
            raise ValueError("incompatible R-02 model architecture")
        # Names are never model inputs. Compile each licensed frame once, not once per sentence.
        return cls({p: labels[model.predict([vocab[f] for f in features(p)])] for p in facts}, questions)

    def extract(self, parts):
        matches = set()
        for frame, label in self.roles.items():
            args = bindings(frame, parts)
            if args is not None:
                rel, reverse = label.split(":")
                a, b = reversed(args) if reverse == "1" else args
                matches.add((a, rel, b))
        return matches.pop() if len(matches) == 1 else None

    def query(self, parts):
        matches = set()
        for frame, (path, step) in self.questions.items():
            args = bindings(frame, parts)
            if args is not None:
                values = dict(zip((t for t in frame.split() if t.startswith("@")), args))
                matches.add((values["@start"], tuple(path), step, values.get("@kind")))
        return matches.pop() if len(matches) == 1 else None

    def answer(self, text):
        clauses = split_story(text)
        if clauses is None:
            return result("format")
        edges = []
        for source in clauses[:-1]:
            triple = self.extract(tokens(source["text"][:-1]))
            if triple is None:
                return result("unsupported_fact", source=source)
            edges.append({"triple": list(triple), "source": source})
        plan = self.query(tokens(clauses[-1]["text"][:-1]))
        if plan is None:
            return result("unsupported_question", source=clauses[-1])
        return follow(edges, *plan)


def load_bundle(directory):
    directory = Path(directory)
    doc = json.loads(_read(directory / "reader.json", 65536))
    if (not isinstance(doc, dict) or set(doc) != {"version", "facts", "questions", "sha256"}
            or doc["version"] != "R-02"):
        raise ValueError("invalid R-02 manifest")
    facts, questions = doc["facts"], doc["questions"]
    _validate_frames(facts, questions)
    data = _read(directory / "roles.gnnw", 1024 * 1024)
    if digest(data) != doc["sha256"]:
        raise ValueError("R-02 weights differ from their manifest")
    return Reader.from_model(facts, questions, loads(data))


def split_clauses(text):
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_CHARS:
        return None
    clauses, pos = [], 0
    for match in re.finditer(r"\s*([^.!?;\s][^.!?;]*[.!?;])", text):
        if match.start() != pos or len(clauses) > MAX_FACTS:
            return None
        pos = match.end()
        clauses.append({"id": len(clauses) + 1, "start": match.start(1), "end": pos, "text": match[1]})
    return clauses if clauses and not text[pos:].strip() else None


def split_story(text):
    clauses = split_clauses(text)
    if (not clauses or not 2 <= len(clauses) <= MAX_FACTS + 1 or clauses[-1]["text"][-1] != "?"
            or any(c["text"][-1] not in ".;" for c in clauses[:-1])):
        return None
    return clauses


def result(status, proof=(), answer=None, **details):
    return {"status": status, "answer": answer, "proof": list(proof), **details}


def follow(edges, start, path, kind_step=-1, kind=None):
    """Follow a functional path. Never resolve a fork by picking the first complete branch."""
    at, proof = start, []
    for i, relation in enumerate(path):
        choices = {}
        for edge in edges:
            a, rel, b = edge["triple"]
            if a == at and rel == relation:
                group = b.split()
                if i != kind_step or (slot_type(group) == "@owned" and group[1] == kind):
                    choices.setdefault(b, edge)
        if len(choices) != 1:
            return result("ambiguous" if choices else "missing", proof, at=at, relation=relation,
                          alternatives=list(choices.values()))
        at, edge = next(iter(choices.items()))
        proof.append(edge)
    return result("answered", proof, at)


def render(reply):
    status = reply["status"]
    if status == "answered":
        return reply["answer"] + "\n" + "\n".join(
            f'  [{e["source"]["id"]}] {e["source"]["text"]}' for e in reply["proof"])
    if status in ("missing", "ambiguous"):
        msg = "Il manque un lien" if status == "missing" else "Plusieurs liens sont possibles"
        return f'{msg} : {reply["at"]} → {reply["relation"]}.'
    if status == "format":
        return f"Donne 1 à {MAX_FACTS} phrases suivies d'une question (maximum {MAX_CHARS} caractères)."
    return f'Je ne sais pas interpréter : « {reply["source"]["text"]} »'


def cli(args, *, reader=None, display=render, prompt="Une histoire et sa question par ligne. Ctrl+D pour quitter."):
    if reader is None:
        reader = load_bundle(args.model)
    def reply(text):
        answer = reader.answer(text)
        print(json.dumps(answer, ensure_ascii=False) if args.json else display(answer))
    if args.text is not None:
        reply(args.text)
    else:
        if sys.stdin.isatty():
            print(prompt, file=sys.stderr)
        for line in iter(lambda: sys.stdin.readline(MAX_CHARS + 2), ""):
            if len(line.rstrip("\n")) > MAX_CHARS:
                raise ValueError(f"line exceeds {MAX_CHARS} characters; nothing was truncated")
            reply(line.rstrip("\n"))
    return 0
