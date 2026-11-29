"""GI-05: rank extracts in a short French note, relative to a question's named activity."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from ..nn.models import MLPClassifier
from ..nn.serialize import digest, loads
from . import instruction as lm
from .span_instruction import tokenize


ARTICLES = frozenset("la le les un une des".split())
LINKS = ARTICLES | {"de", "du", "en", "à"}
WIDTH = 6


def config(size):
    return dict(vocab_size=size + 1, n_classes=2, dim=16, hidden=32, seed=107)


def analyze(q, doc, syntax, *, event=None):
    if not isinstance(q, str) or not q.strip() or not isinstance(doc, str):
        raise ValueError("supply a nonempty question and a document")
    if max(len(q), len(doc)) > lm.MAX_CHARS:
        raise ValueError(f"inputs exceed {lm.MAX_CHARS} characters; nothing was truncated")
    if any(not c.isprintable() and c not in "\t\r\n" for c in q + doc):
        raise ValueError("unexpected control character in input")
    words = tokenize(doc)
    content = {w.casefold() for w, *_ in tokenize(q) if w.isalpha() and w.casefold() not in syntax}
    if event is not None:
        if not isinstance(event, str) or event.casefold() not in content:
            raise ValueError("the supplied event must be one content word from the question")
        content = {event.casefold()}
    hits = [i for i, t in enumerate(words) if t[0].casefold() in content]
    return words, hits[0] if len(hits) == 1 else None


def candidates(words, anchor, syntax):
    folded = [w.casefold() for w, *_ in words]
    shapes = ["@" if i == anchor else w if w in syntax or not w.isalpha() else "*"
              for i, w in enumerate(folded)]

    def at(j):
        return shapes[j] if 0 <= j < len(words) else "#"

    for a, first in enumerate(folded):
        clause = words[a][3] - words[anchor][3]
        if first not in ARTICLES or abs(clause) > 1:
            continue
        for b in range(a + 1, min(a + WIDTH, len(words))):
            if not folded[b].isalpha() or words[b][3] != words[a][3] or a <= anchor <= b:
                break
            left = b < anchor
            near = anchor - b if left else a - anchor
            inside = shapes[a + 1:b + 1]
            blockers = sum(s != "*" and s not in LINKS for s in inside)
            side = "L" if left else "R"
            lo, hi = (b, anchor) if left else (anchor, a)
            gap = shapes[lo + 1:hi]
            before, after = at(a - 1), at(b + 1)
            fs = [side, f"clause:{clause}", f"{side}:dist:{min(8, near)}",
                  f"len:{min(4, b-a)}", "interior:" + "/".join(inside),
                  f"blockers:{min(2, blockers)}", f"gap:{side}:" + "/".join(gap[:2]),
                  f"endgap:{side}:" + "/".join(gap[-2:]), f"around:{before}/{after}",
                  f"end:{at(b)}/{after}", f"pre:{at(a-2)}/{before}", f"post:{after}/{at(b+2)}",
                  f"previous:{before}", f"next:{after}", f"head:{at(a+1)}", f"last:{at(b)}"]
            proximity = (abs(clause), blockers, int(after == "*"), near, -(b-a), a)
            yield (words[a][1], words[b][2]), fs, proximity


def result(doc, words, anchor, span, why):
    if span is None:
        return {"status": "insufficient", "text": None, "verified": False, "reason": why}
    start, end = span
    return {"status": "extract", "text": doc[start:end], "verified": False,
            "evidence": {"span": [start, end], "anchor": words[anchor][0],
                         "anchor_span": list(words[anchor][1:3])}}


@dataclass
class Reader:
    model: MLPClassifier
    vocab: dict
    syntax: frozenset

    def read(self, question, doc, *, proximity=False, event=None):
        words, anchor = analyze(question, doc, self.syntax, event=event)
        if anchor is None:
            return result(doc, words, anchor, None, "no_unique_anchor")
        spans = list(candidates(words, anchor, self.syntax))
        if not spans:
            return result(doc, words, anchor, None, "no_candidate")
        if proximity:
            span = min(spans, key=lambda row: row[2])[0]
        else:
            ranked = sorted(((self.model.predict_proba([self.vocab.get(f, 0) for f in fs])[1], span)
                             for span, fs, _ in spans), reverse=True)
            score, span = ranked[0]
            if score < 0.65 or len(ranked) > 1 and score - ranked[1][0] < 0.08:
                return result(doc, words, anchor, None, "weak_or_competing_passage")
        return result(doc, words, anchor, span, None)


def load(directory):
    path = Path(directory)
    manifest = json.loads(lm._read(path / "reader.json", 192 * 1024))
    if (not isinstance(manifest, dict) or set(manifest) != {"version", "features", "syntax", "weights_sha256"}
            or manifest["version"] != "GI-05"):
        raise ValueError("invalid GI-05 manifest")
    for key, bound in (("features", 4096), ("syntax", 1024)):
        values = manifest[key]
        if (not isinstance(values, list) or not 1 <= len(values) <= bound
                or any(not isinstance(s, str) or not 1 <= len(s) <= 256 for s in values)
                or values != sorted(set(values))):
            raise ValueError(f"invalid GI-05 {key}")
    raw = lm._read(path / "reader.gnnw", 1024 * 1024)
    if digest(raw) != manifest["weights_sha256"]:
        raise ValueError("GI-05 weights differ from manifest")
    model = loads(raw)
    fs = manifest["features"]
    if type(model) is not MLPClassifier or model.config != config(len(fs)):
        raise ValueError("incompatible GI-05 architecture")
    return Reader(model, {f: i for i, f in enumerate(fs, 1)}, frozenset(manifest["syntax"]))


def cli(args):
    doc = sys.stdin.read(lm.MAX_CHARS + 1) if args.stdin else args.text
    reply = load(args.model).read(args.question, doc, event=args.event)
    if args.event is not None:
        reply["supplied_event"] = args.event
    if args.json:
        print(json.dumps(reply, ensure_ascii=False))
    elif reply["status"] == "extract":
        print("Extrait proposé : " + reply["text"])
    elif reply["reason"] == "no_unique_anchor" and args.event is None:
        print("Événement non identifié de façon unique. Précisez un mot de la question avec --event.")
    else:
        print("Aucun extrait suffisamment étayé.")
    return 0 if reply["status"] == "extract" else 1
