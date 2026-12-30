"""Word problems: Genesis reads a problem written in English and builds, step by step, the calculation that answers it.

Nobody gives Genesis the formula. It finds the numbers of the problem (digits, and words such as "half", "twice" or
"dozen"), adds a few constants that problems often leave unsaid (60 minutes, 7 days, 12 months, 100 for a percent),
and then builds a path: at every step it combines two quantities it already has with +, -, x or / into a new one,
and it decides when to stop. Which step to take is what it learned: from the worked solutions of the GSM8K training
problems (each one lists its calculations), a log-linear model learns which pairs of quantities and which operation
go together, from the words around each number (its unit, the words before it), how each quantity was made, and the
words of the question. A beam search then keeps the most likely paths. The model is Genesis's own, trained from
zero on that public training set; nothing comes from another model.

The path it found is part of its answer: ``solve`` returns the value and the steps.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from fractions import Fraction
from typing import Optional

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "word_problems.json")
OPS = ("+", "-", "*", "/")
CONSTANTS = (2, 3, 4, 7, 10, 12, 24, 52, 60, 100, 1000)
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "half": 2,
         "twice": 2, "double": 2, "triple": 3, "thrice": 3, "dozen": 12, "quarter": 4, "third": 3, "fourth": 4,
         "fifth": 5}
MAX_STEPS = 8
BEAM = 24
# Words that say what happens to a quantity, read in the quantity's own sentence.
CUES = {"minus": ("gave", "give", "gives", "lost", "lose", "loses", "spent", "spend", "spends", "ate", "eat", "eats",
                  "sold", "sell", "sells", "used", "use", "uses", "left", "remaining", "remain", "remains", "paid",
                  "pay", "pays", "broke", "broken", "missing", "away", "off", "discount", "cost", "costs"),
        "plus": ("bought", "buy", "buys", "received", "receive", "receives", "found", "find", "earned", "earn",
                 "earns", "got", "get", "gets", "gained", "gain", "added", "add", "adds", "collected", "picked",
                 "total", "altogether", "together", "combined", "sum", "also"),
        "times": ("each", "per", "every", "times", "twice", "double", "triple", "rate", "hourly", "weekly",
                  "daily", "monthly", "dozen"),
        "divide": ("split", "shared", "share", "divided", "divide", "half", "average", "equally", "evenly",
                   "among", "between", "quarter", "third")}
CUE_OF = {w: c for c, ws in CUES.items() for w in ws}
COMPARE = {"more": "more", "less": "less", "fewer": "less", "times": "times", "longer": "more", "shorter": "less",
           "older": "more", "younger": "less", "taller": "more", "cheaper": "less", "expensive": "more"}
NOT_SUBJECTS = {"The", "A", "An", "If", "How", "What", "When", "In", "On", "At", "After", "Before", "Each", "Every",
                "There", "This", "That", "It", "He", "She", "They", "His", "Her", "Their", "Then", "So", "But",
                "And", "For", "Of", "To", "Mr", "Mrs", "Ms", "Dr", "One", "Two", "Three"}
STOP_WORDS = {"the", "a", "an", "of", "to", "and", "in", "on", "for", "is", "are", "was", "were", "it", "at", "with",
              "that", "this", "his", "her", "their", "he", "she", "they", "by", "as", "be", "has", "have", "had"}


# ------------------------------------------------------------------ reading the problem
def _tokens(text: str) -> list:
    return re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?|[a-z]+|[?.!,]", text.lower().replace("\u2019", "'"))


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


class Quantity:
    __slots__ = ("value", "kind", "feats", "label")

    def __init__(self, value: Fraction, kind: str, feats: tuple, label: str):
        self.value, self.kind, self.feats, self.label = value, kind, feats, label


def _subject(sentence: str) -> Optional[str]:
    """The first name-like word of a sentence (a capitalised word that is not a common sentence opener)."""
    for w in re.findall(r"[A-Za-z]+", sentence):
        if w[0].isupper() and w not in NOT_SUBJECTS:
            return w.lower()
    return None


def read(question: str) -> tuple:
    """(quantities of the problem, words of the question sentence).

    Each number also carries what its own sentence says about it: who the sentence is about (and whether the
    question asks about the same person), the words that say what happens (given, spent, bought, each, shared...),
    a comparison right after it (more than, less than, times as many), and where the sentence stands."""
    sentences = [x for x in re.split(r"(?<=[.?!])\s+", question.strip()) if x]
    asked = next((x for x in reversed(sentences) if "?" in x), sentences[-1] if sentences else "")
    asked_subject = _subject(asked)
    quantities = []
    for si, sentence in enumerate(sentences):
        toks = _tokens(sentence)
        subject = _subject(sentence)
        where = "q" if sentence is asked else ("first" if si == 0 else "mid")
        cues_here = [(k, CUE_OF[w]) for k, w in enumerate(toks) if w in CUE_OF]
        for i, t in enumerate(toks):
            value = None
            if t[0] in "$0123456789":
                raw = t.lstrip("$").rstrip("%").replace(",", "")
                try:
                    value = Fraction(raw)
                except (ValueError, ZeroDivisionError):
                    continue
                if t.endswith("%") or (i + 1 < len(toks) and toks[i + 1] == "percent"):
                    kind = "percent"
                elif t.startswith("$"):
                    kind = "money"
                else:
                    kind = "number"
            elif t in WORDS:
                value, kind = Fraction(WORDS[t]), "word:" + t
            if value is None:
                continue
            after = [w for w in toks[i + 1:i + 4] if w.isalpha() and w not in STOP_WORDS][:2]
            before = [w for w in toks[max(0, i - 4):i] if w.isalpha() and w not in STOP_WORDS][-2:]
            unit = _stem(after[0]) if after else "-"
            near = sorted(cues_here, key=lambda kc: abs(kc[0] - i))[:2]
            extra = tuple(sorted({"cue:" + c for _, c in near}))
            cmp = next((COMPARE[w] for w in toks[i + 1:i + 4] if w in COMPARE), None)
            extra += (f"sent:{where}", f"subj_asked:{subject is not None and subject == asked_subject}")
            if cmp:
                extra += ("cmp:" + cmp,)
            feats = ("src:q", "kind:" + kind, "unit:" + unit) + tuple("pre:" + w for w in before) + extra
            quantities.append(Quantity(value, kind, feats, t))
    qwords = tuple(sorted({w for w in _tokens(asked) if w.isalpha() and w not in STOP_WORDS}))
    for c in CONSTANTS:
        quantities.append(Quantity(Fraction(c), "const", ("src:const", f"const:{c}"), str(c)))
    return quantities, qwords


# ------------------------------------------------------------------ features of a step
def _feats(a: Quantity, b: Quantity, op: str, qwords: tuple, step: int, n_q_unused: int,
           a_last: bool = False, b_last: bool = False, a_used: bool = False, b_used: bool = False) -> list:
    out = [f"op:{op}", f"op:{op}|step:{min(step, 4)}", f"op:{op}|last:{a_last}{b_last}",
           f"op:{op}|used:{a_used}{b_used}", f"unused:{min(n_q_unused, 4)}|op:{op}|newq:{(not a_used and a.kind != 'made' and a.kind != 'const') or (not b_used and b.kind != 'made' and b.kind != 'const')}"]
    v = _apply(op, a.value, b.value)
    if v is not None:
        out.append(f"op:{op}|res_int:{v.denominator == 1}|res_neg:{v < 0}")
    for side, q in (("a", a), ("b", b)):
        for f in q.feats:
            out.append(f"op:{op}|{side}|{f}")
    ua = next((f for f in a.feats if f.startswith("unit:")), None)
    ub = next((f for f in b.feats if f.startswith("unit:")), None)
    out.append(f"op:{op}|sameunit:{ua is not None and ua == ub}")
    out.append(f"op:{op}|kinds:{a.feats[0]}|{b.feats[0]}")
    for w in qwords:
        out.append(f"op:{op}|qw:{w}")
    if a.value == b.value:
        out.append(f"op:{op}|same_value")
    return out


def _stop_feats(last: Optional[Quantity], qwords: tuple, step: int, n_q_unused: int) -> list:
    out = ["stop", f"stop|step:{min(step, 6)}", f"stop|unused:{min(n_q_unused, 4)}"]
    if last is not None:
        out += [f"stop|last|{f}" for f in last.feats[:3]]
        if last.value.denominator != 1:
            out.append("stop|fraction")
        if last.value < 0:
            out.append("stop|negative")
    for w in qwords:
        out.append(f"stop|qw:{w}")
    return out


def _apply(op: str, x: Fraction, y: Fraction) -> Optional[Fraction]:
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    return x / y if y else None


def _made(a: Quantity, b: Quantity, op: str, value: Fraction) -> Quantity:
    feats = ("src:made", f"made:{op}") + tuple(f"from{s}:{f}" for s, q in (("a", a), ("b", b))
                                               for f in q.feats[1:3])
    return Quantity(value, "made", feats, f"({a.label} {op} {b.label})")


def _actions(quantities: list) -> list:
    out = []
    n = len(quantities)
    for i in range(n):
        for j in range(n):
            if i == j and quantities[i].kind == "const":
                continue
            for op in OPS:
                if op in "+*" and j < i:
                    continue  # the same as (j, i)
                out.append((i, j, op))
    return out


def _step_feats(qs: list, used: set, i: int, j: int, op: str, qwords: tuple, step: int) -> list:
    last = len(qs) - 1 if qs[-1].kind == "made" else -1
    unused = sum(1 for k, q in enumerate(qs) if q.feats[0] == "src:q" and k not in used)
    return _feats(qs[i], qs[j], op, qwords, step, unused, i == last, j == last, i in used, j in used)


def _unused(qs: list, used: set) -> int:
    return sum(1 for k, q in enumerate(qs) if q.feats[0] == "src:q" and k not in used)


def _score(w: dict, feats: list) -> float:
    return sum(w.get(f, 0.0) for f in feats)


# ------------------------------------------------------------------ learning from worked solutions
def _steps_of(answer: str) -> list:
    """The worked solution's calculations as binary steps (a, op, b, result), left to right."""
    out = []
    for expr in re.findall(r"<<([^>=]*)=([^>]*)>>", answer):
        lhs = expr[0].replace(" ", "")
        parts = re.findall(r"\d+(?:\.\d+)?|[-+*/]", lhs)
        if not parts or any(p in "+-*/" for p in parts[::2]) or len(parts) % 2 == 0:
            return []
        try:
            acc = Fraction(parts[0])
            for k in range(1, len(parts), 2):
                b = Fraction(parts[k + 1])
                res = _apply(parts[k], acc, b)
                if res is None:
                    return []
                out.append((acc, parts[k], b, res))
                acc = res
        except (ValueError, ZeroDivisionError):
            return []
    return out


def _find(quantities: list, value: Fraction) -> Optional[int]:
    best = None
    for k, q in enumerate(quantities):
        if q.value == value:
            if q.kind == "made":
                return k  # a quantity built on the way is the likeliest
            if best is None:
                best = k
    return best


def train(problems: list, epochs: int = 3, negatives: int = 40, lr: float = 0.1, seed: int = 0, log=print) -> dict:
    """Weights from worked solutions: for every gold step, the step against sampled other steps (softmax)."""
    rng = random.Random(seed)
    w: dict = {}
    examples = []
    for p in problems:
        steps = _steps_of(p["answer"])
        if not steps:
            continue
        quantities, qwords = read(p["question"])
        path, ok, used = [], True, set()
        qs = list(quantities)
        for k, (x, op, y, res) in enumerate(steps):
            i, j = _find(qs, x), _find(qs, y)
            if i is None or j is None:
                ok = False
                break
            path.append((list(qs), (i, j, op), k, set(used)))
            used |= {i, j}
            qs.append(_made(qs[i], qs[j], op, res))
        if ok:
            examples.append((qwords, path, qs, used))
    if log:
        log(f"{len(examples)} worked solutions read out of {len(problems)}")
    for epoch in range(epochs):
        rng.shuffle(examples)
        total = 0.0
        for qwords, path, final, final_used in examples:
            for qs, gold, k, used in path + [(final, None, len(path), final_used)]:
                last = qs[-1] if qs[-1].kind == "made" else None
                acts = [a for a in rng.sample(_actions(qs), min(negatives, len(_actions(qs)))) if a != gold]
                negs = [_step_feats(qs, used, i, j, op, qwords, k) for i, j, op in acts]
                if gold is None:
                    pos = _stop_feats(last, qwords, k, _unused(qs, used))
                else:
                    i, j, op = gold
                    pos = _step_feats(qs, used, i, j, op, qwords, k)
                    if last is not None:
                        negs.append(_stop_feats(last, qwords, k, _unused(qs, used)))
                feats = [pos] + negs
                scores = [_score(w, f) for f in feats]
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                z = sum(exps)
                total -= math.log(exps[0] / z)
                for f, e in zip(feats, exps):
                    g = e / z
                    for name in f:
                        w[name] = w.get(name, 0.0) - lr * g
                for name in pos:
                    w[name] = w.get(name, 0.0) + lr
        if log:
            log(f"epoch {epoch + 1}: loss {total / max(sum(len(x[1]) + 1 for x in examples), 1):.4f}")
        lr *= 0.6
    return {k: round(v, 4) for k, v in w.items() if abs(v) > 1e-3}


# ------------------------------------------------------------------ solving
_model: dict = {"loaded": False, "w": None}


def load() -> Optional[dict]:
    if not _model["loaded"]:
        _model["loaded"] = True
        try:
            with open(WEIGHTS) as f:
                _model["w"] = json.load(f)
        except (OSError, ValueError):
            _model["w"] = None
    return _model["w"]


def solve(question: str, weights: Optional[dict] = None, beam: int = BEAM, max_steps: int = MAX_STEPS) \
        -> Optional[dict]:
    """{"answer": value, "steps": [...], "score": log-probability} for the best path found, or None."""
    w = weights if weights is not None else load()
    if not w:
        return None
    start, qwords = read(question)
    if not any(q.kind != "const" for q in start):
        return None
    beams = [(0.0, start, [], frozenset())]
    finished = []
    for step in range(max_steps):
        nxt = []
        for logp, qs, labels, used in beams:
            acts = _actions(qs)
            opts = []
            for i, j, op in acts:
                v = _apply(op, qs[i].value, qs[j].value)
                if v is None or abs(v) > 10 ** 9:
                    continue
                opts.append((_score(w, _step_feats(qs, used, i, j, op, qwords, step)), (i, j, op, v)))
            last = qs[-1] if qs[-1].kind == "made" else None
            stop = _score(w, _stop_feats(last, qwords, step, _unused(qs, used))) if last is not None else None
            scores = [s for s, _ in opts] + ([stop] if stop is not None else [])
            if not scores:
                continue
            m = max(scores)
            z = m + math.log(sum(math.exp(s - m) for s in scores))
            if stop is not None:
                finished.append((logp + stop - z, last, labels))
            for s, (i, j, op, v) in sorted(opts, key=lambda t: -t[0])[:beam]:
                q = _made(qs[i], qs[j], op, v)
                nxt.append((logp + s - z, qs + [q], labels + [f"{qs[i].label} {op} {qs[j].label} = {_fmt(v)}"],
                            used | {i, j}))
        beams = sorted(nxt, key=lambda t: -t[0])[:beam]
        if not beams:
            break
    if not finished:
        return None
    logp, q, labels = max(finished, key=lambda t: t[0])
    return {"answer": q.value, "steps": labels, "score": logp}


def _fmt(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{float(v):g}"


def gold_answer(answer: str) -> Fraction:
    return Fraction(answer.split("####")[-1].strip().replace(",", ""))


def add_parser(sub) -> None:
    p = sub.add_parser("words", help="word problems: solve one, or learn from worked solutions (GSM8K format)")
    p.add_argument("action", choices=["solve", "learn"])
    p.add_argument("text", nargs="?", help="the problem to solve (solve)")
    p.add_argument("--train", help="a JSON-lines file of {question, answer} (learn)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--out", default=WEIGHTS)


def main(args) -> int:
    if args.action == "solve":
        r = solve(args.text or "")
        if r is None:
            print("no path found")
            return 1
        for line in r["steps"]:
            print(line)
        print("answer:", _fmt(r["answer"]))
        return 0
    with open(args.train) as f:
        problems = [json.loads(line) for line in f if line.strip()]
    w = train(problems, epochs=args.epochs)
    w = {k: v for k, v in w.items() if abs(v) >= 0.02}  # the smallest weights change nothing that matters
    with open(args.out, "w") as f:
        json.dump(w, f, separators=(",", ":"))
    print(f"{len(w)} weights saved to {args.out}")
    return 0
