"""Genesis checks the arithmetic of a worked answer written by another model (Qwen), after the fact.

Qwen writes its whole answer first, untouched. Genesis then reads every calculation ``a op b = c`` in it, computes
each one exactly, and carries any correction forward: a wrong result that a later calculation or the final answer
reuses is replaced by the right one, and the later calculations are computed again. When Qwen gives no final
number, Genesis's own solver answers instead. Nothing here changes how Qwen reasons; it only corrects the sums.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
FINAL = re.compile(r"answer is\s*:?\s*\**\s*\$?\s*\\?(?:boxed\{)?\s*(-?[\d,]*\.?\d+)")
_CLEAN = [(re.compile(r"\\text\{[^}]*\}"), " "), (re.compile(r"\\(?:times|cdot)"), "*"), (re.compile(r"\\div"), "/"),
          (re.compile(r"[×]"), "*"), (re.compile(r"[÷]"), "/"), (re.compile(r"\*\*"), " "), (re.compile(r"\$"), " "),
          (re.compile(r"\\[\[\]()]"), " "), (re.compile(r"\\[a-zA-Z]+"), " ")]
# an expression of numbers, + - * / and brackets, then = and a number
CALC = re.compile(r"((?:[(\s]*-?\d[\d,]*(?:\.\d+)?[)\s]*[-+*/x][\s(]*)+-?\d[\d,]*(?:\.\d+)?[)\s]*)=\s*(-?\d[\d,]*(?:\.\d+)?)")
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[-+*/x()]")


def number(s: str) -> Optional[Fraction]:
    try:
        return Fraction(s.replace(",", "").rstrip("."))
    except (ValueError, ZeroDivisionError):
        return None


def _evaluate(expr: str, fixed: dict) -> Optional[Fraction]:
    """The exact value of ``expr`` (numbers, + - * / and brackets), with corrected values put in place of wrong
    results reused from earlier lines. None when it cannot be read."""
    toks = _TOKEN.findall(expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def atom():
        t = peek()
        if t == "(":
            take()
            v = add()
            if take() != ")":
                raise ValueError
            return v
        if t == "-":
            take()
            return -atom()
        if t is None or not t[0].isdigit():
            raise ValueError
        v = number(take())
        return fixed.get(v, v)

    def mul():
        v = atom()
        while peek() in ("*", "x", "/"):
            op = take()
            r = atom()
            if op == "/":
                if r == 0:
                    raise ValueError
                v = v / r
            else:
                v = v * r
        return v

    def add():
        v = mul()
        while peek() in ("+", "-"):
            op = take()
            r = mul()
            v = v + r if op == "+" else v - r
        return v

    try:
        v = add()
    except (ValueError, IndexError, TypeError):
        return None
    return v if pos[0] == len(toks) else None


def check(text: str) -> dict:
    """``{"answer", "claimed", "calculations", "wrong"}``: the final answer after Genesis's corrections, Qwen's own
    final answer, how many calculations were read, and the ones that were wrong (``a op b = c, right r``)."""
    clean = text
    for pat, rep in _CLEAN:
        clean = pat.sub(rep, clean)
    fixed: dict = {}  # a wrong result -> its right value
    wrong, n = [], 0
    for line in clean.split("\n"):
        for m in CALC.finditer(line):
            c = number(m.group(2))
            r = _evaluate(m.group(1), fixed)
            if c is None or r is None:
                continue
            n += 1
            if r != c:
                fixed[c] = r
                wrong.append(f"{' '.join(m.group(1).split())} = {m.group(2)}, right {r}")
    finals = FINAL.findall(clean)
    claimed = number(finals[-1]) if finals else None
    if claimed is None:
        nums = re.findall(_NUM, clean)
        claimed = number(nums[-1]) if nums else None
    answer = fixed.get(claimed, claimed) if claimed is not None else None
    return {"answer": answer, "claimed": claimed, "calculations": n, "wrong": wrong}


def answer(question: str, text: str) -> dict:
    """Qwen's answer checked by Genesis; Genesis's own solver answers when Qwen gives no number."""
    r = check(text)
    r["by"] = "qwen, checked by genesis" if r["wrong"] else "qwen"
    if r["answer"] is None:
        from .. import word_problems as W
        g = W.solve(question)
        if g is not None:
            r["answer"], r["by"] = g["answer"], "genesis"
    return r
