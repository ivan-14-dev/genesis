"""The GENESIS family: its modules, their versions, and which one answers each request.

GENESIS is several modules built here and nothing else: induction of rules, symbolic logic, the story reader,
pixel perception, object grounding, planning and its language faculty. Each has a version and the digest of its
source, both recorded in long-term memory: a module that changes is logged with the session it arrived in, never
silently (as the innate manifests are). The orchestrator, in the chat, names the module that produced every
reply (``meta["module"]``).

Each module is measured by its own benchmarks. ``scorecard`` reads the reports of ``genesis eval run`` and
``compare`` checks a new report against an earlier one: a version is kept only if no module's score drops.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class Module:
    name: str
    version: str
    role: str
    sources: tuple
    benchmarks: tuple = ()  # suites of genesis.bench (or "internal" for docs/RESULTS.md only)


MODULES = (
    Module("induction", "1.3.0", "rules of sequences and causal worlds, from few observations, and the sequence analyst",
           ("induction.py", "search.py", "linear.py", "expressions.py", "library.py", "_search.c", "sequences.py"),
           ("oeis",)),
    Module("logic", "1.0.0", "taught classes and relations, deductions that cite their premises",
           ("semantic.py",), ("r01",)),
    Module("reader", "1.0.0", "stories read with frames learned from demonstrations",
           ("reader.py", "reader_demos.py"), ("babi",)),
    Module("vision", "1.0.0", "rules discovered from pixels", ("vision.py",), ("internal",)),
    Module("grounding", "1.0.0", "object concepts, their words and sentence constructions",
           ("grounding.py", "grounded_language.py", "constructions.py"), ("internal",)),
    Module("language", "1.0.0", "innate FR/EN faculty, learned words and the in-house language model",
           ("language.py", "lexicon.py", "lm/ngram.py", "lm/bpe.py", "lm/registry.py"), ("lm",)),
    Module("grids", "2.4.0", "abstraction on coloured grids: programs, objects, lines, patterns, symmetries, "
           "local rules, its own tools, chains of steps searched in C, and two networks that learn each task, "
           "one of which adds layers to see farther, that explain every example",
           ("grids.py", "grid_rules.py", "grid_objects.py", "grid_tools.py", "grid_learner.py", "grid_growing.py",
            "data/grid_tools.json", "grid_search.py", "_grid_search.c"), ("arc",)),
    Module("arithmetic", "1.0.0", "word problems read in English and solved by a calculation built step by step, "
           "learned from worked solutions", ("word_problems.py", "data/word_problems.json"), ("gsm8k",)),
    Module("planning", "1.0.0", "action sequences toward one or several goals, through the learned world model",
           ("planner.py",), ("planning",)),
)
BY_NAME = {m.name: m for m in MODULES}

# The module behind each kind of reply of the chat.
INTENT_MODULE = {
    "sequence": "induction", "predict": "induction", "explore": "induction", "explain": "induction",
    "reader-read": "reader", "reader-answer": "reader",
    "discourse": "orchestrator",
}
PREFIX_MODULE = (("semantic-", "logic"), ("object-", "grounding"), ("construction-", "grounding"),
                 ("lm-", "language"))
SELF_INTENTS = {"knowledge", "stage", "limitations", "questions", "vocabulary"}
GOVERNANCE_INTENTS = {"refused", "policy-denied", "declined"}


def module_for(intent: Optional[str]) -> str:
    """Name of the module that produced a reply with this intent."""
    if intent in INTENT_MODULE:
        return INTENT_MODULE[intent]
    for prefix, name in PREFIX_MODULE:
        if intent and intent.startswith(prefix):
            return name
    if intent in SELF_INTENTS:
        return "memory"
    if intent in GOVERNANCE_INTENTS:
        return "governance"
    return "language"


def label(name: str) -> str:
    m = BY_NAME.get(name)
    return f"{name} {m.version}" if m else name


def digest(module: Module) -> Optional[str]:
    """SHA-256 over the module's source files (None for a module with no code yet)."""
    if not module.sources:
        return None
    h = hashlib.sha256()
    for rel in module.sources:
        path = os.path.join(HERE, rel)
        h.update(rel.encode() + b"\0")
        try:
            with open(path, "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def manifest() -> dict:
    return {m.name: {"version": m.version, "digest": digest(m), "role": m.role} for m in MODULES}


def register(ltm, session: int) -> list:
    """Records the family in memory; every module whose version or code changed is logged with this session.
    Returns the changes."""
    current, stored = manifest(), ltm.get_meta("family") or {}
    changes = [{"module": name, "from": stored.get(name, {}).get("version"), "to": info["version"],
                "digest_from": stored.get(name, {}).get("digest"), "digest_to": info["digest"]}
               for name, info in current.items()
               if stored.get(name, {}).get("digest") != info["digest"]
               or stored.get(name, {}).get("version") != info["version"]]
    if changes:
        history = ltm.get_meta("family_history") or []
        history.append({"session": session, "ts": time.time(), "changes": changes})
        ltm.set_meta("family_history", history)
        ltm.set_meta("family", current)
    return changes


# ------------------------------------------------------------------ scores
def scores(report: dict) -> dict:
    """``{module: {"score": rate, "solved", "of", "suite"}}`` from one report of ``genesis eval run``."""
    out = {}
    for suite, res in report.get("suites", {}).items():
        if res.get("status") == "missing":
            continue
        s = res.get("summary", {})
        if suite == "oeis":
            g = s["genesis"]
            # The number of terms shown is part of the test: 14 is the reference, other settings are variants.
            name = "oeis" if res.get("shown") == 14 else f"oeis-shown{res.get('shown')}"
            out["induction"] = {"suite": name, "solved": g["solved"], "of": g["of"], "score": g["rate"],
                                "validated_right": s.get("validated_right")}
        elif suite == "arc":
            g = s["genesis"]
            out["grids"] = {"suite": "arc", "solved": g["solved"], "of": g["of"], "score": g["rate"]}
        elif suite == "planning":
            solved, of = (int(x) for x in s["total"]["plan"].split("/"))
            out["planning"] = {"suite": "planning", "solved": solved, "of": of,
                               "score": round(solved / of, 4) if of else None}
        elif suite == "lm" and not res.get("quick") and res.get("split") == "test":
            # Bits per byte of French prose by the in-house Transformer: lower is better.
            bpb = s["gpt_after"]
            out["language"] = {"suite": "lm", "solved": None, "of": res["bytes"]["test"], "score": bpb,
                               "lower_is_better": True, "display": f"{bpb} bits/byte"}
        elif suite == "gsm8k":
            g = s["genesis"]
            out["arithmetic"] = {"suite": "gsm8k", "solved": g["solved"], "of": g["of"],
                                 "score": round(g["solved"] / g["of"], 4) if g["of"] else None}
        elif suite == "babi":
            n = s["questions"]
            out["reader"] = {"suite": "babi", "solved": s["genesis_correct"], "of": n,
                             "score": round(s["genesis_correct"] / n, 4) if n else None}
    return out


def scorecard(paths: list) -> dict:
    """Latest score of each module over several reports (by measurement time), with the report it came from."""
    best: dict = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rep = json.load(fh)
        when = rep.get("environment", {}).get("measured_at", "")
        for name, sc in scores(rep).items():
            if sc["suite"] not in BY_NAME[name].benchmarks:
                continue  # a variant of the reference test (another number of terms shown, for instance)
            if name not in best or when >= best[name]["measured_at"]:
                best[name] = {**sc, "measured_at": when, "report": os.path.basename(p),
                              "commit": rep.get("environment", {}).get("genesis_commit")}
    return best


def compare(before: dict, after: dict, tolerance: float = 0.0) -> dict:
    """Per module, the score before and after; ``regressions`` lists the modules whose score dropped by more than
    ``tolerance``, or which were measured before and are missing now. Suites must match to be compared."""
    a, b = scores(before), scores(after)
    rows, regressions = {}, []
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if x and y and x["suite"] == y["suite"] and x["of"] == y["of"]:
            delta = round(y["score"] - x["score"], 4)
            rows[name] = {"before": x["score"], "after": y["score"], "delta": delta}
            if (delta > tolerance) if y.get("lower_is_better") else (delta < -tolerance):
                regressions.append(name)
        elif x and not y:
            rows[name] = {"before": x["score"], "after": None}
            regressions.append(name)
        else:
            rows[name] = {"before": x and x["score"], "after": y and y["score"], "note": "not comparable"}
    return {"modules": rows, "regressions": regressions, "ok": not regressions}
