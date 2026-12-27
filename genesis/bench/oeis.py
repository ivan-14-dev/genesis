"""Integer sequences from the OEIS: show the first terms, ask for the next ones.

Data: the official OEIS data repository (https://github.com/oeis/oeisdata, CC BY-SA 4.0), one ``.seq`` file per
sequence. Only the ``%S %T %U`` lines (the terms) and ``%K`` (keywords) are read; names, formulas and programs
are never shown to the agent.

Task, for every sampled sequence with enough terms: GENESIS reads the first ``shown`` terms one by one through
its ordinary cognitive cycle (predicting each term before seeing it), then rolls out the next ``asked`` terms.
An item counts as solved only if all ``asked`` terms are exactly right. A finite prefix does not force a unique
continuation: the reference is the OEIS sequence, not a universal law, and the baselines face the same rule.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import tempfile
from typing import Optional

from .common import run_isolated

SHOWN = 14
ASKED = 5
_TERMS = re.compile(r"^%([STU]) (A\d{6}) ?(.*)$")
_KEYS = re.compile(r"^%K (A\d{6}) (.*)$")


def parse_seq(text: str) -> Optional[dict]:
    """``{"id", "terms", "keywords"}`` from the text of one ``.seq`` file, or None if it has no terms."""
    parts, seq_id, keywords = [], None, []
    for line in text.splitlines():
        m = _TERMS.match(line)
        if m:
            seq_id = m.group(2)
            parts.append(m.group(3).strip())
            continue
        k = _KEYS.match(line)
        if k:
            keywords = [w for w in k.group(2).replace(" ", "").split(",") if w]
    joined = "".join(parts).strip(",")
    if not seq_id or not joined:
        return None
    try:
        terms = [int(x) for x in joined.split(",") if x != ""]
    except ValueError:
        return None
    return {"id": seq_id, "terms": terms, "keywords": keywords}


def list_sequences(data_dir: str) -> list:
    """Every ``seq/Annn/Annnnnn.seq`` path of the catalogue, sorted (the sample is drawn from this list).

    In a git checkout the list comes from git itself, so a sparse checkout that holds only the sampled files
    (what ``genesis eval fetch`` downloads) draws exactly the same sample as a full one."""
    try:
        out = subprocess.run(["git", "-C", data_dir, "ls-tree", "-r", "--name-only", "HEAD", "seq/"],
                             capture_output=True, text=True, timeout=300)
        if out.returncode == 0 and out.stdout.strip():
            return sorted(p for p in out.stdout.split("\n") if p.endswith(".seq"))
    except (OSError, subprocess.SubprocessError):
        pass
    root = os.path.join(data_dir, "seq")
    out = []
    for sub in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            out += [os.path.join("seq", sub, f) for f in sorted(os.listdir(d)) if f.endswith(".seq")]
    return out


def sample_ids(all_ids: list, n: int, seed: int) -> list:
    """A fixed sample: the same ``seed`` and catalogue always give the same sequences."""
    ids = sorted(all_ids)
    random.Random(seed).shuffle(ids)
    return sorted(ids[:n])


def load(data_dir: str, paths: list, shown: int = SHOWN, asked: int = ASKED) -> tuple:
    """Parsed items with at least ``shown + asked`` terms, and the paths skipped (too short or unreadable)."""
    items, skipped = [], []
    for rel in paths:
        try:
            with open(os.path.join(data_dir, rel), encoding="utf-8") as fh:
                s = parse_seq(fh.read())
        except OSError:
            s = None
        if s is None or len(s["terms"]) < shown + asked:
            skipped.append(rel)
            continue
        items.append(s)
    return items, skipped


# ------------------------------------------------------------------ baselines (same input, same scoring)
def baseline_repeat_last(prefix: list, k: int) -> list:
    return [prefix[-1]] * k


def baseline_differences(prefix: list, k: int, max_order: int = 4) -> list:
    """The lowest-order difference table that is constant over the last terms, extended: it continues every
    polynomial sequence of degree <= ``max_order`` exactly. Falls back to repeating the last term."""
    for order in range(max_order + 1):
        rows = [list(prefix)]
        for _ in range(order):
            rows.append([b - a for a, b in zip(rows[-1], rows[-1][1:])])
        last = rows[-1]
        if len(last) >= 3 and len(set(last[-3:])) == 1:
            out = []
            tails = [r[-1] for r in rows]
            for _ in range(k):
                for i in range(len(tails) - 2, -1, -1):
                    tails[i] = tails[i] + tails[i + 1]
                out.append(tails[0])
            return out
    return baseline_repeat_last(prefix, k)


def baseline_linear_recurrence(prefix: list, k: int, max_order: int = 3) -> list:
    """Smallest integer linear recurrence a(n) = c1 a(n-1) + ... + cr a(n-r) + c0 that fits every shown term
    exactly (solved on the first equations, checked on the rest). Falls back to the difference baseline."""
    from fractions import Fraction
    n = len(prefix)
    for r in range(1, max_order + 1):
        rows = [[Fraction(prefix[i - j]) for j in range(1, r + 1)] + [Fraction(1)] for i in range(r, n)]
        rhs = [Fraction(prefix[i]) for i in range(r, n)]
        m = r + 1
        if len(rows) < m + 2:
            break
        a = [row[:] + [y] for row, y in zip(rows[:m], rhs[:m])]
        ok = True
        for c in range(m):  # Gauss-Jordan with exact fractions
            piv = next((i for i in range(c, m) if a[i][c] != 0), None)
            if piv is None:
                ok = False
                break
            a[c], a[piv] = a[piv], a[c]
            for i in range(m):
                if i != c and a[i][c] != 0:
                    f = a[i][c] / a[c][c]
                    a[i] = [x - f * y for x, y in zip(a[i], a[c])]
        if not ok:
            continue
        coef = [a[i][m] / a[i][i] for i in range(m)]
        if any(sum(cf * x for cf, x in zip(coef, row)) != y for row, y in zip(rows, rhs)):
            continue
        seq = list(prefix)
        for _ in range(k):
            v = sum(coef[j] * seq[-1 - j] for j in range(r)) + coef[r]
            if v.denominator != 1:
                break
            seq.append(int(v))
        if len(seq) == n + k:
            return seq[n:]
    return baseline_differences(prefix, k)


BASELINES = {"repeat_last": baseline_repeat_last, "differences": baseline_differences,
             "linear_recurrence": baseline_linear_recurrence}


# ------------------------------------------------------------------ GENESIS
def solve_with_genesis(item: dict, shown: int = SHOWN, asked: int = ASKED, max_seconds: float = 30.0) -> dict:
    """Runs in a child process: a fresh agent in a temporary memory reads the prefix and predicts the rest."""
    from ..agent import Genesis
    from ..chat import UserSequenceAdapter
    prefix, truth = item["terms"][:shown], item["terms"][shown:shown + asked]
    with tempfile.TemporaryDirectory() as d:
        agent = Genesis(os.path.join(d, "memory.db"))
        try:
            key = "bench/oeis"
            agent.live(UserSequenceAdapter(agent, "bench", key, prefix), len(prefix), "curiosity",
                       stop_when_idle=False, max_seconds=max_seconds)
            lr = agent.learners.get(key)
            status = lr.status() if lr else "unknown"
            top = lr.best()[0] if lr else None
            rule = str(top.expr) if top else None
            predicted = agent.rollout_sequence(key, asked) if status in ("validated", "candidate") else []
            if status != "validated":  # the analyst looks at the whole prefix when the learner is not sure
                found = agent.analyse_sequence(prefix, asked)
                if found is not None:
                    predicted, h = found
                    status, rule = "analyst", f"{h.family}: {h.describe}"
        finally:
            agent.close()
    return {"status": status, "rule": rule, "predicted": predicted, "solved": predicted == truth}


def _solve(args):
    item, shown, asked, max_seconds = args
    return solve_with_genesis(item, shown, asked, max_seconds)


def run(data_dir: str, n: int = 500, seed: int = 2026, shown: int = SHOWN, asked: int = ASKED,
        timeout: float = 60.0, workers: int = 1, progress=None, paths: Optional[list] = None) -> dict:
    """Samples ``n`` sequences (``seed``), runs GENESIS and the baselines, and returns the full report."""
    catalogue = paths if paths is not None else list_sequences(data_dir)
    chosen = sample_ids(catalogue, n, seed) if paths is None else sorted(paths)
    items, skipped = load(data_dir, chosen, shown, asked)
    outcomes = run_isolated(_solve, [(it, shown, asked, max(1.0, timeout / 2)) for it in items], timeout,
                            workers, progress)
    per_item = []
    for it, out in zip(items, outcomes):
        prefix, truth = it["terms"][:shown], it["terms"][shown:shown + asked]
        row = {"id": it["id"], "keywords": it["keywords"], "truth": truth,
               "genesis": out if out.get("status") not in ("timeout", "error") else {**out, "solved": False},
               "baselines": {name: fn(prefix, asked) == truth for name, fn in BASELINES.items()}}
        per_item.append(row)
    return {"suite": "oeis", "shown": shown, "asked": asked, "seed": seed, "requested": n,
            "sample_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
            "skipped_too_short": len(skipped), "items": per_item, "summary": summarize(per_item)}


def summarize(rows: list) -> dict:
    n = len(rows)

    def rate(pred) -> dict:
        k = sum(1 for r in rows if pred(r))
        return {"solved": k, "of": n, "rate": round(k / n, 4) if n else None}

    statuses: dict = {}
    for r in rows:
        s = r["genesis"].get("status", "unknown")
        statuses[s] = statuses.get(s, 0) + 1
    out = {"genesis": rate(lambda r: r["genesis"].get("solved")),
           "baselines": {b: rate(lambda r, b=b: r["baselines"][b]) for b in BASELINES},
           "genesis_status": statuses,
           "genesis_only": sum(1 for r in rows if r["genesis"].get("solved") and not any(r["baselines"].values())),
           "baselines_only": sum(1 for r in rows if not r["genesis"].get("solved") and any(r["baselines"].values()))}
    valid = [r for r in rows if r["genesis"].get("status") == "validated"]
    out["validated_right"] = {"right": sum(1 for r in valid if r["genesis"].get("solved")), "of": len(valid)}
    ana = [r for r in rows if r["genesis"].get("status") == "analyst"]
    out["analyst_right"] = {"right": sum(1 for r in ana if r["genesis"].get("solved")), "of": len(ana)}
    for kw in ("easy", "nice", "hard"):
        sub = [r for r in rows if kw in r["keywords"]]
        if sub:
            k = sum(1 for r in sub if r["genesis"].get("solved"))
            out[f"genesis_on_{kw}"] = {"solved": k, "of": len(sub), "rate": round(k / len(sub), 4)}
    return out
