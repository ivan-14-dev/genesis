"""``python -m genesis eval``: fetch the public test sets, run the suites, write one report per run."""

from __future__ import annotations

import json
import os
import sys

from . import arc, babi, gsm8k, lm, oeis, planning, sources
from .common import environment, git_commit

SUITES = ("oeis", "arc", "babi", "planning", "lm", "gsm8k")


def _paths(root: str) -> dict:
    return {"oeis": os.path.join(root, "oeisdata"), "arc": os.path.join(root, "ARC-AGI"),
            "babi": os.path.join(root, "babi", "tasks_1-20_v1-2"), "lm": os.path.join(root, "gutenberg-fr"),
            "gsm8k": os.path.join(root, "grade-school-math")}


def run_suites(root: str, suites=SUITES, workers: int = 1, oeis_n: int = 500, seed: int = 2026,
               shown: int = oeis.SHOWN, babi_questions: int = 100, timeout: float = 60.0,
               quiet: bool = False) -> dict:
    paths = _paths(root)

    def progress(done, total, res):
        if not quiet and (done == total or done % 25 == 0):
            print(f"  {done}/{total}", file=sys.stderr, flush=True)

    report = {"environment": environment(), "suites": {}}
    for s in suites:
        if s == "planning":  # generated from seeds: nothing to fetch
            if not quiet:
                print("planning …", file=sys.stderr, flush=True)
            res = planning.run()
            res["dataset"] = {"generated": "causal worlds from seeds", "seeds": planning.SEEDS}
            report["suites"][s] = res
            continue
        p = paths[s]
        if not os.path.isdir(p):
            report["suites"][s] = {"status": "missing", "hint": f"python -m genesis eval fetch --suite {s}"}
            continue
        if not quiet:
            print(f"{s} …", file=sys.stderr, flush=True)
        if s == "oeis":
            res = oeis.run(p, n=oeis_n, seed=seed, shown=shown, timeout=timeout, workers=workers,
                           progress=progress)
        elif s == "arc":
            res = arc.run(p, workers=workers)
        elif s == "gsm8k":
            res = gsm8k.run(p, workers=workers)
        elif s == "lm":  # bit-identical results whatever the thread count; more threads only go faster
            res = lm.run(p, threads=max(1, min(4, os.cpu_count() or 1)))
        else:
            res = babi.run(p, questions_per_task=babi_questions, timeout=2 * timeout, workers=workers,
                           progress=progress)
        commit = None if s == "lm" else git_commit(p)  # lm: one repository per book, commits in fetch's answer
        res["dataset"] = {"path": p, "commit": commit, "licence": sources.SOURCES[s]["licence"]}
        report["suites"][s] = res
    return report


def summary_lines(report: dict) -> list:
    """A short human summary; the JSON report keeps every item."""
    lines = []
    for name, res in report["suites"].items():
        if res.get("status") == "missing":
            lines.append(f"{name}: data missing ({res['hint']})")
            continue
        s = res["summary"]
        if name == "oeis":
            g = s["genesis"]
            base = ", ".join(f"{b} {v['solved']}" for b, v in s["baselines"].items())
            lines.append(f"oeis: GENESIS {g['solved']}/{g['of']} sequences, next {res['asked']} terms exact "
                         f"after {res['shown']} shown (baselines: {base})")
        elif name == "arc":
            g = s["genesis"]
            base = ", ".join(f"{b} {v['solved']}" for b, v in s["baselines"].items())
            lines.append(f"arc-agi-1 ({res['split']}): GENESIS {g['solved']}/{g['of']} [{g['status']}, "
                         f"{g.get('answered', 0)} answered, 3 attempts] (baselines, 1 attempt: {base})")
        elif name == "lm":
            lines.append(f"lm (French prose, bits per byte, lower is better): TinyGPT {s['gpt_after']} "
                         f"(defaults {s['gpt_before']}), n-gram {s['ngram_after']} (defaults {s['ngram_before']}), "
                         f"unigram {s['unigram']}, zlib {s['zlib']}")
        elif name == "gsm8k":
            g = s["genesis"]
            base = ", ".join(f"{b} {v['solved']}" for b, v in s["baselines"].items())
            lines.append(f"gsm8k (English word problems): GENESIS {g['solved']}/{g['of']}, {g['answered']} "
                         f"answered (baselines: {base})")
        elif name == "planning":
            parts = ", ".join(f"{k} {v['plan']}" for k, v in s.items() if isinstance(v, dict) and "plan" in v
                              and k != "total")
            t = s["total"]
            lines.append(f"planning: GENESIS {t['plan']} goals reached (random {t['random']}, true-physics "
                         f"planner {t['oracle']}); {parts}")
        else:
            lines.append(f"babi: GENESIS {s['genesis_correct']}/{s['questions']} correct, "
                         f"{s['genesis_answered']} answered (majority baseline {s['majority_correct']})")
    return lines


def add_parser(sub) -> None:
    ev = sub.add_parser("eval", help="benchmarks (OEIS, ARC-AGI-1, bAbI, planning, French LM): fetch the data, then run")
    esub = ev.add_subparsers(dest="eval_cmd", required=True)
    f = esub.add_parser("fetch", help="download the test sets from their official sources")
    f.add_argument("--data", default=sources.DEFAULT_DIR)
    f.add_argument("--suite", default="all", choices=("all",) + SUITES)
    f.add_argument("--oeis-n", type=int, default=500)
    f.add_argument("--seed", type=int, default=2026)
    f.add_argument("--babi-archive", default=None, help="use an already downloaded tasks_1-20_v1-2.tar.gz")
    r = esub.add_parser("run", help="run the suites and write a JSON report")
    r.add_argument("--data", default=sources.DEFAULT_DIR)
    r.add_argument("--suite", default="all", choices=("all",) + SUITES)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--oeis-n", type=int, default=500)
    r.add_argument("--seed", type=int, default=2026)
    r.add_argument("--shown", type=int, default=oeis.SHOWN, help="OEIS terms shown before predicting")
    r.add_argument("--babi-questions", type=int, default=100, help="questions per bAbI task")
    r.add_argument("--timeout", type=float, default=60.0, help="seconds per item before it is stopped")


def main(args) -> int:
    suites = SUITES if args.suite == "all" else (args.suite,)
    if args.eval_cmd == "fetch":
        res = sources.fetch(args.data, suites, args.oeis_n, args.seed, args.babi_archive)
        print(json.dumps(res, indent=2))
        return 0 if not any("error" in v for v in res.values()) else 1
    report = run_suites(args.data, suites, args.workers, args.oeis_n, args.seed, args.shown,
                        args.babi_questions, args.timeout)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print("\n".join(summary_lines(report)))
    return 0
