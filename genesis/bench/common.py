"""Shared helpers for the public benchmarks: run an item in an isolated process with a wall-clock limit,
and describe the environment a score was measured in."""

from __future__ import annotations

import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from typing import Callable, Iterable, Optional


def _child(fn: Callable, item, conn) -> None:
    try:
        conn.send(("ok", fn(item)))
    except BaseException as exc:  # reported, never raised in the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def run_isolated(fn: Callable, items: Iterable, timeout: float, workers: int = 1,
                 progress: Optional[Callable] = None) -> list:
    """Runs ``fn(item)`` for every item, each in its own process, at most ``workers`` at a time.

    An item that exceeds ``timeout`` seconds is killed and reported as ``{"status": "timeout"}``; an item that
    raises is reported as ``{"status": "error"}``. Results keep the order of ``items``. A fresh process per item
    means a fresh agent and a fresh memory: nothing learned on one item can leak into the next."""
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    items = list(items)
    results: list = [None] * len(items)
    running: dict = {}
    nxt = 0
    done = 0
    while done < len(items):
        while nxt < len(items) and len(running) < max(1, workers):
            parent, child = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(fn, items[nxt], child), daemon=True)
            p.start()
            child.close()
            running[nxt] = (p, parent, time.monotonic())
            nxt += 1
        time.sleep(0.01)
        for i, (p, parent, t0) in list(running.items()):
            elapsed = time.monotonic() - t0
            res = None
            if parent.poll():
                try:
                    kind, value = parent.recv()
                except EOFError:
                    kind, value = "error", "worker exited without a result"
                res = value if kind == "ok" else {"status": "error", "error": value}
            elif not p.is_alive():
                res = {"status": "error", "error": f"worker exited with code {p.exitcode}"}
            elif elapsed > timeout:
                p.kill()
                res = {"status": "timeout"}
            if res is None:
                continue
            p.join(1)
            parent.close()
            if isinstance(res, dict):
                res.setdefault("seconds", round(elapsed, 3))
            results[i] = res
            del running[i]
            done += 1
            if progress:
                progress(done, len(items), res)
    return results


def git_commit(path: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    """What a reader needs to judge a score: which GENESIS, which machine."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from importlib.metadata import version
        ver = version("genesis")
    except Exception:
        ver = None
    from .. import family
    return {"genesis_commit": git_commit(here), "genesis_version": ver,
            "family": {m.name: m.version for m in family.MODULES}, "python": sys.version.split()[0],
            "platform": platform.platform(), "cpus": os.cpu_count(),
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
