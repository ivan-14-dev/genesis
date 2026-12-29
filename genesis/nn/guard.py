"""Genesis looks after the machine it runs on, all through training, so that it never makes it crash or freeze.

``Guard`` reads the machine every few seconds (free memory, processor load, free disk) and answers with what to do:

- memory or processor getting tight: train with a smaller batch, and use fewer threads;
- memory nearly gone: save a restart point, then pause until the machine has room again;
- still no room after the pause: give back the layers the network added last;
- disk nearly full: stop writing restart points.

When the machine has room again, the batch and threads go back up step by step. Every decision is recorded with
the readings behind it. ``Checkpoint`` writes restart points atomically, so that training interrupted by anything
(a reboot, a kill) starts again from the last one instead of from zero.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import time
from array import array
from typing import Callable, Optional


def read_machine(path: str = ".") -> dict:
    """``{"mem_free", "mem_total", "load", "cores", "disk_free"}`` (bytes; load = 1-minute load average), read
    directly; the guard reads through Genesis's resource agent (``genesis.resource_agent``) by default."""
    out = {"mem_free": None, "mem_total": None, "load": None, "cores": os.cpu_count() or 1, "disk_free": None}
    try:
        out["cores"] = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        with open("/proc/meminfo") as fh:
            info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in fh if ":" in line}
        out["mem_total"], out["mem_free"] = info.get("MemTotal"), info.get("MemAvailable", info.get("MemFree"))
    except (OSError, ValueError, IndexError):
        try:
            out["mem_total"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            out["mem_free"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            pass
    try:
        out["load"] = os.getloadavg()[0]
    except (AttributeError, OSError):
        pass
    try:
        out["disk_free"] = shutil.disk_usage(path).free
    except OSError:
        pass
    return out


class Guard:
    """Decides, from the machine's readings, how hard training may push it.

    ``tight_memory`` / ``critical_memory``: shares of the total memory below which free memory counts as tight or
    nearly gone. ``max_load``: processor load per core above which the machine counts as overloaded.
    ``min_disk``: bytes of free disk below which no restart point is written. ``every``: seconds between readings.
    ``reader`` can be replaced, for tests or another operating system.
    """

    def __init__(self, tight_memory: float = 0.15, critical_memory: float = 0.05, max_load: float = 1.5,
                 min_disk: int = 512 << 20, every: float = 15.0, pause: float = 10.0, max_pause: float = 600.0,
                 reader: Optional[Callable[[], dict]] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.tight_memory, self.critical_memory, self.max_load = tight_memory, critical_memory, max_load
        self.min_disk, self.every, self.pause, self.max_pause = min_disk, every, pause, max_pause
        if reader is None:
            from ..resource_agent import ResourceAgent
            reader = ResourceAgent(tight_memory=tight_memory, critical_memory=critical_memory, max_load=max_load,
                                   min_disk=min_disk).reading
        self.reader, self.sleep, self.clock = reader, sleep, clock
        self.last = None
        self.events = []

    def level(self, r: dict) -> str:
        """``"ok"``, ``"tight"`` or ``"critical"`` for one reading."""
        share = r["mem_free"] / r["mem_total"] if r.get("mem_free") is not None and r.get("mem_total") else None
        if share is not None and share < self.critical_memory:
            return "critical"
        load = r["load"] / r["cores"] if r.get("load") is not None and r.get("cores") else None
        if (share is not None and share < self.tight_memory) or (load is not None and load > self.max_load) \
                or r.get("hot") or r.get("low_battery"):  # too hot, or a battery running down: slow down too
            return "tight"
        return "ok"

    def due(self) -> bool:
        return self.last is None or self.clock() - self.last >= self.every

    def disk_ok(self, r: Optional[dict] = None) -> bool:
        r = r or self.reader()
        return r.get("disk_free") is None or r["disk_free"] >= self.min_disk

    def watch(self, state: dict, save: Optional[Callable[[], None]] = None,
              shrink: Optional[Callable[[], bool]] = None) -> dict:
        """Read the machine and adjust ``state`` (``batch``, ``threads``, ``max_batch``, ``max_threads``) in place.

        Returns the reading with ``"level"`` and the ``"actions"`` taken."""
        self.last = self.clock()
        r = self.reader()
        lvl = self.level(r)
        actions = []
        if lvl == "critical":
            if save is not None and self.disk_ok(r):
                save()
                actions.append("restart point saved")
            waited = 0.0
            while lvl == "critical" and waited < self.max_pause:
                self.sleep(self.pause)
                waited += self.pause
                r = self.reader()
                lvl = self.level(r)
            actions.append(f"paused {waited:.0f} s")
            if lvl == "critical" and shrink is not None and shrink():
                actions.append("gave back the last layers")
                r = self.reader()
                lvl = self.level(r)
        if lvl in ("tight", "critical"):
            if state["batch"] > 1:
                state["batch"] = max(1, state["batch"] // 2)
                actions.append(f"batch {state['batch']}")
            if state["threads"] > 1:
                state["threads"] -= 1
                actions.append(f"threads {state['threads']}")
        else:  # room again: come back up one notch at a time
            if state["batch"] < state["max_batch"]:
                state["batch"] = min(state["max_batch"], state["batch"] * 2)
                actions.append(f"batch {state['batch']}")
            if state["threads"] < state["max_threads"]:
                state["threads"] += 1
                actions.append(f"threads {state['threads']}")
        r = dict(r, level=lvl, actions=actions)
        if actions:
            self.events.append(r)
        return r


class Checkpoint:
    """A restart point: the model, the optimizer's moments, the step reached and the random state, written
    atomically (``path`` for the model, ``path + ".state"`` for the rest)."""

    def __init__(self, path: str):
        self.path = path

    def save(self, model, opt, step: int, rng, extra: Optional[dict] = None) -> None:
        from . import serialize
        serialize.save(model, self.path)
        meta = {"step": step, "t": opt.t, "rng": _rng_to_json(rng.getstate()), "extra": extra or {},
                "sizes": [len(m) for m in opt.m]}
        mb = json.dumps(meta).encode()
        body = b"".join(array("d", m).tobytes() + array("d", v).tobytes() for m, v in zip(opt.m, opt.v))
        d = os.path.dirname(os.path.abspath(self.path))
        fd, tmp = tempfile.mkstemp(prefix=".gnck_", dir=d)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(struct.pack("<I", len(mb)) + mb + body)
            os.replace(tmp, self.path + ".state")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def exists(self) -> bool:
        return os.path.exists(self.path) and os.path.exists(self.path + ".state")

    def load(self):
        """``(model, meta, moments)`` where moments is a list of ``(m, v)`` arrays in parameter order."""
        from . import serialize
        model = serialize.load(self.path)
        with open(self.path + ".state", "rb") as fh:
            data = fh.read()
        n = struct.unpack("<I", data[:4])[0]
        meta = json.loads(data[4:4 + n])
        pos, moments = 4 + n, []
        for size in meta["sizes"]:
            m = array("d"); m.frombytes(data[pos:pos + 8 * size]); pos += 8 * size
            v = array("d"); v.frombytes(data[pos:pos + 8 * size]); pos += 8 * size
            moments.append((m, v))
        if [len(p.data) for p in model.parameters()] != meta["sizes"]:
            raise ValueError("restart point: optimizer state does not match the model")
        return model, meta, moments


def _rng_to_json(state):
    return [state[0], list(state[1]), state[2]]


def rng_from_json(state):
    return (state[0], tuple(state[1]), state[2])
