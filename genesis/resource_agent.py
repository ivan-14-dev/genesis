"""Genesis's resource agent: one agent, controlled by Genesis, that talks to the machine's hardware through its
drivers and keeps Genesis from making the machine crash or freeze.

Genesis sends it messages (``agent.handle({"cmd": ...})``) and it answers with what it read and what it did:

- ``inventory``: every kind of hardware it knows how to read, what it found, and what is missing and why;
- ``status``: one reading of all of them (memory, processor, disks, graphics cards, temperature, battery);
- ``advise``: for a piece of work Genesis is about to run (the memory it needs), where to run it (processor or
  graphics card), how many threads, and whether it fits now;
- ``plan``: where Genesis computes: the processor, one or several graphics cards, or both, weighted by the speed
  it measures, with the processor as fallback (``genesis.nn.devices``);
- ``watch``: adjusts Genesis's own training (batch, threads, pause, restart point, layers given back) from one
  reading, as ``genesis.nn.guard.Guard`` does; the guard reads the machine through this agent;
- ``settings`` / ``proposals`` / ``set``: Genesis finds by itself the settings the machine offers (processor
  governors and frequencies, swappiness, disks' read-ahead, graphics cards' power limits) and the limits that the
  hardware and its drivers report, which are the absolute bound. It decides what to change for a goal (speed,
  cooling, saving memory or battery), measures the work before and after, keeps a change only if it helped and the
  machine stayed stable, and otherwise puts the old value back (``try_setting``, ``tune``). Every change is written
  to a journal. If the machine becomes unstable after a change, the old values come back by themselves
  (``check``). Changing settings is off until the machine's owner turns it on for that machine
  (``GENESIS_ALLOW_HARDWARE_CHANGES=1``, or ``allow_system_changes=True``), and it needs administrator rights.

Each kind of hardware has its own probe, which goes through the interfaces the operating system and the drivers
offer: ``/proc`` and ``/sys`` on Linux, ``os`` and ``shutil`` everywhere, ``nvidia-smi`` (NVIDIA driver),
``rocm-smi`` (AMD ROCm driver) and ``smartctl`` (disk health, SMART). A probe whose interface is missing says so
instead of guessing. Every probe takes the root of the file system and the command runner as arguments, so the
agent can be tested on simulated hardware.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Callable, Optional


def _run_command(args: list, timeout: float = 5.0) -> Optional[str]:
    exe = shutil.which(args[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe] + list(args[1:]), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


class Probe:
    kind = "?"
    interface = "?"

    def __init__(self, root: str = "/", run: Callable[[list], Optional[str]] = _run_command):
        self.root, self.run = root, run

    def path(self, *parts) -> str:
        return os.path.join(self.root, *parts)

    def read_text(self, *parts) -> Optional[str]:
        try:
            with open(self.path(*parts)) as fh:
                return fh.read()
        except OSError:
            return None

    def read(self) -> dict:
        """``{"found": bool, ...}``; with ``found`` false, ``"why"`` says what is missing."""
        raise NotImplementedError


class MemoryProbe(Probe):
    kind, interface = "memory", "/proc/meminfo (Linux), sysconf elsewhere"

    def read(self) -> dict:
        text = self.read_text("proc", "meminfo")
        if text:
            info = {}
            for line in text.splitlines():
                name, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    info[name] = int(parts[0]) * 1024
            total = info.get("MemTotal")
            free = info.get("MemAvailable", info.get("MemFree"))
            if total:
                return {"found": True, "total": total, "free": free, "swap_total": info.get("SwapTotal"),
                        "swap_free": info.get("SwapFree")}
        if self.root == "/":
            try:
                page = os.sysconf("SC_PAGE_SIZE")
                return {"found": True, "total": page * os.sysconf("SC_PHYS_PAGES"),
                        "free": page * os.sysconf("SC_AVPHYS_PAGES"), "swap_total": None, "swap_free": None}
            except (AttributeError, OSError, ValueError):
                pass
        return {"found": False, "why": "no /proc/meminfo and no sysconf memory counters"}


class CpuProbe(Probe):
    kind, interface = "processor", "/proc/stat, /proc/loadavg, /sys/devices/system/cpu"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._last = None

    def _stat(self):
        text = self.read_text("proc", "stat")
        if not text or not text.startswith("cpu "):
            return None
        vals = [int(x) for x in text.splitlines()[0].split()[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle

    def read(self) -> dict:
        cores = None
        if self.root == "/":
            try:
                cores = len(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                cores = os.cpu_count()
        else:
            online = self.read_text("sys", "devices", "system", "cpu", "online")
            if online:
                cores = 0
                for part in online.strip().split(","):
                    a, _, b = part.partition("-")
                    cores += (int(b) - int(a) + 1) if b else 1
        load_text = self.read_text("proc", "loadavg")
        load = float(load_text.split()[0]) if load_text else None
        if load is None and self.root == "/":
            try:
                load = os.getloadavg()[0]
            except (AttributeError, OSError):
                pass
        busy = None
        st = self._stat()
        if st and self._last:
            dt, di = st[0] - self._last[0], st[1] - self._last[1]
            busy = round(1.0 - di / dt, 3) if dt > 0 else None
        if st:
            self._last = st
        freq = self.read_text("sys", "devices", "system", "cpu", "cpu0", "cpufreq", "scaling_cur_freq")
        if cores is None and load is None:
            return {"found": False, "why": "no processor counters (/proc/stat, /proc/loadavg) on this system"}
        return {"found": True, "cores": cores or 1, "load": load, "busy": busy,
                "mhz": int(freq) // 1000 if freq and freq.strip().isdigit() else None}


class DiskProbe(Probe):
    kind, interface = "disks", "statvfs (shutil.disk_usage), /proc/diskstats, smartctl (SMART)"

    def __init__(self, *a, paths=(".",), **k):
        super().__init__(*a, **k)
        self.paths = paths

    def read(self) -> dict:
        volumes = []
        for p in self.paths:
            try:
                u = shutil.disk_usage(p if self.root == "/" else self.path(p.lstrip("/")))
                volumes.append({"path": p, "total": u.total, "free": u.free})
            except OSError:
                pass
        devices = []
        stats = self.read_text("proc", "diskstats")
        for line in (stats or "").splitlines():
            f = line.split()
            if len(f) >= 14 and not f[2].startswith(("loop", "ram")):
                devices.append({"name": f[2], "reads": int(f[3]), "writes": int(f[7]), "busy_ms": int(f[12])})
        health = None
        if devices:
            out = self.run(["smartctl", "-H", f"/dev/{devices[0]['name']}"])
            if out is None:
                health = {"found": False, "why": "smartctl is not installed, or needs administrator rights"}
            else:
                ok = "PASSED" in out or ": OK" in out
                health = {"found": True, "device": devices[0]["name"], "ok": ok}
        if not volumes and not devices:
            return {"found": False, "why": "no file system usage and no /proc/diskstats"}
        return {"found": True, "volumes": volumes, "devices": devices, "health": health,
                "free": min((v["free"] for v in volumes), default=None)}


class GpuProbe(Probe):
    kind, interface = "graphics cards", "nvidia-smi (NVIDIA driver), rocm-smi (AMD ROCm), /sys/class/drm"

    def read(self) -> dict:
        cards = []
        out = self.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits"])
        for line in (out or "").splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 5:
                cards.append({"vendor": "NVIDIA", "name": f[0], "memory_total_mib": _num(f[1]),
                              "memory_used_mib": _num(f[2]), "busy": _num(f[3]), "temp_c": _num(f[4]),
                              "driver": "nvidia-smi"})
        out = self.run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"])
        for line in (out or "").splitlines()[1:]:
            f = [x.strip() for x in line.split(",")]
            if f and f[0].startswith("card"):
                cards.append({"vendor": "AMD", "name": f[1] if len(f) > 1 else f[0], "driver": "rocm-smi"})
        drm = self.path("sys", "class", "drm")
        if not cards and os.path.isdir(drm):
            for name in sorted(os.listdir(drm)):
                vendor = self.read_text("sys", "class", "drm", name, "device", "vendor")
                if name.startswith("card") and "-" not in name and vendor:
                    v = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}.get(vendor.strip(), vendor.strip())
                    cards.append({"vendor": v, "name": name, "driver": "/sys/class/drm (no vendor tool)"})
        if not cards:
            return {"found": False, "why": "no graphics card: no nvidia-smi, no rocm-smi, nothing in /sys/class/drm"}
        return {"found": True, "cards": cards,
                "computing_libraries": _gpu_libs()}


class ThermalProbe(Probe):
    kind, interface = "temperature", "/sys/class/thermal, /sys/class/hwmon"

    def read(self) -> dict:
        temps = []
        base = self.path("sys", "class", "thermal")
        if os.path.isdir(base):
            for z in sorted(os.listdir(base)):
                t = self.read_text("sys", "class", "thermal", z, "temp")
                if t and t.strip().lstrip("-").isdigit():
                    temps.append({"zone": z, "celsius": int(t) / 1000})
        if not temps:
            return {"found": False, "why": "no temperature sensor exposed in /sys/class/thermal"}
        return {"found": True, "zones": temps, "max_c": max(t["celsius"] for t in temps)}


class BatteryProbe(Probe):
    kind, interface = "battery", "/sys/class/power_supply"

    def read(self) -> dict:
        base = self.path("sys", "class", "power_supply")
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                if (self.read_text("sys", "class", "power_supply", name, "type") or "").strip() == "Battery":
                    cap = self.read_text("sys", "class", "power_supply", name, "capacity")
                    status = (self.read_text("sys", "class", "power_supply", name, "status") or "").strip()
                    return {"found": True, "name": name, "percent": int(cap) if cap and cap.strip().isdigit()
                            else None, "charging": status in ("Charging", "Full")}
        return {"found": False, "why": "no battery (mains power, or not exposed in /sys/class/power_supply)"}


def _gpu_libs() -> dict:
    from .nn import devices as D
    return {"cuda": D.CudaDevice.available(), "rocm": D.RocmDevice.available()}


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


# ------------------------------------------------------------------ settings the agent finds and may change
class Setting:
    """One changeable setting that Genesis found on the machine, with the limits the hardware or its driver reports.

    ``limits()`` gives ``{"choices": [...]}`` or ``{"min": x, "max": y}``, read from the machine itself (the
    manufacturer's or the driver's limits), never from a list written in advance. They are the absolute bound."""

    def __init__(self, agent, target: str, kind: str):
        self.agent, self.target, self.kind = agent, target, kind

    def read(self):
        raise NotImplementedError

    def limits(self) -> Optional[dict]:
        raise NotImplementedError

    def write(self, value) -> None:
        raise NotImplementedError

    def check(self, value):
        """``None`` if ``value`` is within what the hardware reports, else why not."""
        lim = self.limits()
        if self.read() is None or lim is None:
            return f"{self.target} is not available on this machine"
        if "choices" in lim:
            return None if str(value) in lim["choices"] else f"{value!r} is not one of {lim['choices']}"
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return "a number is needed"
        if not lim["min"] <= value <= lim["max"]:
            return f"{value} is outside the limits the hardware reports, {lim['min']:g} to {lim['max']:g}"
        return None


class SysfsSetting(Setting):
    """A file of ``/proc`` or ``/sys`` whose limits come from other files of the same driver."""

    def __init__(self, agent, target, kind, rel, choices_rel=None, min_rel=None, max_rel=None, min_value=None,
                 max_value=None, scale=1):
        super().__init__(agent, target, kind)
        self.rel, self.choices_rel, self.min_rel, self.max_rel = rel, choices_rel, min_rel, max_rel
        self.min_value, self.max_value, self.scale = min_value, max_value, scale

    def _text(self, rel):
        try:
            with open(os.path.join(self.agent.root, rel)) as fh:
                return fh.read().strip()
        except OSError:
            return None

    def read(self):
        v = self._text(self.rel)
        if v is None:
            return None
        return int(v) if v.lstrip("-").isdigit() else v

    def limits(self):
        if self.choices_rel:
            ch = self._text(self.choices_rel)
            return {"choices": ch.split()} if ch else None
        lo = self._text(self.min_rel) if self.min_rel else None
        hi = self._text(self.max_rel) if self.max_rel else None
        lo = int(lo) * self.scale if lo and lo.isdigit() else self.min_value
        hi = int(hi) * self.scale if hi and hi.isdigit() else self.max_value
        return None if lo is None or hi is None else {"min": lo, "max": hi}

    def write(self, value):
        with open(os.path.join(self.agent.root, self.rel), "w") as fh:
            fh.write(f"{value}\n")


class GpuPowerLimit(Setting):
    """An NVIDIA card's power limit, through ``nvidia-smi``, between the limits its driver reports."""

    def _q(self):
        out = self.agent.run(["nvidia-smi", "--query-gpu=power.limit,power.min_limit,power.max_limit",
                              "--format=csv,noheader,nounits"])
        if not out:
            return None
        f = [_num(x) for x in out.splitlines()[0].split(",")]
        return f if len(f) == 3 and None not in f else None

    def read(self):
        q = self._q()
        return None if q is None else q[0]

    def limits(self):
        q = self._q()
        return None if q is None else {"min": q[1], "max": q[2]}

    def write(self, value):
        if self.agent.run(["nvidia-smi", "-pl", f"{value:g}"]) is None:
            raise OSError("nvidia-smi refused the power limit")


def discover(agent) -> dict:
    """Find the settings this machine offers and the limits its hardware reports."""
    root, found = agent.root, {}
    cpu = os.path.join(root, "sys", "devices", "system", "cpu")
    if os.path.isdir(cpu):
        for c in sorted(n for n in os.listdir(cpu) if n.startswith("cpu") and n[3:].isdigit()):
            f = f"sys/devices/system/cpu/{c}/cpufreq"
            found[f"{c} governor"] = SysfsSetting(agent, f"{c} governor", "processor", f"{f}/scaling_governor",
                                                  choices_rel=f"{f}/scaling_available_governors")
            found[f"{c} max frequency"] = SysfsSetting(agent, f"{c} max frequency", "processor",
                                                       f"{f}/scaling_max_freq", min_rel=f"{f}/cpuinfo_min_freq",
                                                       max_rel=f"{f}/cpuinfo_max_freq")
    # the kernel documents swappiness as 0 to 200 (0 to 100 before Linux 5.8)
    found["swappiness"] = SysfsSetting(agent, "swappiness", "memory", "proc/sys/vm/swappiness", min_value=0,
                                       max_value=200 if os.path.exists(os.path.join(root, "proc/sys/vm/watermark_boost_factor")) else 100)
    block = os.path.join(root, "sys", "block")
    if os.path.isdir(block):
        for dev in sorted(os.listdir(block)):
            if not dev.startswith(("loop", "ram")):
                q = f"sys/block/{dev}/queue"
                found[f"{dev} read-ahead"] = SysfsSetting(agent, f"{dev} read-ahead", "disks", f"{q}/read_ahead_kb",
                                                          min_value=0, max_rel=f"{q}/max_hw_sectors_kb")
    found["gpu power limit"] = GpuPowerLimit(agent, "gpu power limit", "graphics cards")
    return {k: v for k, v in found.items() if v.read() is not None and v.limits() is not None}


PROBES = (MemoryProbe, CpuProbe, DiskProbe, GpuProbe, ThermalProbe, BatteryProbe)


class ResourceAgent:
    """The agent. ``root`` and ``run`` let tests give it simulated hardware.

    Limits it keeps for Genesis's own use: ``tight_memory`` / ``critical_memory`` (shares of memory), ``max_load``
    (load per core), ``hot_c`` (degrees above which the processor counts as too hot), ``low_battery`` (percent,
    when not charging), ``min_disk`` (bytes free)."""

    def __init__(self, root: str = "/", run: Callable[[list], Optional[str]] = _run_command, disk_paths=(".",),
                 tight_memory: float = 0.15, critical_memory: float = 0.05, max_load: float = 1.5,
                 hot_c: float = 90.0, low_battery: int = 15, min_disk: int = 512 << 20,
                 allow_system_changes: Optional[bool] = None, journal: Optional[str] = None,
                 is_admin: Optional[Callable[[], bool]] = None, clock: Callable[[], float] = time.time,
                 settle: float = 60.0):
        self.probes = {}
        for cls in PROBES:
            p = cls(root, run, paths=disk_paths) if cls is DiskProbe else cls(root, run)
            self.probes[p.kind] = p
        self.tight_memory, self.critical_memory, self.max_load = tight_memory, critical_memory, max_load
        self.hot_c, self.low_battery, self.min_disk = hot_c, low_battery, min_disk
        self.root, self.run = root, run
        if allow_system_changes is None:  # the owner turns it on for this machine only
            allow_system_changes = os.environ.get("GENESIS_ALLOW_HARDWARE_CHANGES", "").strip() == "1"
        self.allow_system_changes = allow_system_changes
        self.journal = journal
        self.is_admin = is_admin or (lambda: hasattr(os, "geteuid") and os.geteuid() == 0)
        self.clock, self.settle = clock, settle
        self.changes = []  # changes still in force, newest last: {"target", "before", "after", "at"}
        self.log = []

    # -------------------------------------------------------------- readings
    def status(self) -> dict:
        out = {"time": time.time()}
        for kind, p in self.probes.items():
            try:
                out[kind] = p.read()
            except Exception as exc:  # a broken driver interface must not stop Genesis
                out[kind] = {"found": False, "why": f"reading failed: {type(exc).__name__}"}
        return out

    def inventory(self) -> dict:
        st = self.status()
        return {kind: {"interface": p.interface, "found": st[kind]["found"],
                       **({} if st[kind]["found"] else {"why": st[kind]["why"]})}
                for kind, p in self.probes.items()}

    def reading(self) -> dict:
        """The flat reading the training guard uses: ``mem_free``, ``mem_total``, ``load``, ``cores``,
        ``disk_free``, plus ``hot`` and ``low_battery`` flags."""
        st = self.status()
        mem, cpu, disk = st["memory"], st["processor"], st["disks"]
        therm, bat = st["temperature"], st["battery"]
        return {"mem_free": mem.get("free") if mem["found"] else None,
                "mem_total": mem.get("total") if mem["found"] else None,
                "load": cpu.get("load") if cpu["found"] else None,
                "cores": cpu.get("cores", 1) if cpu["found"] else (os.cpu_count() or 1),
                "disk_free": disk.get("free") if disk["found"] else None,
                "hot": therm["found"] and therm["max_c"] >= self.hot_c,
                "low_battery": bat["found"] and not bat["charging"] and (bat["percent"] or 100) <= self.low_battery}

    def level(self, r: dict) -> str:
        share = r["mem_free"] / r["mem_total"] if r.get("mem_free") is not None and r.get("mem_total") else None
        if share is not None and share < self.critical_memory:
            return "critical"
        load = r["load"] / r["cores"] if r.get("load") is not None and r.get("cores") else None
        if (share is not None and share < self.tight_memory) or (load is not None and load > self.max_load) \
                or r.get("hot") or r.get("low_battery"):
            return "tight"
        return "ok"

    # -------------------------------------------------------------- advice
    def advise(self, need_bytes: int = 0, want_threads: Optional[int] = None) -> dict:
        """Where and how to run a piece of work that needs ``need_bytes`` of memory."""
        st = self.status()
        r = self.reading()
        lvl = self.level(r)
        cores = r["cores"]
        threads = want_threads or cores
        if lvl == "tight":
            threads = max(1, min(threads, cores // 2 or 1))
        threads = max(1, min(threads, cores))
        free = r["mem_free"]
        fits = free is None or need_bytes <= (1 - self.tight_memory) * free
        gpu = st["graphics cards"]
        from .nn import devices as D
        usable = D.CudaDevice.available() or D.RocmDevice.available()
        device = "cpu+gpu" if gpu["found"] and usable else "cpu"
        why = "the processor and the graphics cards, through their drivers' libraries" if device != "cpu" else \
            ("a graphics card is present but its driver's computing libraries (CUDA or ROCm) are not installed"
             if gpu["found"] else "no graphics card: the processor alone")
        return {"device": device, "threads": threads, "fits": fits, "level": lvl,
                "need_mib": need_bytes >> 20, "free_mib": None if free is None else free >> 20, "why": why}

    # -------------------------------------------------------------- changing settings
    def settings(self) -> dict:
        """Every setting found on this machine: its value now and the limits its hardware reports."""
        return {name: {"value": st.read(), "limits": st.limits(), "kind": st.kind}
                for name, st in discover(self).items()}

    def _journal(self, entry: dict) -> None:
        entry = dict(entry, at=self.clock())
        self.log.append(entry)
        if self.journal:
            with open(self.journal, "a") as fh:
                fh.write(json.dumps(entry) + "\n")

    def set(self, target: str, value, reason: str = "") -> dict:
        if not self.allow_system_changes:
            return {"ok": False, "refused": True,
                    "why": "changing the hardware's settings is off: the machine's owner has to turn it on"}
        if not self.is_admin():
            return {"ok": False, "refused": True, "why": "changing the hardware's settings needs administrator rights"}
        st = discover(self).get(target)
        if st is None:
            return {"ok": False, "refused": True, "why": f"{target!r} is not a setting this machine offers"}
        bad = st.check(value)
        if bad:
            return {"ok": False, "refused": True, "why": bad}
        before = st.read()
        if before == value:
            return {"ok": True, "unchanged": True, "target": target, "value": value}
        try:
            st.write(value)
        except OSError as exc:
            self._journal({"event": "failed", "target": target, "value": value, "why": str(exc)})
            return {"ok": False, "why": f"the system refused: {exc}"}
        if st.read() != value:  # the driver did not take it: put the old value back
            try:
                st.write(before)
            except OSError:
                pass
            self._journal({"event": "not taken", "target": target, "value": value})
            return {"ok": False, "why": "the driver did not keep the new value; the old one is back"}
        self.changes.append({"target": target, "before": before, "after": value, "at": self.clock()})
        self._journal({"event": "set", "target": target, "before": before, "after": value, "reason": reason})
        return {"ok": True, "target": target, "before": before, "after": value}

    def revert(self, why: str = "asked") -> list:
        """Put back every value the agent changed, newest first."""
        done = []
        while self.changes:
            ch = self.changes.pop()
            st = discover(self).get(ch["target"])
            try:
                st.write(ch["before"])
                done.append(ch["target"])
                self._journal({"event": "reverted", "target": ch["target"], "value": ch["before"], "why": why})
            except (OSError, AttributeError) as exc:
                self._journal({"event": "revert failed", "target": ch["target"], "why": str(exc)})
        return done

    def check(self) -> dict:
        """After a change: if the machine has become unstable (critical memory, too hot) while a change made in the
        last ``settle`` seconds is in force, put the old values back."""
        r = self.reading()
        lvl = self.level(r)
        recent = [c for c in self.changes if self.clock() - c["at"] <= self.settle]
        unstable = lvl == "critical" or r.get("hot")
        if unstable and recent:
            return {"level": lvl, "reverted": self.revert("the machine became unstable after a change")}
        return {"level": lvl, "reverted": []}

    def proposals(self, goal: str = "speed") -> list:
        """What Genesis would change for ``goal`` ("speed": go faster, "cool": less heat and power, "save": spare
        memory and battery), each value taken from the limits the hardware reports."""
        out = []
        for name, st in discover(self).items():
            lim, now = st.limits(), st.read()
            if "choices" in lim:
                want = {"speed": ("performance",), "cool": ("powersave", "conservative"),
                        "save": ("powersave", "conservative")}[goal]
                pick = next((c for c in want if c in lim["choices"]), None)
            elif name.endswith("max frequency") or name == "gpu power limit":
                pick = lim["max"] if goal == "speed" else lim["min"] + (lim["max"] - lim["min"]) // 2 \
                    if isinstance(lim["min"], int) else (lim["min"] + lim["max"]) / 2
            elif name.endswith("read-ahead"):
                pick = min(lim["max"], max(now, 1024)) if goal == "speed" else now
            elif name == "swappiness":
                pick = 10 if goal in ("speed", "save") else now
            else:
                pick = None
            if pick is not None and pick != now:
                out.append({"target": name, "from": now, "to": pick})
        return out

    def try_setting(self, target: str, value, measure: Callable[[], float], reason: str = "") -> dict:
        """Change one setting, measure the work again, and keep the change only if the work went faster and the
        machine stayed stable; otherwise put the old value back. ``measure`` returns seconds (lower is better)."""
        before_s = measure()
        r = self.set(target, value, reason)
        if not r.get("ok") or r.get("unchanged"):
            return {**r, "kept": False}
        after_s = measure()
        stable = self.check()["reverted"] == []
        if not stable:
            return {**r, "kept": False, "why": "the machine became unstable", "before_s": before_s}
        if after_s >= before_s:
            self.changes = [c for c in self.changes if c["target"] != target] + \
                [c for c in self.changes if c["target"] == target]
            st = discover(self)[target]
            st.write(r["before"])
            self.changes = [c for c in self.changes if c["target"] != target]
            self._journal({"event": "reverted", "target": target, "value": r["before"],
                           "why": f"no gain ({before_s:.3f} s then {after_s:.3f} s)"})
            return {**r, "kept": False, "before_s": before_s, "after_s": after_s}
        self._journal({"event": "kept", "target": target, "before_s": before_s, "after_s": after_s})
        return {**r, "kept": True, "before_s": before_s, "after_s": after_s}

    def tune(self, goal: str, measure: Callable[[], float]) -> list:
        """Genesis tries each proposal for ``goal`` in turn and keeps what helps."""
        return [self.try_setting(p["target"], p["to"], measure, reason=goal) for p in self.proposals(goal)]

    # -------------------------------------------------------------- where to compute
    def compute_plan(self, mode: str = "auto", gpus=None, bench_n: int = 192):
        """A ``genesis.nn.devices.Plan`` for ``mode``: ``"cpu"``, ``"gpu"`` (cards only, the processor as fallback),
        ``"cpu+gpu"`` (all of them), or ``"auto"`` (every card that works, with the processor, weighted by the
        speed measured here). ``gpus``: the cards to use (default: the real ones whose drivers load). A card whose
        memory is nearly full now is left out. Returns ``(plan, report)``."""
        from .nn import devices as D
        cards = D.find_gpus() if gpus is None else list(gpus)
        st = self.status().get("graphics cards", {})
        busy = {c["name"] for c in st.get("cards", []) if c.get("memory_total_mib") and c.get("memory_used_mib")
                and c["memory_used_mib"] > 0.9 * c["memory_total_mib"]}
        left_out = [c.name for c in cards if c.name in busy]
        cards = [c for c in cards if c.name not in busy]
        report = {"mode": mode, "cards": [c.name for c in cards], "left_out_full": left_out}
        if mode == "cpu" or not cards:
            report["using"] = "processor" + ("" if mode == "cpu" else " (no graphics card Genesis can use)")
            return D.Plan([D.CpuDevice()]), report
        speeds = [_bench(dev, bench_n) for dev in [D.CpuDevice()] + cards]
        weights = [s / speeds[0] for s in speeds]
        if mode == "gpu":
            weights[0] = 0.0
        plan = D.Plan([D.CpuDevice()] + cards, weights)
        report["using"] = plan.describe()
        report["speed_vs_processor"] = [round(w, 2) for w in weights]
        return plan, report

    # -------------------------------------------------------------- commands
    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "inventory":
            reply = {"ok": True, "inventory": self.inventory()}
        elif cmd == "status":
            reply = {"ok": True, "status": self.status()}
        elif cmd == "advise":
            reply = {"ok": True, **self.advise(int(msg.get("need_bytes", 0)), msg.get("threads"))}
        elif cmd == "settings":
            reply = {"ok": True, "settings": self.settings(), "enabled": self.allow_system_changes}
        elif cmd == "set":
            reply = self.set(str(msg.get("target", "?")), msg.get("value"), str(msg.get("reason", "")))
        elif cmd == "proposals":
            reply = {"ok": True, "proposals": self.proposals(str(msg.get("goal", "speed")))}
        elif cmd == "plan":
            _, rep = self.compute_plan(str(msg.get("mode", "auto")))
            reply = {"ok": True, **rep}
        elif cmd == "check":
            reply = {"ok": True, **self.check()}
        elif cmd == "revert":
            reply = {"ok": True, "reverted": self.revert()}
        else:
            reply = {"ok": False, "why": f"unknown command {cmd!r}"}
        self.log.append({"msg": {k: v for k, v in msg.items() if k != "secret"}, "ok": reply["ok"]})
        return reply


def _bench(dev, n: int) -> float:
    """Products per second of an n x n x n product on ``dev`` (0 if it fails)."""
    from array import array
    a = array("d", [0.5] * (n * n))
    try:
        dev.matmul(a, a, n, n, n, False, False, None, False)  # warm up (a card loads its code)
        t0 = time.perf_counter()
        for _ in range(3):
            dev.matmul(a, a, n, n, n, False, False, None, False)
        return 3 / max(1e-9, time.perf_counter() - t0)
    except Exception:
        return 0.0


def add_parser(sub) -> None:
    p = sub.add_parser("agent", help="the resource agent: what hardware Genesis can read, and its state now")
    p.add_argument("action", choices=["inventory", "status", "advise", "settings", "plan"])
    p.add_argument("--mode", default="auto", choices=["auto", "cpu", "gpu", "cpu+gpu"])
    p.add_argument("--need-mib", type=int, default=0, help="memory the work needs (advise)")


def main(args) -> int:
    import json
    agent = ResourceAgent()
    if args.action == "inventory":
        print(json.dumps(agent.inventory(), indent=2))
    elif args.action == "status":
        print(json.dumps(agent.status(), indent=2))
    elif args.action == "plan":
        print(json.dumps(agent.compute_plan(args.mode)[1], indent=2))
    elif args.action == "settings":
        print(json.dumps(agent.settings(), indent=2))
    else:
        print(json.dumps(agent.advise(args.need_mib << 20), indent=2))
    return 0
