"""Genesis's resource agent: one agent, controlled by Genesis, that talks to the machine's hardware through its
drivers and keeps Genesis from making the machine crash or freeze.

Genesis sends it messages (``agent.handle({"cmd": ...})``) and it answers with what it read and what it did:

- ``inventory``: every kind of hardware it knows how to read, what it found, and what is missing and why;
- ``status``: one reading of all of them (memory, processor, disks, graphics cards, temperature, battery);
- ``advise``: for a piece of work Genesis is about to run (the memory it needs), where to run it (processor or
  graphics card), how many threads, and whether it fits now;
- ``watch``: adjusts Genesis's own training (batch, threads, pause, restart point, layers given back) from one
  reading, as ``genesis.nn.guard.Guard`` does; the guard reads the machine through this agent;
- ``set``: a change to the system or a driver (a governor, a fan, a clock, a power limit). Always refused unless
  the agent was created with ``allow_system_changes=True`` by a person; even then it only records the request,
  because Genesis has no code that writes to drivers.

Each kind of hardware has its own probe, which goes through the interfaces the operating system and the drivers
offer: ``/proc`` and ``/sys`` on Linux, ``os`` and ``shutil`` everywhere, ``nvidia-smi`` (NVIDIA driver),
``rocm-smi`` (AMD ROCm driver) and ``smartctl`` (disk health, SMART). A probe whose interface is missing says so
instead of guessing. Every probe takes the root of the file system and the command runner as arguments, so the
agent can be tested on simulated hardware.
"""

from __future__ import annotations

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
                "usable_by_genesis": False,
                "why_not_used": "Genesis's neural engine computes on the processor; it has no GPU backend yet"}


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


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


PROBES = (MemoryProbe, CpuProbe, DiskProbe, GpuProbe, ThermalProbe, BatteryProbe)


class ResourceAgent:
    """The agent. ``root`` and ``run`` let tests give it simulated hardware.

    Limits it keeps for Genesis's own use: ``tight_memory`` / ``critical_memory`` (shares of memory), ``max_load``
    (load per core), ``hot_c`` (degrees above which the processor counts as too hot), ``low_battery`` (percent,
    when not charging), ``min_disk`` (bytes free)."""

    def __init__(self, root: str = "/", run: Callable[[list], Optional[str]] = _run_command, disk_paths=(".",),
                 tight_memory: float = 0.15, critical_memory: float = 0.05, max_load: float = 1.5,
                 hot_c: float = 90.0, low_battery: int = 15, min_disk: int = 512 << 20,
                 allow_system_changes: bool = False):
        self.probes = {}
        for cls in PROBES:
            p = cls(root, run, paths=disk_paths) if cls is DiskProbe else cls(root, run)
            self.probes[p.kind] = p
        self.tight_memory, self.critical_memory, self.max_load = tight_memory, critical_memory, max_load
        self.hot_c, self.low_battery, self.min_disk = hot_c, low_battery, min_disk
        self.allow_system_changes = allow_system_changes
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
        device = "cpu"
        why = "Genesis's neural engine computes on the processor"
        if gpu["found"]:
            why = gpu["why_not_used"]
        return {"device": device, "threads": threads, "fits": fits, "level": lvl,
                "need_mib": need_bytes >> 20, "free_mib": None if free is None else free >> 20, "why": why}

    # -------------------------------------------------------------- commands
    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "inventory":
            reply = {"ok": True, "inventory": self.inventory()}
        elif cmd == "status":
            reply = {"ok": True, "status": self.status()}
        elif cmd == "advise":
            reply = {"ok": True, **self.advise(int(msg.get("need_bytes", 0)), msg.get("threads"))}
        elif cmd == "set":
            target = str(msg.get("target", "?"))
            if not self.allow_system_changes:
                reply = {"ok": False, "refused": True,
                         "why": f"changing {target} is a change to the system or a driver: it needs a person's "
                                "explicit agreement, and the agent only manages Genesis's own use"}
            else:
                reply = {"ok": False, "refused": True, "recorded": True,
                         "why": "agreement recorded, but Genesis has no code that writes to drivers"}
        else:
            reply = {"ok": False, "why": f"unknown command {cmd!r}"}
        self.log.append({"msg": {k: v for k, v in msg.items() if k != "secret"}, "ok": reply["ok"]})
        return reply


def add_parser(sub) -> None:
    p = sub.add_parser("agent", help="the resource agent: what hardware Genesis can read, and its state now")
    p.add_argument("action", choices=["inventory", "status", "advise"])
    p.add_argument("--need-mib", type=int, default=0, help="memory the work needs (advise)")


def main(args) -> int:
    import json
    agent = ResourceAgent()
    if args.action == "inventory":
        print(json.dumps(agent.inventory(), indent=2))
    elif args.action == "status":
        print(json.dumps(agent.status(), indent=2))
    else:
        print(json.dumps(agent.advise(args.need_mib << 20), indent=2))
    return 0
