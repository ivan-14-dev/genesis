"""What the machine offers, and how GENESIS uses it: from a small IoT board to a server.

``detect()`` reads, with the standard library only, the processor cores GENESIS may use, the vector
instructions its C kernels picked (scalar, 2-wide, AVX, AVX-512), the memory, and whether an NVIDIA graphics card
is present. ``profile()`` names the class of machine; ``apply()`` sets what GENESIS itself controls: the threads
of its neural kernels and the workers of the benchmark runner.

A graphics card is used when its driver's computing libraries (CUDA or ROCm) load: the resource agent then spreads
matrix products over the processor and the cards (``genesis.nn.devices``, ``python -m genesis agent plan``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

PROFILES = {
    "device": "2 cores or fewer, or less than 2 GB of memory: one thread, smallest budgets (IoT boards)",
    "desktop": "a usual computer: threads up to the number of cores",
    "server": "8 cores or more and 16 GB of memory or more: up to 8 threads for the kernels, parallel benchmarks",
}


def _cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))  # the cores this process may run on (containers, taskset)
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _memory() -> Optional[int]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _usable(info: dict) -> dict:
    from .nn import devices
    ok = devices.CudaDevice.available() or devices.RocmDevice.available()
    info["used"] = ok
    if not ok:
        info["why"] = "its driver's computing libraries (CUDA cuBLAS or ROCm rocBLAS) are not installed"
    return info


def _gpu() -> dict:
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=5)
            names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
            if out.returncode == 0 and names:
                return _usable({"present": True, "devices": names})
        except (OSError, subprocess.SubprocessError):
            pass
    if os.path.isdir("/proc/driver/nvidia/gpus") and os.listdir("/proc/driver/nvidia/gpus"):
        return _usable({"present": True, "devices": ["NVIDIA (driver present)"]})
    return {"present": False, "devices": [], "used": False}


def detect() -> dict:
    from .nn import backend
    info = backend.backend_info()
    mem = _memory()
    return {"cores": _cores(), "cpu_count": os.cpu_count(), "memory_bytes": mem,
            "memory_gb": round(mem / 2 ** 30, 1) if mem else None,
            "kernels": {"backend": info.get("name"), "simd": info.get("simd"), "threads": info.get("threads")},
            "gpu": _gpu()}


def profile(hw: Optional[dict] = None) -> str:
    hw = hw or detect()
    cores, mem = hw["cores"], hw.get("memory_gb") or 0
    if cores <= 2 or (mem and mem < 2):
        return "device"
    if cores >= 8 and mem >= 16:
        return "server"
    return "desktop"


def plan(hw: Optional[dict] = None) -> dict:
    """What GENESIS will use on this machine: kernel threads and benchmark workers."""
    hw = hw or detect()
    prof = profile(hw)
    threads = 1 if prof == "device" else min(hw["cores"], 8)
    workers = 1 if prof == "device" else max(1, hw["cores"] - 1)
    return {"profile": prof, "threads": threads, "benchmark_workers": workers}


def apply(hw: Optional[dict] = None) -> dict:
    """Use what ``plan`` says, unless ``GENESIS_NN_THREADS`` already fixes the thread count. Results stay
    bit-identical whatever the thread count; only the speed changes."""
    from .nn import backend
    hw = hw or detect()
    p = plan(hw)
    if not os.environ.get("GENESIS_NN_THREADS", "").strip().isdigit():
        p["threads"] = backend.set_threads(p["threads"])
    else:
        p["threads"] = backend.backend_info().get("threads")
    return {**hw, "plan": p}


def describe(report: dict) -> str:
    k, p = report["kernels"], report["plan"]
    gpu = report["gpu"]
    lines = [f"profile: {p['profile']} ({PROFILES[p['profile']]})",
             f"cores: {report['cores']} usable (of {report['cpu_count']}), memory: {report['memory_gb']} GB",
             f"kernels: {k['backend']} backend, vector instructions {k['simd']}, {p['threads']} thread(s)",
             f"benchmark workers: {p['benchmark_workers']}"]
    if gpu["present"]:
        lines.append(f"graphics card: {', '.join(gpu['devices'])} (not used: {gpu['why']})")
    else:
        lines.append("graphics card: none found")
    return "\n".join(lines)
