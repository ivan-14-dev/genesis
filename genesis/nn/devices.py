"""Where Genesis computes: the processor, graphics cards, or both at once.

A ``Device`` multiplies matrices (the bulk of the work of Genesis's networks). ``Plan`` spreads each large product
over several devices (the processor and one or more graphics cards), in proportion to how fast each one is, and
falls back to the processor by itself when a card is missing, full or fails. ``use(plan)`` makes Genesis's neural
engine compute through a plan; ``use(None)`` goes back to the processor alone.

Devices:

- ``CpuDevice``: Genesis's own C kernels (or its pure Python kernels).
- ``CudaDevice``: an NVIDIA card through the CUDA driver's libraries (``libcudart``, ``libcublas``), loaded with
  ``ctypes`` only when present.
- ``RocmDevice``: an AMD card through ROCm's libraries (``libamdhip64``, ``librocblas``), the same way.
- ``SimulatedGpu``: a card simulated on the processor, with a memory size, a speed and failures that tests choose.

Results: a product is split by rows of the output, so each number of the result comes from one device, which adds
its terms in its own order. On the processor and on a simulated card the result is bit-identical whatever the
split. A real graphics card adds the same terms in another order: its results agree with the processor's to the
last digits (about 1e-15 relative), not bit for bit.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import threading
import time
from array import array
from typing import Optional

from . import backend


class DeviceFull(MemoryError):
    """The device has no room for this product."""


class Device:
    kind = "cpu"
    name = "?"
    memory_bytes: Optional[int] = None

    def matmul(self, a, b, m, k, n, ta, tb, out, acc):
        raise NotImplementedError

    def close(self) -> None:
        pass


class CpuDevice(Device):
    kind, name = "cpu", "processor"

    def __init__(self, kernels=None):
        self.k = kernels

    def matmul(self, a, b, m, k, n, ta, tb, out, acc):
        k_ = self.k or backend._cpu_ops()
        return k_.matmul(a, b, m, k, n, ta, tb, out, acc)


class SimulatedGpu(Device):
    """A graphics card simulated on the processor: ``memory_bytes`` of memory, ``speed`` times the processor's
    throughput (only reported, for the plan's weights), and ``fail_after`` products before it starts failing."""

    kind = "gpu"

    def __init__(self, name: str = "simulated card", memory_bytes: int = 1 << 30, speed: float = 4.0,
                 fail_after: Optional[int] = None):
        self.name, self.memory_bytes, self.speed, self.fail_after = name, memory_bytes, speed, fail_after
        self.calls = 0

    def matmul(self, a, b, m, k, n, ta, tb, out, acc):
        need = 8 * (m * k + k * n + m * n)
        if need > self.memory_bytes:
            raise DeviceFull(f"{self.name}: needs {need >> 20} MiB, has {self.memory_bytes >> 20} MiB")
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError(f"{self.name}: device error")
        return backend._cpu_ops().matmul(a, b, m, k, n, ta, tb, out, acc)


class _BlasGpu(Device):
    """Shared code of the CUDA and ROCm devices: copy A and B to the card, ``dgemm``, copy C back."""

    kind = "gpu"
    rt_names: tuple = ()
    blas_names: tuple = ()

    def __init__(self, index: int = 0):
        self.index = index
        self.rt = _load(self.rt_names)
        self.blas = _load(self.blas_names)
        if self.rt is None or self.blas is None:
            raise OSError(f"{type(self).__name__}: driver libraries not found")
        self._init()

    @staticmethod
    def available() -> bool:
        raise NotImplementedError

    def _check(self, code, what):
        if code != 0:
            raise RuntimeError(f"{self.name}: {what} failed ({code})")

    def matmul(self, a, b, m, k, n, ta, tb, out, acc):
        if out is None:
            out, acc = array("d", bytes(8 * m * n)), False
        if m == 0 or n == 0:
            return out
        sizes = (8 * m * k, 8 * k * n, 8 * m * n)
        if self.memory_bytes and sum(sizes) > self.memory_bytes:
            raise DeviceFull(f"{self.name}: needs {sum(sizes) >> 20} MiB")
        ptrs = [ctypes.c_void_p() for _ in range(3)]
        try:
            for p, s in zip(ptrs, sizes):
                self._check(self._malloc(ctypes.byref(p), s), "allocation")
            for p, buf, s in zip(ptrs, (a, b, out), sizes):
                if buf is out and not acc:
                    continue
                self._check(self._copy(p, buf.buffer_info()[0], s, 1), "copy to card")
            # Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T: swap the operands.
            lda = m if ta else k
            ldb = k if tb else n
            self._gemm(tb, ta, n, m, k, ptrs[1], ldb, ptrs[0], lda, 1.0 if acc else 0.0, ptrs[2], n)
            self._check(self._copy(out.buffer_info()[0], ptrs[2], sizes[2], 2), "copy from card")
        finally:
            for p in ptrs:
                if p.value:
                    self._free(p)
        return out


class CudaDevice(_BlasGpu):
    rt_names = ("cudart",)
    blas_names = ("cublas",)

    @staticmethod
    def available() -> bool:
        return _find(CudaDevice.rt_names) is not None and _find(CudaDevice.blas_names) is not None

    def _init(self):
        rt, blas = self.rt, self.blas
        self._check(rt.cudaSetDevice(self.index), "select card")
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            self.memory_bytes = int(free.value * 0.8)
        self.name = f"NVIDIA card {self.index}"
        self.handle = ctypes.c_void_p()
        self._check(blas.cublasCreate_v2(ctypes.byref(self.handle)), "cuBLAS start")
        self._malloc = lambda p, s: rt.cudaMalloc(p, ctypes.c_size_t(s))
        self._free = lambda p: rt.cudaFree(p)
        self._copy = lambda dst, src, s, kind: rt.cudaMemcpy(ctypes.c_void_p(dst) if isinstance(dst, int) else dst,
                                                            ctypes.c_void_p(src) if isinstance(src, int) else src,
                                                            ctypes.c_size_t(s), kind)
        dgemm = blas.cublasDgemm_v2

        def gemm(tA, tB, M, N, K, A, lda, B, ldb, beta, C, ldc):
            alpha, beta_ = ctypes.c_double(1.0), ctypes.c_double(beta)
            self._check(dgemm(self.handle, int(tA), int(tB), M, N, K, ctypes.byref(alpha), A, lda, B, ldb,
                              ctypes.byref(beta_), C, ldc), "dgemm")
        self._gemm = gemm

    def close(self):
        if getattr(self, "handle", None):
            self.blas.cublasDestroy_v2(self.handle)
            self.handle = None


class RocmDevice(_BlasGpu):
    rt_names = ("amdhip64",)
    blas_names = ("rocblas",)

    @staticmethod
    def available() -> bool:
        return _find(RocmDevice.rt_names) is not None and _find(RocmDevice.blas_names) is not None

    def _init(self):
        rt, blas = self.rt, self.blas
        self._check(rt.hipSetDevice(self.index), "select card")
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if rt.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            self.memory_bytes = int(free.value * 0.8)
        self.name = f"AMD card {self.index}"
        self.handle = ctypes.c_void_p()
        self._check(blas.rocblas_create_handle(ctypes.byref(self.handle)), "rocBLAS start")
        self._malloc = lambda p, s: rt.hipMalloc(p, ctypes.c_size_t(s))
        self._free = lambda p: rt.hipFree(p)
        self._copy = lambda dst, src, s, kind: rt.hipMemcpy(ctypes.c_void_p(dst) if isinstance(dst, int) else dst,
                                                           ctypes.c_void_p(src) if isinstance(src, int) else src,
                                                           ctypes.c_size_t(s), kind)
        dgemm = blas.rocblas_dgemm

        def gemm(tA, tB, M, N, K, A, lda, B, ldb, beta, C, ldc):
            alpha, beta_ = ctypes.c_double(1.0), ctypes.c_double(beta)
            op = {False: 111, True: 112}  # rocblas_operation_none / _transpose
            self._check(dgemm(self.handle, op[bool(tA)], op[bool(tB)], M, N, K, ctypes.byref(alpha), A, lda, B,
                              ldb, ctypes.byref(beta_), C, ldc), "dgemm")
        self._gemm = gemm

    def close(self):
        if getattr(self, "handle", None):
            self.blas.rocblas_destroy_handle(self.handle)
            self.handle = None


def _find(names):
    for n in names:
        path = ctypes.util.find_library(n)
        if path:
            return path
    return None


def _load(names):
    path = _find(names)
    if not path:
        return None
    try:
        return ctypes.CDLL(path)
    except OSError:
        return None


def _rows(buf, start, stop, k, m, transposed):
    """Rows ``start:stop`` of op(A), as a contiguous (stop - start) x k buffer, and whether it is transposed."""
    if not transposed:
        return buf[start * k:stop * k], False
    out = array("d")
    for r in range(k):  # A is stored k x m: keep the columns start:stop of each row, still transposed
        out.extend(buf[r * m + start:r * m + stop])
    return out, True


class Plan:
    """Spreads matrix products over ``devices`` (the processor first). ``weights``: share of the rows each device
    takes (by default its relative speed). Products smaller than ``min_flops`` stay on the processor, where moving
    data to a card would cost more than it saves. A device that fails or is full gets its rows recomputed on the
    processor and is set aside for ``cooldown`` seconds."""

    def __init__(self, devices, weights=None, min_flops: int = 2_000_000, cooldown: float = 30.0):
        self.devices = list(devices) or [CpuDevice()]
        if self.devices[0].kind != "cpu":
            self.devices.insert(0, CpuDevice())
        self.weights = list(weights) if weights else [getattr(d, "speed", 1.0) for d in self.devices]
        self.min_flops, self.cooldown = min_flops, cooldown
        self.benched = {}
        self.events = []
        self.stats = {d.name: 0 for d in self.devices}

    def describe(self) -> str:
        parts = [f"{d.name} ({w:.2g})" for d, w in zip(self.devices, self.weights)]
        return " + ".join(parts) if len(parts) > 1 else parts[0]

    def _active(self):
        now = time.monotonic()
        return [(d, w) for d, w in zip(self.devices, self.weights)
                if d.kind == "cpu" or self.benched.get(d.name, 0) <= now]

    def matmul(self, a, b, m, k, n, ta=False, tb=False, out=None, acc=False):
        if out is None:
            out, acc = array("d", bytes(8 * m * n)), False
        active = self._active()
        if len(active) == 1 or 2 * m * k * n < self.min_flops or m < len(active):
            self.stats[self.devices[0].name] += 1
            return self.devices[0].matmul(a, b, m, k, n, ta, tb, out, acc)
        total = sum(w for _, w in active)
        bounds, start = [], 0
        for i, (d, w) in enumerate(active):
            stop = m if i == len(active) - 1 else min(m, start + round(m * w / total))
            if stop > start:
                bounds.append((d, start, stop))
            start = stop
        results, errors = {}, {}

        def run(d, s, e):
            rows, t = _rows(a, s, e, k, m, ta)
            part = out[s * n:e * n] if acc else None
            try:
                results[(s, e)] = d.matmul(rows, b, e - s, k, n, t if ta else False, tb, part, acc)
            except Exception as exc:  # the card is full or failed: the processor takes its rows back
                errors[(s, e)] = (d, exc)

        threads = [threading.Thread(target=run, args=job) for job in bounds[1:]]
        for t in threads:
            t.start()
        run(*bounds[0])
        for t in threads:
            t.join()
        for (s, e), (d, exc) in errors.items():
            self.benched[d.name] = time.monotonic() + self.cooldown
            self.events.append({"device": d.name, "error": type(exc).__name__, "detail": str(exc)[:120],
                                "rows": e - s})
            rows, t = _rows(a, s, e, k, m, ta)
            part = out[s * n:e * n] if acc else None
            results[(s, e)] = self.devices[0].matmul(rows, b, e - s, k, n, t if ta else False, tb, part, acc)
        for d, s, e in bounds:
            out[s * n:e * n] = results[(s, e)]
            self.stats[d.name if (s, e) not in errors else self.devices[0].name] += 1
        return out


def use(plan: Optional[Plan]) -> None:
    """Make Genesis's neural engine compute through ``plan`` (``None``: the processor alone)."""
    backend._set_matmul(plan.matmul if plan is not None else None)


def find_gpus() -> list:
    """The real graphics cards whose driver libraries load on this machine (``[]`` if none)."""
    found = []
    for cls in (CudaDevice, RocmDevice):
        if not cls.available():
            continue
        for i in range(16):
            try:
                found.append(cls(i))
            except (OSError, RuntimeError):
                break
    return found
