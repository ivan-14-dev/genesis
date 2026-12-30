"""Qwen3 (Alibaba Cloud's Qwen team), run on Genesis's own engine: no PyTorch, no other library.

The weights are Qwen's, under the Apache License 2.0 (see ``genesis/external/LICENSES/Qwen3-APACHE-2.0.txt``);
they are not shipped with Genesis but downloaded by the user from Qwen's official page
(``python -m genesis qwen fetch``). This file only reads them and computes with Genesis's C matrix kernels:

- the weights come from ``model.safetensors`` (bfloat16, turned into the doubles Genesis computes with);
- the text is cut into tokens with Qwen's own byte-level BPE (``vocab.json`` and ``merges.txt``);
- the network is Qwen3's: RMSNorm, rotary positions, grouped-query attention with a norm on queries and keys,
  SwiGLU feed-forward layers, a cache of keys and values so each new token costs one pass.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import unicodedata
from array import array
from typing import Optional

from ..nn import backend

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".genesis", "models", "Qwen3-0.6B")
FILES = ("config.json", "generation_config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
         "model.safetensors", "LICENSE")
REPO = "Qwen/Qwen3-0.6B"
SHA256 = {"model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}
SPECIAL = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<think>": 151667,
           "</think>": 151668}


# ------------------------------------------------------------------ weights
_KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_qwen.c")
_lib = {"handle": None, "tried": False}


def _kernels():
    """The bfloat16 product kernels, compiled once by Genesis's native loader (``None`` if no compiler)."""
    if not _lib["tried"]:
        import ctypes
        from .. import native

        def setup(lib):
            lib.qw_gemm_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.qw_gemm_bf16.restype = ctypes.c_int
            lib.qw_row_bf16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            w = array("H", [0x3F80, 0x4000, 0x4040, 0x4080])  # 1, 2, 3, 4
            x = array("d", [1.0, 1.0])
            y = array("d", [0.0, 0.0])
            lib.qw_gemm_bf16(w.buffer_info()[0], x.buffer_info()[0], y.buffer_info()[0], 1, 2, 2, 2)
            if list(y) != [3.0, 7.0]:
                raise RuntimeError("bf16 kernel self-test failed")
            return lib
        flags = ("-O3", "-shared", "-fPIC", "-std=c99", "-march=native", "-pthread")
        _lib["handle"] = native.load(_KERNEL, "gn_qwen", setup, flags)["handle"]
        _lib["tried"] = True
    return _lib["handle"]


def _bf16_to_doubles(raw: bytes) -> array:
    wide = bytearray(len(raw) * 2)  # bfloat16 is the top half of a float32: put two zero bytes under each value
    wide[2::4] = raw[0::2]
    wide[3::4] = raw[1::2]
    return array("d", array("f", bytes(wide)))


def load_weights(path: str, keep_bf16: bool = False) -> dict:
    """``{name: (array('d'), shape)}`` from a safetensors file of bfloat16 tensors (``array('H')`` of the raw
    bfloat16 values with ``keep_bf16``)."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > 100 << 20:
            raise ValueError("safetensors header too large")
        header = json.loads(fh.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["dtype"] != "BF16":
                raise ValueError(f"{name}: dtype {info['dtype']} not supported")
            a, b = info["data_offsets"]
            fh.seek(base + a)
            raw = fh.read(b - a)
            if keep_bf16 and len(info["shape"]) == 2:
                h = array("H")
                h.frombytes(raw)
                out[name] = (h, tuple(info["shape"]))
            else:
                out[name] = (_bf16_to_doubles(raw), tuple(info["shape"]))
    return out


# ------------------------------------------------------------------ tokens
def _bytes_to_unicode() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_L = r"[^\W\d_]"      # a letter (Python's re has no \p{L})
_N = r"\d"
PRETOKEN = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?" + _L + r"+|[^\r\n" + r"\W\d_]?" + _L + r"+|" + _N +
                      r"| ?[^\s\w]+[\r\n]*| ?_+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tokenizer:
    def __init__(self, folder: str):
        with open(os.path.join(folder, "vocab.json"), encoding="utf-8") as fh:
            self.vocab = json.load(fh)
        with open(os.path.join(folder, "merges.txt"), encoding="utf-8") as fh:
            lines = [ln.rstrip("\n") for ln in fh if ln.strip() and not ln.startswith("#version")]
        self.ranks = {tuple(ln.split(" ")): i for i, ln in enumerate(lines)}
        self.inv = {v: k for k, v in self.vocab.items()}
        for k, v in SPECIAL.items():
            self.inv[v] = k
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache = {}

    def _bpe(self, word: str) -> list:
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        self.cache[word] = parts
        return parts

    def encode(self, text: str) -> list:
        ids = []
        pattern = "(" + "|".join(re.escape(s) for s in SPECIAL) + ")"
        for chunk in re.split(pattern, unicodedata.normalize("NFC", text)):
            if not chunk:
                continue
            if chunk in SPECIAL:
                ids.append(SPECIAL[chunk])
                continue
            for piece in PRETOKEN.findall(chunk):
                word = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                ids += [self.vocab[p] for p in self._bpe(word)]
        return ids

    def decode(self, ids) -> str:
        text = "".join(self.inv.get(i, "") for i in ids)
        out = bytearray()
        for ch in text:
            if ch in self.u2b:
                out.append(self.u2b[ch])
            else:
                out += ch.encode("utf-8")
        return out.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ the network
def _rms(x: array, w: array, eps: float, n: int) -> array:
    out = array("d", bytes(8 * len(x)))
    for s in range(0, len(x), n):
        seg = x[s:s + n]
        inv = 1.0 / math.sqrt(sum(v * v for v in seg) / n + eps)
        out[s:s + n] = array("d", [v * inv * g for v, g in zip(seg, w)])
    return out


class Qwen3:
    def __init__(self, folder: str = DEFAULT_DIR):
        with open(os.path.join(folder, "config.json")) as fh:
            c = json.load(fh)
        self.c = c
        self.D, self.L, self.H, self.KV = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], \
            c["num_key_value_heads"]
        self.hd, self.F, self.V, self.eps = c["head_dim"], c["intermediate_size"], c["vocab_size"], c["rms_norm_eps"]
        self.k = _kernels()
        self.threads = backend.set_threads(None)
        w = load_weights(os.path.join(folder, "model.safetensors"), keep_bf16=self.k is not None)
        self.w = {k: v[0] for k, v in w.items()}
        if "lm_head.weight" not in self.w or c.get("tie_word_embeddings"):
            self.w["lm_head.weight"] = self.w["model.embed_tokens.weight"]
        half = self.hd // 2
        self.inv_freq = [c["rope_theta"] ** (-2 * i / self.hd) for i in range(half)]
        self.tok = Tokenizer(folder)
        self.reset()

    def reset(self) -> None:
        self.k_cache = [array("d") for _ in range(self.L)]
        self.v_cache = [array("d") for _ in range(self.L)]
        self.pos = 0

    def _lin(self, x: array, name: str, T: int, n_in: int, n_out: int) -> array:
        w = self.w[name]
        if self.k is not None and w.typecode == "H":
            y = array("d", bytes(8 * T * n_out))
            self.k.qw_gemm_bf16(w.buffer_info()[0], x.buffer_info()[0], y.buffer_info()[0], T, n_in, n_out,
                                self.threads)
            return y
        return backend.matmul(x, w, T, n_in, n_out, trans_b=True)

    def _rope(self, x: array, T: int, heads: int, start: int) -> None:
        hd, half = self.hd, self.hd // 2
        for t in range(T):
            p = start + t
            cs = [(math.cos(p * f), math.sin(p * f)) for f in self.inv_freq]
            for h in range(heads):
                b = (t * heads + h) * hd
                for i, (c, s) in enumerate(cs):
                    a1, a2 = x[b + i], x[b + i + half]
                    x[b + i] = a1 * c - a2 * s
                    x[b + i + half] = a2 * c + a1 * s

    def forward(self, ids: list) -> array:
        """Feed ``ids`` after what is already in the cache; returns the logits of the last one."""
        T, D, H, KV, hd = len(ids), self.D, self.H, self.KV, self.hd
        E = self.w["model.embed_tokens.weight"]
        x = array("d")
        for i in ids:
            if E.typecode == "H":
                row = array("d", bytes(8 * D))
                self.k.qw_row_bf16(E.buffer_info()[0], i, D, row.buffer_info()[0])
                x.extend(row)
            else:
                x.extend(E[i * D:(i + 1) * D])
        start = self.pos
        group = H // KV
        scale = 1.0 / math.sqrt(hd)
        for l in range(self.L):
            p = f"model.layers.{l}."
            h = _rms(x, self.w[p + "input_layernorm.weight"], self.eps, D)
            q = self._lin(h, p + "self_attn.q_proj.weight", T, D, H * hd)
            k = self._lin(h, p + "self_attn.k_proj.weight", T, D, KV * hd)
            v = self._lin(h, p + "self_attn.v_proj.weight", T, D, KV * hd)
            q = _rms(q, self.w[p + "self_attn.q_norm.weight"], self.eps, hd)
            k = _rms(k, self.w[p + "self_attn.k_norm.weight"], self.eps, hd)
            self._rope(q, T, H, start)
            self._rope(k, T, KV, start)
            self.k_cache[l].extend(k)
            self.v_cache[l].extend(v)
            S = start + T
            kc, vc = self.k_cache[l], self.v_cache[l]
            att = array("d", bytes(8 * T * H * hd))
            for g in range(KV):
                Kg = array("d")
                Vg = array("d")
                for s in range(S):
                    o = (s * KV + g) * hd
                    Kg.extend(kc[o:o + hd])
                    Vg.extend(vc[o:o + hd])
                for hh in range(group):
                    head = g * group + hh
                    Q = array("d")
                    for t in range(T):
                        o = (t * H + head) * hd
                        Q.extend(q[o:o + hd])
                    sc = backend.matmul(Q, Kg, T, hd, S, trans_b=True)
                    for t in range(T):  # causal softmax over the positions up to this token
                        lim = start + t + 1
                        row = sc[t * S:t * S + lim]
                        m = max(row)
                        e = [math.exp((r - m) * scale) for r in row]
                        z = sum(e)
                        sc[t * S:(t + 1) * S] = array("d", [v / z for v in e] + [0.0] * (S - lim))
                    out = backend.matmul(sc, Vg, T, S, hd)
                    for t in range(T):
                        o = (t * H + head) * hd
                        att[o:o + hd] = out[t * hd:(t + 1) * hd]
            o = self._lin(att, p + "self_attn.o_proj.weight", T, H * hd, D)
            x = backend.ops().add(x, o)
            h = _rms(x, self.w[p + "post_attention_layernorm.weight"], self.eps, D)
            gte = self._lin(h, p + "mlp.gate_proj.weight", T, D, self.F)
            up = self._lin(h, p + "mlp.up_proj.weight", T, D, self.F)
            act = array("d", [g / (1.0 + math.exp(-g)) * u if g > -50 else 0.0 for g, u in zip(gte, up)])
            x = backend.ops().add(x, self._lin(act, p + "mlp.down_proj.weight", T, self.F, D))
        self.pos = start + T
        last = _rms(x[(T - 1) * D:], self.w["model.norm.weight"], self.eps, D)
        return self._lin(last, "lm_head.weight", 1, D, self.V)

    def generate(self, prompt: str, max_new: int = 256, stop=(151645, 151643), on_token=None) -> str:
        """Greedy continuation of ``prompt`` (the most likely token each time), until a stop token."""
        self.reset()
        logits = self.forward(self.tok.encode(prompt))
        out = []
        for _ in range(max_new):
            nxt = max(range(len(logits)), key=logits.__getitem__)
            if nxt in stop:
                break
            out.append(nxt)
            if on_token:
                on_token(nxt)
            logits = self.forward([nxt])
        return self.tok.decode(out)

    def chat(self, user: str, max_new: int = 256, think: bool = False, system: Optional[str] = None) -> str:
        msgs = (f"<|im_start|>system\n{system}<|im_end|>\n" if system else "") + \
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        if not think:
            msgs += "<think>\n\n</think>\n\n"
        return self.generate(msgs, max_new)


# ------------------------------------------------------------------ Qwen with Genesis's exact arithmetic
_CALC = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*([+\-*/×x÷])\s*(-?\d[\d,]*(?:\.\d+)?)\s*=\s*$")


def _exact(a: str, op: str, b: str) -> Optional[str]:
    from fractions import Fraction
    try:
        x, y = Fraction(a.replace(",", "")), Fraction(b.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    if op in "+":
        v = x + y
    elif op == "-":
        v = x - y
    elif op in "*×x":
        v = x * y
    else:
        if y == 0:
            return None
        v = x / y
    if v.denominator == 1:
        return str(v.numerator)
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


def generate_with_calculator(model: Qwen3, prompt: str, max_new: int = 256, stop=(151645, 151643)) -> dict:
    """Greedy generation where Genesis does the arithmetic: each time Qwen writes ``a op b =``, Genesis computes
    the exact result and writes it in Qwen's place, then Qwen goes on from there. Returns the text and the
    calculations Genesis made."""
    model.reset()
    logits = model.forward(model.tok.encode(prompt))
    out, calcs, text = [], [], ""
    while len(out) < max_new:
        nxt = max(range(len(logits)), key=logits.__getitem__)
        if nxt in stop:
            break
        out.append(nxt)
        text = model.tok.decode(out)
        m = _CALC.search(text[-60:])
        if m and text.endswith("="):
            val = _exact(*m.groups())
            if val is not None:
                forced = model.tok.encode(" " + val)
                calcs.append(f"{m.group(1)} {m.group(2)} {m.group(3)} = {val}")
                model.forward([nxt])
                out += forced
                logits = model.forward(forced)
                continue
        logits = model.forward([nxt])
    return {"text": model.tok.decode(out), "calculations": calcs, "tokens": len(out)}


# ------------------------------------------------------------------ command line: python -m genesis qwen ...
def fetch(folder: str = DEFAULT_DIR, revision: str = "main") -> dict:
    """Download Qwen3-0.6B's files from Qwen's official page into ``folder`` and check the weights' fingerprint."""
    import hashlib
    import urllib.request
    os.makedirs(folder, exist_ok=True)
    done = {}
    for name in FILES:
        dest = os.path.join(folder, name)
        if not os.path.exists(dest):
            url = f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
            tmp = dest + ".part"
            with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
        if name in SHA256:
            h = hashlib.sha256()
            with open(dest, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != SHA256[name]:
                os.remove(dest)
                raise ValueError(f"{name}: fingerprint does not match Qwen's, file removed")
        done[name] = os.path.getsize(dest)
    return done


def add_parser(sub) -> None:
    q = sub.add_parser("qwen", help="Qwen3-0.6B (Apache 2.0) run on Genesis's own engine")
    qs = q.add_subparsers(dest="qwen_cmd", required=True)
    f = qs.add_parser("fetch", help="download Qwen3-0.6B from its official page")
    f.add_argument("--dir", default=DEFAULT_DIR)
    a = qs.add_parser("ask", help="ask Qwen a question")
    a.add_argument("question")
    a.add_argument("--dir", default=DEFAULT_DIR)
    a.add_argument("--max-new", type=int, default=256)
    a.add_argument("--calculator", action="store_true", help="let Genesis do the arithmetic Qwen writes")


def main(args) -> int:
    if args.qwen_cmd == "fetch":
        for name, size in fetch(args.dir).items():
            print(f"{name}: {size} bytes")
        print("Qwen3 is under the Apache License 2.0: see genesis/external/LICENSES/Qwen3-APACHE-2.0.txt")
        return 0
    if not os.path.exists(os.path.join(args.dir, "model.safetensors")):
        print("Qwen's weights are missing: run  python -m genesis qwen fetch")
        return 1
    model = Qwen3(args.dir)
    if args.calculator:
        msg = ("<|im_start|>user\n" + args.question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = generate_with_calculator(model, msg, args.max_new)
        print(r["text"])
        for c in r["calculations"]:
            print("  Genesis:", c)
    else:
        print(model.chat(args.question, args.max_new))
    return 0
