"""Compare disk-only signed int8 quantization and native FP64 in fresh Linux processes."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from genesis.nn.models import TinyGPT
from tools.common_benchmark import ROOT, evaluate, read_cases, write_report
from tools.common_transfer import SUCCESS, predictor


MODEL = ROOT / "reasoned"


def encode_tensor(values):
    scale = max(map(abs, values)) / 127 or 1.0
    return struct.pack("<d", scale) + array("b", (round(x / scale) for x in values)).tobytes()


def unpack(stream, model):
    for tensor in model.parameters():
        scale_bytes = stream.read(8)
        raw = stream.read(len(tensor.data))
        if len(scale_bytes) != 8 or len(raw) != len(tensor.data):
            raise ValueError("truncated quantized weights")
        scale, = struct.unpack("<d", scale_bytes)
        if not math.isfinite(scale) or scale <= 0 or scale > sys.float_info.max / 128:
            raise ValueError("invalid tensor scale")
        tensor.data[:] = array("d", (n * scale for n in array("b", raw)))
    if stream.read(1):
        raise ValueError("trailing quantized data")


def rss_now():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("Linux VmRSS missing")


def worker(action, path):
    cap = limit_training_memory()
    import resource
    manifest = json.loads((MODEL / "instruction.json").read_text())
    header = b"GCQ1" + bytes.fromhex(manifest["weights_sha256"])
    if action == "pack":
        model, _ = lm.load(MODEL)
        with path.open("xb") as out:
            out.write(header)
            for tensor in model.parameters():
                out.write(encode_tensor(tensor.data))
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if action == "int8":
        codec = lm.read_codec(manifest["tokenizer"], manifest["frequent"], manifest["addresses"])
        model = TinyGPT(**lm.config(codec.tok.vocab_size))
        with path.open("rb") as stream:
            if stream.read(len(header)) != header:
                raise ValueError("wrong quantized parent")
            unpack(stream, model)
    else:
        model, codec = lm.load(MODEL)
    resident = rss_now()
    scored = evaluate(read_cases(), predictor(model, codec))
    return {"by_family": scored["by_family"], "records": scored["records"], "rss_loaded_kib": resident,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "as_limit_bytes": cap, "runtime_parameter_bytes": sum(len(t.data) * t.data.itemsize for t in model.parameters()),
            "weight_file_bytes": (path if action == "int8" else MODEL / "instruction.gnnw").stat().st_size}


def compare(out):
    def child(action):
        result = subprocess.check_output([sys.executable, "-m", "tools.common_precision", "--worker", action,
                                          "--out", str(packed)], text=True)
        return json.loads(result)
    with tempfile.TemporaryDirectory() as tmp:
        packed = Path(tmp) / "common.q8"
        receipt, native, small = child("pack"), child("native"), child("int8")
    reference = json.loads((ROOT / "transfer.json").read_text())["reasoned"]
    if native["records"] != reference["records"]:
        raise ValueError("native reference does not reproduce the frozen predictions")
    pairs = list(zip(native["records"], small["records"], strict=True))
    report = {"int8_sha256": receipt["sha256"], "native": native, "int8": small,
              "changed_predictions": [b["source"] for a, b in pairs if a["prediction"] != b["prediction"]],
              "lost_successes": [b["source"] for a, b in pairs if a["outcome"] in SUCCESS and b["outcome"] not in SUCCESS],
              "gained_successes": [b["source"] for a, b in pairs if a["outcome"] not in SUCCESS and b["outcome"] in SUCCESS]}
    write_report(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=("pack", "native", "int8"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.out)))
    else:
        compare(args.out)
