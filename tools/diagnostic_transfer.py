"""Inference-only D20 transfer and paired retention, after publication of the candidate."""
import argparse
from collections import Counter
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.common_benchmark import evaluate, incumbent, lexical, write_report
from tools.common_transfer import ARMS, SUCCESS, decision, predictor
from tools.diagnostic_fit import PARENT, ROOT
from tools.diagnostic_remedy import successes


SEALED = "91f0993f56eb0cbcab88bc7b8645560a2419d8ad62b7205a3d9f246075242d8c"
PINS = {"parent": (PARENT, "a77ebb5b503e95b30014a2c70e58101f3b8a214b44bb0b498ef9c8bc9dffbd56"),
        "combined": (ROOT / "remedy/combined", "731200ea457529c00d9c41232069227a4e2134e8adaaa494bba46f0c75c5a4eb")}


def frozen(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"{path.name}: no longer matches the frozen experiment")
    return data


def verdict(arms, prior_hits, current_hits):
    candidate = arms["combined"]
    gate = decision(arms, candidate, arms=(*ARMS, "parent"))
    def hits(arm):
        return {r["source"] for r in arm["records"] if r["outcome"] in SUCCESS}
    lost_parent = sorted(hits(arms["parent"]) - hits(candidate))
    lost_old = sorted(set(prior_hits) - set(current_hits))
    return {**gate, "lost_parent_cases": lost_parent, "lost_old_development": lost_old,
            "eligible_for_review": bool(gate["eligible_for_review"] and not lost_parent and not lost_old)}


def image_peak_kib():
    # ru_maxrss may include the launcher before exec; VmHWM describes this Linux process image.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:") and line.endswith(" kB"):
            return int(line.split()[1])
    raise RuntimeError("Linux VmHWM unavailable")


def run(out):
    cap = limit_training_memory()
    pinned = {arm: json.loads(frozen(path / "instruction.json", sha)) for arm, (path, sha) in PINS.items()}
    cases = [json.loads(line) for line in frozen(ROOT / "reserve.jsonl", SEALED).splitlines()]
    arms = {arm: evaluate(cases, predict) for arm, predict in (
        ("chat", lambda c: incumbent(c, "chat")), ("writer", lambda c: incumbent(c, "write")), ("lexical", lexical))}
    old = {}
    for arm, (path, _) in PINS.items():
        model, codec = lm.load(path)
        arms[arm] = evaluate(cases, predictor(model, codec))
        old[arm] = successes(model, codec)
    result = verdict(arms, old["parent"], old["combined"])
    write_report(out, {"reserve_sha256": SEALED, "weights": {k: v["weights_sha256"] for k, v in pinned.items()},
                       "by_arm": arms, "old_development_successes": old, "decision": result,
                       "as_limit_bytes": cap, "peak_rss_kib": image_peak_kib(), "rss_source": "/proc/self/status:VmHWM"})
    return result, {k: Counter(r["outcome"] for r in v["records"]) for k, v in arms.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
