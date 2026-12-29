"""Open the frozen Common-01 reserve once weights are fixed. No training or routing by task."""
import argparse
import hashlib
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from tools.common_benchmark import ROOT, RESERVE, document, evaluate, read_cases, write_report


SUCCESS = {"correct", "justified_refusal"}
ARMS = ("chat", "writer", "lexical")


def predictor(model, codec):
    def predict(case):
        result = lm.draft(model, codec, case["q"], document(case))
        return result["text"] if result["status"] == "draft" else None
    return predict


def decision(controls, candidate, *, arms=ARMS):
    def scores(arm):
        return {k: sum(v.get(s, 0) for s in SUCCESS) for k, v in arm["by_family"].items()}

    def unsupported(arm):
        return sum(row["outcome"] == "unsupported_on_missing" for row in arm["records"])

    def index(arm):
        result = {r["source"]: r["outcome"] for r in arm["records"]}
        if len(result) != len(arm["records"]):
            raise ValueError("duplicate source in evaluation")
        return result

    actual, items = scores(candidate), index(candidate)
    if not actual or any(index(controls[a]).keys() != items.keys() or scores(controls[a]).keys() != actual.keys()
                         for a in arms):
        raise ValueError("cannot compare different evaluation populations")
    delta = {k: v - max(scores(controls[a])[k] for a in arms) for k, v in actual.items()}
    lost = [key for key, outcome in index(controls["writer"]).items() if outcome in SUCCESS and items[key] not in SUCCESS]
    allowed = min(unsupported(controls[a]) for a in arms)
    promote = (sum(x > 0 for x in delta.values()) >= 2 and min(delta.values()) >= 0
               and unsupported(candidate) <= allowed and not lost)
    return {"eligible_for_review": promote, "delta_vs_best_by_family": delta, "lost_writer_cases": lost,
            "unsupported_on_missing": unsupported(candidate), "max_allowed_unsupported": allowed}


def run(out):
    cap = limit_training_memory()
    import resource
    baseline = json.loads((ROOT / "baseline.json").read_text())
    fingerprint = hashlib.sha256(RESERVE.read_bytes()).hexdigest()
    if baseline["reserve_sha256"] != fingerprint:
        raise ValueError("reserve no longer matches the original baseline")
    cases = read_cases()
    report = {"reserve_sha256": fingerprint, "as_limit_bytes": cap}
    for arm in ("pretrained", "instructed", "reasoned"):
        model, codec = lm.load(ROOT / arm)
        report[arm] = evaluate(cases, predictor(model, codec))
        report[arm]["weights_sha256"] = json.loads((ROOT / arm / "instruction.json").read_text())["weights_sha256"]
    report["decision"] = decision(baseline, report["reasoned"])
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_report(out, report)
    return report["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
