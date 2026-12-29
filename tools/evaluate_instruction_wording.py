"""Inference only: can examples bridge differently worded instructions without overwriting the GPT?"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from genesis.lm import instruction as lm, instruction_adaptation as adaptation, instruction_wording as wording
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools import evaluate_instruction_replay as prior
from tools.evaluate_instruction import exact


def evaluate(out):
    limit_training_memory()
    study = prior.STUDY
    path = study / "models/revision"
    model, codec = lm.load(path)
    guide = wording.Wording.load(prior.DATA / "varie.jsonl", codec, model.config["block_size"])
    previous = json.loads((study / "mesure/rapport.json").read_bytes())
    if (digest((path / "instruction.json").read_bytes()) != previous["models_sha256"]["revision"]
            or guide.source_hash != previous["inputs_sha256"]["docs/science/instruction-gi04/data/varie.jsonl"]):
        raise ValueError("frozen weights or example set differ from GI-04")
    supplement = json.loads((study / "supplement.json").read_bytes())
    if len(supplement["pairs"]) != 12 or len(supplement["outside"]) != 8:
        raise ValueError("invalid supplement size")
    if any(r[k] in guide.familiar for r in supplement["pairs"] for k in ("double", "square")):
        raise ValueError("supplement contains a training instruction")
    old_cases = prior.fresh_cases(prior.read_reserve(study / "reserve.json", prior.DATA))
    cases = [*old_cases, *prior.checks()]
    for i, r in enumerate(supplement["pairs"]):
        for j, field in enumerate(("double", "square")):
            expected = prior.gi03.code(r["name"], j, 0)["answer"]
            cases.append(("supplement", "code", i, j, r[field], r["name"], expected))
    out.mkdir(parents=True, exist_ok=False)
    groups, routes = defaultdict(dict), defaultdict(Counter)
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def measure(suite, q, doc, **meta):
            before = lm.draft(model, codec, q, doc)
            after = guide.draft(model, codec, q, doc)
            why = after["wording"]["status"]
            if why != "rephrased" and before != {k: v for k, v in after.items() if k != "wording"}:
                raise ValueError("fallback modified a frozen-model prediction")
            routes[suite][why] += 1
            raw.write((json.dumps({"suite": suite, **meta, "instruction": q, "document": doc,
                                   "before": before, "after": after}, ensure_ascii=False,
                                  separators=(",", ":")) + "\n").encode())
            return before, after

        for suite, task, g, j, q, doc, target in cases:
            arms = measure(suite, q, doc, task=task, group=g, variant=j, answer=target)
            groups[suite, task, g][j] = tuple(exact(p, target) for p in arms)
        for i, row in enumerate(supplement["outside"]):
            measure("outside", row["instruction"], row["name"], group=i)
        for kind, q, doc, criterion in json.loads((prior.SCI / "instruction-gi02/reserve.json").read_bytes())["open"]:
            measure("open", q, doc, task=kind, criterion=criterion)

    by_suite = defaultdict(lambda: {k: defaultdict(set) for k in ("before", "after")})
    singles = Counter()
    for (suite, task, group), variants in groups.items():
        if set(variants) != ({0} if task == "absent" and suite == "old01" else {0, 1}):
            raise ValueError("incomplete paired measurement")
        for i, arm in enumerate(("before", "after")):
            ids = by_suite[suite][arm][task]
            if all(row[i] for row in variants.values()):
                ids.add(group)
            if suite == "supplement":
                singles[arm] += sum(row[i] for row in variants.values())
    outcomes = {suite: prior.outcomes(items, "before") for suite, items in by_suite.items()}
    no_loss = not any(m["lost"] for s in ("old01", "old03") for m in outcomes[s]["after"].values())
    paired = outcomes["supplement"]["after"]["code"]["correct"]
    inputs = [Path(__file__), Path(prior.__file__), Path(lm.__file__), Path(adaptation.__file__), Path(wording.__file__),
              study / "reformulation.md", study / "supplement.json", study / "reserve.json", study / "mesure/rapport.json"]
    report = {"version": "GI-04R", "results": outcomes, "routes": routes, "supplement_exact_singles": singles,
              "passes_scoped_thresholds": paired >= 8 and routes["outside"]["rephrased"] <= 1 and no_loss,
              "intact_previous_successes": no_loss, "examples_sha256": guide.source_hash,
              "manifest_sha256": previous["models_sha256"]["revision"],
              "inputs_sha256": {str(p.relative_to(prior.ROOT)): digest(p.read_bytes()) for p in inputs},
              "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes())}
    (out / "rapport.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    r = evaluate(parser.parse_args().out)
    print(json.dumps({k: r[k] for k in ("routes", "supplement_exact_singles", "passes_scoped_thresholds",
                                         "intact_previous_successes", "predictions_sha256")}, indent=2))
