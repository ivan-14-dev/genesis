"""D20 factorial experiment: preserve recurring words, vary examples, or do both."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from shutil import copyfile
from tempfile import TemporaryDirectory

from genesis.lm import instruction as lm
from genesis.lm.instruction_adaptation import adapt
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.common_adapt import evidence_data
from tools.common_benchmark import UNKNOWN, write_report
from tools.common_data import export, records, sources
from tools.diagnostic_contrast import measure
from tools.diagnostic_fit import PARENT, QUESTIONS, inspect, routes, write_rows


ARMS = (("control", False, False), ("lexical", True, False), ("examples", False, True), ("combined", True, True))
WORDINGS = (QUESTIONS, ("D’où part le trajet ?", "Où arrive le trajet ?"),
            ("Indique le point initial.", "Indique le point final."),
            ("Dans quelle commune commence le voyage ?", "Dans quelle commune se termine le voyage ?"))
STOPS = ("Valmont", "Rivaz", "Clairval", "Prébois", "Montlac", "Belrieu",
         "Hautpré", "Nerval", "Torvis", "Lormes", "Mirabel", "Cernay")


def recurring_words(rows):
    docs = {row["document"] for row in rows}
    counts = Counter(w for doc in docs for w in {s.casefold() for s in lm.PART.findall(doc) if s.isalpha()})
    return {w for w, count in counts.items() if count >= 4 and 2 * count > len(docs)}


def revised_parent(directory):
    directory.mkdir()
    manifest = json.loads((PARENT / "instruction.json").read_text())
    added = recurring_words(routes()) - set(manifest["frequent"])
    manifest["frequent"] = sorted(set(manifest["frequent"]) | added)
    copyfile(PARENT / "instruction.gnnw", directory / "instruction.gnnw")
    write_report(directory / "instruction.json", manifest)
    return sorted(added)


def lessons():
    yield from routes()
    for i, start in enumerate(STOPS):
        end = STOPS[(i + 1) % len(STOPS)]
        fields = (f"Départ : {start}", f"Arrivée : {end}")
        for wording in WORDINGS:
            for role, q in enumerate(wording):
                for indices in ((0, 1), (1, 0), (0,), (1,)):
                    yield {"instruction": q, "document": "\n".join(fields[k] for k in indices),
                           "answer": (start, end)[role] if role in indices else UNKNOWN}


def sample_file(path, seed):
    sample, rng = [], random.Random(seed)
    with path.open(encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            if i < 128:
                sample.append(line)
            else:
                j = rng.randrange(i + 1)
                if j < len(sample):
                    sample[j] = line
    return [json.loads(line) for line in sample]


def replay_file(tmp):
    data = tmp / "common-data"
    export(data)
    evidence, _ = evidence_data(data, tmp)
    replay = data / "retained.jsonl"
    write_rows(replay, sample_file(data / "train-instruct.jsonl", 307) + sample_file(evidence, 311))
    return replay


def old_development():
    for stage in ("instruct", "evidence"):
        for src in sources("dev"):
            count = Counter()
            for i, row in enumerate(records(src, stage)):
                q = row["instruction"]
                if count[q] < 4:
                    yield f"{stage}/{src['id']}/{i}", row
                    count[q] += 1


def successes(model, codec):
    hits = []
    for key, row in old_development():
        reply = lm.draft(model, codec, row["instruction"], row["document"])
        if reply["status"] == "draft" and reply["text"] == row["answer"]:
            hits.append(key)
    return hits


def run(out):
    cap = limit_training_memory()
    out.mkdir(parents=True, exist_ok=False)
    old = successes(*lm.load(PARENT))
    result = {"as_limit_bytes": cap, "old_parent_successes": old, "arms": {}}
    with TemporaryDirectory() as work:
        tmp = Path(work)
        revised = tmp / "revised"
        result["preserved_words"] = revised_parent(revised)
        replay = replay_file(tmp)
        for name, rows in (("plain", routes()), ("augmented", lessons())):
            write_rows(tmp / f"{name}.jsonl", rows)
        for name, lexical, augmented in ARMS:
            directory = (out if name == "combined" else tmp) / name
            data = tmp / ("augmented.jsonl" if augmented else "plain.jsonl")
            receipt = adapt(revised if lexical else PARENT, data, directory, 840, replay=replay)
            model, codec = lm.load(directory)
            fit = inspect(model, codec, routes())
            contrasts = measure(directory)
            retained = successes(model, codec)
            result["arms"][name] = {
                "training": receipt, "known": {k: v for k, v in fit.items() if k != "rows"},
                "contrasts": contrasts["stats"], "old_successes": retained,
                "old_losses": sorted(set(old) - set(retained)), "old_gains": sorted(set(retained) - set(old)),
                "predictions": [{arm: [r["status"], r["prediction"]] for arm, r in pair.items()}
                                for pair in contrasts["records"]]}
    arms = result["arms"].values()
    if any(len({arm["training"][k] for arm in arms}) != 1 for k in
           ("parent_weights_sha256", "replay_sha256", "steps", "seed", "batch")):
        raise ValueError("unmatched experimental arms")
    result["candidate_manifest_sha256"] = digest((out / "combined/instruction.json").read_bytes())
    write_report(out / "comparison.json", result)
    return {name: {k: c["exact"] for k, c in arm["contrasts"].items()} for name, arm in result["arms"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
