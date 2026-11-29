"""GI-04: fixed-weight paired evaluation of independent wording and item-level retention."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import string

from genesis.lm import instruction as lm, instruction_adaptation as adaptation
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools import prepare_instruction_replay as prep, study_instruction_adaptation as gi03
from tools.evaluate_instruction import exact, trials


ROOT, SCI = gi03.ROOT, gi03.SCI
STUDY = SCI / "instruction-gi04"
DATA = STUDY / "data"


def read_reserve(path, data):
    rows = json.loads(path.read_bytes())
    keys = set("a b x y name question document double square".split())
    varied = [json.loads(line) for line in (data / "varie.jsonl").read_text(encoding="utf-8").splitlines()]
    train_text = "\n".join(s for row in varied for s in row.values()).casefold()
    phrases = {row["instruction"].casefold() for row in varied}
    if not isinstance(rows, list) or len(rows) != 12:
        raise ValueError("expected twelve reserved groups")
    seen = set()
    for r in rows:
        if not isinstance(r, dict) or set(r) != keys or not all(isinstance(s, str) and s.strip() for s in r.values()):
            raise ValueError("invalid reserved group")
        for field, placeholders in (("question", ["target"]), ("document", ["a", "b", "x", "y"])):
            found = [name for _, name, _, _ in string.Formatter().parse(r[field]) if name is not None]
            if sorted(found) != placeholders:
                raise ValueError(f"invalid {field} placeholders")
        if (r["double"] == r["square"] or r["name"] in seen or r["a"] == r["b"] or r["x"] == r["y"]
                or not r["name"].isidentifier()):
            raise ValueError("degenerate reserve pair")
        seen.add(r["name"])
        for word in (r["a"], r["b"], r["x"], r["y"], r["name"]):
            if re.search(r"(?<!\w)" + re.escape(word.casefold()) + r"(?!\w)", train_text):
                raise ValueError(f"reserved content also in varied train: {word}")
        if any(s.casefold() in phrases for s in (r["double"], r["square"])):
            raise ValueError("reserved Python wording also in training")
    return rows


def fresh_cases(rows):
    for i, r in enumerate(rows):
        target = i % 2
        n = r["b" if target else "a"]
        for j, (x, y) in enumerate(((r["x"], r["y"]), (r["y"], r["x"]))):
            known = gi03.cause(r["a"], r["b"], x, y, target, i % 3, i % 4 < 2)
            new_q = r["question"].format(target=n)
            new_doc = r["document"].format(a=r["a"], b=r["b"], x=x, y=y)
            for tag, q, doc in (("familiar", known["instruction"], known["document"]),
                                ("question", new_q, known["document"]),
                                ("document", known["instruction"], new_doc), ("both", new_q, new_doc)):
                yield "fresh", "cause_" + tag, i, j, q, doc, known["answer"]
        for j, field in enumerate(("double", "square")):
            known = gi03.code(r["name"], j, i % 3)
            for tag, q in (("familiar", known["instruction"]), ("new", r[field])):
                yield "fresh", "code_" + tag, i, j, q, r["name"], known["answer"]


def checks():
    for g, _, task, swap, q, doc, target in trials(json.loads((SCI / "instruction-gi01/reserve.json").read_bytes())):
        yield "old01", task, g, int(swap), q, doc, target
    for i, (a, b, x, y, name) in enumerate(json.loads((gi03.STUDY / "reserve.json").read_bytes())):
        form = i % 3 + (3 if i >= 6 else 0)
        for j, (v, w) in enumerate(((x, y), (y, x))):
            for label, r in (("cause", gi03.cause(a, b, v, w, i % 2, form, i % 4 < 2)),
                             ("code", gi03.code(name, bool(j), form))):
                yield "old03", label, i, j, r["instruction"], r["document"], r["answer"]
    for i, (left, right) in enumerate((("mare", "tour"), ("fer", "lin"), ("rose", "lilas"),
                                        ("sel", "orge"), ("pièce", "jeton"), ("oiseau", "chat"))):
        for j, (first, last) in enumerate((("gauche", "droite"), ("droite", "gauche"))):
            signal = "MO" if i % 2 else "PI"
            q = f"Ici MO signifie {first}, PI signifie {last}. Donne le mot du côté indiqué par {signal}."
            answer = (left if first == "gauche" else right) if signal == "MO" else (left if last == "gauche" else right)
            yield "rule", "local_convention", i, j, q, f"{left} | {right}", answer


def outcomes(items, reference):
    """Keep identities: a newly correct group does not replace a lost reference success."""
    ref = items[reference]
    return {arm: {task: {"correct": len(ids), "kept": len(ids & ref[task]),
                         "lost": sorted(ref[task] - ids), "gained": sorted(ids - ref[task])}
                  for task, ids in per_task.items()} for arm, per_task in items.items()}


def model_arms(models, data):
    parent_bytes = (gi03.PARENT / "instruction.json").read_bytes()
    base = json.loads(parent_bytes)["weights_sha256"]
    initial = json.loads((gi03.PARENT.parent / "entrainement.json").read_bytes())["arms"]["local"]
    if digest(parent_bytes) != initial["manifest_sha256"]:
        raise ValueError("unexpected GI-01 parent")
    arms, hashes = {"parent": lm.load(gi03.PARENT)}, {"parent": digest(parent_bytes)}
    for arm, path, ex in (("gi03", gi03.STUDY / "model", gi03.STUDY / "train.jsonl"),
                          ("varie", models / "varie", data / "varie.jsonl"),
                          ("revision", models / "revision", data / "varie.jsonl")):
        receipt = json.loads((path / "adaptation.json").read_bytes())
        manifest = (path / "instruction.json").read_bytes()
        if (receipt["parent_weights_sha256"] != base or receipt["manifest_sha256"] != digest(manifest)
                or receipt["weights_sha256"] != json.loads(manifest)["weights_sha256"]
                or receipt["dataset_sha256"] != digest(ex.read_bytes())
                or (receipt["steps"], receipt["batch"], receipt["seed"]) != (1152, 4, 79)
                or (arm == "revision") != ("replay_sha256" in receipt)
                or arm == "revision" and (receipt["replay_sha256"] != digest((data / "revision.jsonl").read_bytes())
                                          or receipt["replay_per_batch"] != 1)):
            raise ValueError(f"unexpected lineage, budget or sampling: {arm}")
        arms[arm], hashes[arm] = lm.load(path), digest(manifest)
    return arms, hashes


def evaluate(models, out):
    limit_training_memory()
    rows = read_reserve(STUDY / "reserve.json", DATA)
    arms, hashes = model_arms(models, DATA)
    groups = defaultdict(dict)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.jsonl.gz").open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0) as raw:
        def measure(q, doc, **metadata):
            replies = {k: lm.draft(*arm, q, doc) for k, arm in arms.items()}
            raw.write((json.dumps({**metadata, "instruction": q, "document": doc, "responses": replies},
                                  ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            return replies

        for suite, task, g, j, q, doc, target in (*fresh_cases(rows), *checks()):
            replies = measure(q, doc, suite=suite, task=task, group=g, variant=j, answer=target)
            groups[suite, task, g][j] = {k: exact(p, target) for k, p in replies.items()}
        for kind, q, doc, criterion in json.loads((SCI / "instruction-gi02/reserve.json").read_bytes())["open"]:
            measure(q, doc, suite="open", task=kind, criterion=criterion)

    items = defaultdict(lambda: {k: defaultdict(set) for k in arms})
    for (suite, task, g), variants in groups.items():
        if set(variants) != ({0} if suite == "old01" and task == "absent" else {0, 1}):
            raise ValueError("incomplete paired measurement")
        for k in arms:
            ids = items[suite][k][task]
            if all(verdict[k] for verdict in variants.values()):
                ids.add(g)
    scores = {suite: {k: {t: len(ids) for t, ids in tasks.items()} for k, tasks in by_arm.items()}
              for suite, by_arm in items.items()}
    retention = {s: outcomes(items[s], ref) for s, ref in (("old01", "parent"), ("old03", "gi03"))}
    candidate = scores["fresh"]["revision"]
    transfer = candidate["cause_both"] >= 8 and candidate["code_new"] >= 8
    no_loss = not any(r["lost"] for r in retention["old01"]["revision"].values())
    sources = [Path(__file__), Path(prep.__file__), Path(adaptation.__file__), Path(lm.__file__),
               Path(gi03.__file__), ROOT / "tools/train_instruction.py", STUDY / "protocole.md", STUDY / "reserve.json",
               DATA / "varie.jsonl", DATA / "revision.jsonl", gi03.STUDY / "reserve.json", gi03.STUDY / "train.jsonl",
               SCI / "instruction-gi01/reserve.json", SCI / "instruction-gi02/reserve.json"]
    result = {"version": "GI-04", "scores": scores, "retention": retention, "passes_transfer": transfer,
              "keeps_all_parent_successes": no_loss, "passes_joint": transfer and no_loss, "models_sha256": hashes,
              "inputs_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources},
              "predictions_sha256": digest((out / "predictions.jsonl.gz").read_bytes())}
    (out / "rapport.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.models, args.out)["scores"], indent=2))
