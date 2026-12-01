"""Post-GI-05 diagnostic: keep the frozen reader, supply only the correct activity name."""
import argparse
import json
from pathlib import Path

from genesis.lm import cause_reader as cr
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.evaluate_cause_reader import STUDY, cases


def measure(out):
    limit_training_memory()
    reader = cr.load(STUDY / "model")
    rows = json.loads((STUDY / "reserve.json").read_bytes())
    counts = dict(assisted=0, automatic=0, recovered_anchor_refusals=0, lost=0, complete_groups=0)
    predictions, groups = [], {}
    for i, side, swap, q, doc, answer, span in cases(rows):
        name = rows[i]["b" if side else "a"]
        before, after = reader.read(q, doc), reader.read(q, doc, event=name)
        exact = [p["text"] == answer and p.get("evidence", {}).get("span") == span for p in (before, after)]
        counts["automatic"] += exact[0]
        counts["assisted"] += exact[1]
        counts["lost"] += exact[0] and not exact[1]
        counts["recovered_anchor_refusals"] += exact[1] and before.get("reason") == "no_unique_anchor"
        groups.setdefault(i, []).append(exact[1])
        predictions.append(dict(group=i, side=side, swap=swap, supplied=name, question=q, document=doc,
                                expected=answer, expected_span=span, automatic=before, assisted=after))
    counts["complete_groups"] = sum(len(v) == 4 and all(v) for v in groups.values())
    report = {"counts": counts, "reserve_sha256": digest((STUDY / "reserve.json").read_bytes()),
              "manifest_sha256": digest((STUDY / "model/reader.json").read_bytes()), "predictions": predictions}
    with out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(measure(parser.parse_args().out), indent=2))
