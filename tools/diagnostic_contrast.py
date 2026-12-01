"""D20 paired interventions in development. No weight updates and no final reserve."""
import argparse
from collections import Counter
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from tools.common_benchmark import UNKNOWN, write_report
from tools.diagnostic_fit import PARENT, QUESTIONS, ROOT, routes


ALTERNATIVES = ("Où le voyage débute-t-il ?", "Où le voyage finit-il ?")
UNSEEN = ("Figeac", "Orthez", "Provins", "Senlis", "Foix", "Issoire", "Lannion", "Meaux", "Aubusson", "Saumur")


def variants(row, replacement):
    q, doc, answer = (row[k] for k in ("instruction", "document", "answer"))
    lines = doc.splitlines()
    field, = [line for line in lines if line.split(" : ")[1] == answer]
    return {
        "known": row,
        "reworded": {**row, "instruction": ALTERNATIVES[QUESTIONS.index(q)]},
        "changed_value": {**row, "document": doc.replace(field, field.rsplit(" ", 1)[0] + " " + replacement),
                          "answer": replacement},
        "swapped_lines": {**row, "document": "\n".join(reversed(lines))},
        "removed": {**row, "document": "\n".join(line for line in lines if line != field), "answer": UNKNOWN},
    }


def measure(directory):
    model, codec = lm.load(directory)
    stats, records = {}, []
    for i, original in enumerate(routes()):
        pair = {}
        ref = codec.prompt(original["instruction"], original["document"]).ids
        for arm, case in variants(original, UNSEEN[i // 2]).items():
            prompt = codec.prompt(case["instruction"], case["document"])
            result = lm.decode_prompt(model, codec, prompt)
            pair[arm] = {**case, "prediction": result["text"], "status": result["status"],
                         "same_network_input": prompt.ids == ref,
                         "exact": result["status"] == "draft" and result["text"] == case["answer"]}
        for arm, row in pair.items():
            c = stats.setdefault(arm, Counter())
            c["tested"] += 1
            c["exact"] += row["exact"]
            c["both_exact"] += row["exact"] and pair["known"]["exact"]
            c["same_input"] += row["same_network_input"]
        records.append(pair)
    return {"stats": stats, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    limit_training_memory()
    results = {arm: measure(directory) for arm, directory in (("parent", PARENT), ("fit", ROOT / "fit"))}
    write_report(args.out, results)
    print(json.dumps({arm: r["stats"] for arm, r in results.items()}, indent=2))
