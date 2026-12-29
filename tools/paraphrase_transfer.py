"""Inference only: open the P01 test after the two model manifests have been published."""
import argparse
import gzip
import json
from pathlib import Path

from genesis.lm import instruction as lm
from genesis.nn.budget import limit_training_memory
from genesis.nn.serialize import digest
from tools.common_benchmark import UNKNOWN, write_report
from tools.common_transfer import SUCCESS
from tools.diagnostic_contrast import measure
from tools.diagnostic_remedy import successes
from tools.diagnostic_transfer import frozen, image_peak_kib
from tools.paraphrase_cases import PARENT, PARENT_MANIFEST, ROOT, fingerprint, pairs, predictor, retrieval, score


SEALED = "b3a697625df1413df4a9e969066c961fbba3dac14c0844aa29cf91516bd3f9fc"
PINS = {"parent": (PARENT, PARENT_MANIFEST),
        "canonical": (ROOT / "models/canonical", "80ab9c4dd44741e7c87f018fb4ed72ff3abd6f7ba5b70615e01c7c9fee3e827d"),
        "varied": (ROOT / "models/varied", "1b1736f751f60681bc609f389efd5afab065b775f832d9261684315718bc8f02")}


def decision(stats, prose_domains, old_losses):
    novel = stats["varied"]["novel"]
    best = max(v["novel"]["both"] for name, v in stats.items() if name != "varied")
    primary = (novel["both"] > best and novel["full_pairs"] > 0
               and 2 * novel["both_full"] >= novel["full_pairs"])
    prose = bool(prose_domains) and all(n > 0 for n in prose_domains.values())
    no_more_unsupported = stats["varied"]["prose"]["unsupported"] <= stats["parent"]["prose"]["unsupported"]
    return {"best_control_novel_pairs": best, "paired_paraphrase_gain": primary,
            "prose_pair_in_every_domain": prose, "no_extra_unsupported_in_prose": no_more_unsupported,
            "old_losses": old_losses, "broader_progress": bool(primary and prose and no_more_unsupported and not old_losses)}


def run(out):
    cap = limit_training_memory()
    if out.exists():
        raise FileExistsError(out)
    if fingerprint("test") != SEALED:
        raise ValueError("the P01 test no longer matches preregistration")
    manifests = {k: json.loads(frozen(path / "instruction.json", sha)) for k, (path, sha) in PINS.items()}
    cases = list(pairs("test"))
    stats, traces, family_pairs = {}, {}, {}
    old, d20 = {}, {}
    for arm in (*PINS, "lexical", "always_refuse"):
        if arm in PINS:
            path = PINS[arm][0]
            predict = predictor(path)
            old[arm] = successes(*lm.load(path))
            d20[arm] = measure(path)["stats"]
        else:
            predict = retrieval if arm == "lexical" else lambda q, d: UNKNOWN
        result = score(cases, predict)
        stats[arm], traces[arm] = result["stats"], result["rows"]
        groups = {}
        for pair in cases:
            family = pair.key.split("/", 1)[0]
            c = groups.setdefault(family, {"pairs": 0, "both": 0})
            c["pairs"] += 1
            c["both"] += all(s in SUCCESS for s in traces[arm][pair.key]["outcomes"])
        family_pairs[arm] = groups
    prose_domains = {p.key.split("/", 1)[0] for p in cases if p.category == "prose"}
    gate = decision(stats, {k: family_pairs["varied"][k]["both"] for k in prose_domains},
                    sorted(set(old["parent"]) - set(old["varied"])))
    raw = json.dumps(traces, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    out.mkdir(parents=True)
    (out / "predictions.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    report = {"test_sha256": SEALED, "predictions_json_sha256": digest(raw),
              "weights_sha256": {k: v["weights_sha256"] for k, v in manifests.items()},
              "stats": stats, "family_pairs": family_pairs, "old_development_successes": old,
              "d20_routes": d20, "decision": gate, "as_limit_bytes": cap, "process_image_peak_kib": image_peak_kib()}
    write_report(out / "report.json", report)
    return gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
