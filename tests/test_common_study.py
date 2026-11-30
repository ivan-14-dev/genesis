from tools.common_benchmark import UNKNOWN, grade
from tools import common_data
from tools.common_benchmark import read_cases
from tools.common_transfer import ARMS, decision
from collections import Counter
from io import BytesIO

import pytest

from genesis.nn.models import MLPClassifier
from tools.common_precision import encode_tensor, unpack


def test_scoring_distinguishes_unusable_output_from_refusal_and_evidence():
    assert grade(None, None) == "invalid"
    assert grade(None, "indigo") == "unsupported_on_missing"
    assert grade(None, UNKNOWN) == "justified_refusal"
    assert grade("indigo", UNKNOWN) == "unnecessary_refusal"
    assert grade("- Lin\n- Soie", "- lin - soie") == "wrong"
    assert grade("indigo", " Indigo. ") == "correct"


def test_sources_topics_and_supervised_inputs_are_disjoint():
    train, dev = (list(common_data.sources(s)) for s in ("train", "dev"))
    reserve = read_cases()
    domains = [{s["topic"] for s in split} for split in (train, dev)] + [{s["domain"] for s in reserve}]
    assert sum(map(len, domains)) == len(set.union(*domains))
    assert len({s["id"] for s in train + dev} | {s["source"] for s in reserve}) == len(train + dev + reserve)
    for stage in ("instruct", "evidence"):
        def prompts(split):
            return {(r["instruction"], r["document"]) for src in split for r in common_data.records(src, stage)}
        assert prompts(train).isdisjoint(prompts(dev))


def test_promotion_requires_paired_retention_and_no_extra_unsupported_answers():
    def arm(outcomes):
        return {"by_family": {k: Counter(outcomes[i:i + 2]) for k, i in [("a", 0), ("b", 2), ("c", 4)]},
                "records": [{"source": i, "outcome": v} for i, v in enumerate(outcomes)]}

    controls = dict.fromkeys(ARMS, arm(["correct", "wrong", "wrong", "wrong", "wrong", "wrong"]))
    candidate = ["correct", "correct", "correct", "wrong", "wrong", "wrong"]
    assert decision(controls, arm(candidate))["eligible_for_review"]
    assert not decision(controls, arm([*candidate[:5], "unsupported_on_missing"]))["eligible_for_review"]
    swapped = ["wrong", "correct", "correct", "correct", "correct", "wrong"]
    assert decision(controls, arm(swapped))["lost_writer_cases"] == [0]
    assert not decision(controls, arm(swapped))["eligible_for_review"]
    with pytest.raises(ValueError, match="populations"):
        decision(controls, arm(candidate[:-1]))


def test_quantized_payload_roundtrip_is_bounded_and_rejects_truncation():
    model = MLPClassifier(4, 2, dim=3, hidden=4)
    originals = [p.data[:] for p in model.parameters()]
    payload = b"".join(encode_tensor(a) for a in originals)
    unpack(BytesIO(payload), model)
    for old, p in zip(originals, model.parameters()):
        assert max(abs(x - y) for x, y in zip(old, p.data)) <= max(map(abs, old)) / 254 + 1e-15
    with pytest.raises(ValueError, match="truncated"):
        unpack(BytesIO(payload[:-1]), model)
