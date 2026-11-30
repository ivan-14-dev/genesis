from tools.common_benchmark import UNKNOWN, grade
from tools import common_data
from tools.common_benchmark import read_cases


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
