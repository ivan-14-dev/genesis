from types import SimpleNamespace

from genesis.lm import instruction as lm
from tools.common_benchmark import UNKNOWN
from tools.diagnostic_contrast import variants
from tools.diagnostic_fit import PARENT, inspect, routes


def test_diagnostic_detects_identical_network_inputs_with_opposite_targets():
    _, codec = lm.load(PARENT)
    rows = [{"instruction": "Où ?", "document": doc, "answer": "Lyon"} for doc in
            ("Départ : Lyon\nArrivée : Lille", "Arrivée : Lille\nDépart : Lyon")]
    logits = [0.] * lm.config(codec.tok.vocab_size)["vocab_size"]
    logits[codec.tok.eos_id] = 1.
    model = SimpleNamespace(config={"block_size": 128}, next_logits=lambda _: logits)
    result = inspect(model, codec, rows)
    assert result["conflicting_prompts"] == result["canonical_sequence_ceiling"] == 1
    assert result["first_token_exact"] == result["free_exact"] == 0
    assert result["forced_eos_exact"] == 2


def test_pairs_change_only_the_requested_factor_for_either_field_order():
    for row in routes():
        pairs = variants(row, "Berne")
        known = row["document"].splitlines()
        assert pairs["reworded"]["document"] == row["document"]
        assert pairs["reworded"]["instruction"] != row["instruction"]
        assert pairs["reworded"]["answer"] == row["answer"]
        assert pairs["swapped_lines"]["document"].splitlines() == known[::-1]
        assert pairs["swapped_lines"]["answer"] == row["answer"]
        assert pairs["changed_value"]["document"].replace("Berne", row["answer"]) == row["document"]
        assert pairs["changed_value"]["answer"] == "Berne"
        assert pairs["removed"]["document"] in known
        assert row["answer"] not in pairs["removed"]["document"] and pairs["removed"]["answer"] == UNKNOWN
