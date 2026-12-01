from types import SimpleNamespace

from genesis.lm import instruction as lm
from tools.diagnostic_fit import PARENT, inspect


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
