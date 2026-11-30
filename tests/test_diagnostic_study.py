from types import SimpleNamespace

from genesis.lm import instruction as lm
from tools.common_benchmark import UNKNOWN
from tools.diagnostic_contrast import variants
from tools.diagnostic_fit import PARENT, inspect, routes
from tools.diagnostic_remedy import lessons, revised_parent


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


def test_lexical_intervention_separates_field_order_without_relabeling_cities(tmp_path):
    new = tmp_path / "model"
    revised_parent(new)
    _, codec = lm.load(new)
    row = next(routes())
    first = codec.prompt(row["instruction"], row["document"])
    other = codec.prompt(row["instruction"], variants(row, "Berne")["swapped_lines"]["document"])
    assert first.ids != other.ids
    assert set(first.words) == set(other.words) == {"Lyon", "Lille"}
    for prompt in (first, other):
        assert codec.decode(prompt, codec.target(prompt, "Lyon")[:-1])[0] == "Lyon"


def test_augmented_single_field_documents_include_answerable_and_missing_queries():
    grouped = {}
    for row in lessons():
        if "\n" not in row["document"]:
            grouped.setdefault(row["document"], set()).add(row["answer"])
    assert grouped and all(answers == {doc.split(" : ")[1], UNKNOWN} for doc, answers in grouped.items())
