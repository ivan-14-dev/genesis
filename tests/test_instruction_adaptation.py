import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from genesis.lm import instruction as lm, instruction_adaptation as adaptation
from genesis.lm.bpe import BPETokenizer


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/science/instruction-gi01/models/local"


def test_answer_supervision_round_trips_without_an_assigned_task_or_document(tmp_path):
    codec = lm.Codec(BPETokenizer(special_tokens=lm.SPECIALS), [], True)
    path = tmp_path / "examples"
    row = {"instruction": "Invente.", "answer": "Une étoile ☀"}
    path.write_text(json.dumps(row), encoding="utf-8")
    [(seq, first)], sha = adaptation.read_examples(path, codec, 128)
    prompt = codec.prompt(row["instruction"], "")
    assert seq[:first + 1] == prompt.ids and seq[-1] == codec.tok.eos_id
    assert codec.decode(prompt, seq[first + 1:-1]) == (row["answer"], [])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha


@pytest.mark.parametrize("extra,reason", [
    (b'{"instruction":"Q","answer":"a","answer":"b"}', "duplicate"),
    (b'{"instruction":"Q","answer":"' + b"x" * 50 + b'"}', "generation budget"),
    (b"x" * (adaptation.MAX_RECORD_BYTES + 1), "dataset budget"),
    (b'{"instruction":"Q","answer":"\\u0000"}', "invalid answer"),
    (b"\xff", "utf-8"),
])
def test_bad_row_is_reported_instead_of_skipped_or_truncated(tmp_path, extra, reason):
    codec = lm.Codec(BPETokenizer(special_tokens=lm.SPECIALS), [], True)
    path = tmp_path / "examples"
    path.write_bytes(b'{"instruction":"Q","answer":"x"}\n' + extra)
    with pytest.raises(ValueError, match=f"line 2: .*{reason}"):
        adaptation.read_examples(path, codec, 128)


def test_replay_replaces_only_the_last_draw_on_every_update():
    new, old = range(40), range(100, 130)
    control = list(adaptation.batches(new, None, 12))
    revised = list(adaptation.batches(new, old, 12))
    assert all(c[:3] == r[:3] and len(r) == 4 and r[-1] in old for c, r in zip(control, revised))
    assert revised == list(adaptation.batches(new, old, 12))


@pytest.mark.parametrize("cap", ["MAX_EXAMPLES", "MAX_FILE_BYTES"])
def test_replay_cannot_double_the_total_input_budget(tmp_path, monkeypatch, cap):
    row = b'{"instruction":"Q","answer":"a"}\n'
    new, old = tmp_path / "new", tmp_path / "old"
    new.write_bytes(row * 2)
    old.write_bytes(row)
    monkeypatch.setattr(adaptation, cap, 2 if cap == "MAX_EXAMPLES" else 2 * len(row))
    codec = lm.Codec(BPETokenizer(special_tokens=lm.SPECIALS), [], True)
    budget = adaptation.InputBudget()
    adaptation.read_examples(new, codec, 128, budget=budget)
    with pytest.raises(ValueError, match="line 1: dataset budget exceeded"):
        adaptation.read_examples(old, codec, 128, budget=budget)


@pytest.mark.skipif(sys.platform != "linux", reason="training budget requires Linux")
def test_adapt_cli_saves_a_separate_loadable_candidate_only(tmp_path):
    path, out = tmp_path / "examples", tmp_path / "copy"
    path.write_bytes(b'{"instruction":"Q","answer":"test"}\n')
    cmd = [sys.executable, "-m", "genesis", "adapt", "--model", str(BASE),
           "--examples", str(path), "--steps", "1", "--out", str(out)]
    env = {**os.environ, "GENESIS_NN_THREADS": "1"}
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True, env=env)
    receipt = json.loads(result.stdout)
    assert receipt == json.loads((out / "adaptation.json").read_bytes())
    parent = json.loads((BASE / "instruction.json").read_bytes())
    assert receipt["parent_weights_sha256"] == parent["weights_sha256"] != receipt["weights_sha256"]
    assert hashlib.sha256((BASE / "instruction.gnnw").read_bytes()).hexdigest() == parent["weights_sha256"]
    assert lm.load(out)[1].tok.to_dict() == parent["tokenizer"]
    before = (out / "instruction.gnnw").read_bytes()
    retry = subprocess.run(cmd, cwd=ROOT, capture_output=True, env=env)
    assert retry.returncode == 2 and b"no model will be overwritten" in retry.stderr
    assert (out / "instruction.gnnw").read_bytes() == before
