"""Qwen3 on Genesis's engine: the parts that need no weights always run; the whole model runs only when
Qwen's files are present (``python -m genesis qwen fetch`` or GENESIS_QWEN_DIR)."""

import os
from array import array

import pytest

from genesis.external import qwen

QDIR = os.environ.get("GENESIS_QWEN_DIR", qwen.DEFAULT_DIR)
HAVE = os.path.exists(os.path.join(QDIR, "model.safetensors"))


def test_genesis_computes_exactly():
    assert qwen._exact("1,250", "*", "4") == "5000"
    assert qwen._exact("7", "/", "2") == "3.5"
    assert qwen._exact("10", "-", "12") == "-2"
    assert qwen._exact("3", "/", "0") is None
    m = qwen._CALC.search("so 12 × 7 =")
    assert m and qwen._exact(*m.groups()) == "84"


def test_bf16_reads_as_doubles():
    import struct
    raw = b"".join(struct.pack("<f", v)[2:] for v in (1.0, -2.5, 0.15625))
    assert list(qwen._bf16_to_doubles(raw)) == [1.0, -2.5, 0.15625]


def test_licence_is_shipped():
    here = os.path.join(os.path.dirname(qwen.__file__), "LICENSES", "Qwen3-APACHE-2.0.txt")
    assert "Apache License" in open(here).read()


def test_command_line_knows_qwen():
    import argparse
    p = argparse.ArgumentParser()
    qwen.add_parser(p.add_subparsers(dest="cmd"))
    a = p.parse_args(["qwen", "ask", "2+2?", "--calculator"])
    assert a.qwen_cmd == "ask" and a.calculator


@pytest.mark.skipif(not HAVE, reason="Qwen's weights are not downloaded")
def test_tokenizer_round_trip():
    tok = qwen.Tokenizer(QDIR)
    for s in ("Natalia sold 48 clips.", "Bonjour, ça va ?", "<|im_start|>user\nhi<|im_end|>"):
        assert tok.decode(tok.encode(s)) == s


@pytest.mark.skipif(not HAVE, reason="Qwen's weights are not downloaded")
def test_qwen_answers_and_genesis_calculates():
    m = qwen.Qwen3(QDIR)
    r = qwen.generate_with_calculator(
        m, "<|im_start|>user\nReply with exactly this line, completed: 37 * 41 =<|im_end|>\n<|im_start|>assistant\n"
           "<think>\n\n</think>\n\n", 16)
    assert "1517" in r["text"] and r["calculations"] == ["37 * 41 = 1517"]
