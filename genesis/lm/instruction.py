"""GI-01 experimental instruction LM. Two plain texts in, unconstrained next-token draft out."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from ..nn.models import TinyGPT
from ..nn.serialize import digest, loads
from .bpe import BPETokenizer, DEFAULT_SPECIAL_TOKENS


SPECIALS = (*DEFAULT_SPECIAL_TOKENS, "<|document|>", "<|answer|>")
ADDRESSES, MAX_CHARS, MAX_NEW = 32, 4096, 48
PART = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)


def config(vocab_size):
    return dict(vocab_size=vocab_size+ADDRESSES, block_size=128, dim=32, n_layers=1,
                n_heads=2, mlp_mult=2, seed=59)


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    words: tuple[str, ...]
    positions: dict[str, list[tuple[int, int]]]


class Codec:
    def __init__(self, tokenizer, frequent, use_addresses):
        self.tok, self.frequent, self.use_addresses = tokenizer, frozenset(frequent), use_addresses

    def _encode(self, text, mapping, *, compact):
        out = []
        for m in PART.finditer(text):
            part = m[0]
            if compact and part.isspace():
                continue
            if part in mapping:
                out.append(mapping[part])
            else:
                out.extend(self.tok.encode(part))
        return out

    def prompt(self, instruction, document):
        if (not isinstance(instruction, str) or not instruction.strip() or not isinstance(document, str)
                or max(len(instruction), len(document)) > MAX_CHARS):
            raise ValueError(f"supply a nonempty instruction and texts of at most {MAX_CHARS} characters")
        positions = {}
        if self.use_addresses:
            for m in PART.finditer(document):
                if m[0][0].isalnum() and m[0].casefold() not in self.frequent:
                    positions.setdefault(m[0], []).append(m.span())
        # Ordering by mention exposes word equality, never an answer or a task-specific field.
        mentioned = (m[0] for m in PART.finditer(instruction) if m[0] in positions)
        words = tuple(dict.fromkeys((*mentioned, *positions)))[:ADDRESSES]
        mapping = {w: self.tok.vocab_size+i for i, w in enumerate(words)}
        ids = (self.tok.bos_id, *self._encode(instruction, mapping, compact=True),
               self.tok.special_id("<|document|>"), *self._encode(document, mapping, compact=True),
               self.tok.special_id("<|answer|>"))
        if len(ids) >= config(self.tok.vocab_size)["block_size"]:
            raise ValueError("instruction and document exceed the model context; nothing was truncated")
        return Prompt(ids, words, {w: positions[w] for w in words})

    def target(self, prompt, answer):
        mapping = {w: self.tok.vocab_size+i for i, w in enumerate(prompt.words)}
        return [*self._encode(answer, mapping, compact=False), self.tok.eos_id]

    def decode(self, prompt, ids):
        raw, copies = bytearray(), []
        for i in ids:
            if not 0 <= i < self.tok.vocab_size + len(prompt.words):
                raise ValueError("unbound source word")
            if i >= self.tok.vocab_size:
                word = prompt.words[i-self.tok.vocab_size]
                copies.append({"word": word, "source_spans": prompt.positions[word]})
                raw.extend(word.encode("utf-8"))
            elif self.tok.is_special(i):
                raise ValueError("unexpected framing token")
            else:
                raw.extend(self.tok.token_bytes(i))
        text = raw.decode("utf-8")
        if any(not c.isprintable() and c not in "\n\t" for c in text):
            raise ValueError("non-printing output")
        return text, copies


def draft(model, codec, instruction, document="", limit=MAX_NEW):
    return decode_prompt(model, codec, codec.prompt(instruction, document), limit)


def decode_prompt(model, codec, prompt, limit=MAX_NEW):
    if type(limit) is not int or not 1 <= limit <= MAX_NEW:
        raise ValueError(f"output budget must be 1–{MAX_NEW} tokens")
    seq, out = list(prompt.ids), []
    budget = min(limit, model.config["block_size"] - len(seq) + 1)
    stopped = False
    for _ in range(budget):
        logits = model.next_logits(seq)
        token = logits.index(max(logits))
        if token == codec.tok.eos_id:
            stopped = True
            break
        out.append(token)
        seq.append(token)
    try:
        text, copies = codec.decode(prompt, out)
    except ValueError as exc:
        return {"status": "invalid", "text": None, "verified": False, "error": str(exc), "tokens": out}
    return {"status": "draft" if stopped and text.strip() else "empty" if stopped else "limit",
            "text": text, "verified": False, "copies": copies, "tokens": out}


def _read(path, cap):
    with path.open("rb") as f:
        raw = f.read(cap+1)
    if len(raw) > cap:
        raise ValueError(f"{path.name} exceeds its size limit")
    return raw


def load(directory):
    directory = Path(directory)
    doc = json.loads(_read(directory/"instruction.json", 128*1024))
    if (not isinstance(doc, dict) or set(doc) != {"version", "tokenizer", "frequent", "addresses", "weights_sha256"}
            or doc["version"] != "GI-01" or type(doc["addresses"]) is not bool):
        raise ValueError("invalid GI-01 manifest")
    codec = read_codec(doc["tokenizer"], doc["frequent"], doc["addresses"])
    raw = _read(directory/"instruction.gnnw", 1024*1024)
    if digest(raw) != doc["weights_sha256"]:
        raise ValueError("GI-01 weights differ from their manifest")
    model = loads(raw)
    if type(model) is not TinyGPT or model.config != config(codec.tok.vocab_size):
        raise ValueError("incompatible GI-01 architecture")
    return model, codec


def read_codec(tok, words, addresses):
    if (not isinstance(tok, dict) or tok.get("specials") != list(SPECIALS)
            or not isinstance(tok.get("merges"), list) or len(tok["merges"]) > 512
            or not isinstance(words, list) or len(words) > 1024
            or any(not isinstance(w, str) or not 1 <= len(w) <= 64 for w in words)
            or words != sorted(set(words))):
        raise ValueError("invalid GI-01 vocabulary")
    sizes = [1]*256 + [len(s) for s in SPECIALS]
    for pair in tok["merges"]:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(i) is not int or not 0 <= i < len(sizes) for i in pair)
                or sizes[pair[0]] + sizes[pair[1]] > 256):
            raise ValueError("invalid or oversized BPE merge")
        sizes.append(sizes[pair[0]] + sizes[pair[1]])
    return Codec(BPETokenizer.from_dict(tok), words, addresses)


def cli(args):
    document = sys.stdin.read(MAX_CHARS+1) if args.stdin else args.text
    if args.spans:
        from . import span_instruction
        reply = span_instruction.load(args.model).draft(args.instruction, document, args.max_new)
    elif args.paraphrases:
        from .instruction_wording import Wording
        model, codec = load(args.model)
        guide = Wording.load(args.paraphrases, codec, model.config["block_size"])
        reply = guide.draft(model, codec, args.instruction, document, args.max_new)
    else:
        reply = draft(*load(args.model), args.instruction, document, args.max_new)
    if args.json:
        print(json.dumps(reply, ensure_ascii=False))
    else:
        labels = {"draft": "Brouillon non vérifié", "limit": "Brouillon incomplet (limite atteinte)",
                  "empty": "Le modèle n'a produit aucun texte", "invalid": "Sortie du modèle invalide",
                  "insufficient": "Passage source non identifié de façon unique"}
        if reply.get("wording", {}).get("status") == "rephrased":
            print("Consigne reformulée : " + json.dumps(reply["wording"]["instruction_used"], ensure_ascii=True))
        print(labels[reply["status"]] + (": " + reply["text"] if reply.get("text") else ""))
    return 0 if reply["status"] == "draft" else 1
