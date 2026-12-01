"""GC-01: an autoregressive French realizer over request-local symbolic proofs."""
from __future__ import annotations

import json
from pathlib import Path
import re

from ..nn.models import TinyGPT
from ..nn.serialize import digest, loads
from . import relation_lessons as lessons, relation_reader as rr


VOCAB = tuple(("<go> <end> <answered> <missing> <ambiguous> <bref> <explique> <0> <1> <2> <3> "
               "@v @s1 @s2 @s3 @point La la réponse est Je trouve Selon puis , . Les faits donnent "
               "Il manque un lien pour Plusieurs liens sont possibles").split())
CONFIG = dict(vocab_size=len(VOCAB), block_size=32, dim=24, n_layers=1, n_heads=2, mlp_mult=2, seed=43)
STYLES = ("bref", "explique")


def prefix(status, hops, style):
    return [VOCAB.index(t) for t in (f"<{status}>", f"<{hops}>", f"<{style}>", "<go>")]


def decode(model, status, hops, style):
    ids = prefix(status, hops, style)
    words = []
    for _ in range(22):
        scores = model.next_logits(ids)
        nxt = scores.index(max(scores))
        token = VOCAB[nxt]
        if token == "<end>":
            return words, True
        words.append(token)
        ids.append(nxt)
    return words, False


def faithful(words, status, hops, style):
    """Postcondition, not constrained decoding: reject wrong polarity, value, order or extra claims."""
    text = " ".join(words)
    if status == "answered" and 1 <= hops <= 3:
        if style == "bref":
            return re.fullmatch(r"(?:La réponse est|Je trouve) @v \.", text) is not None
        if style == "explique":
            refs = " puis ".join(f"@s{i+1}" for i in range(hops))
            return text in (f"Selon {refs} , la réponse est @v .", f"Les faits {refs} donnent @v .")
    if status == "missing":
        return text == "Il manque un lien pour @point ."
    if status == "ambiguous":
        return text == "Plusieurs liens sont possibles pour @point ."
    return False


class Speaker:
    def __init__(self, model):
        self.model = model
        self.cache = {}

    def utterance(self, reply, style):
        if style not in STYLES:
            raise ValueError(f"unknown GC-01 style: {style}")
        status = reply["status"]
        if status not in ("answered", "missing", "ambiguous"):
            return {"status": "not_applicable", "style": style}
        hops = len(reply["proof"]) if status == "answered" else 0
        key = (status, hops, style)
        if key not in self.cache:
            self.cache[key] = decode(self.model, *key)
        words, stopped = self.cache[key]
        if not stopped or not faithful(words, *key):
            return {"status": "rejected", "style": style, "tokens": list(words), "stopped": stopped}
        slots = {f"@s{i}": f'[{edge["source"]["id"]}]' for i, edge in enumerate(reply["proof"], 1)}
        if status == "answered":
            slots["@v"] = reply["answer"]
        else:
            slots["@point"] = reply["at"]
        text = " ".join(slots.get(w, w) for w in words).replace(" ,", ",").replace(" .", ".")
        return {"status": "generated", "style": style, "tokens": list(words), "text": text}


class GroundedReader:
    def __init__(self, reader, speaker, style):
        self.reader, self.speaker, self.style = reader, speaker, style

    def answer(self, text):
        reply = self.reader.answer(text)
        return {**reply, "generation": self.speaker.utterance(reply, self.style)}


def render(reply):
    gen = reply["generation"]
    if gen["status"] == "not_applicable":
        return rr.render(reply)
    if gen["status"] == "rejected":
        return "Je n'ai pas pu formuler une réponse fidèle aux faits."
    lines = [gen["text"]]
    if gen["style"] == "explique" and reply["status"] == "answered":
        lines += [f'  [{e["source"]["id"]}] {e["source"]["text"]}' for e in reply["proof"]]
    return "\n".join(lines)


def read_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("GC-01 JSON exceeds 64 KiB")
    return json.loads(raw)


def load(directory):
    directory = Path(directory)
    doc = read_json(directory / "generator.json")
    if (not isinstance(doc, dict) or set(doc) != {"version", "lesson", "weights_sha256"}
            or doc["version"] != "GC-01"):
        raise ValueError("invalid GC-01 generator manifest")
    with (directory / "speaker.gnnw").open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024 or digest(data) != doc["weights_sha256"]:
        raise ValueError("GC-01 weights exceed limit or differ from manifest")
    model = loads(data)
    if type(model) is not TinyGPT or model.config != CONFIG:
        raise ValueError("incompatible GC-01 generator architecture")
    return doc["lesson"], Speaker(model)


def cli(args):
    builtin, speaker = load(args.compose)
    reader = lessons.extend(rr.load_bundle(args.model), builtin)
    if args.lesson:
        reader = lessons.extend(reader, read_json(args.lesson))
    model = GroundedReader(reader, speaker, args.style or "explique")
    if args.dialogue:
        from . import working_dialogue
        return rr.cli(args, reader=working_dialogue.Session(model), display=working_dialogue.render,
                      prompt=working_dialogue.HELP)
    return rr.cli(args, reader=model, display=render)
