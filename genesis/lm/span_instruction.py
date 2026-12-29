"""GI-02: learned source spans, followed by a byte-capable conditional TinyGPT."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from ..nn.models import MLPClassifier, TinyGPT
from ..nn.serialize import digest, loads
from . import instruction as lm


TOKEN = re.compile(r"\w+|[^\w\s]")
MAX_TOKENS = 128


def tokenize(text):
    words, clause, end = [], 0, 0
    for m in TOKEN.finditer(text):
        if "\n" in text[end:m.start()]:
            clause += 1
        words.append((m[0], m.start(), m.end(), clause))
        clause += int(m[0] in ".;!?")
        end = m.end()
    if len(words) > MAX_TOKENS:
        raise ValueError(f"text exceeds {MAX_TOKENS} lexical tokens; nothing was truncated")
    return words


def anchors(instruction, words, frequent):
    present = {w for w, *_ in words}
    return list(dict.fromkeys(m[0] for i,m in enumerate(TOKEN.finditer(instruction))
                              if m[0][0].isupper() and m[0].casefold() not in frequent
                              and (i != 0 or m[0] in present)))


def features(words, anchor, frequent):
    """Local syntax and distance to the named entry, not topic, answer, or a parsed relation."""
    clause = words[anchor][3]
    same = [i for i,w in enumerate(words) if w[3] == clause]
    shapes = {}
    for i in same:
        word = words[i][0]
        shapes[i] = ("@" if i == anchor else word.casefold() if word.casefold() in frequent or not word.isalnum()
                     else "Aa" if word[0].isupper() else "0" if word[0].isdigit() else "xx")
    for i in same:
        window = [shapes.get(i+j, "#") for j in range(-3,4)]
        side = "left" if i < anchor else "right" if i > anchor else "anchor"
        fs = ["side:"+side, "distance:"+str(max(-9,min(9,i-anchor))), "shape:"+shapes[i]+":"+side]
        fs += [f"{j}:{w}" for j,w in enumerate(window)]
        fs += [f"{j}:{a}/{b}" for j,(a,b) in enumerate(zip(window,window[1:]))]
        yield i, fs


def reader_config(vocab):
    return dict(vocab_size=len(vocab)+1, n_classes=3, dim=16, hidden=32, seed=67)


def writer_config(tok):
    return {**lm.config(tok.vocab_size), "seed": 67}


def find_span(model, vocab, words, anchor, frequent):
    tagged = [(i,model.predict([vocab.get(f,0) for f in fs])) for i,fs in features(words,anchor,frequent)]
    starts = [i for i,label in tagged if label == 1]
    inside = [i for i,label in tagged if label == 2]
    if len(starts) != 1 or inside != list(range(starts[0]+1, starts[0]+1+len(inside))):
        return None
    first, last = starts[0], starts[0]+len(inside)
    if first <= anchor <= last or not (words[first][0][0].isalnum() and words[last][0][-1].isalnum()):
        return None
    return words[first][1], words[last][2]


def bind(codec, instruction, evidence):
    words, positions = [], {}
    memory = []
    for edge in evidence:
        for key in ("entry","value"):
            word = edge[key]
            if word not in positions:
                words.append(word)
                positions[word] = []
            pos = tuple(edge[key+"_span"])
            if pos not in positions[word]:
                positions[word].append(pos)
            memory.append(codec.tok.vocab_size+words.index(word))
    mapping = {w: codec.tok.vocab_size+i for i,w in enumerate(words)}
    ids = (codec.tok.bos_id, *codec._encode(instruction,mapping,compact=True), codec.tok.special_id("<|document|>"),
           *memory, codec.tok.special_id("<|answer|>"))
    if len(ids) >= writer_config(codec.tok)["block_size"]:
        raise ValueError("instruction exceeds writer context; nothing was truncated")
    return lm.Prompt(ids, tuple(words), positions)


def encode_target(codec, prompt, text):
    pattern = re.compile(r"(?<!\w)(?:"+"|".join(re.escape(w) for w in sorted(prompt.words,key=len,reverse=True))+r")(?!\w)")
    ids, end = [], 0
    for m in pattern.finditer(text):
        ids += codec._encode(text[end:m.start()], {}, compact=False)
        ids.append(codec.tok.vocab_size+prompt.words.index(m[0]))
        end = m.end()
    return [*ids,*codec._encode(text[end:], {}, compact=False),codec.tok.eos_id]


@dataclass
class Writer:
    reader: MLPClassifier
    vocab: dict
    model: TinyGPT
    codec: lm.Codec

    def draft(self, instruction, document, limit=lm.MAX_NEW):
        if (not isinstance(instruction,str) or not instruction.strip() or not isinstance(document,str)
                or max(len(instruction),len(document)) > lm.MAX_CHARS or type(limit) is not int or not 1 <= limit <= lm.MAX_NEW):
            raise ValueError("invalid input length or output budget for GI-02")
        words = tokenize(document)
        terms = anchors(instruction,words,self.codec.frequent)
        evidence = []
        if 1 <= len(terms) <= 2:
            for term in terms:
                occur = [i for i,w in enumerate(words) if w[0] == term]
                # Do not silently choose between repeated (possibly conflicting) mentions.
                if len(occur) != 1:
                    break
                i = occur[0]
                span = find_span(self.reader,self.vocab,words,i,self.codec.frequent)
                if span is None:
                    break
                evidence.append({"entry": term, "entry_span": words[i][1:3], "value": document[slice(*span)],
                                 "value_span": span})
            else:
                return {**lm.decode_prompt(self.model,self.codec,bind(self.codec,instruction,evidence),limit),
                        "evidence": evidence}
        return {"status": "insufficient", "text": None, "verified": False, "evidence": evidence}


def load(directory):
    directory = Path(directory)
    doc = json.loads(lm._read(directory/"spans.json",256*1024))
    if (not isinstance(doc,dict) or set(doc) != {"version","tokenizer","frequent","features","reader","writer"}
            or doc["version"] != "GI-02"):
        raise ValueError("invalid GI-02 manifest")
    codec = lm.read_codec(doc["tokenizer"],doc["frequent"],True)
    fs = doc["features"]
    if (not isinstance(fs,list) or not 1 <= len(fs) <= 4096 or
            any(not isinstance(f,str) or len(f)>150 for f in fs) or fs != sorted(set(fs))):
        raise ValueError("invalid GI-02 reader features")
    vocab = {f:i for i,f in enumerate(fs,1)}
    models = []
    for key,cls,cfg in (("reader",MLPClassifier,reader_config(vocab)),("writer",TinyGPT,writer_config(codec.tok))):
        raw = lm._read(directory/(key+".gnnw"),1024*1024)
        if digest(raw) != doc[key]:
            raise ValueError(f"GI-02 {key} weights differ from manifest")
        model = loads(raw)
        if type(model) is not cls or model.config != cfg:
            raise ValueError(f"incompatible GI-02 {key} architecture")
        models.append(model)
    return Writer(models[0],vocab,models[1],codec)
