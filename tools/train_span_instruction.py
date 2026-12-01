"""Fit the GI-02 evidence tagger and open writer on synthetic training texts only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time

from genesis.lm import instruction as lm, span_instruction as si
from genesis.nn.models import MLPClassifier, TinyGPT
from genesis.nn.optim import AdamW, cosine_lr
from genesis.nn.serialize import digest, save
from genesis.nn.tensor import cross_entropy, embedding, scale
from tools.contrast_reading import limit_training_memory
from tools.train_instruction import prepare, training_groups


def groups():
    for i, original in enumerate(training_groups()):
        (qa, _, x), (qb, _, y) = original[0], original[4]
        # The synthetic names occur in their direct question and document, unlike the question opener.
        a, b = [next(w for w,*_ in si.tokenize(q)[1:] if w[0].isupper()) for q in (qa,qb)]
        if i%4 == 0:
            x, y = "reflet de "+x, "éclat de "+y
        if i%5 == 0:
            x, y = x.capitalize(), y.capitalize()
        def line(n,v):
            return (f"Le repère {n} correspond à {v}.", f"Sous la rubrique {n}, on retrouve « {v} ».",
                    f"« {v} » sert de désignation pour {n}.", f"Près de {n}, on a inscrit {v}.",
                    f"La notice associe {n} au libellé {v}.", f"La mention {v} désigne {n}.",
                    f"Sur la fiche de {n} figure {v}.", f"{v} est le nom retenu pour {n}.")[i%8]
        lines = [line(a,x), line(b,y)]
        if i%3:
            lines.reverse()
        extra_doc = ("Note provisoire. " if i%2 else "")+" ".join(lines)
        extra = []
        for n,v,m,w in ((a,x,b,y),(b,y,a,x)):
            extra.extend([
                ((f"Que précise la note pour {n} ?", f"Quel libellé correspond à {n} ?")[i%2], extra_doc, v),
                (f"Propose un titre pour {n}.", extra_doc, f"{n} — {v}"),
                (f"Présente en une phrase la mention de {n}.", extra_doc, f"Pour {n}, on retient {v}."),
                (f"Dresse une liste pour {n} puis {m}.", extra_doc, f"- {n} : {v}\n- {m} : {w}")])
        yield original[:8], extra


def annotation(doc, entry, value):
    def unique(text):
        hits = list(re.finditer(r"(?<!\w)"+re.escape(text)+r"(?!\w)", doc))
        if len(hits) != 1:
            raise ValueError(f"ambiguous supervision for {text}")
        return hits[0].span()
    return {"entry": entry, "value": value, "entry_span": unique(entry), "value_span": unique(value)}


def examples(codec, blocks):
    tagging, writing = [], []
    for group in blocks:
        for rows in group:
            direct = {}
            for q,doc,value in (rows[0],rows[4]):
                words = si.tokenize(doc)
                terms = si.anchors(q,words,codec.frequent)
                if len(terms) != 1:
                    raise ValueError("ambiguous training anchor")
                term = terms[0]
                edge = direct[term] = annotation(doc,term,value)
                anchor = next(i for i,w in enumerate(words) if w[1:3] == edge["entry_span"])
                left,right = edge["value_span"]
                for i,fs in si.features(words,anchor,codec.frequent):
                    start,end = words[i][1:3]
                    tagging.append((fs,1 if start == left else 2 if left < start and end <= right else 0))
                blank = si.tokenize(f"La fiche de {term} reste vide.")
                blank_anchor = next(i for i,w in enumerate(blank) if w[0] == term)
                tagging.extend((fs,0) for _,fs in si.features(blank,blank_anchor,codec.frequent))
            for q,doc,answer in rows:
                terms = si.anchors(q,si.tokenize(doc),codec.frequent)
                prompt = si.bind(codec,q,[direct[t] for t in terms])
                ids = (*prompt.ids,*si.encode_target(codec,prompt,answer))
                if len(ids)-1 > si.writer_config(codec.tok)["block_size"]:
                    raise ValueError("writer training sequence exceeds context")
                writing.append((ids,len(prompt.ids)-1))
    return tagging, writing


def train(out):
    cap = limit_training_memory()
    import resource

    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    blocks = list(groups())
    tok, frequent = prepare([a+b for a,b in blocks])
    codec = lm.Codec(tok,frequent,True)
    tagging, writing = examples(codec,blocks)
    vocab = {f:i for i,f in enumerate(sorted({f for fs,_ in tagging for f in fs}),1)}
    by_label = [[],[],[]]
    for fs,label in tagging:
        by_label[label].append([vocab[f] for f in fs])
    reader = MLPClassifier(**si.reader_config(vocab))
    writer = TinyGPT(**si.writer_config(tok))
    rng = random.Random(67)
    steps = 1152
    for model in (reader, writer):
        rate = 0.009 if model is reader else 0.004
        opt = AdamW(model.parameters(),lr=rate)
        for step in range(steps):
            opt.lr = cosine_lr(step,steps,rate,warmup=25)
            opt.zero_grad()
            if model is reader:
                for label in (0,0,0,0,1,1,2,2):
                    scale(reader.loss(rng.choice(by_label[label]),label),1/8).backward()
            else:
                for seq,begin in rng.sample(writing,4):
                    logits = embedding(writer.forward(seq[:-1]),range(begin,len(seq)-1))
                    scale(cross_entropy(logits,seq[begin+1:]),0.25).backward()
            opt.step()
    manifest = {"version":"GI-02","features":sorted(vocab),"tokenizer":tok.to_dict(),"frequent":frequent,
                "writer":save(writer,str(out/"writer.gnnw")),"reader":save(reader,str(out/"reader.gnnw"))}
    encoded = json.dumps(manifest,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n"
    (out/"spans.json").write_text(encoded,encoding="utf-8")
    report = {"version":"GI-02","steps_per_model":steps,"writer_examples":len(writing),
              "reader_token_labels":list(map(len,by_label)), "parameters":[reader.n_params(),writer.n_params()],
              "manifest_sha256":digest(encoded.encode()),"trainer_sha256":digest(Path(__file__).read_bytes()),
              "seconds":round(time.monotonic()-start,2),"as_limit_bytes":cap,"threads":1,
              "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/"entrainement.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    print(json.dumps(train(parser.parse_args().out),indent=2))
