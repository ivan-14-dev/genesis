"""Optional lexical choice of an illustrated instruction. The frozen GPT still writes every token."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import re
import unicodedata

from . import instruction as lm
from .instruction_adaptation import iter_examples


def words(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c)))


def features(tokens):
    return set(tokens) | {a + " " + b for a, b in zip(tokens, tokens[1:])}


@dataclass
class Wording:
    representatives: list
    familiar: set
    hints: dict
    context: set
    source_hash: str

    @classmethod
    def load(cls, path, codec, block_size):
        groups, names = defaultdict(dict), defaultdict(set)
        h = hashlib.sha256()
        for row, _, raw in iter_examples(path, codec, block_size):
            h.update(raw)
            name, q = row.get("document", ""), row["instruction"]
            if (not name.isidentifier() or len(name) > 64
                    or re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q, flags=re.IGNORECASE)):
                continue
            slots = tuple(re.split(r"(?<!\w)" + re.escape(name) + r"(?!\w)", row["answer"]))
            if len(slots) < 2:
                continue
            if slots not in groups and len(groups) >= 64:
                raise ValueError("too many example formats for the wording index (limit 64)")
            groups[slots].setdefault(q, None)
            names[slots].add(name)
        prompts = [list(qs) for sig, qs in groups.items() if len(names[sig]) >= 2 and len(qs) >= 2]
        if len(prompts) < 2:
            raise ValueError("wording needs at least two contrasting formats with multiple names and instructions")
        counts = [Counter(f for q in qs for f in features(words(q))) for qs in prompts]
        owners = defaultdict(list)
        for i, bag in enumerate(counts):
            for f in bag:
                owners[f].append(i)
        hints = {f: ids[0] for f, ids in owners.items()
                 if len(ids) == 1 and counts[ids[0]][f] >= 2 and (" " in f or len(f) >= 3)}
        context = {f for f, ids in owners.items() if len(ids) == len(counts) and " " not in f and len(f) >= 5}
        use = Counter(q for qs in prompts for q in qs)
        representatives = [next((q for q in qs if use[q] == 1), None) for qs in prompts]
        if None in representatives or not hints or not context:
            raise ValueError("the illustrated formats have no distinct instructions or usable contrasting evidence")
        return cls(representatives, set(use), hints, context, h.hexdigest())

    def select(self, instruction, document):
        if not document.isidentifier() or len(document) > 64:
            return None, "outside_source_shape"
        if instruction in self.familiar:
            return None, "illustrated"
        tokens = words(instruction)
        # Conservative French guard: an isolated operation word does not resolve negation or chaining.
        if set(tokens) & {"ne", "n", "non", "pas", "ni", "sans", "sauf", "jamais", "plutot", "puis", "ensuite"}:
            return None, "qualified_request"
        if not self.context.intersection(tokens):
            return None, "no_shared_context"
        votes = {self.hints[f] for f in features(tokens) if f in self.hints}
        if len(votes) != 1:
            return None, "ambiguous" if votes else "no_contrast"
        return self.representatives[votes.pop()], "rephrased"

    def draft(self, model, codec, instruction, document, limit=lm.MAX_NEW):
        original = codec.prompt(instruction, document)
        q, why = self.select(instruction, document)
        prompt = original if q is None else codec.prompt(q, document)
        return {**lm.decode_prompt(model, codec, prompt, limit),
                "wording": {"status": why, "instruction_used": instruction if q is None else q,
                            "examples_sha256": self.source_hash}}
