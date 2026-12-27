"""Reading short stories: sentences become events, questions become queries on what was read.

Two parts, kept apart so that what is given and what is learned stay visible:

* **Frames are learned from demonstrations.** A demonstration pairs a sentence with its meaning, an operator and
  its arguments (``"Mary moved to the bathroom."`` → ``move(mary, bathroom)``). The words of each argument are
  aligned with the sentence and replaced by slots; the rest becomes the frame (``$1 moved to the $2``). A new
  sentence is read only if a learned frame matches it word for word around its slots, with new names in the
  slots. Nothing else is guessed: an unknown sentence is reported as such and the reader abstains.
* **Operators are innate and declared** (``OPERATORS``): where a person or an object is over time, who holds
  what, who gave what to whom, class membership and the properties a class shares, spatial and size relations
  with their transitive consequences. They contain no knowledge of any particular world; the stories supply it.

Like the rest of GENESIS, the reader answers only from what it read in this conversation, says "unknown" when the
story does not decide, and keeps the facts each answer used. See ``docs/EVALUATION.md`` for what it covers.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .language import fold

MAX_SLOT_TOKENS = 4
MAX_FACTS = 2000

# Designer-provided and declared: operators the reader can apply. Each takes the words a frame captured.
OPERATORS = {
    "move": "a person goes to a place (the latest move holds)",
    "at": "a person is in a place",
    "not_at": "a person is not in a place",
    "either": "a person is in one of two places",
    "take": "a person picks up an object (it then goes where they go)",
    "drop": "a person puts an object down where they are",
    "give": "a person gives an object to another person",
    "isa": "an individual belongs to a class",
    "afraid": "members of a class are afraid of members of another class",
    "prop": "an individual has a property (a colour)",
    "rel": "a place or shape lies in a direction from another (north of, above, to the left of)",
    "fits": "something fits in something else (it is smaller)",
    "bigger": "something is bigger than something else",
}
QUESTIONS = {
    "where": "where a person or an object is now",
    "where_before": "where a person or an object was just before a given place",
    "is_at": "whether a person is in a place: yes, no or maybe",
    "count": "how many objects a person holds",
    "holding": "which objects a person holds",
    "fear_of": "what an individual is afraid of",
    "colour_of": "the colour of an individual, from the members of its class",
    "what_rel": "what lies in a direction from something",
    "rel_what": "what something lies in a direction from",
    "is_rel": "whether one thing lies in a direction from another",
    "path": "the directions from one place to another",
    "fits_q": "whether something fits in something else",
    "bigger_q": "whether something is bigger than something else",
    "giver": "who gave an object (to someone)",
    "receiver": "who received an object (from someone)",
    "gift": "what a person gave to another",
}
# Declared: opposite directions, and the axis and sign of each direction on a plane.
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east",
            "above": "below", "below": "above", "left": "right", "right": "left"}
AXIS = {"north": (0, 1), "south": (0, -1), "east": (1, 1), "west": (1, -1),
        "above": (0, 1), "below": (0, -1), "right": (1, 1), "left": (1, -1)}
PATH_LETTER = {"north": "n", "south": "s", "east": "e", "west": "w"}
# Declared discourse: markers that only order the story, and times of day that order it explicitly.
DISCOURSE = ("following that", "after that", "afterwards", "afterward", "then", "subsequently", "ensuite",
             "puis", "apres cela", "apres ca")
TIMES = {"yesterday": 0, "this morning": 1, "this afternoon": 2, "this evening": 3,
         "hier": 0, "ce matin": 1, "cet apres-midi": 2, "ce soir": 3}
SINGULAR_PRONOUNS = {"he", "she", "il", "elle"}
PLURAL_PRONOUNS = {"they", "ils", "elles"}
NUMBER_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ARTICLES = {"the", "a", "an", "le", "la", "les", "l", "un", "une"}


def tokens(text: str) -> list:
    t = fold(text).replace("’", "'").replace("'", "' ")
    t = re.sub(r"[.,;:!?]", " ", t)
    return t.split()


def singular(word: str) -> str:
    """Declared English and French plural endings, for class names (mice, wolves, cats, chats)."""
    irregular = {"mice": "mouse", "geese": "goose", "sheep": "sheep", "people": "person"}
    if word in irregular:
        return irregular[word]
    if word.endswith("ves") and len(word) > 4:
        return word[:-3] + "f"
    if word.endswith("aux"):
        return word[:-3] + "al"
    if word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def _strip_articles(words: list) -> str:
    while words and words[0] in ARTICLES:
        words = words[1:]
    return " ".join(words)


def _slot(p):
    """Index of a slot element of a pattern (an int, or ("dir", k) for a slot that takes one direction word)."""
    return p if isinstance(p, int) else p[1] if isinstance(p, tuple) else None


@dataclass
class Frame:
    pattern: tuple  # literal words, slot indices (int) and direction slots (("dir", k))
    op: str
    arity: int
    demos: int = 1

    @property
    def literals(self) -> int:
        return sum(1 for p in self.pattern if isinstance(p, str))

    def text(self) -> str:
        return " ".join(p if isinstance(p, str) else f"${_slot(p) + 1}" + ("<dir>" if isinstance(p, tuple) else "")
                        for p in self.pattern)


def induce_frame(sentence: str, op: str, args: list) -> Frame:
    """The frame of one demonstration: each argument's words, found in the sentence (in any order, without
    overlapping), become a slot numbered as in the meaning."""
    words = tokens(sentence)
    taken: set = set()
    spans = []
    for k, arg in enumerate(args):
        a = tokens(arg)
        for j in range(len(words) - len(a) + 1):
            if words[j:j + len(a)] == a and not taken & set(range(j, j + len(a))):
                spans.append((j, j + len(a), k))
                taken |= set(range(j, j + len(a)))
                break
        else:
            raise ValueError(f"argument {arg!r} not found in {sentence!r}")
    pattern: list = []
    pos = 0
    for s, e, k in sorted(spans):
        pattern += words[pos:s]
        # A direction is a closed class of words (OPPOSITE): its slot takes only one of them, so that two slots
        # side by side ("is the $1 $2 the $3") stay unambiguous.
        pattern.append(("dir", k) if e - s == 1 and words[s] in OPPOSITE else k)
        pos = e
    pattern += words[pos:]
    return Frame(tuple(pattern), op, len(args))


def match(pattern: tuple, words: list, stop: frozenset = frozenset()) -> Optional[list]:
    """Slot fillers if ``words`` fit ``pattern`` exactly (each slot takes 1 to MAX_SLOT_TOKENS words, a direction
    slot exactly one direction word). No filler may contain a word of ``stop``: the words frames are made of
    ("is", "not", "there") belong to the frame, never to a name."""
    n_slots = max((_slot(p) for p in pattern if not isinstance(p, str)), default=-1) + 1
    out: list = [None] * n_slots

    def go(pi: int, wi: int) -> bool:
        if pi == len(pattern):
            return wi == len(words)
        p = pattern[pi]
        if isinstance(p, str):
            return wi < len(words) and words[wi] == p and go(pi + 1, wi + 1)
        if isinstance(p, tuple):
            if wi < len(words) and words[wi] in OPPOSITE:
                out[p[1]] = words[wi:wi + 1]
                return go(pi + 1, wi + 1)
            return False
        for k in range(1, MAX_SLOT_TOKENS + 1):
            if wi + k > len(words) or words[wi + k - 1] in stop:
                break
            out[p] = words[wi:wi + k]
            if go(pi + 1, wi + k):
                return True
        return False

    return out if go(0, 0) else None


class FrameLexicon:
    """Frames induced from demonstrations; a frame is kept only if it reads its own demonstrations back."""

    def __init__(self, demonstrations=()):
        self.frames: dict = {}
        self.stop: frozenset = frozenset()
        for sentence, meaning in demonstrations:
            self.learn(sentence, meaning[0], list(meaning[1:]))

    def learn(self, sentence: str, op: str, args: list) -> Frame:
        if op not in OPERATORS and op not in QUESTIONS:
            raise ValueError(f"unknown operator {op!r}")
        frame = induce_frame(sentence, op, args)
        got = match(frame.pattern, tokens(sentence))
        if got is None or [" ".join(g) for g in got] != [" ".join(tokens(a)) for a in args]:
            raise ValueError(f"frame {frame.text()!r} does not read back its demonstration")
        known = self.frames.get(frame.pattern)
        if known is not None:
            if known.op != op:
                raise ValueError(f"conflicting demonstrations for {frame.text()!r}: {known.op} and {op}")
            known.demos += 1
            return known
        self.frames[frame.pattern] = frame
        self.stop = self.stop | {p for p in frame.pattern if isinstance(p, str)} - ARTICLES
        return frame

    def parse(self, sentence: str) -> Optional[tuple]:
        """(operator, [argument words], frame) of the most specific matching frame, or None."""
        words = tokens(sentence)
        best = None
        for frame in self.frames.values():
            got = match(frame.pattern, words, self.stop)
            if got is not None and (best is None or frame.literals > best[2].literals):
                best = (frame.op, [list(g) for g in got], frame)
        return best


@dataclass
class Story:
    """What one conversation's story said, in reading order."""
    events: list = field(default_factory=list)  # (order, time, op, args)
    last_single: Optional[str] = None
    last_group: list = field(default_factory=list)

    def to_json(self) -> dict:
        return {"events": [list(e) for e in self.events], "last_single": self.last_single,
                "last_group": self.last_group}

    @classmethod
    def from_json(cls, d: Optional[dict]) -> "Story":
        if not d:
            return cls()
        return cls([tuple(e[:3]) + (list(e[3]),) for e in d.get("events", [])], d.get("last_single"),
                   list(d.get("last_group", [])))


class Reader:
    def __init__(self, lexicon: FrameLexicon):
        self.lexicon = lexicon

    # ------------------------------------------------------------------ reading
    def _prepare(self, sentence: str) -> tuple:
        """Leading discourse markers are dropped; a time of day becomes the event's explicit time."""
        t = " ".join(tokens(sentence))
        time = None
        changed = True
        while changed:
            changed = False
            for marker in DISCOURSE:
                if t.startswith(marker + " "):
                    t, changed = t[len(marker) + 1:], True
            for marker, rank in TIMES.items():
                if t.startswith(marker + " "):
                    t, time, changed = t[len(marker) + 1:], rank, True
                elif t.endswith(" " + marker):
                    t, time, changed = t[:-len(marker) - 1], rank, True
        return t, time

    def _people(self, words: list, story: Story) -> list:
        """A slot that names people: names joined by "and"/"et", or a pronoun for the last people named."""
        if len(words) == 1 and words[0] in SINGULAR_PRONOUNS:
            return [story.last_single] if story.last_single else []
        if len(words) == 1 and words[0] in PLURAL_PRONOUNS:
            return list(story.last_group)
        names, cur = [], []
        for w in words:
            if w in ("and", "et"):
                names.append(" ".join(cur))
                cur = []
            else:
                cur.append(w)
        names.append(" ".join(cur))
        return [n for n in names if n]

    def read(self, sentence: str, story: Story) -> Optional[dict]:
        """Reads a statement into the story; None if no frame matches or it is a question."""
        text, time = self._prepare(sentence)
        parsed = self.lexicon.parse(text)
        if parsed is None or parsed[0] in QUESTIONS:
            return None
        op, args, frame = parsed
        if op in ("move", "at", "not_at", "either", "take", "drop", "give"):
            people = self._people(args[0], story)
            if not people:
                return None
            rest = [_strip_articles(a) for a in args[1:]]
            for p in people:
                story.events.append((len(story.events), time, op, [p] + rest))
            if len(people) == 1:
                story.last_single = people[0]
            else:
                story.last_group = people
            if op == "give":
                story.last_single = people[0]
        else:
            story.events.append((len(story.events), time, op, [_strip_articles(a) for a in args]))
        del story.events[:-MAX_FACTS]
        return {"op": op, "args": args, "frame": frame.text()}

    def ask(self, question: str, story: Story) -> Optional[dict]:
        """Answers a question about the story: ``{"answer": word or None, "facts": [...]}``, or None if the
        question has no learned frame."""
        text, _ = self._prepare(question)
        parsed = self.lexicon.parse(text)
        if parsed is None or parsed[0] not in QUESTIONS:
            return None
        op, args, frame = parsed
        a = [_strip_articles(x) for x in args]
        if a and a[0] in SINGULAR_PRONOUNS and story.last_single:
            a[0] = story.last_single
        answer, facts = getattr(self, "_q_" + op)(story, *a)
        return {"op": op, "args": a, "answer": answer, "facts": facts, "frame": frame.text()}

    # ------------------------------------------------------------------ the world the story describes
    @staticmethod
    def _timeline(story: Story) -> list:
        """Events in story time: by their explicit time of day, an event without one taking the time of the
        event read before it; then in reading order."""
        keyed, current = [], -1
        for ev in story.events:
            if ev[1] is not None:
                current = ev[1]
            keyed.append(((current, ev[0]), ev))
        return [ev for _, ev in sorted(keyed, key=lambda t: t[0])]

    def _trace(self, story: Story) -> dict:
        """For every person and object, the places it was in, in order, with the event that put it there."""
        where: dict = {}
        holder: dict = {}
        trace: dict = {}

        def put(x, place, ev):
            if place is not None and (not trace.get(x) or trace[x][-1][0] != place):
                trace.setdefault(x, []).append((place, ev))

        for ev in self._timeline(story):
            _, _, op, args = ev
            if op in ("move", "at"):
                p, place = args
                where[p] = place
                put(p, place, ev)
                for o, h in holder.items():
                    if h == p:
                        put(o, place, ev)
            elif op == "take":
                p, o = args
                holder[o] = p
                put(o, where.get(p), ev)
            elif op == "drop":
                p, o = args
                if holder.get(o) == p:
                    del holder[o]
                put(o, where.get(p), ev)
            elif op == "give":
                p, o, r = args
                holder[o] = r
                put(o, where.get(r), ev)
        return {"trace": trace, "holder": holder, "where": where}

    def _q_where(self, story: Story, x: str):
        tr = self._trace(story)["trace"].get(x)
        return (tr[-1][0], [tr[-1][1]]) if tr else (None, [])

    def _q_where_before(self, story: Story, x: str, place: str):
        tr = self._trace(story)["trace"].get(x, [])
        for i in range(len(tr) - 1, 0, -1):
            if tr[i][0] == place:
                return tr[i - 1][0], [tr[i - 1][1], tr[i][1]]
        return None, []

    def _q_is_at(self, story: Story, p: str, place: str):
        for ev in reversed(self._timeline(story)):
            _, _, op, args = ev
            if args[0] != p:
                continue
            if op in ("move", "at"):
                return ("yes" if args[1] == place else "no"), [ev]
            if op == "not_at":
                if args[1] == place:
                    return "no", [ev]
                return "maybe", [ev]
            if op == "either":
                return ("maybe" if place in args[1:] else "no"), [ev]
        return None, []

    def _held(self, story: Story, p: str) -> list:
        held = []
        for ev in self._timeline(story):
            _, _, op, args = ev
            if op == "take" and args[0] == p and args[1] not in held:
                held.append(args[1])
            elif op == "drop" and args[0] == p and args[1] in held:
                held.remove(args[1])
            elif op == "give":
                if args[0] == p and args[1] in held:
                    held.remove(args[1])
                if args[2] == p and args[1] not in held:
                    held.append(args[1])
            elif op == "take" and args[0] != p and args[1] in held:
                held.remove(args[1])
        return held

    def _q_count(self, story: Story, p: str):
        n = len(self._held(story, p))
        return (NUMBER_WORDS[n] if n < len(NUMBER_WORDS) else str(n)), []

    def _q_holding(self, story: Story, p: str):
        held = self._held(story, p)
        return (",".join(held) if held else "nothing"), []

    def _classes(self, story: Story) -> dict:
        out = {}
        for ev in story.events:
            if ev[2] == "isa":
                out[ev[3][0]] = singular(ev[3][1])
        return out

    def _q_fear_of(self, story: Story, x: str):
        cls = self._classes(story).get(x, singular(x))
        for ev in reversed(story.events):
            if ev[2] == "afraid" and singular(ev[3][0]) == cls:
                return singular(ev[3][1]), [ev]
        return None, []

    def _q_colour_of(self, story: Story, x: str):
        props = {}
        for ev in story.events:
            if ev[2] == "prop":
                props[ev[3][0]] = (ev[3][1], ev)
        if x in props:
            return props[x][0], [props[x][1]]
        classes = self._classes(story)
        cls = classes.get(x)
        if cls is None:
            return None, []
        for ev in reversed(story.events):  # the latest member of the same class whose colour is known
            if ev[2] == "isa" and ev[3][0] != x and classes.get(ev[3][0]) == cls and ev[3][0] in props:
                return props[ev[3][0]][0], [ev, props[ev[3][0]][1]]
        return None, []

    # spatial relations
    def _edges(self, story: Story) -> list:
        """(a, direction, b): a lies in that direction from b, with every stated relation's opposite."""
        out = []
        for ev in story.events:
            if ev[2] == "rel":
                a, d, b = ev[3]
                d = d.split()[-1]
                if d in OPPOSITE:
                    out += [(a, d, b, ev), (b, OPPOSITE[d], a, ev)]
        return out

    def _q_what_rel(self, story: Story, d: str, b: str):
        d = d.split()[-1]
        for a, dd, bb, ev in reversed(self._edges(story)):
            if dd == d and bb == b:
                return a, [ev]
        return None, []

    def _q_rel_what(self, story: Story, a: str, d: str):
        d = d.split()[-1]
        for aa, dd, b, ev in reversed(self._edges(story)):
            if dd == d and aa == a:
                return b, [ev]
        return None, []

    def _q_path(self, story: Story, start: str, goal: str):
        graph: dict = {}
        for a, d, b, ev in self._edges(story):
            if d in PATH_LETTER:
                graph.setdefault(b, []).append((d, a, ev))  # going d from b reaches a
        prev = {start: None}
        todo = deque([start])
        while todo:
            node = todo.popleft()
            if node == goal:
                break
            for d, nxt, ev in graph.get(node, []):
                if nxt not in prev:
                    prev[nxt] = (node, d, ev)
                    todo.append(nxt)
        if goal not in prev:
            return None, []
        steps, facts, node = [], [], goal
        while prev[node] is not None:
            node, d, ev = prev[node]
            steps.append(PATH_LETTER[d])
            facts.append(ev)
        return ",".join(reversed(steps)), list(reversed(facts))

    def _q_is_rel(self, story: Story, a: str, d: str, b: str):
        d = d.split()[-1]
        if d not in AXIS:
            return None, []
        axis, sign = AXIS[d]
        offset: dict = {b: (0, 0)}
        edges = self._edges(story)
        changed = True
        while changed:  # place every shape relative to b, one step per relation
            changed = False
            for x, dd, y, ev in edges:
                if y in offset and x not in offset and dd in AXIS:
                    ax, sg = AXIS[dd]
                    pos = list(offset[y])  # (vertical, horizontal)
                    pos[ax] += sg
                    offset[x] = tuple(pos)
                    changed = True
        if a not in offset:
            return None, []
        v = offset[a][axis] * sign
        return ("yes" if v > 0 else "no"), []

    def _smaller(self, story: Story) -> dict:
        less: dict = {}
        for ev in story.events:
            if ev[2] == "fits":
                less.setdefault(ev[3][0], set()).add(ev[3][1])
            elif ev[2] == "bigger":
                less.setdefault(ev[3][1], set()).add(ev[3][0])
        return less

    def _is_smaller(self, story: Story, a: str, b: str) -> bool:
        less, seen, todo = self._smaller(story), {a}, [a]
        while todo:
            x = todo.pop()
            for y in less.get(x, ()):
                if y == b:
                    return True
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        return False

    def _q_fits_q(self, story: Story, a: str, b: str):
        return ("yes" if self._is_smaller(story, a, b) else "no"), []

    def _q_bigger_q(self, story: Story, a: str, b: str):
        return ("yes" if self._is_smaller(story, b, a) else "no"), []

    # gifts
    def _gifts(self, story: Story) -> list:
        return [ev for ev in self._timeline(story) if ev[2] == "give"]

    def _q_giver(self, story: Story, o: str, r: Optional[str] = None):
        for ev in reversed(self._gifts(story)):
            if ev[3][1] == o and (r is None or ev[3][2] == r):
                return ev[3][0], [ev]
        return None, []

    def _q_receiver(self, story: Story, o: str, p: Optional[str] = None):
        for ev in reversed(self._gifts(story)):
            if ev[3][1] == o and (p is None or ev[3][0] == p):
                return ev[3][2], [ev]
        return None, []

    def _q_gift(self, story: Story, p: str, r: str):
        for ev in reversed(self._gifts(story)):
            if ev[3][0] == p and ev[3][2] == r:
                return ev[3][1], [ev]
        return None, []
