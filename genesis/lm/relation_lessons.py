"""Induce flat fact frames and question plans from small, local teaching graphs."""
from __future__ import annotations

from collections import defaultdict
import re

from . import relation_reader as rr


def align(parts, arguments):
    replacements = {}
    covered = set()
    for words, marker in arguments:
        positions = [i for i in range(len(parts)) if parts[i:i + len(words)] == words]
        if len(positions) != 1:
            raise ValueError("demonstration must uniquely align each argument")
        i = positions[0]
        span = set(range(i, i + len(words)))
        if covered & span:
            raise ValueError("overlapping argument annotations")
        covered.update(span)
        replacements[i] = marker
    pattern = " ".join(replacements.get(i, w) for i, w in enumerate(parts)
                       if i in replacements or i not in covered)
    return pattern, min(replacements)


def fact_frame(sentence, triple):
    left, relation, right = triple
    parts = rr.tokens(sentence)
    a, b = rr.tokens(left), rr.tokens(right)
    kinds = rr.slot_type(a), rr.slot_type(b)
    if not all(kinds):
        raise ValueError("unsupported annotated noun phrase")
    frame, first = align(parts, ((a, kinds[0]), (b, kinds[1])))
    reverse = parts[first:first + len(b)] == b
    return frame, f"{relation}:{int(reverse)}"


def question_frame(question, graph, answer):
    parts = rr.tokens(question)
    candidates = []

    def visit(nodes, path):
        if path and nodes[-1] == answer:
            candidates.append((nodes, path))
        elif len(path) < 3:
            for a, rel, b in graph:
                if a == nodes[-1] and b not in nodes:
                    visit((*nodes, b), (*path, rel))

    for anchor in sorted({a for a, _, _ in graph if a in parts}):
        visit((anchor,), ())
    if len(candidates) != 1:
        raise ValueError("question demonstration does not identify a unique anchor and path")
    nodes, path = candidates[0]
    arguments = [((nodes[0],), "@start")]
    step = -1
    for i, node in enumerate(nodes[1:]):
        group = node.split()
        if rr.slot_type(group) == "@owned" and group[1] in parts:
            if step >= 0:
                raise ValueError("ambiguous noun-kind constraint in question")
            arguments.append(((group[1],), "@kind"))
            step = i
    frame, _ = align(parts, arguments)
    return frame, [list(path), step]


def agree(table, frame, meaning):
    if table.setdefault(frame, meaning) != meaning:
        raise ValueError(f"inconsistent demonstrations for {frame}")


def _rows(doc, key, width):
    rows = doc[key]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 24:
        raise ValueError(f"a lesson needs 1–24 {key} examples")
    for row in rows:
        if (not isinstance(row, list) or len(row) != width or
                any(not isinstance(s, str) or not s.strip() or len(s) > 256 for s in row)):
            raise ValueError(f"invalid {key} example: expected {width} short strings")
    return rows


def extend(reader, lesson, *, compose=True):
    """Keep earlier meanings; only cross halves licensing the same path and slot placement."""
    if not isinstance(lesson, dict) or set(lesson) != {"facts", "questions"}:
        raise ValueError("lesson needs facts and questions")
    roles, questions, graph = dict(reader.roles), dict(reader.questions), []
    for text, a, rel, b in _rows(lesson, "facts", 4):
        if not re.fullmatch(r"[a-z_]{1,32}", rel):
            raise ValueError("invalid lesson relation name")
        triple = (" ".join(rr.tokens(a)), rel, " ".join(rr.tokens(b)))
        agree(roles, *fact_frame(text.removesuffix("."), triple))
        if triple not in graph:
            graph.append(triple)
    families = defaultdict(list)
    for first, last, value in _rows(lesson, "questions", 3):
        frame, plan = question_frame(first + " " + last.removesuffix("?"), graph, " ".join(rr.tokens(value)))
        cut = len(rr.tokens(first))
        left, right = frame.split()[:cut], frame.split()[cut:]
        if not left or not right:
            raise ValueError("both question fragments must contain tokens")
        agree(questions, frame, plan)
        slots = tuple(tuple(t for t in side if t.startswith("@")) for side in (left, right))
        families[tuple(plan[0]), plan[1], slots].append((" ".join(left), " ".join(right)))
    if compose:
        for (path, step, _), examples in families.items():
            for left, _ in examples:
                for _, right in examples:
                    agree(questions, left + " " + right, [list(path), step])
    rr._validate_frames(roles, questions)
    return rr.Reader(roles, questions)
