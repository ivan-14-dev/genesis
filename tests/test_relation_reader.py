import json
from pathlib import Path
import tempfile
import unittest

from genesis.lm import relation_reader as rr
from tools.evaluate_relation_reader import grade
from tools.train_relation_reader import fact_frame, question_frame


MODEL = Path(__file__).resolve().parents[1] / "docs/science/relations-r02/reader"


class Induction(unittest.TestCase):
    def test_role_orientation_and_noun_identity(self):
        frame, label = fact_frame("Le plan de Tera revient à Ania", ("ania", "affecte", "le plan de tera"))
        reader = rr.Reader({frame: label}, {})
        self.assertEqual(reader.extract(rr.tokens("La carte de Rilo revient à Kera")),
                         ("kera", "affecte", "la carte de rilo"))
        self.assertIsNone(reader.extract(rr.tokens("La carte de Rilo ne revient pas à Kera")))

    def test_question_path_inferred_not_supplied(self):
        graph = [("ila", "garde", "le vase de tor"), ("le vase de tor", "origine", "tolis"),
                 ("ila", "aime", "soran")]
        self.assertEqual(question_frame("Pour Ila, d'où vient le vase", graph, "tolis"),
                         ("pour @start , d'où vient le @kind", [["garde", "origine"], 0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            question_frame("Pour Ila, d'où vient le vase", [*graph, ("soran", "origine", "tolis")], "tolis")


class FrozenReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = rr.load_bundle(MODEL)

    def test_exact_source_spans_and_no_carry_over(self):
        q = "Quel est le contenu du pli reçu par Maël ?"
        text = f"  Duval se trouve dans le pli de Loïc;\n Le pli de Loïc revient à Maël. {q}"
        pred = self.reader.answer(text)
        self.assertEqual((pred["answer"], [e["source"]["id"] for e in pred["proof"]]), ("duval", [2, 1]))
        for e in pred["proof"]:
            src = e["source"]
            self.assertEqual(src["text"], text[src["start"]:src["end"]])
        self.assertEqual(self.reader.answer("Le pli de Loïc revient à Maël. " + q)["status"], "missing")

    def test_object_kind_branch_and_unread_fact(self):
        q = "Quel matériau Maia trouvera-t-elle dans son pli ?"
        item = "Maia reçoit le pli de Jano. "
        self.assertEqual(self.reader.answer(item + "Le sac de Jano contient du grès. " + q)["status"], "missing")
        known = item + "Le pli de Jano contient du grès. "
        self.assertEqual(self.reader.answer(known + q.replace("son pli", "son sac"))["status"], "missing")
        pred = self.reader.answer(known + "Maia reçoit le pli de Rino. " + q)
        self.assertEqual((pred["status"], pred["answer"], len(pred["alternatives"])), ("ambiguous", None, 2))
        pred = self.reader.answer(known + "Sauf que le second envoi annule le premier. " + q)
        self.assertEqual((pred["status"], pred["source"]["id"], pred["answer"]), ("unsupported_fact", 3, None))
        self.assertEqual(self.reader.answer(known + item + q)["answer"], "grès")

    def test_question_in_middle_and_oversize_never_truncated(self):
        text = "Maia reçoit le pli de Jano. Quel matériau Maia trouvera-t-elle dans son pli ?"
        for malformed in (text + " Note.", text + " reste", text + (" " * rr.MAX_CHARS), text.replace(". ", ".. ")):
            self.assertEqual(self.reader.answer(malformed)["status"], "format")

    def test_bundle_rejects_mismatched_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "reader.json").write_bytes((MODEL / "reader.json").read_bytes())
            (dest / "roles.gnnw").write_bytes(b"not the frozen model")
            with self.assertRaisesRegex(ValueError, "weights differ"):
                rr.load_bundle(dest)

    def test_grader_rejects_reversed_or_misattributed_proof(self):
        text = ("Le carnet de Nin revient à Aki. Le carnet de Nin contient du sable. "
                "Quel matériau Aki trouvera-t-elle dans son carnet ?")
        pred = self.reader.answer(text)
        proof = json.loads(json.dumps(pred["proof"]))
        self.assertEqual(grade(pred, "answered", "sable", proof), (True, True))
        self.assertEqual(grade(pred, "answered", "sable", proof[::-1]), (True, False))
        proof[0]["source"]["start"] += 1
        self.assertEqual(grade(pred, "answered", "sable", proof), (True, False))
