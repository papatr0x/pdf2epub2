"""Local-model helpers, with a scripted stand-in for the model (standard library only).

Run with: uv run python -m unittest discover tests
"""

import unittest

from pdf2epub.assist import decide, figure_images, heading_answer, hyphen_answer, report


class FakeModel:
    """Answers each prompt with the first reply whose key appears in it."""

    name = "fake"

    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    def ask(self, prompt: str, images=None, max_tokens: int = 60) -> str:
        return next((r for k, r in self.replies.items() if k in prompt), "")


def hyphen_case(key: str, context: str) -> dict:
    return {"type": "hyphen", "key": key, "context": context, "default": "join"}


class Hyphens(unittest.TestCase):
    def test_decided_only_when_both_questions_agree(self):
        case = hyphen_case("trans-lations", "…synthesize the trans-|lations into…")
        both = {'"translations"': "Yes", '"trans-lations"': "No"}
        self.assertEqual(hyphen_answer(FakeModel(both), case), "join")
        keep = {'"metaanalysts"': "no", '"meta-analysts"': "yes."}
        self.assertEqual(hyphen_answer(FakeModel(keep), hyphen_case("meta-analysts", "…for meta-|analysts, as…")), "keep")
        unsure = {'"translations"': "Yes", '"trans-lations"': "Yes"}
        self.assertIsNone(hyphen_answer(FakeModel(unsure), case))

    def test_words_are_asked_as_printed(self):
        """The prompt carries the printed halves (case kept), not the lowercase key."""
        case = hyphen_case("kun-schak", "…led by Leopold Kun-|schak, promoted…")
        model = FakeModel({'"Kunschak"': "yes", '"Kun-schak"': "no"})
        self.assertEqual(hyphen_answer(model, case), "join")

    def test_hand_decisions_win(self):
        overrides = {"hyphenation": {"trans-lations": "keep"}}
        model = FakeModel({'"translations"': "yes", '"trans-lations"': "no"})
        asked = decide([hyphen_case("trans-lations", "…the trans-|lations…")], overrides, "Book", model)
        self.assertEqual(asked, [])
        self.assertEqual(overrides["hyphenation"]["trans-lations"], "keep")


class Headings(unittest.TestCase):
    def test_model_only_names_the_proper_nouns(self):
        case = {"type": "heading_case", "key": "the babenbergs, 1000–1278"}
        model = FakeModel({"babenbergs": "Babenbergs"})
        self.assertEqual(heading_answer(model, case, "Austria"), "The Babenbergs, 1000–1278")

    def test_none_gives_sentence_case(self):
        case = {"type": "heading_case", "key": "culture wars, 1927–1938"}
        self.assertEqual(heading_answer(FakeModel({"culture": "none"}), case, "Austria"), "Culture wars, 1927–1938")


class Figures(unittest.TestCase):
    def test_only_cropped_renders_are_checked(self):
        cap = [{"t": "Fig. 1.1", "s": "b"}, {"t": " A plot", "s": ""}]
        doc = {"sections": [{"blocks": [
            {"t": "fig", "caption": cap, "images": [{"src": "images/p025-map.png"}, {"src": "images/p025-map1.png"}]},
            {"t": "fig", "caption": [], "images": [{"src": "images/p006-0.jpg"}]},  # embedded photo
            {"t": "p", "runs": []},
        ]}]}
        found = figure_images(doc)
        self.assertEqual([(f["pno"], f["src"]) for f in found], [(25, "images/p025-map.png"), (25, "images/p025-map1.png")])
        self.assertEqual(found[0]["caption"], "Fig. 1.1 A plot")

    def test_report_lists_flags_and_pending(self):
        asked = [{"type": "hyphen", "key": "a-b", "context": "…a-|b…", "answer": None}]
        flags = [{"page": 26, "src": "images/p025-map.png", "caption": "Fig. 1.1", "model": "cut: top | left"}]
        text = report(asked, flags, 2, "fake")
        self.assertIn("0 decided, 1 left pending", text)
        self.assertIn("2 checked, 1 may be cut", text)
        self.assertIn("cut: top / left", text)


if __name__ == "__main__":
    unittest.main()
