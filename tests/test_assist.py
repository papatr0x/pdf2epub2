"""Local-model helpers, with a scripted stand-in for the model (standard library only).

Run with: uv run python -m unittest discover tests
"""

import unittest
from pathlib import Path

from pdf2epub.assist import decide, heading_answer, hyphen_answer, report


class FakeModel:
    """Answers each prompt with the first reply whose key appears in it."""

    name = "fake"

    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    def ask(self, prompt: str, images=None, max_tokens: int = 60) -> str:
        return next((r for k, r in self.replies.items() if k in prompt), "")


def hyphen_case(key: str, context: str) -> dict:
    return {"type": "hyphen", "key": key, "context": context, "default": "join"}


class ChoiceModel(FakeModel):
    """Picks ``choose`` in the spelling question, whatever its order; yes/no as given."""

    def __init__(self, choose: str | None, replies: dict[str, str] | None = None):
        super().__init__(replies or {})
        self.choose = choose

    def ask(self, prompt: str, images=None, max_tokens: int = 60) -> str:
        if "Answer A or B" in prompt:
            if self.choose is None:
                return "I am not sure."
            a = prompt.split('(A) "')[1].split('"')[0]
            return "The usual English spelling is **(A" if a == self.choose else "**(B)**"
        return super().ask(prompt, images, max_tokens)


class Hyphens(unittest.TestCase):
    def test_keep_when_the_hyphened_spelling_is_picked_both_ways(self):
        case = hyphen_case("the-art", "…about the state-of-the-|art should…")
        self.assertEqual(hyphen_answer(ChoiceModel("state-of-the-art"), case), "keep")

    def test_join_needs_the_yes_no_questions_too(self):
        # "countercyclical" was picked for the book's "counter-cyclical"; the yes/no
        # questions say yes to both spellings, so the case stays open
        case = hyphen_case("counter-cyclical", "…a counter-|cyclical policy…")
        both = {'"countercyclical"': "Yes", '"counter-cyclical"': "Yes"}
        self.assertIsNone(hyphen_answer(ChoiceModel("countercyclical", both), case))
        case = hyphen_case("trans-lations", "…synthesize the trans-|lations into…")
        sure = {'"translations"': "Yes", '"trans-lations"': "No"}
        self.assertEqual(hyphen_answer(ChoiceModel("translations", sure), case), "join")

    def test_no_pick_is_no_answer(self):
        self.assertIsNone(hyphen_answer(ChoiceModel(None), hyphen_case("sub-groups", "…between sub-|groups of…")))

    def test_page_image_only_when_the_words_leave_it_open(self):
        class PageModel(ChoiceModel):  # unsure on the words; sure with the page in view
            def __init__(self):
                super().__init__(None)
                self.images = []

            def ask(self, prompt, images=None, max_tokens=60):
                self.images.append(images)
                self.choose = "sub-groups" if images else None
                return super().ask(prompt, images, max_tokens)
        model = PageModel()
        case = hyphen_case("sub-groups", "…between sub-|groups of…")
        self.assertEqual(hyphen_answer(model, case, "page.png"), "keep")
        self.assertEqual(model.images, [None, None, ["page.png"], ["page.png"]])
        sure = ChoiceModel("state-of-the-art")
        self.assertEqual(hyphen_answer(sure, hyphen_case("the-art", "…state-of-the-|art…"), "page.png"), "keep")

    def test_words_are_asked_as_printed(self):
        """The prompt carries the printed halves (case kept), not the lowercase key."""
        case = hyphen_case("kun-schak", "…led by Leopold Kun-|schak, promoted…")
        model = ChoiceModel("Kunschak", {'"Kunschak"': "yes", '"Kun-schak"': "no"})
        self.assertEqual(hyphen_answer(model, case), "join")
        case = hyphen_case("nondefect-prone", "…‘defect-prone/nondefect-|prone’ functional…")
        self.assertEqual(hyphen_answer(ChoiceModel("nondefect-prone"), case), "keep")

    def test_hand_decisions_win(self):
        overrides = {"hyphenation": {"trans-lations": "keep"}}
        model = ChoiceModel("translations", {'"translations"': "yes", '"trans-lations"': "no"})
        asked = decide([hyphen_case("trans-lations", "…the trans-|lations…")], overrides, "Book", model)
        self.assertEqual(asked, [])
        self.assertEqual(overrides["hyphenation"]["trans-lations"], "keep")


class Headings(unittest.TestCase):
    def test_model_only_names_the_proper_nouns(self):
        case = {"type": "heading_case", "key": "the medici, 1434–1737"}
        model = FakeModel({"medici": "Medici"})
        self.assertEqual(heading_answer(model, case, "A History"), "The Medici, 1434–1737")

    def test_names_match_through_punctuation(self):
        """Regression: a word printed with a comma or quotes, or named with markup,
        was not matched."""
        case = {"type": "heading_case", "key": "“golden prague,” 1346–1378"}
        model = FakeModel({"prague": "**Prague.**"})
        self.assertEqual(heading_answer(model, case, "A History"), "“Golden Prague,” 1346–1378")

    def test_none_gives_sentence_case(self):
        case = {"type": "heading_case", "key": "culture wars, 1927–1938"}
        self.assertEqual(heading_answer(FakeModel({"culture": "none"}), case, "A History"), "Culture wars, 1927–1938")


class Report(unittest.TestCase):
    def test_report_lists_what_is_pending(self):
        asked = [{"type": "hyphen", "key": "a-b", "context": "…a-|b…", "answer": None}]
        self.assertIn("0 decided, 1 left pending", report(asked, "fake"))


class BreakImage(unittest.TestCase):
    def test_lines_around_the_break_are_pictured(self):
        import tempfile

        import pymupdf

        from pdf2epub.assist import break_image
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        for k, line in enumerate(["a line before the break comes", "the readers of both sub-",
                                  "groups said so in the end", "and a line after it"]):
            page.insert_text((50, 100 + 12 * k), line, fontname="tiro", fontsize=10)
        tmp = Path(tempfile.mkdtemp())
        doc.save(tmp / "b.pdf")
        case = dict(hyphen_case("sub-groups", "…both sub-|groups said…"), page=0)
        out = break_image(tmp / "b.pdf", case, tmp / "b.png")
        self.assertEqual(out, str(tmp / "b.png"))
        self.assertTrue((tmp / "b.png").exists())
        self.assertIsNone(break_image(tmp / "b.pdf", dict(case, page=None), tmp / "c.png"))


if __name__ == "__main__":
    unittest.main()
