"""Local-model helpers, with a scripted stand-in for the model (standard library only).

Run with: uv run python -m unittest discover tests
"""

import unittest
from pathlib import Path

from pdf2epub.assist import CROP_ROUNDS, CROP_STEP, EDGES, cut_edges, decide, figure_images, fix_crops, heading_answer, hyphen_answer, report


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
        case = {"type": "heading_case", "key": "the babenbergs, 1000–1278"}
        model = FakeModel({"babenbergs": "Babenbergs"})
        self.assertEqual(heading_answer(model, case, "Austria"), "The Babenbergs, 1000–1278")

    def test_names_match_through_punctuation(self):
        """Regression: a word printed with a comma or quotes, or named with markup,
        was not matched."""
        case = {"type": "heading_case", "key": "“red vienna,” 1919–1934"}
        model = FakeModel({"vienna": "**Vienna.**"})
        self.assertEqual(heading_answer(model, case, "Austria"), "“Red Vienna,” 1919–1934")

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
        self.assertIn("2 checked, 0 crop(s) widened, 1 still look cut", text)
        self.assertIn("cut: top / left", text)


    def test_cut_edges_from_the_answer(self):
        self.assertEqual(cut_edges("complete"), [])
        self.assertEqual(cut_edges("**cut: top and left**"), ["top", "left"])
        self.assertEqual(cut_edges("cut: the label is sliced"), list(EDGES))  # no edge named: all
        # regression: a "complete" phrased otherwise was read as a cut
        self.assertEqual(cut_edges("The figure is complete; nothing at the top is cut."), [])
        self.assertEqual(cut_edges('"Complete."'), [])


class Crops(unittest.TestCase):
    """fix_crops with a stand-in for extract: an edge request grows the image only
    when the page has ink beyond that edge."""

    def run_fix(self, replies: list[str], ink: set[str], room: float = 1e9) -> tuple[dict, dict]:
        """`room`: how far the page has ink beyond the inked edges."""
        state = {"w": 100}
        doc = lambda: {"sections": [{"blocks": [{"t": "fig", "caption": [],
                                                  "images": [{"src": "images/p010-map.png", "w": state["w"], "h": 50}]}]}]}
        overrides: dict = {}

        def rebuild():
            grow = overrides.get("figure_crop", {}).get("p010-map.png", {})
            state["w"] = 100 + sum(min(v, room) for e, v in grow.items() if e in ink)

        model = FakeModel({})
        answers = iter(replies)
        self.calls = 0

        def ask(prompt, images=None, max_tokens=60):
            self.calls += 1
            return next(answers, "complete")
        model.ask = ask
        res = fix_crops(model, doc, rebuild, overrides, lambda: None, Path("."))
        return res, overrides

    def test_cut_edge_is_widened_and_kept(self):
        res, overrides = self.run_fix(["cut: right", "complete"], ink={"right"})
        self.assertEqual(len(res["widened"]), 1)
        self.assertEqual(overrides["figure_crop"], {"p010-map.png": {"right": CROP_STEP}})

    def test_wrong_edge_named_then_all_four(self):
        """The model says top, the cut is on the left (a turned map): the first request
        gains nothing, the second asks for every edge; extract moves only the inked one."""
        res, overrides = self.run_fix(["cut: top", "complete"], ink={"left"})
        self.assertEqual(len(res["widened"]), 1)
        self.assertEqual(set(overrides["figure_crop"]["p010-map.png"]), set(EDGES))

    def test_widened_image_is_not_asked_forever(self):
        """Regression: a widened crop the model still calls cut, with no more ink beyond,
        was re-flagged every round. Once a request gains nothing it is done."""
        res, overrides = self.run_fix(["cut: right"] * 10, ink={"right"}, room=CROP_STEP)
        self.assertEqual(len(res["widened"]), 1)
        self.assertEqual(res["findings"], [])
        self.assertEqual(overrides["figure_crop"], {"p010-map.png": {"right": CROP_STEP}})
        self.assertEqual(self.calls, 2)  # first look, one recheck after the change

    def test_requests_stop_at_the_cap(self):
        res, overrides = self.run_fix(["cut: right"] * 10, ink={"right"})
        self.assertEqual(overrides["figure_crop"]["p010-map.png"]["right"], CROP_STEP * CROP_ROUNDS)
        self.assertEqual(len(res["findings"]), 1)  # reported as still cut, not looped on

    def test_false_alarm_leaves_nothing(self):
        res, overrides = self.run_fix(["cut: top"], ink=set())
        self.assertEqual(len(res["dismissed"]), 1)
        self.assertEqual(res["findings"], [])
        self.assertNotIn("figure_crop", overrides)


class Widen(unittest.TestCase):
    def test_edges_stop_at_body_text_and_follow_rotation(self):
        import pymupdf
        from pdf2epub.extract import image_to_page_edges, widen
        region, page = pymupdf.Rect(100, 100, 200, 200), pymupdf.Rect(0, 0, 400, 600)
        text_above = pymupdf.Rect(90, 80, 300, 92)
        self.assertEqual(widen(region, {"top": 30, "right": 10}, [text_above], page), pymupdf.Rect(100, 93, 210, 200))
        self.assertEqual(image_to_page_edges({"top": 5}, 0), {"top": 5})
        self.assertEqual(set(image_to_page_edges({"top": 5}, 90)), {"left"})


def glyph_boxes(page) -> list:
    import pymupdf
    return [(c["c"], pymupdf.Rect(c["bbox"])) for b in page.get_text("rawdict")["blocks"]
            for ln in b["lines"] for s in ln["spans"] for c in s["chars"]]


def furniture(boxes) -> list:
    """As Extractor._page builds it: each glyph box, and its middle to redact."""
    import pymupdf
    return [(r, pymupdf.Rect(r.x0 + .3 * r.width, r.y0 + .3 * r.height, r.x1 - .3 * r.width, r.y1 - .3 * r.height))
            for r in boxes]


class CropRendering(unittest.TestCase):
    """Regressions found on real pages, rebuilt on small synthetic ones."""

    def test_stamp_removal_keeps_a_label_it_brushes(self):
        """Austria Map 6: the download stamp touched the "S" of "SWITZ."; redacting the
        stamp's line box removed the S too. Only the middles of its glyphs go."""
        import pymupdf
        from pdf2epub.extract import furniture_in, has_ink
        page = pymupdf.open().new_page(width=300, height=300)
        page.insert_text((100, 100), "S", fontsize=12)
        page.insert_text((106, 100), "Down", fontsize=12)  # the stamp, 2 pt into the S
        stamp = [r for c, r in glyph_boxes(page) if c != "S"]
        hide = furniture_in(furniture(stamp), pymupdf.Rect(0, 0, 300, 300))
        self.assertTrue(has_ink(page, pymupdf.Rect(100, 88, 102.5, 103), hide))  # the S stays
        self.assertFalse(has_ink(page, pymupdf.Rect(109, 88, 136, 103), hide))  # the stamp goes

    def widen_crop(self, page, region, grow, rows=(), furniture_lines=()):
        from types import SimpleNamespace
        from pdf2epub.extract import Extractor
        ext = SimpleNamespace(furniture=[], furniture_lines=list(furniture_lines), stats={"crops_widened": 0})
        rows = [SimpleNamespace(bbox=tuple(r)) for r in rows]
        return Extractor._widen_crop(ext, page, region, grow, 0, rows)

    def test_inked_edge_moves_and_blank_edge_stays(self):
        import pymupdf
        page = pymupdf.open().new_page(width=300, height=400)
        page.draw_rect(pymupdf.Rect(100, 90, 200, 200), color=(0, 0, 0))  # the drawing reaches above
        region = pymupdf.Rect(98, 100, 202, 202)  # cut through its top
        out = self.widen_crop(page, region, {"top": 12, "bottom": 12})
        self.assertEqual(out, pymupdf.Rect(98, 88, 202, 202))

    def test_running_head_stops_the_edge(self):
        """Experimentation Fig. 13.1: widening up reached the running head and kept a
        sliver of it. Page furniture is a blocker."""
        import pymupdf
        page = pymupdf.open().new_page(width=300, height=400)
        page.draw_rect(pymupdf.Rect(100, 90, 200, 200), color=(0, 0, 0))
        page.insert_text((100, 85), "Running head", fontsize=8)
        head = pymupdf.Rect(100, 78, 160, 86)
        out = self.widen_crop(page, pymupdf.Rect(98, 100, 202, 202), {"top": 36}, furniture_lines=[head])
        self.assertEqual(out.y0, head.y1 + 1)

    def test_own_caption_is_not_swallowed(self):
        """Experimentation Fig. 13.1: asked to widen the bottom, the crop took in half a
        line of its own caption: a stroke right on the edge counted as ink beyond it.
        Text outside the figure blocks the edge, and the strip skips 1 pt at the edge."""
        import pymupdf
        page = pymupdf.open().new_page(width=300, height=400)
        page.draw_rect(pymupdf.Rect(100, 100, 200, 200), color=(0, 0, 0))  # bottom stroke on the edge
        page.insert_text((100, 212), "Fig. 13.1 Box plot", fontsize=9)
        caption = pymupdf.Rect(100, 204, 190, 214)
        region = pymupdf.Rect(98, 98, 202, 200.2)  # the edge runs inside the stroke
        self.assertEqual(self.widen_crop(page, region, {"bottom": 12}, rows=[caption]), region)
        bare = pymupdf.open().new_page(width=300, height=400)
        bare.draw_rect(pymupdf.Rect(100, 100, 200, 200), color=(0, 0, 0))
        self.assertEqual(self.widen_crop(bare, region, {"bottom": 12}), region)  # edge stroke alone: no ink


if __name__ == "__main__":
    unittest.main()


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
