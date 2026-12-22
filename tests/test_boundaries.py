"""Paragraph boundaries: settled by geometry, by hand (overrides.json), and the
cases that once split or joined paragraphs wrongly. Synthetic text only."""

import unittest

from pdf2epub import boundaries
from pdf2epub.model import plain

from synthetic import FILL, LEFT, body, blocks, convert, wrap


def para(text: str, last: list, lines: int = 3, column: float = 350.0, cls: str = "") -> dict:
    """A paragraph block with its provenance; ``last`` = [page, x0, y0, x1, y1]."""
    return {"t": "p", "cls": cls, "runs": [{"t": text, "s": ""}], "_first": last, "_last": last,
            "_lines": lines, "_right": column, "_column": column}


ABOVE = "the gamut from simplicity to sophistication, robustness"
BELOW = "to flexibility, all in the context of the individual user."


class Suspicious(unittest.TestCase):
    def test_bulleted_item_opening_in_lower_case_is_no_broken_paragraph(self):
        # book C: a sentence leading into a bulleted list was reported as a broken paragraph
        lead = {"t": "p", "runs": [{"t": "The kinds of thing we count are", "s": ""}]}
        item = {"t": "p", "cls": "item", "bullet": True, "runs": [{"t": "small ones found in a garden", "s": ""}]}
        self.assertFalse(boundaries.suspicious(lead, item))
        self.assertTrue(boundaries.suspicious(lead, {"t": "p", "runs": item["runs"]}))


class ByMeasure(unittest.TestCase):
    def test_full_last_line_runs_on(self):
        a = para(ABOVE, [3, 50, 100, 349.5, 110])
        self.assertEqual(boundaries.by_measure(a, para(BELOW, [4, 50, 60, 350, 70])), "join")

    def test_short_last_line_ends_the_paragraph(self):
        # "Analyze <Object(s) of study> / for the purpose of <Purpose>": a template set line by line
        a = para("Analyze the outcome of the course", [3, 80, 100, 220, 110], lines=1)
        b = para("for the purpose of evaluation", [3, 80, 112, 200, 122], lines=1)
        self.assertEqual(boundaries.by_measure(a, b), "keep")

    def test_quotation_is_measured_against_its_own_edge(self):
        # book E p77/78: a quotation set in on the right runs over the page
        a = para(ABOVE, [76, 80, 500, 338, 510], lines=2, column=350)
        a["_right"] = 338.2
        self.assertEqual(boundaries.by_measure(a, para(BELOW, [77, 80, 60, 338, 70])), "join")

    def test_one_line_paragraph_is_measured_against_its_column(self):
        a = para("so that x and y fall under the same rule and", [3, 50, 100, 290, 110], lines=1)
        self.assertEqual(boundaries.by_measure(a, para(BELOW, [3, 50, 112, 350, 122])), "keep")

    def test_list_item_below_is_never_joined(self):
        a = para(ABOVE, [3, 50, 100, 350, 110])
        b = para(BELOW, [3, 60, 112, 350, 122], cls="item")
        self.assertEqual(boundaries.by_measure(a, b), "keep")

    def test_formula_pieces_and_unclear_lines_stay_open(self):
        a = para("i=1 αi xi and", [3, 50, 100, 349, 110])
        self.assertIsNone(boundaries.by_measure(a, para("i=1 βi xi so", [3, 50, 112, 350, 122])))
        a = para(ABOVE, [3, 50, 100, 335, 110])  # short by 1.5 line heights
        self.assertIsNone(boundaries.by_measure(a, para(BELOW, [3, 50, 112, 350, 122])))


class Apply(unittest.TestCase):
    def doc(self, *blocks_):
        return {"sections": [{"blocks": list(blocks_)}]}

    def test_join_takes_the_page_marker_inside(self):
        a, b = para(ABOVE, [3, 50, 100, 350, 110]), para(BELOW, [4, 50, 60, 350, 70])
        doc = self.doc(a, {"t": "pb", "n": "78"}, b)
        self.assertEqual(boundaries.apply(doc, {}), 1)
        (only,) = doc["sections"][0]["blocks"]
        self.assertEqual(plain(only["runs"]), f"{ABOVE} {BELOW}")
        self.assertIn({"t": "", "s": "pb", "n": "78"}, only["runs"])
        self.assertEqual(only["_last"], [4, 50, 60, 350, 70])

    def test_pages_apart_in_the_book_are_not_joined(self):
        # an excerpt holds book pages 15 and 41 side by side (book B): text on one does not run on to the other
        a, b = para(ABOVE, [0, 50, 500, 350, 510]), para(BELOW, [1, 50, 60, 350, 70])
        doc = self.doc(a, {"t": "pb", "n": "42"}, b)
        self.assertEqual(boundaries.apply(doc, {}, [15, 41].__getitem__), 0)
        self.assertEqual(boundaries.apply(doc, {}, [15, 16].__getitem__), 1)

    def test_hand_decision_wins_over_geometry(self):
        a, b = para(ABOVE, [3, 50, 100, 350, 110]), para(BELOW, [4, 50, 60, 350, 70])
        key = boundaries.boundary_key(a, b)
        doc = self.doc(a, b)
        self.assertEqual(boundaries.apply(doc, {key: "keep"}), 0)
        self.assertEqual(doc["sections"][0]["blocks"][1].get("_break"), "keep")
        self.assertEqual([c["decided"] for c in boundaries.cases(doc)], ["keep"])

    def test_three_pieces_join_into_one(self):
        doc = self.doc(para("the gamut from simplicity to sophistication and", [3, 50, 100, 350, 110]),
                       para("on to flexibility, all in the context of the user and", [3, 50, 112, 350, 122]),
                       para("the steps of the consultation process.", [3, 50, 124, 200, 134]))
        self.assertEqual(boundaries.apply(doc, {}), 2)
        self.assertEqual(len(doc["sections"][0]["blocks"]), 1)


class EndToEnd(unittest.TestCase):
    def test_paragraph_after_a_list_is_not_the_item_turnover(self):
        # book D p193: "• 1,000 runs ... are simulated." then an indented
        # paragraph whose next lines go back to the margin; it was glued into the item
        tail = wrap("The hypothesis is tested with the test and the results are presented in the figure. " + FILL)
        doc = convert([body()[:40], body()[40:] + [(LEFT, "(a) 1,000 runs of each inspection are simulated.")] + tail])
        found = blocks(doc)
        item = next(k for k, (cls, _) in enumerate(found) if cls == "item")
        self.assertEqual(found[item][1], "(a) 1,000 runs of each inspection are simulated.")
        self.assertTrue(found[item + 1][1].startswith("The hypothesis is tested"))

    def test_text_does_not_run_between_far_pages_of_an_excerpt(self):
        # an excerpt sets book pages 29 and 55 side by side: the paragraph ending the
        # first page ran on into the text at the top of the other
        first = body()[:39] + wrap("and so the last paragraph of this page stops in the middle of " + FILL)[:3]
        second = [(LEFT, line) for _, line in wrap("example, a sentence that begins another page " + FILL * 2, indent=0)]
        whole = convert([first, second])
        apart = convert([first, second], params_extra={"excerpt_of": {"pages": [28, 54]}})
        self.assertFalse(any(text.startswith("example, a sentence") for _, text in blocks(whole)))
        self.assertTrue(any(text.startswith("example, a sentence") for _, text in blocks(apart)))

    def test_template_lines_in_small_type_stay_apart(self):
        # book D p105: "Analyze <Object(s) of study> / for the purpose of <Purpose> / ...",
        # one line each in smaller type, set in: the widest of them is not a full line
        lines = ["Analyze the outcome of the course", "for the purpose of evaluation",
                 "with respect to the background of the individuals", "from the point of view of the teachers",
                 "in the context of the course."]
        page = body()[:30] + [(80, line, 8) for line in lines] + body()[30:36]
        found = [text for _, text in blocks(convert([body()[:40], page]))]
        for line in lines:
            self.assertIn(line, found)

    def test_item_paragraph_after_a_short_line_is_set_apart(self):
        # book E p39: a question set as an item, its answer a paragraph of the item hanging
        # under it; it was glued to the question
        answer = wrap("Not if the array is resident in the cache, which it is on most machines that matter "
                      "for this kind of work and its many users.", indent=0, left=LEFT + 18)
        doc = convert([body()[:40], body(1) + [(LEFT, "(a) So there is also an array lookup?")] + answer
                       + body(1)])
        found = blocks(doc)
        self.assertIn(("item", "(a) So there is also an array lookup?"), found)
        more = next(text for cls, text in found if cls == "item-more")
        self.assertTrue(more.startswith("Not if the array is resident"))

    def test_item_turnover_of_one_line_stays_in_the_item(self):
        doc = convert([body()[:40], body(1) + [(LEFT, "(a) So there is also an array lookup?"),
                                                   (LEFT + 18, "Not if it is cached.")] + body(1)])
        self.assertIn(("item", "(a) So there is also an array lookup? Not if it is cached."), blocks(doc))


class SharedEdge(unittest.TestCase):
    """Right-edge x of each line of a set-in passage (numbers from the books)."""

    def edge(self, ends, column=438.0, size=11.0):
        from pdf2epub.extract import _shared_edge
        return _shared_edge(ends, column, size)

    def test_justified_lines_give_their_edge(self):
        self.assertEqual(self.edge([360.1, 360.2, 360.0, 250.0], 385, 10), 360.2)  # a quotation, last line short

    def test_two_lines_ending_alike_by_chance_are_no_edge(self):
        # book C p55: a list of chapters, two of them ending 1.4 pt apart, others longer
        self.assertIsNone(self.edge([378.4, 331.0, 329.6, 369.4]))

    def test_ragged_template_well_short_of_the_column_has_no_edge(self):
        self.assertIsNone(self.edge([233.0, 210.0, 285.0, 240.0, 205.0], 410, 10))

    def test_two_line_passage_and_passage_nearly_filling_the_column(self):
        self.assertEqual(self.edge([359.7, 123.1], 385, 10), 359.7)
        # book E p153: "in which positions is ... has / been observed." under shorter lines
        self.assertEqual(self.edge([165.5, 219.7, 359.7, 123.1], 385, 10), 359.7)



class FillerPages(unittest.TestCase):
    def test_logo_pages_are_left_out_by_default(self):
        # book C: blank pages carrying only the publisher's ornament
        import tempfile
        from pathlib import Path
        import pymupdf
        from synthetic import make_pdf
        from pdf2epub.analyze import analyze
        from pdf2epub.extract import extract
        src = make_pdf([body()[:40], body()[:40], body()[:40], body()[:40], body()[:40]])
        doc = pymupdf.open(src)
        logo = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        logo.set_rect(logo.irect, (200, 30, 30))
        xref = 0
        blank = []
        for k in range(3):
            page = doc.new_page(pno=2 + 2 * k, width=400, height=600)
            if xref:
                page.insert_image(pymupdf.Rect(100, 200, 300, 400), xref=xref)
            else:
                xref = page.insert_image(pymupdf.Rect(100, 200, 300, 400), pixmap=logo)
            blank.append(2 + 2 * k)
        path = Path(tempfile.mkdtemp()) / "filler.pdf"
        doc.save(path)
        params, _ = analyze(path)
        out, _ = extract(path, params, {}, Path(tempfile.mkdtemp()))
        kept, _ = extract(path, params, {}, Path(tempfile.mkdtemp()), drop_filler=False)
        def figs(d):
            return sum(b["t"] == "fig" or b["t"] == "img" for s in d["sections"] for b in s["blocks"])
        self.assertEqual(figs(out), 0)
        self.assertGreater(figs(kept), 0)

if __name__ == "__main__":
    unittest.main()
