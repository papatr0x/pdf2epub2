"""Extraction by zones: each zone of a page is written by what the layout model says it
is. Synthetic pages, and zones given by hand: no model runs here."""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from pdf2epub import zoned
from pdf2epub.analyze import analyze
from pdf2epub.layout import Zone, tidy
from pdf2epub.model import plain
from tests.synthetic import FILL, FONT, LEADING, LEFT, RIGHT, SIZE, wrap

TOP = 60


def zone(kind: str, first: int, last: int, x0: float = LEFT - 2, x1: float = RIGHT + 2, score: float = 0.9) -> Zone:
    """A box around lines `first`..`last` of a page (lines are one leading apart)."""
    return Zone(kind, score, x0, TOP + LEADING * first - 9, x1, TOP + LEADING * last + 3)


def convert(pages: list[list[tuple[float, int, str]]], zones: dict[int, list[Zone]],
            photo: pymupdf.Rect | None = None, params: dict | None = None) -> dict:
    """Pages of (x, line number, text), with the zones of each page; `photo`: where the
    first page holds a raster picture."""
    pdf = pymupdf.open()
    for lines in pages:
        page = pdf.new_page(width=400, height=600)
        if photo is not None and page.number == 0:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40))
            pix.set_rect(pix.irect, (120, 140, 160))
            page.insert_image(photo, pixmap=pix)
        for x, n, text, *size in lines:  # (x, line, text[, size])
            page.insert_text((x, TOP + LEADING * n), text, fontname=FONT, fontsize=size[0] if size else SIZE)
    path = Path(tempfile.mkdtemp()) / "synthetic.pdf"
    pdf.save(path)
    extra = params or {}
    params, _ = analyze(path)
    params.update(front_matter={}, cover_page=None, skip_pages=[])  # short pages are no title pages here
    params.update(extra)
    doc, _ = zoned.extract(path, params, {}, Path(tempfile.mkdtemp()), zones)
    return doc


def para(start: int, text: str = FILL * 3, indent: float = 15) -> list[tuple[float, int, str]]:
    return [(x, start + k, t) for k, (x, t) in enumerate(wrap(text, indent))]


def blocks(doc: dict) -> list[tuple[str, str]]:
    return [(b.get("cls", b["t"]), " ".join(plain(b.get("runs", [])).split()))
            for s in doc["sections"] for b in s["blocks"] if b["t"] != "pb"]


class Tidy(unittest.TestCase):
    def test_weak_boxes_are_dropped(self):
        self.assertEqual([z.kind for z in tidy([Zone("text", 0.9, 0, 0, 100, 20), Zone("formula", 0.3, 0, 30, 100, 50)])],
                         ["text"])

    def test_of_two_boxes_over_one_place_the_surer_stays(self):
        kept = tidy([Zone("formula", 0.6, 0, 0, 100, 20), Zone("text", 0.9, 1, 1, 99, 19)])
        self.assertEqual([z.kind for z in kept], ["text"])

    def test_a_listing_keeps_the_lines_inside_it(self):
        # an algorithm's lines came out as formulas of their own, surer than the box around them
        kept = tidy([Zone("code", 0.6, 0, 0, 200, 100), Zone("formula", 0.95, 10, 10, 150, 22),
                     Zone("formula", 0.95, 10, 30, 150, 42)])
        self.assertEqual([z.kind for z in kept], ["code"])


class Text(unittest.TestCase):
    def setUp(self):
        self.first = para(0)
        self.n = len(self.first)

    def test_formula_between_the_lines_of_a_paragraph_keeps_its_place(self):
        n = self.n
        lines = self.first + [(LEFT + 60, n + 1, "a + b = c")] + para(n + 3, "where the sum is small. " + FILL * 2, 0)
        last = max(k for _, k, _ in lines)
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("formula", n + 1, n + 1, LEFT + 40, LEFT + 160),
                                    zone("text", n + 3, last)]})
        got = blocks(doc)
        self.assertEqual([c for c, _ in got], ["p", "eq", "noindent"])
        self.assertEqual(got[1][1], "a + b = c")
        self.assertTrue(got[2][1].startswith("where the sum is small."))

    def test_equation_number_in_the_margin_goes_with_its_equation(self):
        n = self.n
        lines = self.first + [(10, n + 1, "(2.1)"), (LEFT + 60, n + 1, "a + b = c")]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("formula", n + 1, n + 1, LEFT + 40, LEFT + 160)]})
        eq = [b for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "eq"]
        self.assertEqual([b.get("tag") for b in eq], ["(2.1)"])
        self.assertNotIn("(2.1)", " ".join(t for _, t in blocks(doc)))

    def test_equation_image_does_not_draw_the_margin_number_again(self):
        # book F p21 (printed): "(2.16)" stood inside the equation's image and again beside it
        n = self.n
        lines = self.first + [(10, n + 1, "(2.1)"), (LEFT + 60, n + 1, "a + b"), (LEFT + 60, n + 2, "= c + d")]
        for box_left in (5, LEFT + 40):  # the model's box may or may not reach over the number
            doc = convert([lines], {0: [zone("text", 0, n - 1), zone("formula", n + 1, n + 2, box_left, LEFT + 160)]})
            eq = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "eq")
            self.assertEqual(eq["tag"], "(2.1)")
            self.assertGreater(eq["img"]["box"][0], 10 + pymupdf.get_text_length("(2.1)", FONT, SIZE))

    def test_note_in_the_margin_is_left_out(self):
        doc = convert([self.first + [(5, 2, "KEYWORD", 6)]], {0: [zone("text", 0, self.n - 1)]})
        self.assertNotIn("KEYWORD", " ".join(t for _, t in blocks(doc)))
        self.assertEqual(doc["stats"]["margin_notes"], 1)

    def test_running_head_is_left_out(self):
        doc = convert([[(LEFT, -2, "A Running Head")] + self.first],
                      {0: [zone("page_header", -2, -2), zone("text", 0, self.n - 1)]})
        self.assertNotIn("Running Head", " ".join(t for _, t in blocks(doc)))

    def test_paragraph_goes_on_over_the_page_and_its_cut_word_is_whole(self):
        head = wrap(FILL * 2)[:-1] + [(LEFT, "the measure of the column is clear to anyone who reads with pa-")]
        page1 = [(x, k, t) for k, (x, t) in enumerate(head)]
        tail = [(x, k, t) for k, (x, t) in enumerate(wrap("tience. " + FILL * 2, 0))]
        doc = convert([page1, tail], {0: [zone("text", 0, len(page1) - 1)], 1: [zone("text", 0, len(tail) - 1)]})
        got = blocks(doc)
        self.assertEqual(len(got), 1)
        self.assertIn("who reads with patience. Plain body", got[0][1])

    def test_text_the_model_boxed_nowhere_is_kept(self):
        doc = convert([self.first + para(self.n + 1, "A line nobody boxed. " + FILL)], {0: [zone("text", 0, self.n - 1)]})
        self.assertIn("A line nobody boxed.", " ".join(t for _, t in blocks(doc)))
        self.assertGreater(doc["stats"]["rows_outside_zones"], 0)

    def test_heading_zone_becomes_a_heading(self):
        n = self.n
        lines = self.first + [(LEFT, n + 1, "A Heading Line")] + para(n + 3)
        last = max(k for _, k, _ in lines)
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("section_header", n + 1, n + 1), zone("text", n + 3, last)]})
        got = blocks(doc)
        # body type, not set apart: a line of text, whatever the model says
        self.assertEqual(got[1][1], "A Heading Line")
        self.assertIn(got[1][0], ("p", "noindent"))


class Footnotes(unittest.TestCase):
    def test_note_size_block_at_the_foot_is_a_footnote_whatever_the_model_says(self):
        # book F: the model boxed footnotes as text; the notes ran on inside the chapter's text
        body = para(0) + para(8) + para(16)
        last = max(k for _, k, _ in body)
        lines = body + [(LEFT, last + 3, "1 A note at the foot of the page, in small type.", 7)]
        from pdf2epub.analyze import analyze  # noqa: F401  (params come from the page itself)
        doc = convert([lines], {0: [zone("text", 0, last), zone("text", last + 3, last + 3)]},
                      params={"note_size": 7.0, "note_marker_max_size": 7.0})
        notes = [n for s in doc["sections"] for n in s["notes"]]
        self.assertEqual([(n["n"], plain(n["runs"])) for n in notes], [("1", "A note at the foot of the page, in small type.")])
        self.assertNotIn("A note at the foot", " ".join(t for _, t in blocks(doc)))


class InlineMath(unittest.TestCase):
    def test_glyph_with_no_character_is_drawn_in_its_line(self):
        # book F: a sum sign inside a paragraph came out as "\ufffd"; the PDF sets such a glyph
        # in a box above its ink, so it is found on the line over the one it belongs to
        from unittest import mock
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 2, "A line of a paragraph that has in it"),
                         (LEFT + 30, n + 2.75, "@", 5), (LEFT, n + 3, "sum        of terms and goes on.")]
        with mock.patch.object(zoned.Zoned, "_unmapped", staticmethod(lambda c: c.c == "@")):
            doc = convert([lines], {0: [zone("text", 0, n - 1), zone("text", n + 2, n + 3)]})
        runs = [r for s in doc["sections"] for b in s["blocks"] if b["t"] == "p" for r in b["runs"]]
        math = [r for r in runs if r["s"] == "math"]
        self.assertEqual(len(math), 1)
        self.assertTrue(math[0]["src"].endswith(".svg"))
        text = plain([r for r in runs if r["s"] != "math"])
        self.assertNotIn("@", text)
        self.assertIn("of terms and goes on.", text)


class GlyphRows(unittest.TestCase):
    def test_big_delimiter_goes_to_the_zone_its_ink_is_in(self):
        # book F (printed p. 356): the closing bracket of a matrix, boxed by the PDF a line
        # above its ink, was read with the paragraph line over the formula it closes
        from unittest import mock
        from pdf2epub.textline import Char, Row
        with mock.patch.object(zoned.Zoned, "_unmapped", staticmethod(lambda c: c.c == "@")):
            row = Row([Char("@", 100, 100, 106, 110, 10, "f", 0, 108)], (1, 0))
            above, below = Zone("text", 0.9, 50, 98, 300, 111), Zone("formula", 0.9, 50, 111, 300, 135)
            self.assertIs(zoned.Zoned._zone_of(row, [above, below]), below)


class DelimiterInFormula(unittest.TestCase):
    def test_equation_drawing_does_not_reach_up_into_the_line_above(self):
        # book F (printed p. 356): a tall bracket's box, set a line above its ink, pulled the
        # paragraph line over the equation into the equation's drawing, where it showed twice
        from unittest import mock
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 120, n + 1, "@"), (LEFT + 40, n + 2, "a = b + c"), (LEFT + 40, n + 3, "d = e")]
        with mock.patch.object(zoned.Zoned, "_unmapped", staticmethod(lambda c: c.c == "@")):
            doc = convert([lines], {0: [zone("text", 0, n - 1), zone("formula", n + 2, n + 3)]})
        eq = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "eq")
        self.assertGreater(eq["img"]["box"][1], TOP + LEADING * (n + 1) - 9)


class BackMatter(unittest.TestCase):
    def test_index_in_two_columns_reads_one_column_then_the_other(self):
        # book F: a line of the left column and the one level with it in the right column
        # came as one row, and the index read across the page ("alpha, 3 delta, 9")
        body = para(0) + para(8) + para(16)
        entries = [("alpha, 3", "delta, 9"), ("beta, 5", "epsilon, 11"), ("gamma, 7", "zeta, 13")]
        page = [(LEFT, 0, "Index", 17)]
        zs = [zone("section_header", -1, 0)]
        for k, (a, b) in enumerate(entries):
            page += [(LEFT, 3 + k, a), (LEFT + 160, 3 + k, b)]
            zs += [zone("text", 3 + k, 3 + k, LEFT - 2, LEFT + 100), zone("text", 3 + k, 3 + k, LEFT + 158, LEFT + 260)]
        page += [(LEFT + 12, 6, "of a kind, 8")]
        zs += [zone("text", 6, 6, LEFT + 10, LEFT + 100)]
        doc = convert([body, page], {0: [zone("text", 0, 22)], 1: zs})
        ix = [(b["level"], plain(b["runs"])) for s in doc["sections"] for b in s["blocks"] if b["t"] == "ix"]
        self.assertEqual(ix, [(0, "alpha, 3"), (0, "beta, 5"), (0, "gamma, 7"), (2, "of a kind, 8"),
                              (0, "delta, 9"), (0, "epsilon, 11"), (0, "zeta, 13")])

    def test_bibliography_entries_are_set_as_such(self):
        body = para(0) + para(8) + para(16)
        page = [(LEFT, 0, "Bibliography", 17), (LEFT, 3, "Able, A. 2001. A first title. A journal 3:1."),
                (LEFT, 5, "Baker, B. 2002. Another title. A journal 4:2.")]
        doc = convert([body, page], {0: [zone("text", 0, 22)],
                                     1: [zone("section_header", -1, 0), zone("list_item", 3, 3), zone("text", 5, 5)]})
        got = [c for c, _ in blocks(doc) if c not in ("p", "h1")]
        self.assertEqual(got[-2:], ["biblio", "biblio"])


class Chapters(unittest.TestCase):
    """Chapter openings: (x, line, text, size) rows well above body size."""

    def test_big_number_in_the_margin_is_the_chapter_number(self):
        # book F: the chapter's number hangs left of the text block: it was dropped as a margin note
        lines = [(10, 2, "3", 40), (LEFT, 2, "A Chapter Title", 17)] + para(5) + para(12)
        doc = convert([lines], {0: [zone("section_header", 0, 2, 5), zone("text", 5, 10), zone("text", 12, 17)]})
        sec = doc["sections"][-1]
        self.assertEqual((sec["label"], sec["title"]), ("3", "A Chapter Title"))
        self.assertEqual(doc["stats"].get("margin_notes", 0), 0)

    def test_chapter_title_taken_for_a_running_head_is_still_the_title(self):
        # book F ch. 3: the model called the title a page header and the number a picture: the chapter vanished
        lines = [(10, 2, "3", 40), (LEFT, 2, "A Chapter Title", 17)] + para(5) + para(12)
        doc = convert([lines], {0: [zone("picture", 0, 2, 5, 40), zone("page_header", 1, 2, LEFT - 2),
                                    zone("text", 5, 10), zone("text", 12, 17)]})
        sec = doc["sections"][-1]
        self.assertEqual((sec["label"], sec["title"]), ("3", "A Chapter Title"))
        self.assertFalse(any(b["t"] == "fig" for b in sec["blocks"]))

    def test_part_title_in_two_lines_is_one_section(self):
        # book F: "PART I" and its name came out as two sections
        lines = [(LEFT, 2, "PART I", 16), (LEFT, 6, "First Things", 24)]
        body_page = para(0) + para(7) + para(14)
        doc = convert([body_page, lines, body_page],
                      {0: [zone("text", 0, 20)], 1: [zone("section_header", 1, 2), zone("section_header", 4, 6)],
                       2: [zone("text", 0, 20)]})
        self.assertEqual([s["title"] for s in doc["sections"] if s["title"]], ["PART I First Things"])


class WholeZones(unittest.TestCase):
    def test_picture_zone_is_an_image_with_its_caption_and_origin(self):
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 40, n + 3, "label"), (LEFT, n + 6, "Figure 1. What the drawing shows.")]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("picture", n + 1, n + 4), zone("caption", n + 6, n + 6)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual(len(figs), 1)
        self.assertEqual(plain(figs[0]["caption"]), "Figure 1. What the drawing shows.")
        self.assertEqual(figs[0]["origin"], "drawing")
        self.assertNotIn("label", " ".join(t for _, t in blocks(doc)))  # the label is in the picture

    def test_numbered_caption_wins_over_a_label_boxed_as_caption(self):
        # book F fig. 13.9: a title printed over the drawing was taken as its caption; "Figure 13.9" was left out
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 30, n + 2, "a label over it", 7), (LEFT, n + 9, "Figure 1. What the drawing shows.", 9)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("caption", n + 2, n + 2, LEFT + 20, LEFT + 150),
                                    zone("picture", n + 3, n + 7), zone("caption", n + 9, n + 9)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([plain(f["caption"]) for f in figs], ["Figure 1. What the drawing shows."])
        self.assertNotIn("a label over it", " ".join(t for _, t in blocks(doc)))

    def test_caption_the_model_called_text_is_still_the_caption(self):
        # book F table 3.1: the caption was boxed as text and its table went out without it
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 3, "x = y"), (LEFT, n + 6, "Table 1. What the listing does.", 9)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("code", n + 2, n + 4), zone("text", n + 6, n + 6)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([plain(f["caption"]) for f in figs], ["Table 1. What the listing does."])

    def test_panels_of_one_figure_share_its_caption(self):
        # book F: figures in two panels came out as two figures, the first with no caption
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 12, "Figure 1. Two panels, one caption.", 9)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("picture", n + 1, n + 4), zone("picture", n + 6, n + 10),
                                    zone("caption", n + 12, n + 12)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([(len(f["images"]), plain(f["caption"])) for f in figs], [(2, "Figure 1. Two panels, one caption.")])

    def test_caption_set_apart_from_its_picture_by_labels_only(self):
        # book F fig. 11.1: a label line stood between the drawing and its caption, five lines below
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 8, "A label", 9), (LEFT, n + 12, "Figure 1. Far below its drawing.", 9)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("picture", n + 1, n + 5),
                                    zone("section_header", n + 8, n + 8), zone("caption", n + 12, n + 12)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([plain(f["caption"]) for f in figs], ["Figure 1. Far below its drawing."])

    def test_picture_is_the_whole_image_not_the_part_the_model_boxed(self):
        # book F fig. 11.1: words drawn in the image were boxed as a heading and a formula, the
        # picture lost its lower strip and its caption, left too far below, stood as a paragraph
        first = para(0)
        n = len(first)
        top, bottom = TOP + LEADING * (n + 1), TOP + LEADING * (n + 12)
        lines = first + [(LEFT, n + 14, "Figure 1. Under the whole image.", 9)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("picture", n + 2, n + 5),
                                    zone("section_header", n + 8, n + 8, LEFT, LEFT + 60),
                                    zone("caption", n + 14, n + 14)]},
                      photo=pymupdf.Rect(LEFT, top, RIGHT, bottom))
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual(plain(fig["caption"]), "Figure 1. Under the whole image.")
        box = fig["images"][0]["box"]
        self.assertLessEqual(box[1], top + 1)
        self.assertGreaterEqual(box[3], bottom - 1)

    def test_photograph_is_saved_as_jpeg(self):
        # book F whole: every picture went out as PNG and the EPUB weighed 41 MB against 26
        first = para(0)
        n = len(first)
        box = zone("picture", n + 1, n + 6, LEFT, LEFT + 120)
        doc = convert([first], {0: [zone("text", 0, n - 1), box]}, photo=box.rect)
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual(fig["origin"], "image")
        self.assertTrue(fig["images"][0]["src"].endswith(".jpg"))

    def test_text_kept_as_a_picture_is_drawn_in_vectors(self):
        # book F (printed p. 27): aligned equations the model called a table went out as a
        # white bitmap, unreadable against a dark page; they are drawn as the formulas are
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT, n + 2, "p(a) = 1"), (LEFT, n + 3, "p(b) = 0")]],
                      {0: [zone("text", 0, n - 1), zone("table", n + 2, n + 3)]})
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertTrue(fig["images"][0]["src"].endswith(".svg"))
        self.assertIn("width_em", fig["images"][0])

    def test_table_zone_is_a_fallback_image_and_counted(self):
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT, n + 2, "one   two"), (LEFT, n + 3, "3     4")]],
                      {0: [zone("text", 0, n - 1), zone("table", n + 2, n + 3)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([f["origin"] for f in figs], ["fallback"])
        self.assertEqual(doc["stats"]["fallback_table"], 1)

    def test_frame_of_formula_lines_is_one_listing(self):
        z = zoned.Zoned.__new__(zoned.Zoned)
        from collections import Counter
        z.stats = Counter()
        frame = pymupdf.Rect(40, 100, 360, 200)
        zones = [Zone("formula", 0.9, 60, 110, 300, 122), Zone("formula", 0.9, 60, 130, 300, 142),
                 Zone("text", 0.9, 50, 220, 350, 300)]
        z.p = {"line_pitch": 12}
        out = z._listings(zones, [frame])
        self.assertEqual([k.kind for k in out], ["code", "text"])

    def test_frame_named_by_a_numbered_caption_is_one_zone(self):
        # book F table 12.1: a framed listing of plain lines, boxed by the model as loose text
        from collections import Counter
        z = zoned.Zoned.__new__(zoned.Zoned)
        z.stats, z.p = Counter(), {"line_pitch": 12}
        frame = pymupdf.Rect(40, 100, 360, 200)
        inside = [Zone("text", 0.9, 60, 110, 300, 122), Zone("list_item", 0.9, 60, 130, 300, 142)]
        caption = Zone("caption", 0.9, 50, 208, 350, 220)
        self.assertEqual([k.kind for k in z._listings(inside + [caption], [frame], [caption])], ["code", "caption"])
        self.assertEqual([k.kind for k in z._listings(inside + [caption], [frame], [])], ["text", "list_item", "caption"])


if __name__ == "__main__":
    unittest.main()
