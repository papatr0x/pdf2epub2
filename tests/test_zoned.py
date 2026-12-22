"""Extraction by zones: each zone of a page is written by what the layout model says it
is. Synthetic pages, and zones given by hand: no model runs here."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import pymupdf

import re

from pdf2epub import extract as extract_module
from pdf2epub import epub, textline, zoned
from pdf2epub.analyze import analyze
from pdf2epub.layout import Zone, tidy
from pdf2epub.model import plain
from tests.synthetic import FILL, FONT, LEADING, LEFT, RIGHT, SIZE, wrap

TOP = 60


def zone(kind: str, first: int, last: int, x0: float = LEFT - 2, x1: float = RIGHT + 2, score: float = 0.9) -> Zone:
    """A box around lines `first`..`last` of a page (lines are one leading apart)."""
    return Zone(kind, score, x0, TOP + LEADING * first - 9, x1, TOP + LEADING * last + 3)


def convert(pages: list[list[tuple[float, int, str]]], zones: dict[int, list[Zone]],
            photo: pymupdf.Rect | None = None, params: dict | None = None, rules: tuple = (),
            frame: tuple | None = None, strokes: tuple = (), dress=None) -> dict:
    """Pages of (x, line number, text), with the zones of each page; `photo`: where the
    first page holds a raster picture; `rules`: (x0, y, x1) lines ruled across it."""
    pdf = pymupdf.open()
    for lines in pages:
        page = pdf.new_page(width=400, height=600)
        if photo is not None and page.number == 0:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40))
            pix.set_rect(pix.irect, (120, 140, 160))
            page.insert_image(photo, pixmap=pix)
        for x0, y0, x1, y1 in strokes if page.number == 0 else ():
            page.draw_line((x0, y0), (x1, y1), width=0.5)
        if frame is not None and page.number == 0:
            page.draw_rect(pymupdf.Rect(*frame), width=0.5)
            rules = ()
        for x0, y, x1 in rules if page.number == 0 else ():
            page.draw_line((x0, y), (x1, y), width=0.5)
        for x, n, text, *size in lines:  # (x, line, text[, size])
            page.insert_text((x, TOP + LEADING * n), text, fontname=size[1] if len(size) > 1 else FONT,
                             fontsize=size[0] if size else SIZE)  # (x, line, text[, size[, font]])
    if dress is not None:
        dress(pdf)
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
        lines = self.first + [(10, n + 1, "(2.1)"), (LEFT + 60, n + 1, "a + b @"), (LEFT + 60, n + 2, "= c + d")]
        for box_left in (5, LEFT + 40):  # the model's box may or may not reach over the number
            with mock.patch.object(zoned.Zoned, "_unmapped", staticmethod(lambda c: c.c == "@")):  # a sign text cannot say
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


class BookA(unittest.TestCase):
    """What the first whole run of book A by zones showed."""

    PLATE = pymupdf.Rect(60, 100, 300, 500)  # on the page as it is before it is turned

    def figs(self, doc: dict) -> list[dict]:
        return [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]

    def plate(self, turned: bool, foot: bool = False) -> list[dict]:
        def dress(pdf):
            page = pdf[1]
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 100))
            pix.set_rect(pix.irect, (120, 140, 160))
            page.insert_image(self.PLATE, pixmap=pix)
            page.insert_text((315, 400), "Map 3. A country that was made up for", fontname=FONT, fontsize=9, rotate=90)
            page.insert_text((325, 400), "this test", fontname=FONT, fontsize=9, rotate=90)
            if foot:
                page.insert_text((60, 490), "A line that a shop adds at the foot of every page", fontname=FONT, fontsize=6)
            if turned:
                page.set_rotation(90)

        box = self.PLATE
        if turned:  # the model sees the page turned: 600 wide, 400 high
            box = pymupdf.Rect(600 - box.y1, box.x0, 600 - box.y0, box.x1)
        lines = para(0)
        doc = convert([lines, []], {0: [zone("text", 0, len(lines) - 1)], 1: [Zone("picture", 0.9, *box)]}, dress=dress,
                      params={"body_bottom": 480.0} if foot else None)
        return self.figs(doc)

    def check_plate(self, figs: list[dict]) -> None:
        self.assertEqual([plain(b["caption"]) for b in figs], ["Map 3. A country that was made up for this test"])
        image = figs[0]["images"][0]
        for got, want in zip(image["box"], self.PLATE):
            self.assertAlmostEqual(got, want, delta=3)
        self.assertGreater(image["w"], image["h"])  # upright, as the reader turns the book to see it

    def test_plate_on_a_turned_page_is_whole_upright_and_has_its_caption(self):
        self.check_plate(self.plate(turned=True))

    def test_plate_set_sideways_on_an_upright_page_is_turned_and_has_its_caption(self):
        self.check_plate(self.plate(turned=False))

    def test_foot_of_the_page_is_no_part_of_a_plate_set_sideways(self):
        (fig,) = self.plate(turned=True, foot=True)
        self.assertLess(fig["images"][0]["box"][3], 486)

    def test_two_boxes_grown_to_one_image_give_it_once(self):
        lines = para(0)
        photo = pymupdf.Rect(60, 250, 340, 450)
        doc = convert([lines], {0: [zone("text", 0, len(lines) - 1), Zone("picture", 0.9, 60, 250, 198, 450),
                                    Zone("picture", 0.9, 202, 250, 340, 450)]}, photo=photo)
        self.assertEqual(sum(len(b["images"]) for b in self.figs(doc)), 1)

    def test_image_no_box_holds_is_kept(self):
        # its box, drawn round the caption too, lost to the surer box of the caption
        lines = para(0)
        n = len(lines)
        photo = pymupdf.Rect(60, 200, 340, 400)
        cap = [(LEFT + 20, 30, "Figure 2. A thing that was made up", 9)]
        doc = convert([lines + cap], {0: [zone("text", 0, n - 1), zone("text", 30, 30, LEFT + 18, LEFT + 180)]}, photo=photo)
        self.assertEqual([plain(b["caption"]) for b in self.figs(doc)], ["Figure 2. A thing that was made up"])

    def test_photograph_is_the_file_the_pdf_holds_unless_something_is_drawn_over_it(self):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 90, 60))
        pix.set_rect(pix.irect, (120, 140, 160))
        lines = para(0)
        box = pymupdf.Rect(60, 250, 360, 450)
        for over in (False, True):
            def dress(pdf):
                pdf[0].insert_image(box, stream=pix.tobytes("jpeg"))
                if over:
                    pdf[0].draw_line((80, 300), (300, 400))
            doc = convert([lines], {0: [zone("text", 0, len(lines) - 1), Zone("picture", 0.9, *box)]}, dress=dress)
            (fig,) = self.figs(doc)
            self.assertEqual((fig["images"][0]["w"], fig["images"][0]["h"]) == (90, 60), not over)

    def test_word_in_italics_and_the_rest_of_its_compound_on_the_next_line(self):
        book = {"vocabulary": {"made-up": 3, "up": 3}, "soft_breaks": False}
        runs = [{"t": "it was ", "s": ""}, {"t": "made", "s": "i"}, {"t": "-", "s": ""}]
        zoned.Words(book, {}, {}, Counter(), {}).append(runs, [{"t": "up.", "s": ""}])
        self.assertEqual(plain(runs), "it was made-up.")

    def small_caps(self, heads: list[tuple[int, str]], lines: list, zones: list[Zone]) -> dict:
        real = textline.Char.style.fget
        texts = "".join(t for _, t in heads)
        font = "Courier"  # stands for the small capitals

        def style(c):
            return "sc" if font in c.font else real(c)

        lines = lines + [((LEFT + RIGHT - pymupdf.get_text_length(t, "cour", 10)) / 2, n, t, 10, "cour") for n, t in heads]
        self.assertTrue(texts)
        with mock.patch.object(textline.Char, "style", property(style)):
            return convert([lines], {0: zones})

    def test_small_capitals_in_the_middle_of_the_measure_are_a_section_head(self):
        first = para(0)
        n = len(first)
        after = para(n + 4)
        last = max(k for _, k, _ in after)
        doc = self.small_caps([(n + 1, "the made up years"), (n + 2, "and what came")], first + after,
                              [zone("text", 0, n - 1), zone("formula", n + 1, n + 1), zone("text", n + 2, last)])
        got = blocks(doc)
        self.assertEqual([c for c, _ in got], ["p", "h2", "p"])
        self.assertEqual(got[1][1].lower(), "the made up years and what came")

    def test_years_alone_can_be_a_section_head_and_a_page_number_can_not(self):
        first = para(0)
        n = len(first)
        after = para(n + 3)
        last = max(k for _, k, _ in after)
        doc = self.small_caps([(n + 1, "1740-1918"), (last + 3, "37")], first + after,
                              [zone("text", 0, n - 1), zone("section_header", n + 1, n + 1), zone("text", n + 3, last)])
        self.assertEqual([t for c, t in blocks(doc) if c == "h2"], ["1740-1918"])

    def test_verse_keeps_its_lines(self):
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 60, n + 1, "Let others go to war, and you", 9), (LEFT + 60, n + 2, "Stay in and write a test or two for it", 9),
                         (LEFT + 60 + pymupdf.get_text_length("Stay in and write a test or two for it", FONT, 9), n + 1.7, "1", 5)]
        lines += [(LEFT, 38, "1", 5), (LEFT + 5, 38.3, "A note on who said it.", 8)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("text", n + 1, n + 2, LEFT + 58, LEFT + 215),
                                    zone("footnote", 38, 38)]})
        runs = [plain(b["runs"]) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "quote"]
        self.assertEqual(runs, ["Let others go to war, and you\nStay in and write a test or two for it1"])
        self.assertTrue(any(r["s"] == "ref" for s in doc["sections"] for b in s["blocks"] for r in b.get("runs", [])))

    def test_short_lines_of_a_list_in_small_type_are_entries(self):
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 2, "A Short Book", 7.5), (LEFT, n + 3, "SOME AUTHOR", 7.5), (LEFT, n + 4, "Another Short Book", 7.5)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("text", n + 2, n + 4)]})
        self.assertEqual([t for _, t in blocks(doc)[1:]], ["A Short Book", "SOME AUTHOR", "Another Short Book"])

    def test_line_is_not_cut_at_a_word_space_where_two_boxes_meet(self):
        first = para(0)
        n = len(first)
        half = LEFT + pymupdf.get_text_length("Some studies (a town: ", FONT, 7.5)
        lines = first + [(LEFT, n + 2, "Some studies (a town: a house)", 7.5)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("text", n + 2, n + 2, LEFT - 2, half - 1),
                                    zone("text", n + 2, n + 2, half - 0.5, RIGHT)]})
        self.assertEqual([t for _, t in blocks(doc)[1:]], ["Some studies (a town: a house)"])

    def test_reading_list_in_small_type_is_one_list_whatever_each_entry_is_boxed_as(self):
        s = 7.5
        first = para(0)
        n = len(first)
        entry = lambda k, name: [(LEFT, k, f"{name}, A. A book with a title long enough to fill the whole of this line and to go on", s),
                                 (LEFT + 18, k + 1, "(Town: House, 1901)", s)]
        lines = (first + entry(n + 2, "Able") + [(LEFT, n + 4, "Baker, B. A short one (Town: House, 1902)", s)]
                 + entry(n + 5, "Carr") + [(LEFT + 9, n + 7, "Another by the same (Town: House, 1904)", s)])
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("list_item", n + 2, n + 3), zone("text", n + 4, n + 4),
                                    zone("list_item", n + 5, n + 7)]})
        got = blocks(doc)[1:]
        self.assertEqual([c for c, _ in got], ["biblio"] * 4)
        self.assertEqual([t.split()[0] for _, t in got], ["Able,", "Baker,", "Carr,", "Another"])
        subs = [b.get("sub", False) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "biblio"]
        self.assertEqual(subs, [False, False, False, True])  # set in under the author of the entry above

    def test_struck_l_is_one_letter(self):
        # "L", then the stroke of a TeX font with no character of its own, and that font's space
        chars = [textline.Char(c, x, 0, x + w, 10, 10, f, 0, 8) for c, x, w, f in
                 (("L", 97.0, 6.1, "Body"), ("\ufffd", 96.9, 3.6, "CMR10"), (" ", 96.9, 3.6, "CMR10"), ("o", 103.5, 5.5, "Body"))]
        self.assertEqual("".join(c.c for c in textline._struck_letters(chars)), "Ło")


class BookB(unittest.TestCase):
    """What the first whole run of book B showed."""

    def secs(self, doc):
        return [(s["label"], s["title"]) for s in doc["sections"] if s["title"]]

    def test_number_level_with_the_titles_second_line_names_its_own_chapter(self):
        # the numeral, read after the title's first line, went to the next chapter
        pages = []
        zs = {}
        for k, n in enumerate(("1", "2")):
            pages.append([(LEFT + 60, 1, "A Title in", 20), (LEFT, 2, n, 34), (LEFT + 60, 3, "Two Lines", 20)] + para(6) + para(13))
            zs[k] = [zone("picture", 0, 3, LEFT - 4, LEFT + 30), zone("section_header", 0, 3, LEFT + 56), zone("text", 6, 11),
                     zone("text", 13, 18)]
        doc = convert(pages, zs)
        self.assertEqual(self.secs(doc), [("1", "A Title in Two Lines"), ("2", "A Title in Two Lines")])
        self.assertFalse(any(b["t"] == "fig" for s in doc["sections"] for b in s["blocks"]))

    def test_blank_page_notice_is_left_out(self):
        doc = convert([para(0) + para(8), [(LEFT, 10, "This page intentionally left blank")], para(0)],
                      {0: [zone("text", 0, 13)], 1: [zone("text", 10, 10)], 2: [zone("text", 0, 5)]})
        self.assertNotIn("intentionally", " ".join(t for _, t in blocks(doc)))

    def test_statement_in_body_type_under_a_drawing_is_text_not_its_caption(self):
        first = para(0)
        n = len(first)
        lines = first + [(LEFT, n + 8, "Problem 9.5. A made-up statement about the drawing above.")]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("picture", n + 1, n + 6), zone("caption", n + 8, n + 8)]},
                      photo=pymupdf.Rect(LEFT, TOP + LEADING * (n + 1), RIGHT, TOP + LEADING * (n + 6)))
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual(plain(fig["caption"]), "")
        self.assertIn("Problem 9.5.", " ".join(t for c, t in blocks(doc) if c != "fig"))

    def test_one_line_equation_is_text_with_its_number(self):
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT + 80, n + 1, "a + b = c  (1)")] + para(n + 3)],
                      {0: [zone("text", 0, n - 1), zone("formula", n + 1, n + 1), zone("text", n + 3, n + 3 + n)]})
        eq = next(b for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "eq")
        self.assertEqual((plain(eq["runs"]).strip(), eq.get("tag")), ("a + b = c", "(1)"))

    def test_chapter_opens_with_a_quotation_and_whose_it_is(self):
        lines = [(LEFT, 1, "A Chapter Title", 20), (LEFT + 25, 4, "Some made-up words to open a chapter with.", 8.5),
                 (LEFT + 200, 5, "A. Sage", 8.5)] + para(8) + para(15)
        doc = convert([lines], {0: [zone("section_header", 0, 1), zone("text", 4, 5, LEFT + 20, RIGHT - 20),
                                    zone("text", 8, 13), zone("text", 15, 20)]})
        got = [(c, t) for c, t in blocks(doc) if c in ("quote", "attrib")]
        self.assertEqual(got, [("quote", "Some made-up words to open a chapter with."), ("attrib", "A. Sage")])

    def test_lines_flush_right_under_a_preface_are_its_signature(self):
        first = para(0)
        n = len(first)
        name, place = "A. Writer", "A City, in May"
        w = lambda t: pymupdf.get_text_length(t, FONT, SIZE)
        doc = convert([first + [(RIGHT - w(name), n + 2, name), (RIGHT - w(place), n + 3, place)]],
                      {0: [zone("text", 0, n - 1), zone("text", n + 2, n + 3, RIGHT - 120)]})
        sig = [t for c, t in blocks(doc) if c == "signature"]
        self.assertEqual(sig, ["A. Writer A City, in May"])

    def test_statement_set_in_as_a_block_goes_on_over_the_page(self):
        # the whole block starts a little in from the margin: read as a first-line indent, it opened a new paragraph
        text = FILL * 2
        rows = wrap(text, 0, LEFT + 6, RIGHT - 6)
        a = [(x, k, t) for k, (x, t) in enumerate(rows[:3])]
        b = [(x, k, t) for k, (x, t) in enumerate(rows[3:])]
        body = para(8) + para(15)
        doc = convert([body + [(x, 22 + k, t) for x, k, t in a], b + para(len(b) + 2)],
                      {0: [zone("text", 8, 20), zone("text", 22, 24, LEFT + 4, RIGHT - 4)],
                       1: [zone("text", 0, len(b) - 1, LEFT + 4, RIGHT - 4), zone("text", len(b) + 2, len(b) + 8)]})
        self.assertTrue(any(" ".join(text.split()) == t for _, t in blocks(doc)))

    def test_ruled_table_set_in_columns_is_written_as_a_table(self):
        # the model's "table" zones all went out as drawings of themselves
        first = para(0)
        n = len(first)
        cols = (LEFT + 40, LEFT + 120, LEFT + 200)
        grid = [("Kind", "Ann", "Sum"), ("apples", "4", "13"), ("pears", "8", "13"), ("plums", "1", "13")]
        lines = first + [(x, n + 2 + k, t) for k, row in enumerate(grid) for x, t in zip(cols, row)]
        y = lambda line: TOP + LEADING * (line - 1) + 3  # just over that line
        rules = [(LEFT + 36, y(n + 2), LEFT + 240), (LEFT + 36, y(n + 3), LEFT + 240), (LEFT + 36, y(n + 6), LEFT + 240)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("table", n + 2, n + 5, LEFT + 30, LEFT + 250)]}, rules=rules)
        table = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table")
        self.assertEqual([[plain(c) for c in row["cells"]] for row in table["rows"]], [list(r) for r in grid])
        self.assertTrue(table["rows"][0].get("head"))
        self.assertFalse(any(b["t"] == "fig" for s in doc["sections"] for b in s["blocks"]))

    def test_figures_listed_over_two_lines_are_text(self):
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT + 30, n + 2, "1, 2, 4, 8, 16, 32, 64, 128, 256, 512,"), (LEFT + 40, n + 3, "1024, 2048, . . .")]
                       + para(n + 5)],
                      {0: [zone("text", 0, n - 1), zone("code", n + 2, n + 3), zone("text", n + 5, n + 5 + n)]})
        eqs = [t for c, t in blocks(doc) if c == "eq"]
        self.assertEqual(eqs, ["1, 2, 4, 8, 16, 32, 64, 128, 256, 512,", "1024, 2048, . . ."])
        self.assertFalse(any(b["t"] == "fig" for s in doc["sections"] for b in s["blocks"]))

    def test_derivation_set_line_under_line_is_text_each_line_with_its_number(self):
        # each line can be said, but two of them made the whole a drawing
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT + 60, n + 1, "x = a + b + c"), (LEFT + 70, n + 2, "= b + c + a  (4)")] + para(n + 4)],
                      {0: [zone("text", 0, n - 1), zone("formula", n + 1, n + 2), zone("text", n + 4, n + 4 + n)]})
        eq = [(plain(b["runs"]).strip(), b.get("tag")) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "eq"]
        self.assertEqual(eq, [("x = a + b + c", None), ("= b + c + a", "(4)")])
        self.assertFalse(any(b["t"] == "eq" for s in doc["sections"] for b in s["blocks"]))

    def test_statement_in_a_frame_with_its_formulas_is_text_in_a_box(self):
        # the frame with two displayed formulas was taken for a listing and drawn whole
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 6, n + 2, "Problem 9.9 (a made-up contest)."), (LEFT + 6, n + 3, "Let a, b be numbers such that"),
                         (LEFT + 90, n + 5, "a + b = 1"), (LEFT + 6, n + 7, "holds. Prove that"), (LEFT + 90, n + 9, "a - b = 1.")] \
            + para(n + 12)
        top, bottom = TOP + LEADING * (n + 1) + 2, TOP + LEADING * (n + 9) + 6
        frame = [(LEFT, top, RIGHT), (LEFT, bottom, RIGHT)]
        zs = {0: [zone("text", 0, n - 1), zone("text", n + 2, n + 3, LEFT + 4, RIGHT - 4), zone("formula", n + 5, n + 5, LEFT + 80, RIGHT - 80),
                  zone("text", n + 7, n + 7, LEFT + 4, RIGHT - 4), zone("formula", n + 9, n + 9, LEFT + 80, RIGHT - 80),
                  zone("text", n + 12, n + 12 + n)]}
        doc = convert([lines], zs, rules=frame, frame=(LEFT, top, RIGHT, bottom))
        got = [(b.get("cls"), bool(b.get("box")), plain(b["runs"]).strip()[:20]) for s in doc["sections"] for b in s["blocks"]
               if b["t"] == "p"][1:5]
        self.assertEqual(got, [("noindent", True, "Problem 9.9 (a made-"), ("eq", True, "a + b = 1"),
                               ("noindent", True, "holds. Prove that"), ("eq", True, "a - b = 1.")])
        self.assertFalse(any(b["t"] == "fig" for s in doc["sections"] for b in s["blocks"]))

    def test_item_whose_sentence_ends_over_the_page_as_plain_text_stays_one_item(self):
        text = "(b) " + FILL * 2
        rows = wrap(text, 0, LEFT, RIGHT)
        rest = [(x, k, t) for k, (x, t) in enumerate(rows[3:])]
        body = para(8) + para(15)
        doc = convert([body + [(x, 22 + k, t) for k, (x, t) in enumerate(rows[:3])], rest + para(len(rest) + 2)],
                      {0: [zone("text", 8, 20), zone("list_item", 22, 24)],
                       1: [zone("text", 0, len(rest) - 1), zone("text", len(rest) + 2, len(rest) + 8)]})
        self.assertEqual([t for c, t in blocks(doc) if c == "item"], [" ".join(text.split())])

    def test_list_item_cut_by_the_page_break_stays_one_item(self):
        text = "(a) " + FILL * 2
        rows = wrap(text, 0, LEFT + 10, RIGHT)
        body = para(8) + para(15)
        doc = convert([body + [(x, 22 + k, t) for k, (x, t) in enumerate(rows[:3])],
                       [(x, k, t) for k, (x, t) in enumerate(rows[3:])] + para(len(rows) - 3 + 2)],
                      {0: [zone("text", 8, 20), zone("list_item", 22, 24)],
                       1: [zone("list_item", 0, len(rows) - 4), zone("text", len(rows) - 1, len(rows) + 5)]})
        items = [t for c, t in blocks(doc) if c == "item"]
        self.assertEqual(items, [" ".join(text.split())])

    def test_index_page_boxed_as_a_table_is_still_the_index_with_sub_entries_and_turnovers(self):
        body = para(0) + para(8) + para(16)
        left = [(LEFT, "alpha 3"), (LEFT, "beta"), (LEFT + 3, "of one kind 5"), (LEFT + 3, "of another kind that is"),
                (LEFT + 7, "long 6"), (LEFT, "gamma 7")]
        first = [(LEFT, 0, "Index", 20)] + [(x, 3 + k, t, 7.5) for k, (x, t) in enumerate(left)]
        second = [(LEFT, 3, "delta 9", 7.5), (LEFT, 4, "epsilon", 7.5), (LEFT + 3, 5, "of a kind 11", 7.5)]
        doc = convert([body, first, second], {0: [zone("text", 0, 22)],
                                              1: [zone("section_header", -1, 0), zone("document_index", 3, 8)],
                                              2: [zone("table", 3, 5)]})
        ix = [(b["level"], plain(b["runs"])) for s in doc["sections"] for b in s["blocks"] if b["t"] == "ix"]
        self.assertEqual(ix, [(0, "alpha 3"), (0, "beta"), (1, "of one kind 5"), (1, "of another kind that is long 6"),
                              (0, "gamma 7"), (0, "delta 9"), (0, "epsilon"), (1, "of a kind 11")])
        self.assertFalse(any(b["t"] == "fig" for s in doc["sections"] for b in s["blocks"]))


class BookC(unittest.TestCase):
    """What the first whole run of book C showed."""

    def test_section_head_the_analysis_knows_is_no_chapter_however_large(self):
        # every second-level head, set larger than the size chapters start at, opened a chapter
        lines = [(LEFT, 1, "A Chapter Title", 22)] + para(4) + [(LEFT, 12, "A Section Head", 15)] + para(14)
        doc = convert([lines], {0: [zone("section_header", 0, 1), zone("text", 4, 9), zone("section_header", 12, 12),
                                    zone("text", 14, 19)]},
                      params={"section_heads": [{"font": "Times-Roman", "size": 15.0, "level": 2}], "heading_min_size": 13.8})
        self.assertEqual([s["title"] for s in doc["sections"] if s["title"]], ["A Chapter Title"])
        self.assertIn(("h2", "A Section Head"), blocks(doc))

    def quoted(self):
        text = ("Words of someone else are set in from both margins of the page, line after line, as far as they go on, "
                "and they go on for a while yet so that the passage takes four lines or more of the measure it is set to.")
        return [(x, t) for x, t in wrap(text, 0, LEFT + 30, RIGHT - 50)]

    def test_passage_set_in_from_both_margins_is_a_quotation_with_whose_it_is(self):
        first = para(0)
        n = len(first)
        q = self.quoted()
        who = "(Someone, 1999, p. 9)"
        lines = first + [(x, n + 1 + k, t) for k, (x, t) in enumerate(q)] \
            + [(max(x + pymupdf.get_text_length(t, FONT, SIZE) for x, t in q) - pymupdf.get_text_length(who, FONT, SIZE), n + 1 + len(q), who)] + para(n + 3 + len(q))
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("text", n + 1, n + len(q), LEFT + 16, RIGHT - 16),
                                    zone("text", n + 1 + len(q), n + 1 + len(q), LEFT + 150, RIGHT - 16),
                                    zone("text", n + 3 + len(q), n + 3 + len(q) + n)]})
        got = [(c, t) for c, t in blocks(doc) if c in ("quote", "attrib")]
        self.assertEqual(got, [("quote", " ".join(t for _, t in q)), ("attrib", who)])

    def test_quotation_cut_by_the_page_break_is_one_quotation(self):
        q = self.quoted()
        body = para(0) + para(8) + para(16)
        doc = convert([body + [(x, 24 + k, t) for k, (x, t) in enumerate(q[:2])],
                       [(x, k, t) for k, (x, t) in enumerate(q[2:])] + para(5) + para(13) + para(21)],
                      {0: [zone("text", 0, 6), zone("text", 8, 14), zone("text", 16, 22), zone("text", 24, 25, LEFT + 16, RIGHT - 16)],
                       1: [zone("text", 0, len(q) - 3, LEFT + 16, RIGHT - 16), zone("text", 5, 11), zone("text", 13, 19),
                           zone("text", 21, 27)]})
        self.assertEqual([t for c, t in blocks(doc) if c == "quote"], [" ".join(t for _, t in q)])

    def test_two_bullets_boxed_as_one_item_are_two_and_the_reader_draws_the_marks(self):
        first = para(0)
        n = len(first)
        lines = first + [(LEFT + 18, n + 1, "\u2022 when one thing is so"), (LEFT + 18, n + 2, "\u2022 when another thing is so and its words"),
                         (LEFT + 30, n + 3, "run on")]
        dot = re.compile(r"\s*\u00b7\s")  # the mark the test font has
        with mock.patch.object(zoned, "BULLET", dot), mock.patch.object(extract_module, "BULLET", dot):
            doc = convert([lines], {0: [zone("text", 0, n - 1), zone("list_item", n + 1, n + 3)]})
        items = [(plain(b["runs"]), b.get("bullet")) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "item"]
        self.assertEqual(items, [("when one thing is so", True), ("when another thing is so and its words run on", True)])

    def test_paragraph_set_in_under_a_list_item_is_more_of_the_item(self):
        first = para(0)
        n = len(first)
        item = wrap("1. " + FILL, 0, LEFT + 18, RIGHT)
        item = [item[0]] + [(LEFT + 36, t) for _, t in item[1:]]
        more = wrap(FILL, 0, LEFT + 36, RIGHT)
        k = n + 1 + len(item)
        lines = first + [(x, n + 1 + j, t) for j, (x, t) in enumerate(item)] + [(x, k + j, t) for j, (x, t) in enumerate(more)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("list_item", n + 1, k - 1), zone("text", k, k + len(more) - 1, LEFT + 34)]})
        got = [c for c, _ in blocks(doc)][-2:]
        self.assertEqual(got, ["item", "item-more"])

    def test_table_drawn_as_a_grid_is_a_table_and_its_caption_over_it_is_said_once(self):
        first = para(0)
        n = len(first)
        x = (LEFT + 20, LEFT + 150, LEFT + 280)
        y = [TOP + LEADING * (n + 3 + k) - 10 for k in range(4)]
        cells = [("Kind", "What it is"), ("one", "the first"), ("two", "the second")]
        lines = first + [(LEFT + 20, n + 1, "Table 9.1. Two kinds of thing", 8)] \
            + [(x[c] + 4, n + 3 + r, t) for r, row in enumerate(cells) for c, t in enumerate(row)]
        strokes = [(x[0], yy, x[2], yy) for yy in y] + [(xx, y[0], xx, y[-1]) for xx in x]
        doc = convert([lines], {0: [zone("text", 0, n - 1), zone("caption", n + 1, n + 1, LEFT + 18, LEFT + 200),
                                    zone("table", n + 3, n + 5, x[0] - 2, x[2] + 2)]}, strokes=strokes)
        table = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table")
        self.assertEqual([[plain(c) for c in row["cells"]] for row in table["rows"]], [list(r) for r in cells])
        self.assertEqual(plain(table["caption"]), "Table 9.1. Two kinds of thing")
        self.assertNotIn("Table 9.1. Two kinds of thing", [t for _, t in blocks(doc)])

    def test_name_and_lines_that_sign_a_foreword_are_one_block_line_by_line(self):
        # the name, in bold body type, came out as a section head and the lines under it ran together
        body = para(0) + para(8)
        lines = body + [(LEFT, 16, "A. Writer", SIZE, "tibo"), (LEFT, 17, "Professor of Things"), (LEFT, 18, "University of Somewhere")]
        doc = convert([lines], {0: [zone("text", 0, 6), zone("text", 8, 14), zone("section_header", 16, 16, LEFT - 2, LEFT + 80),
                                    zone("text", 17, 18, LEFT - 2, LEFT + 160)]})
        last = doc["sections"][-1]["blocks"][-1]
        self.assertEqual((last["t"], plain(last["runs"])), ("p", "A. Writer\nProfessor of Things\nUniversity of Somewhere"))
        self.assertFalse(any(b["t"] == "h3" for s in doc["sections"] for b in s["blocks"]))

    def test_index_entry_goes_on_at_the_top_of_the_next_page(self):
        body = para(0) + para(8) + para(16)
        first = [(LEFT, 0, "Index", 20), (LEFT, 3, "alpha 3", 7.5), (LEFT, 4, "beta: of one kind 5; of another", 7.5)]
        second = [(LEFT + 8, 3, "kind that is long 6", 7.5), (LEFT, 4, "gamma 7", 7.5)]
        doc = convert([body, first, second], {0: [zone("text", 0, 22)], 1: [zone("section_header", -1, 0), zone("document_index", 3, 4)],
                                              2: [zone("document_index", 3, 4)]})
        ix = [plain(b["runs"]) for s in doc["sections"] for b in s["blocks"] if b["t"] == "ix"]
        self.assertEqual(ix, ["alpha 3", "beta: of one kind 5; of another kind that is long 6", "gamma 7"])

    def test_numbered_caption_at_the_margin_under_a_narrow_picture_is_its_caption(self):
        first = para(0)
        n = len(first)
        photo = pymupdf.Rect(LEFT + 130, TOP + LEADING * (n + 1), LEFT + 190, TOP + LEADING * (n + 5))
        lines = first + [(LEFT, n + 6, "Figure 9.1. A small thing", 8)]
        doc = convert([lines], {0: [zone("text", 0, n - 1), Zone("picture", 0.9, photo.x0, photo.y0, photo.x1, photo.y1),
                                    zone("caption", n + 6, n + 6, LEFT - 2, LEFT + 100)]}, photo=photo)
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual(plain(fig["caption"]), "Figure 9.1. A small thing")


class BookD(unittest.TestCase):
    """What the first whole run of book D showed: captions beside their figures, terms with
    hanging descriptions, figures made of tables."""

    def setUp(self):
        self.first = para(0)
        self.n = len(self.first)

    def test_a_box_round_a_caption_and_its_table_gives_way_to_them(self):
        kept = tidy([Zone("caption", 0.8, 0, 0, 50, 20), Zone("table", 0.7, 60, 0, 200, 90), Zone("table", 0.6, 0, 0, 200, 90)])
        self.assertEqual([(z.kind, z.x0) for z in kept], [("caption", 0), ("table", 60)])

    def test_a_box_round_two_panels_and_their_titles_stays_whole(self):
        # book F: the panels came out alone, and their titles and axes as loose text
        kept = tidy([Zone("picture", 0.8, 0, 10, 100, 40), Zone("picture", 0.7, 0, 60, 100, 90), Zone("picture", 0.6, 0, 0, 100, 100)])
        self.assertEqual([z.y1 for z in kept], [100])

    def test_a_box_round_two_figures_each_with_its_caption_beside_it_gives_way(self):
        kept = tidy([Zone("caption", 0.9, 0, 0, 50, 10), Zone("picture", 0.8, 60, 0, 200, 40), Zone("caption", 0.9, 0, 60, 50, 70),
                     Zone("picture", 0.7, 60, 60, 200, 100), Zone("picture", 0.75, 60, 0, 200, 100)])
        self.assertEqual([z.y1 for z in kept if z.kind == "picture"], [40, 100])

    def test_caption_beside_its_figure_is_parted_from_the_label_on_its_line(self):
        n = self.n + 1
        lines = self.first + [(LEFT, n, "Figure 9.1. A small", 8), (LEFT + 120, n, "Label", 8), (LEFT, n + 1, "thing", 8)] + para(n + 9)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("caption", n, n + 1, LEFT - 2, LEFT + 80),
                                    zone("picture", n, n + 6, LEFT + 110, RIGHT), zone("text", n + 9, n + 9 + self.n - 1)]},
                      strokes=((LEFT + 130, TOP + LEADING * (n + 1), LEFT + 180, TOP + LEADING * (n + 5)),))
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual(plain(fig["caption"]), "Figure 9.1. A small thing")
        self.assertNotIn("Label", " ".join(t for _, t in blocks(doc)))

    def table(self, n: int, boxes: list[Zone], caption: list) -> dict:
        x = LEFT + 130
        grid = [("Kind", "Sum"), ("apples", "13"), ("pears", "14"), ("plums", "15")]
        lines = self.first + caption
        for k, row in enumerate(grid):
            lines += [(x + 60 * c, n + k, t, 8) for c, t in enumerate(row)]
        rules = [(x, TOP + LEADING * y, x + 90) for y in (n - 0.85, n + 0.25, n + 3.3)]
        doc = convert([lines + para(n + 7)], {0: [zone("text", 0, self.n - 1), zone("text", n + 7, n + 7 + self.n - 1)] + boxes},
                      rules=tuple(rules))
        return next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table"), doc

    def test_caption_boxed_together_with_the_table_beside_it_is_its_caption(self):
        n = self.n + 2
        table, doc = self.table(n, [zone("table", n - 0.4, n + 3)],
                                [(LEFT, n - 0.4, "Table 9.1. Some", 8), (LEFT, n + 0.3, "made-up things", 8),
                                 (LEFT, n + 1, "and more", 8)])  # its last line shares one with the table
        self.assertEqual(plain(table["caption"]), "Table 9.1. Some made-up things and more")
        self.assertEqual(len(table["rows"]), 4)

    def test_caption_lines_beside_a_table_that_no_box_holds_are_its_caption(self):
        n = self.n + 2
        table, doc = self.table(n, [zone("table", n, n + 3, LEFT + 125, RIGHT)],
                                [(LEFT, n, "Table 9.1. Some", 8), (LEFT, n + 0.8, "made-up things", 8)])
        self.assertEqual(plain(table["caption"]), "Table 9.1. Some made-up things")
        self.assertNotIn("made-up", " ".join(t for _, t in blocks(doc)))

    def test_terms_with_hanging_descriptions_are_a_list_of_terms(self):
        n = self.n + 1
        x = LEFT + 60
        lines = self.first + [(LEFT, n, "Apple"), (x, n, "A fruit that people eat"), (x, n + 1, "in the autumn."),
                              (LEFT, n + 2, "Pear"), (x, n + 2, "Another one of them."), (LEFT, n + 3, "Plum"), (x, n + 3, "A third.")]
        doc = convert([lines + para(n + 5)], {0: [zone("text", 0, self.n - 1), zone("table", n, n + 3),
                                                  zone("text", n + 5, n + 5 + self.n - 1)]})
        got = [(plain(b["term"]), plain(b["runs"])) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "hang"]
        self.assertEqual(got, [("Apple", "A fruit that people eat in the autumn."), ("Pear", "Another one of them."), ("Plum", "A third.")])

    def test_description_cut_by_the_page_goes_on(self):
        x = LEFT + 60
        page1 = self.first + [(LEFT, self.n + 1, "Apple"), (x, self.n + 1, "A fruit of theirs."), (LEFT, self.n + 2, "Pear"),
                              (x, self.n + 2, "Another that they"), (x, self.n + 3, "eat when it")]
        page2 = [(x, 0, "is ripe.")] + para(2)
        doc = convert([page1, page2], {0: [zone("text", 0, self.n - 1), zone("text", self.n + 1, self.n + 3)],
                                       1: [zone("text", 0, 0, x - 2), zone("text", 2, self.n + 1)]})
        self.assertIn(("hang", "Another that they eat when it is ripe."), blocks(doc))

    def test_figure_made_of_tables_and_their_titles_is_one_picture(self):
        n = self.n + 1
        lines = self.first + [(LEFT, n, "First output", 7), (LEFT, n + 1, "one 1", 7), (LEFT, n + 3, "Second output", 7),
                              (LEFT, n + 4, "two 2", 7), (LEFT, n + 6, "Figure 9.3. What the program printed", 8)] + para(n + 8)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("section_header", n, n), zone("table", n + 1, n + 1),
                                    zone("section_header", n + 3, n + 3), zone("table", n + 4, n + 4),
                                    zone("caption", n + 6, n + 6), zone("text", n + 8, n + 7 + self.n)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([plain(f["caption"]) for f in figs], ["Figure 9.3. What the program printed"])
        self.assertFalse(any(b["t"] == "h3" for s in doc["sections"] for b in s["blocks"]))

    def test_template_boxed_as_a_listing_is_text_line_by_line(self):
        n = self.n + 1
        lines = self.first + [(LEFT + 20, n, "Look at the thing"), (LEFT + 20, n + 1, "for some made-up reason")] + para(n + 3)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("code", n, n + 1), zone("text", n + 3, n + 2 + self.n)]})
        b = next(b for s in doc["sections"] for b in s["blocks"] if b.get("set_lines"))
        self.assertEqual(plain(b["runs"]), "Look at the thing\nfor some made-up reason")

    def test_sign_the_pdf_gives_a_wrong_letter_for_is_drawn_in_its_line(self):
        # "k = 2" was read "k D 2": the math font has no map to characters
        n = self.n + 1
        w = pymupdf.get_text_length("so that k ", FONT, SIZE)
        lines = self.first + [(LEFT, n, "so that k "), (LEFT + w, n, "+", SIZE, "heit"), (LEFT + w + 9, n, "2 in this line.")]
        with mock.patch.object(extract_module, "unmapped_math_fonts", lambda rows: {"Helvetica-Oblique"}):
            doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("text", n, n)]})
        runs = [r for s in doc["sections"] for b in s["blocks"] for r in b.get("runs", [])]
        self.assertEqual(sum(r["s"] == "math" for r in runs), 1)
        self.assertNotIn("+", plain(runs))

    def test_line_whose_only_sign_has_no_character_is_drawn_not_a_blank_mark(self):
        n = self.n + 1
        w = pymupdf.get_text_length("+ ", FONT, SIZE)
        lines = self.first + [(LEFT, n, "+", SIZE, "heit"), (LEFT + w, n, "is the effect of the cake.")]
        for raw in ({"Helvetica-Oblique"}, set()):  # a math font the PDF scrambles, or any other
            with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == "+" else c), \
                    mock.patch.object(extract_module, "unmapped_math_fonts", lambda rows: raw):
                doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("list_item", n, n)]})
            runs = [r for s in doc["sections"] for b in s["blocks"] for r in b.get("runs", [])]
            self.assertEqual(sum(r["s"] == "math" for r in runs), 1)
            self.assertNotIn("\ufffd", "".join(r["t"] for r in runs if r["s"] != "math"))

    def test_column_of_sentences_is_set_from_the_left(self):
        n, x = self.n + 2, LEFT + 60
        said = ["Some words that fill the column to its edge", "and a few more of them to make it look full", "or so it seems to those who look at the page"]
        end = x + 10 + max(pymupdf.get_text_length(t, FONT, 8) for t in said)
        lines = self.first + [(LEFT, n, "Kind", 8), (x, n, "What it says of the thing it is made to tell", 8)]
        for k, t in enumerate(said):
            lines += [(LEFT, n + 1 + k, "item", 8), (end - pymupdf.get_text_length(t, FONT, 8), n + 1 + k, t, 8)]
        rules = tuple((LEFT, TOP + LEADING * y, end) for y in (n - 0.85, n + 0.25, n + 3.3))
        doc = convert([lines + para(n + 6)], {0: [zone("text", 0, self.n - 1), zone("table", n, n + 3),
                                                  zone("text", n + 6, n + 5 + self.n)]}, rules=rules)
        table = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table")
        self.assertEqual(table["align"], ["l", "l"])

    def test_table_set_sideways_is_read_upright(self):
        upright = pymupdf.open()
        page = upright.new_page(width=500, height=330)
        for k in range(18):
            for c in range(4):
                page.insert_text((20 + 110 * c, 40 + 14 * k), f"Head {c}" if k == 0 else str(k * 10 + c), fontname=FONT, fontsize=9)
        for y in (28, 44, 40 + 14 * 17 + 5):
            page.draw_line((18, y), (420, y), width=0.5)
        pdf = pymupdf.open()
        for x, k, t in self.first:
            pdf[0].insert_text((x, TOP + LEADING * k), t, fontname=FONT, fontsize=SIZE) if len(pdf) else pdf.new_page(
                width=400, height=600).insert_text((x, TOP + LEADING * k), t, fontname=FONT, fontsize=SIZE)
        pdf.new_page(width=400, height=600).show_pdf_page(pymupdf.Rect(35, 50, 365, 550), upright, 0, rotate=90)
        path = Path(tempfile.mkdtemp()) / "synthetic.pdf"
        pdf.save(path)
        params, _ = analyze(path)
        params.update(front_matter={}, cover_page=None, skip_pages=[])
        doc, _ = zoned.extract(path, params, {}, Path(tempfile.mkdtemp()),
                               {0: [zone("text", 0, self.n - 1)], 1: [Zone("table", 0.9, 35, 50, 365, 550)]})
        tables = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table"]
        self.assertEqual([len(t["rows"]) for t in tables], [18])
        pdf.select([1, 0])  # book A: with no upright page before it, the run stopped on an error
        path = path.with_name("turned-first.pdf")
        pdf.save(path)
        doc, _ = zoned.extract(path, params, {}, Path(tempfile.mkdtemp()),
                               {0: [Zone("table", 0.9, 35, 50, 365, 550)], 1: [zone("text", 0, self.n - 1)]})
        self.assertEqual(sum(b["t"] == "table" for s in doc["sections"] for b in s["blocks"]), 1)

    def test_notice_that_a_table_goes_on_is_left_out(self):
        n = self.n + 1
        doc = convert([self.first + [(RIGHT - 50, n, "(continued)", 8)] + para(n + 2)], {0: [
            zone("text", 0, self.n - 1), zone("text", n, n, RIGHT - 52), zone("text", n + 2, n + 1 + self.n)]})
        self.assertNotIn("continued", " ".join(t for _, t in blocks(doc)))


class BookE(unittest.TestCase):
    """What the first whole run of book E showed: examples set in and marked right or
    wrong, notes that go on over the page, entries with hanging lines."""

    def setUp(self):
        self.first = para(0)
        self.n = len(self.first)

    def test_line_set_in_without_a_mark_is_an_example_not_a_list_item(self):
        n = self.n + 1
        lines = self.first + [(LEFT + 20, n, "The cake was eaten."), (LEFT + 20, n + 1, "They ate the cake.")] + para(n + 3)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("list_item", n, n), zone("list_item", n + 1, n + 1),
                                    zone("text", n + 3, n + 2 + self.n)]})
        self.assertEqual([x for x in blocks(doc) if "cake" in x[1]],
                         [("quote", "The cake was eaten."), ("quote", "They ate the cake.")])

    def test_cross_and_tick_drawn_before_an_example_are_written(self):
        n = self.n + 1
        y1, y2, x = TOP + LEADING * n, TOP + LEADING * (n + 1), LEFT
        strokes = ((x, y1 - 7, x + 5, y1), (x, y1, x + 5, y1 - 7), (x, y2 - 2.5, x + 2, y2), (x + 2, y2, x + 6, y2 - 7))
        lines = self.first + [(LEFT + 15, n, "The cake was eaten."), (LEFT + 15, n + 1, "They ate the cake.")] + para(n + 3)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("text", n, n + 1), zone("text", n + 3, n + 2 + self.n)]},
                      strokes=strokes)
        self.assertEqual([x for x in blocks(doc) if "cake" in x[1]],
                         [("quote", "\u2717 The cake was eaten."), ("quote", "\u2713 They ate the cake.")])

    def test_example_that_is_a_formula_with_a_big_sign_is_drawn_whole_after_its_mark(self):
        # the sum stood on a line of its own, and its limits were read as words beside it
        n = self.n + 1
        y, x = TOP + LEADING * n, LEFT
        cross = ((x, y - 7, x + 5, y), (x, y, x + 5, y - 7))
        lines = self.first + [(LEFT + 15, n, "p (A"), (LEFT + 40, n - 0.5, "+")] + para(n + 3)
        with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == "+" else c):
            doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("list_item", n, n), zone("text", n + 3, n + 2 + self.n)]},
                          strokes=cross)
        quote = next(b for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "quote")
        self.assertEqual([(r["t"] if r["s"] != "math" else "drawn") for r in quote["runs"]], ["\u2717 ", "drawn"])
        self.assertNotIn("p (A", " ".join(t for c, t in blocks(doc) if c != "quote"))

    def test_mark_before_a_line_stays_when_one_of_its_signs_is_drawn(self):
        n = self.n + 1
        y, x = TOP + LEADING * n, LEFT
        cross = ((x, y - 7, x + 5, y), (x, y, x + 5, y - 7))
        lines = self.first + [(LEFT + 15, n, "The cake goes + with some milk.")] + para(n + 3)
        with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == "+" else c):
            doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("list_item", n, n), zone("text", n + 3, n + 2 + self.n)]},
                          strokes=cross)
        quote = next(b for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "quote")
        self.assertTrue(plain(quote["runs"]).startswith("\u2717 The cake goes"))
        self.assertEqual(sum(r["s"] == "math" for r in quote["runs"]), 1)

    def test_formula_box_holds_its_small_fractions_whole(self):
        pdf = pymupdf.open()
        page = pdf.new_page(width=400, height=600)
        page.draw_line((100, 100), (130, 100), width=0.5)
        engine = mock.Mock(p={"body_size": 10})
        box = pymupdf.Rect(80, 92, 200, 104)
        got = zoned.Zoned._over_fractions(engine, page, box, [mock.Mock(text="x = (a)/(b)")])
        self.assertGreater(got.y1, 108)
        self.assertEqual(zoned.Zoned._over_fractions(engine, page, box, [mock.Mock(text="x = a")]), box)

    def test_line_ending_in_a_comma_is_no_heading(self):
        n = self.n + 1
        lines = self.first + [(LEFT, n, "As for the cake,", SIZE, "tibo")] + para(n + 2)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("section_header", n, n), zone("text", n + 2, n + 1 + self.n)]})
        self.assertNotIn("h3", [c for c, _ in blocks(doc)])
        self.assertIn("As for the cake,", " ".join(t for _, t in blocks(doc)))

    def test_steps_boxed_as_formulas_are_list_items(self):
        n = self.n + 1
        lines = self.first + [(LEFT + 15, n, "2. for each cake"), (LEFT + 25, n + 1, "(a) set c = 1")] + para(n + 3)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("formula", n, n + 1), zone("text", n + 3, n + 2 + self.n)]})
        self.assertEqual([c for c, t in blocks(doc) if t.startswith(("2.", "(a)"))], ["item", "item"])

    def test_entry_with_hanging_lines_is_one_paragraph(self):
        n = self.n + 1
        rest = [(LEFT + 15, n + 1, "it goes on and on for some lines that all stand in from"), (LEFT + 15, n + 2, "the margin.")]
        lines = self.first + [(LEFT, n, "Sweet. Say what a cake is made of and how it is baked and why")] + rest + para(n + 4)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("text", n, n + 2), zone("text", n + 4, n + 3 + self.n)]})
        got = [x for x in blocks(doc) if x[1].startswith("Sweet.")]
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0][1].endswith("the margin."))

    def test_note_that_goes_on_over_the_page_is_one_note(self):
        page1 = self.first + [(LEFT, 36, "2", 5), (LEFT + 6, 36, "A note about cake that will not", 8)]
        page2 = para(0) + [(LEFT, 36, "(Footnote 2 continued)", 8), (LEFT, 37, "end on its page.", 8)]
        doc = convert([page1, page2], {0: [zone("text", 0, self.n - 1), zone("footnote", 36, 36)],
                                       1: [zone("text", 0, self.n - 1), zone("text", 36, 36), zone("text", 37, 37)]},
                      params={"note_size": 8, "note_marker_max_size": 6, "body_bottom": 590})
        notes = [plain(x["runs"]) for s in doc["sections"] for x in s["notes"]]
        self.assertEqual(notes, ["A note about cake that will not end on its page."])
        self.assertNotIn("Footnote", " ".join(t for _, t in blocks(doc)))

    def test_caption_of_a_figure_shown_as_an_example_is_part_of_the_picture(self):
        n = self.n + 1
        lines = self.first + [(LEFT + 10, n + 4, "Figure 1.3. A caption shown as an example."),
                              (LEFT, n + 6, "Figure 9.9. A figure with too much in it", 8)] + para(n + 8)
        doc = convert([lines], {0: [zone("text", 0, self.n - 1), zone("picture", n, n + 3), zone("caption", n + 4, n + 4),
                                    zone("caption", n + 6, n + 6), zone("text", n + 8, n + 7 + self.n)]})
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([plain(f["caption"]) for f in figs], ["Figure 9.9. A figure with too much in it"])
        self.assertNotIn("shown as an example", " ".join(t for _, t in blocks(doc)))

    def test_work_boxed_apart_from_its_author_is_said_with_them(self):
        w = lambda t: pymupdf.get_text_length(t, FONT, 8)  # noqa: E731
        lines = [(LEFT, 1, "A Title", 20), (LEFT + 60, 3, "Cake is never late, it is only somewhere else, as we all know", 8),
                 (RIGHT - w("A. Baker"), 4, "A. Baker", 8), (RIGHT - w("The Book of Cake"), 4.8, "The Book of Cake", 8)] + para(8)
        x1 = LEFT + 60 + w(lines[1][2])
        lines[2], lines[3] = (x1 - w("A. Baker"), 4, "A. Baker", 8), (x1 - w("The Book of Cake"), 4.8, "The Book of Cake", 8)
        doc = convert([lines], {0: [zone("section_header", 1, 1), zone("text", 3, 3), zone("text", 4, 4, LEFT + 100),
                                    Zone("text", 0.9, LEFT + 100, TOP + LEADING * 4.8 - 7, RIGHT, TOP + LEADING * 4.8 + 3),
                                    zone("text", 8, 7 + self.n)]}, params={"heading_min_size": 18})
        self.assertEqual([t for c, t in blocks(doc) if c == "attrib"], ["A. Baker The Book of Cake"])


class SignsInALine(unittest.TestCase):
    """Signs the PDF gives no character for, on the line or hung from above it, and marks
    set over or under a letter (books D and E)."""

    def setUp(self):
        self.first = para(0)
        self.n = len(self.first)

    def runs(self, line: list, sign: str = "+", **kw) -> list[dict]:
        n = self.n + 1
        with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == sign else c):
            doc = convert([self.first + line + para(n + 3)], {0: [
                zone("text", 0, self.n - 1), zone("text", n, n), zone("text", n + 3, n + 2 + self.n)]}, **kw)
        return next(b["runs"] for s in doc["sections"] for b in s["blocks"] if "cake" in plain(b.get("runs", [])))

    @staticmethod
    def said(runs: list[dict]) -> str:
        return "".join(r["t"] if r["s"] != "math" else "[]" for r in runs)

    def test_sign_on_the_line_leaves_the_line_under_it_whole(self):
        # it was taken for a big one that hangs: the letters under it were cut out of the next line
        n = self.n + 1
        doc_line = [(LEFT, n, "All of the cake is +(n) and so on"), (LEFT, n + 1, "for the authors of the cookery book.")]
        with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == "+" else c):
            doc = convert([self.first + doc_line + para(n + 4)], {0: [
                zone("text", 0, self.n - 1), zone("text", n, n + 1), zone("text", n + 4, n + 3 + self.n)]})
        runs = next(b["runs"] for s in doc["sections"] for b in s["blocks"] if "cake" in plain(b.get("runs", [])))
        self.assertEqual(self.said(runs), "All of the cake is [](n) and so on for the authors of the cookery book.")

    def test_ligature_keeps_its_letters_in_order(self):
        chars = [textline.Char(c, x, y0, x + 5, y0 + 10, 10, "F", 0, y0 + 8) for c, x, y0 in
                 [("d", 0, 0), ("f", 5, 0), ("i", 10.02, 0), ("n", 10, 0), ("e", 15, 0), ("s", 20, 0), ("\ufffd", 30, 0)]]
        row = textline.Row(chars, (1, 0))
        row.runs = textline.build_runs(chars)
        engine = mock.Mock(p={"body_size": 10}, marked={}, stats=Counter(), _unmapped=zoned.Zoned._unmapped,
                           _stands=zoned.Zoned._stands, _math_image=lambda *a: {"t": "", "s": "math"})
        got = zoned.Zoned._undecoded(engine, mock.Mock(rotation=0), 0, [row])
        self.assertTrue(plain(got[0].runs).startswith("dfines"))

    def test_arrow_over_a_letter_is_drawn_with_it(self):
        chars = [textline.Char(c, x, 0, x1, 10, 10, "F", 0, 8) for c, x, x1 in
                 [("a", 0, 5), ("n", 5, 10), ("d", 10, 15), ("\ufffd", 15, 15), (" ", 15, 15), ("u", 18, 23), (".", 23, 25)]]
        row = textline.Row(chars, (1, 0))
        row.runs = textline.build_runs(chars)
        seen = []
        engine = mock.Mock(p={"body_size": 10}, marked={}, stats=Counter(), _unmapped=zoned.Zoned._unmapped, _stands=zoned.Zoned._stands,
                           _math_image=lambda pno, host, x0, x1, top, bottom, body, rows: seen.append("".join(c.c for c in body)) or {"t": "", "s": "math"})
        got = zoned.Zoned._undecoded(engine, mock.Mock(rotation=0), 0, [row])
        self.assertEqual(seen, ["\ufffdu"])
        self.assertEqual(self.said(got[0].runs).strip(), "and [].")
        self.assertEqual(textline._tex_math("\u20d7", "F"), "\ufffd")

    def test_big_sign_is_not_wiped_with_the_line_above_it(self):
        # the box the PDF gives a sum lies over the line above, whose letters are left out of the drawing
        mk = lambda c, x, y0: textline.Char(c, x, y0, x + 8, y0 + 10, 10, "F", 0, y0 + 8)  # noqa: E731
        above, sign, host = mk("a", 100, 0), mk("\ufffd", 100, 5), mk("x", 120, 12)
        rows = [textline.Row([above], (1, 0)), textline.Row([sign, host], (1, 0))]
        engine = mock.Mock(p={"body_size": 10}, img_dir=Path(tempfile.mkdtemp()), _unmapped=zoned.Zoned._unmapped,
                           _reading=zoned.Zoned._reading)
        with mock.patch.object(zoned, "vector_snippet", return_value="") as snippet:
            zoned.Zoned._math_image(engine, 0, rows[1], 100, 108, 8, 24, [sign], rows)
        for spot in snippet.call_args.args[4]:
            self.assertFalse(spot.intersects(pymupdf.Rect(sign.x0, sign.y0, sign.x1, sign.y1)))

    def test_formula_over_two_lines_is_named_line_by_line(self):
        mk = lambda c, x, base, size=10: textline.Char(c, x, base - 8, x + 5, base + 2, size, "F", 0, base)  # noqa: E731
        got = zoned.Zoned._reading([mk("a", 0, 10), mk("d", 1, 22), mk("2", 6, 6, 6), mk("e", 7, 22), mk("b", 12, 10)])
        self.assertEqual("".join(c.c for c in got), "a2bde")

    def test_tilde_under_a_letter_does_not_cut_the_paragraph(self):
        mk = lambda c, x, y0: textline.Char(c, x, y0, x + 5, y0 + 10, 10, "F", 0, y0 + 8)  # noqa: E731
        line = textline.Row([mk("a", 0, 0), mk(",", 5, 0), mk("u", 10, 0)], (1, 0))
        got = textline._marks_under([line, textline.Row([mk("\u02dc", 10, 8.4)], (1, 0))])
        self.assertEqual(["".join(c.c for c in r.chars) for r in got], ["a,u\u0330"])

    def test_line_halves_that_meet_at_piled_scripts_are_one_line(self):
        def mk(text, x, y0, size, base):
            return [textline.Char(c, x + 0.5 * size * k, y0, x + 0.5 * size * (k + 1), y0 + size, size, "F", 0, base) for k, c in enumerate(text)]
        a = textline.Row(mk("about D", 0, 10, 10, 18) + mk("l", 35, 9, 6, 14), (1, 0))
        b = textline.Row(mk("i", 35, 9.5, 6, 14.5) + mk("? Some more words", 40, 10, 10, 18), (1, 0))
        self.assertTrue(textline._same_line(a, b))


class NestedTable(unittest.TestCase):
    def test_table_and_formula_inside_a_cell_stay_in_the_table(self):
        first = para(0)
        m = len(first)
        n, x, x2 = m + 2, LEFT, LEFT + 60
        lines = first + [(x, n - 1, "Table 9.1. A made-up test", 8), (x, n, "Item", 8), (x2, n, "What", 8), (x, n + 1, "Given", 8),
                         (x2, n + 1, "Some cakes set out so:", 8),
                         (x2, n + 2, "Kind", 8), (x2 + 50, n + 2, "Sum", 8), (x2, n + 3, "pears", 8), (x2 + 50, n + 3, "14", 8),
                         (x2, n + 4, "where all are sweet.", 8), (x, n + 5, "Rule", 8), (x2, n + 5, "Eat them.", 8)]
        y = lambda k: TOP + LEADING * k  # noqa: E731
        rules = tuple((x, y(k), RIGHT) for k in (n - 0.8, n + 0.3, n + 5.4)) + tuple((x2, y(k), x2 + 80) for k in (n + 1.3, n + 2.3, n + 3.3))
        doc = convert([lines + para(n + 8)], {0: [
            zone("text", 0, m - 1), zone("caption", n - 1, n - 1), zone("table", n, n + 1, LEFT, RIGHT),
            zone("table", n + 2, n + 3, x2, x2 + 80), zone("text", n + 4, n + 5), zone("text", n + 8, n + 7 + m)]}, rules=rules)
        tables = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table"]
        self.assertEqual(len(tables), 1)
        said = [[SignsInALine.said(c) for c in r["cells"]] for r in tables[0]["rows"]]
        self.assertEqual(said, [["Item", "What"], ["Given", "Some cakes set out so:\n[]\nwhere all are sweet."], ["Rule", "Eat them."]])
        self.assertEqual(plain(tables[0]["caption"]), "Table 9.1. A made-up test")


class Labels(unittest.TestCase):
    def test_label_that_comes_again_and_again_is_no_section(self):
        lines, zones, n = [], [], 0
        for name in ("Given", "Task", "Given", "Task", "Afterword"):
            lines += [(LEFT, n, name, SIZE, "tibo")] + para(n + 1, FILL)
            k = len(para(0, FILL))
            zones += [zone("section_header", n, n), zone("text", n + 1, n + k)]
            n += k + 2
        doc = convert([lines], {0: zones})
        self.assertEqual([t for c, t in blocks(doc) if c == "h3"], ["Afterword"])
        self.assertEqual([t for c, t in blocks(doc) if t in ("Given", "Task")], ["Given", "Task"] * 2)


class MarkedFormulas(unittest.TestCase):
    """Formulas and steps shown as right or wrong: the mark stays with each (book E)."""

    def shown(self, rows: list, kind: str, last: int, tall: int = 0) -> list[str]:
        first = para(0)
        n = len(first) + 1
        y, x = TOP + LEADING * n, LEFT
        strokes = [((x, y - 7, x + 5, y), (x, y, x + 5, y - 7))]
        if last:
            y += LEADING * last
            strokes.append(((x, y - 7, x + 5, y), (x, y, x + 5, y - 7)))
        lines = first + [(LEFT + 15 + dx, n + dn, *rest) for dx, dn, *rest in rows] + para(n + last + 3)
        with mock.patch.object(textline, "_tex_math", lambda c, font: "\ufffd" if c == "+" else c):
            doc = convert([lines], {0: [zone("text", 0, n - 2), zone(kind, n, n + max(last, tall)), zone("text", n + last + 3, 2 * n + last)]},
                          strokes=tuple(s for pair in strokes for s in pair))
        return [SignsInALine.said(b["runs"]) for s in doc["sections"] for b in s["blocks"] if "\u2717" in plain(b.get("runs", []))]

    def test_two_formulas_boxed_as_one_are_drawn_apart(self):
        self.assertEqual(self.shown([(0, 0, "f (x) = +"), (0, 2, "f (y) where + = 2")], "formula", 2), ["\u2717 []", "\u2717 []"])

    def test_step_with_a_sum_is_text_with_the_sum_drawn(self):
        got = self.shown([(0, 0, "3. (Adding.) Set it to + again")], "formula", 0)
        self.assertEqual(got, ["\u2717 3. (Adding.) Set it to [] again"])

    def test_example_with_a_line_in_typewriter_type_is_text(self):
        got = self.shown([(0, 0, "Each cake is a triple"), (10, 1, "(size, taste)", 8.6, "cour"), (0, 2, "in which size is a number.")], "code", 0, 2)
        self.assertEqual(got[:1], ["\u2717 Each cake is a triple\n(size, taste)\nin which size is a number."])


class Listings(unittest.TestCase):
    """Algorithms set as numbered lines (book F's framed "tables")."""

    def page(self, extra=()):
        first = para(0)
        n = len(first)
        code = [("1:", 0, "Algorithm go(x, y):"), ("2:", 20, "for all x do"), ("3:", 40, "y = x + 1"), ("4:", 20, "return y")]
        lines = first + [(LEFT + 10, n + 2 + k, num) for k, (num, _, _) in enumerate(code)] \
            + [(LEFT + 30 + dx, n + 2 + k, text) for k, (_, dx, text) in enumerate(code)] + [(x, n + line, t, size) for x, line, t, size in extra]
        return [lines], {0: [zone("text", 0, n - 1), zone("code", n + 2, n + 5 + (1 if extra else 0))]}

    def test_numbered_lines_are_written_as_lines_each_as_far_in_as_set(self):
        # they went out as a drawing of the box; read as a table they made two columns
        doc = convert(*self.page())
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual((fig["kind"], fig["origin"], fig["images"]), ("listing", "text", []))
        self.assertEqual([(line["n"], plain(line["runs"])) for line in fig["lines"]],
                         [("1:", "Algorithm go(x, y):"), ("2:", "for all x do"), ("3:", "y = x + 1"), ("4:", "return y")])
        self.assertEqual([line["indent"] for line in fig["lines"]], [0.0, 2.0, 4.0, 2.0])

    def test_listing_with_a_line_text_cannot_say_stays_a_drawing(self):
        doc = convert(*self.page(extra=[(LEFT + 60, 6, "3N", 6)]))  # a script row of its own
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual((fig["origin"], len(fig["images"])), ("fallback", 1))

    def test_listing_with_a_bar_set_apart_from_its_letter_stays_a_drawing(self):
        # book F: the bar over a set's name came as a line of its own and ended the line above
        doc = convert(*self.page(extra=[(LEFT + 60, 6, "\u00af", 10)]))
        fig = next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig")
        self.assertEqual((fig["origin"], len(fig["images"])), ("fallback", 1))

    def test_listing_lines_reach_the_book(self):
        from pdf2epub.epub import section_html
        doc = convert(*self.page())
        html = "".join(section_html(sec) for sec in doc["sections"])
        self.assertIn('<span class="lno"', html)
        self.assertIn("for all x do", html)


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
        doc = convert([first + [(LEFT, n + 2, "p(a) = 1"), (LEFT, n + 3, "else 0, as said")]],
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


class Panels(unittest.TestCase):
    """Book F: figures of several panels, each named over its picture ("(a) The path"),
    under one caption. The names were written as text: they parted the panels and cut
    the sentence that runs past the figure."""

    HALF = (LEFT + RIGHT) / 2

    def figure(self, names: list[tuple[float, int, str, float]], kinds: tuple = ("section_header", "caption")) -> dict:
        above, after = para(0, FILL * 2), [(LEFT, 14, "and goes on under it to its end.")]
        above = above[:-1] + [(LEFT, above[-1][1], "one more line filling the measure whose sentence is cut by a")]
        n = above[-1][1]
        page = above + names + [(LEFT, 12, "Figure 1.2 Two paths. (a) First. (b) Second.", SIZE - 1)] + after
        zones = [zone("text", 0, n), zone("picture", 7, 10, LEFT, self.HALF - 6), zone("picture", 7, 10, self.HALF + 6, RIGHT),
                 zone("caption", 12, 12), zone("text", 14, 14)]
        if kinds:
            zones += [zone(kinds[0], 6, 6, LEFT, LEFT + 70), zone(kinds[1], 6, 6, self.HALF + 5, self.HALF + 80)]
        return convert([page], {0: zones}, strokes=((LEFT + 5, TOP + LEADING * 7, self.HALF - 10, TOP + LEADING * 10),
                                                    (self.HALF + 9, TOP + LEADING * 7, RIGHT - 5, TOP + LEADING * 10)))

    def check(self, doc: dict) -> None:
        figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
        self.assertEqual([(len(f["images"]), plain(f["caption"])[:10]) for f in figs], [(1, "Figure 1.2")])
        x0, y0, x1, _ = figs[0]["images"][0]["box"]
        self.assertLess(x0, LEFT + 1)
        self.assertGreater(x1, RIGHT - 3)
        self.assertLess(y0, TOP + LEADING * 6)  # the names are in the drawing
        text = " ".join(t for _, t in blocks(doc))
        self.assertNotIn("(a) One path", text)
        self.assertNotIn("(b) Other", text)

    def test_named_panels_are_one_drawing_under_their_caption(self):
        names = [(LEFT + 2, 6, "(a) One path", SIZE - 2), (self.HALF + 8, 6, "(b) Other path", SIZE - 2)]
        self.check(self.figure(names))
        self.check(self.figure(names, ("list_item", "text")))

    def test_sentence_goes_on_past_a_figure_with_named_panels(self):
        doc = self.figure([(LEFT + 2, 6, "(a) One path", SIZE - 2), (self.HALF + 8, 6, "(b) Other path", SIZE - 2)],
                          ("list_item", "text"))
        self.assertTrue(any("is cut by a and goes on under it" in t for _, t in blocks(doc)))

    def test_name_of_a_panel_the_model_did_not_box_is_drawn_too(self):
        names = [(LEFT + 2, 6, "(a) One path", SIZE - 2), (self.HALF + 8, 6, "(b) Other path", SIZE - 2)]
        real = zoned.tidy
        with mock.patch.object(zoned, "tidy", lambda zs: [z for z in real(zs) if not (z.kind == "section_header")]):
            self.check(self.figure(names))


class CutSentences(unittest.TestCase):
    """Book F: sentences cut where the page or a line set apart comes between."""

    MEASURE = 337  # where the filler lines end
    LAST = "and then one more line filling the measure whose sentence is cut by a"
    FULL = SIZE * (MEASURE - LEFT) / pymupdf.get_text_length(LAST, FONT, SIZE)  # the size at which it does

    def test_sentence_goes_on_in_a_paragraph_set_in_as_a_whole(self):
        lines = para(0, FILL * 2)
        lines = lines[:-1] + [(LEFT, lines[-1][1], self.LAST, self.FULL)]
        doc = convert([lines, [(LEFT + 13, 0, "page that turns here and then ends:")]],
                      {0: [zone("text", 0, lines[-1][1])], 1: [zone("text", 0, 0)]})
        self.assertTrue(any("cut by a page that turns" in t for _, t in blocks(doc)))

    def test_address_in_the_middle_of_the_measure_is_a_line_of_its_own(self):
        lines = para(0, FILL * 2)
        lines = lines[:-1] + [(LEFT, lines[-1][1], self.LAST, self.FULL)]
        n = lines[-1][1]
        width = pymupdf.get_text_length("www.example.org", FONT, SIZE)
        doc = convert([lines + [((LEFT + self.MEASURE - width) / 2, n + 1, "www.example.org"), (LEFT, n + 2, "to look at the rest of it.")]],
                      {0: [zone("text", 0, n + 1), zone("text", n + 2, n + 2)]})
        self.assertIn(("eq", "www.example.org"), blocks(doc))

    def test_text_opening_with_a_table_number_goes_on_with_its_sentence(self):
        first = para(0, FILL * 2)
        first = first[:-1] + [(LEFT, first[-1][1], self.LAST, self.FULL)]
        doc = convert([first, [(LEFT, 6, "Figure 3.1. A drawing of nothing.", SIZE - 1),
                               (LEFT, 8, "Table 2.4. Row 7 finds the sum of it all.")]],
                      {0: [zone("text", 0, first[-1][1])],
                       1: [zone("picture", 0, 4), zone("caption", 6, 6), zone("caption", 8, 8)]})
        self.assertTrue(any("cut by a Table 2.4. Row 7" in t for _, t in blocks(doc)), blocks(doc))

    def test_second_paragraph_of_a_note_stays_in_the_note(self):
        # book E: it cut the sentence of the text going on over the page
        lines = para(0, FILL * 2)
        lines = lines[:-1] + [(LEFT, lines[-1][1], self.LAST, self.FULL)]
        n = lines[-1][1]
        notes = [(LEFT, 30, "1", 5), (LEFT + 5, 30, "A note about something:", 7), (LEFT + 9, 32, "the words of somebody else.", 7)]
        doc = convert([lines + notes, [(LEFT, 0, "page that turns here.")]],
                      {0: [zone("text", 0, n), zone("footnote", 30, 30), zone("text", 32, 32)], 1: [zone("text", 0, 0)]},
                      params={"note_size": 7, "note_marker_max_size": 5})
        self.assertEqual([plain(x["runs"]) for s in doc["sections"] for x in s["notes"]],
                         ["A note about something:\nthe words of somebody else."])
        self.assertTrue(any("cut by a page that turns" in t for _, t in blocks(doc)))


class Scripts(unittest.TestCase):
    """What the characters of one line say, before any zone is looked at."""

    @staticmethod
    def row(*parts: tuple) -> textline.Row:
        """(text, x, size, baseline) of each piece, set at half an em a letter."""
        chars = [textline.Char(c, x + 0.5 * size * k, base - 0.8 * size, x + 0.5 * size * (k + 1), base + 0.2 * size, size, "F", 0, base)
                 for text, x, size, base in parts for k, c in enumerate(text)]
        r = textline.Row(chars, (1, 0))
        textline._script_shifts(r)
        r.runs = textline._build_runs(r.chars)
        return r

    def test_script_of_a_script_is_one_level_deeper(self):
        # book E: "x" with "j", and "i" under the "j", came out as "x" with "ji"
        runs = self.row(("abc x", 0, 10, 100), ("j", 25, 7.6, 102), ("i", 29, 6, 103.5)).runs
        self.assertEqual([(r["t"], r["s"]) for r in runs], [("abc x", ""), ("j", "sub"), ("i", "sub>sub")])
        self.assertEqual(epub.runs_html(runs[1:], "s1"), "<sub>j</sub><sub><sub>i</sub></sub>")

    def test_short_line_with_more_script_than_text_keeps_its_script(self):
        # book D, a table: "SS" with "Treatment" under it lost the subscript
        runs = self.row(("SS", 0, 8.5, 100), ("Treatment", 9, 5.9, 101.3)).runs
        self.assertEqual([(r["t"], r["s"]) for r in runs], [("SS", ""), ("Treatment", "sub")])

    def test_stack_inside_a_subscript_reads_upper_then_lower(self):
        # book F: "δ" with "2" over "rot", all of it an index, read "δr2ot"
        r = self.row(("abcd", 0, 10, 98), ("d", 20, 7, 100), ("r", 23.6, 5, 102.4), ("2", 23.8, 5, 97.6), ("ot", 26.3, 5, 102.4))
        self.assertEqual("".join(c.c for c in r.chars), "abcdd2rot")

    def test_tilde_over_equals_is_one_sign(self):
        # book E: the sign for "congruent" came out as "~="
        c = lambda t, base: textline.Char(t, 10, base - 8, 18, base + 2, 10, "F", 0, base)  # noqa: E731
        self.assertEqual([x.c for x in textline._negations([c("\u223c", 97), c("=", 100)])], ["\u2245"])

    def test_pieces_of_a_line_keep_the_order_of_a_ligature(self):
        # book E: "infinitesimally" read "infni itesimally" where a drawn sign cut its line in two
        def piece(text: str, xs: list, size: float = 10) -> textline.Row:
            return textline.Row([textline.Char(c, x, 0, x + 3, 10, size, "F", 0, 8) for c, x in zip(text, xs)], (1, 0))
        a = piece("infinite", [0, 3, 6, 10.5, 9, 12, 15, 18])  # the ligature's "i" is boxed past the "n"
        b = piece("xy", [-10, 40])
        self.assertIn("infinite", "".join(c.c for c in textline._join_chars(a, b)))

    def test_loose_letters_of_a_math_font_are_one_word(self):
        # book D: "min" set as three variables came out "mi n"
        def chars(font: str) -> list:
            xs = [("m", 0, 4.3), ("i", 4.6, 6.4), ("n", 7.2, 10)]
            return [textline.Char(c, a, 0, b, 6, 5.9, font, 0, 5) for c, a, b in xs]
        self.assertEqual("".join(c.c for c in textline._drop_fake_spaces(chars("MT2MIT"), (1, 0))), "min")
        self.assertEqual("".join(c.c for c in textline._drop_fake_spaces(chars("Times"), (1, 0))), "mi n")
        comma = [textline.Char(c, x, 0, x + 3, 10, 10, "CMMI10", 0, 8) for c, x in ((",", 0), ("b", 4.2))]
        self.assertEqual("".join(c.c for c in textline._drop_fake_spaces(comma, (1, 0))), ", b")


class NestedFractions(unittest.TestCase):
    def rows(self, over: str) -> list:
        pdf = pymupdf.open()
        page = pdf.new_page(width=400, height=200)
        page.insert_text((50, 100), "the value of", fontsize=10)
        w = pymupdf.get_text_length(over, "helv", 6)
        page.insert_text((112, 96), over, fontsize=6)
        page.insert_text((110 + w / 2, 104.5), "2", fontsize=6)
        page.draw_line((111.5, 97.7), (112.5 + w, 97.7), width=0.4)
        page.insert_text((116 + w, 100), "is known", fontsize=10)
        return textline.page_rows(page)

    def test_brackets_in_brackets_are_drawn_as_set(self):
        # book E sets the stacked form beside the one on the line to compare them
        chars = [c for r in self.rows("n(n+1)+1") for c in r.chars]
        self.assertEqual([c.font for c in chars if c.font.startswith(textline.STACKED) and not c.c.isspace()], ["stacked:(n(n+1)+1)/2"])
        line = zoned.spelled(max(self.rows("n(n+1)+1"), key=lambda r: len(r.chars)))
        self.assertIn("(n(n+1)+1)/2", line.text)  # a listing writes it out

    def test_plain_ones_stay_on_the_line(self):
        self.assertIn("(n+1)/2", " ".join(r.text for r in self.rows("n+1")))


class LetteredItems(unittest.TestCase):
    def test_lettered_items_under_a_numbered_one_are_set_in(self):
        # book E: the steps (a), (b) of step 2 stood level with it
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT, n + 1, "2. For each value in the list,"), (LEFT + 16, n + 2, "(a) take the value, and"),
                                (LEFT + 16, n + 3, "(b) add it to the sum.")]],
                      {0: [zone("text", 0, n - 1)] + [zone("list_item", n + k, n + k) for k in (1, 2, 3)]})
        items = [(plain(b["runs"])[:3].strip(), bool(b.get("sub"))) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "item"]
        self.assertEqual(items, [("2.", False), ("(a)", True), ("(b)", True)])
        self.assertFalse(any("_x0" in b for s in doc["sections"] for b in s["blocks"]))


class EquationGroups(unittest.TestCase):
    def test_equations_the_model_called_a_table_are_text(self):
        # book F (printed pp. 28-29): four groups went out as drawings
        first = para(0)
        n = len(first)
        doc = convert([first + [(LEFT + 20, n + 2, "p(open) = 0.6"), (LEFT, n + 3, "and"), (LEFT + 20, n + 4, "p(closed) = 0.4")]],
                      {0: [zone("text", 0, n - 1), zone("table", n + 2, n + 4)]})
        self.assertEqual(blocks(doc)[1:], [("eq", "p(open) = 0.6"), ("eq", "and"), ("eq", "p(closed) = 0.4")])


class StackedTables(unittest.TestCase):
    """A table of a test's steps, with a formula of three levels in one cell (book D, 10.3)."""

    def table(self, zone_end: int = 9) -> tuple[dict, dict]:
        first = para(0)
        n = len(first)
        y = lambda k: TOP + LEADING * (n + k)  # noqa: E731
        small = SIZE - 1.5
        lines = first + [
            (LEFT, n + 2, "Item", small), (LEFT + 60, n + 2, "Description", small),
            (LEFT, n + 3.2, "Input", small), (LEFT + 60, n + 3.2, "Two samples of the same kind", small),
            (LEFT, n + 5, "Steps", small), (LEFT + 60, n + 5, "Find", small), (LEFT + 80, n + 5, "t=", small, "tiit"),
            (LEFT + 92, n + 4.5, "a+b", small, "tiit"), (LEFT + 95, n + 5.6, "c", small, "tiit"),
            (LEFT + 112, n + 5, "where every value is", small),
            (LEFT + 68, n + 6.6, "known in advance", small),
            (LEFT, n + 7.6, "Result", small), (LEFT + 60, n + 7.6, "Two sided: reject it", small),
            (LEFT + 60, n + 8.6, "One sided: keep it", small)]
        ends = [y(1.2), y(2.4), y(9)]
        with mock.patch.object(extract_module, "unmapped_math_fonts", lambda rows: {"Times-Italic"}):
            doc = convert([lines], {0: [zone("text", 0, n - 1), Zone("table", 0.9, LEFT - 1, y(1.2) - 1, RIGHT + 1, y(zone_end) + 1)]},
                          rules=tuple((LEFT, e, RIGHT) for e in ends))
        return doc, next(b for s in doc["sections"] for b in s["blocks"] if b["t"] == "table")

    def check(self, table: dict) -> None:
        rows = [["".join("[m]" if r["s"] == "math" else r["t"] for r in c) for c in row["cells"]] for row in table["rows"]]
        self.assertEqual(rows, [["Item", "Description"], ["Input", "Two samples of the same kind"],
                                ["Steps", "Find [m] where every value is known in advance"],
                                ["Result", "Two sided: reject it"], ["", "One sided: keep it"]])

    def test_formula_of_several_levels_is_one_drawing_in_its_line(self):
        self.check(self.table()[1])

    def test_table_boxed_short_reaches_its_bottom_rule(self):
        doc, table = self.table(zone_end=6.8)
        self.check(table)
        self.assertEqual(doc["stats"]["tables_reached_down"], 1)


if __name__ == "__main__":
    unittest.main()
