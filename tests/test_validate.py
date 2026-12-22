"""Validation checks on the built EPUB: reader settings and kept line breaks."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from pdf2epub import boundaries
from pdf2epub.validate import content_checks, line_breaks, reader_overrides


def epub(css: str = "", body: str = "<p>Text.</p>", extra: dict | None = None) -> Path:
    path = Path(tempfile.mkdtemp()) / "t.epub"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("OEBPS/style.css", css)
        z.writestr("OEBPS/text/s01.xhtml", f"<html><body>{body}</body></html>")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return path


class ReaderSettings(unittest.TestCase):
    def test_relative_styles_and_hairline_borders_pass(self):
        css = ("p { text-indent: 1.2em; margin: 0.4em 0; } table { border-top: 1px solid; } "
               "sup, sub { font-size: 0.6em; } blockquote { font-size: 0.92em; }")
        body = '<p class="fm" style="font-size: 0.75em; margin: 1.1em 0 0">x</p><img style="width: 20em"/>'
        self.assertEqual(reader_overrides(epub(css, body)), [])

    def test_embedded_font_is_caught(self):
        found = reader_overrides(epub("@font-face { src: url(a.otf); }", extra={"OEBPS/fonts/a.otf": "x"}))
        self.assertTrue(any("font file" in f for f in found))
        self.assertTrue(any("@font-face" in f for f in found))

    def test_font_family_is_caught_in_css_and_style(self):
        self.assertTrue(reader_overrides(epub("body { font-family: Palatino; }")))
        self.assertTrue(reader_overrides(epub(body='<p style="font-family: serif">x</p>')))

    def test_absolute_sizes_positions_and_backgrounds_are_caught(self):
        for css in ("p { width: 300px; }", "p { font-size: 10pt; }", "div { position: absolute; }",
                    "p { background-color: white; }"):
            with self.subTest(css=css):
                self.assertTrue(reader_overrides(epub(css)))

    def test_tiny_running_text_is_caught(self):
        self.assertTrue(reader_overrides(epub("p.note { font-size: 0.6em; }")))
        self.assertTrue(reader_overrides(epub(body='<p style="font-size: 55%">x</p>')))


class SentencesCut(unittest.TestCase):
    def cut(self, *blocks):
        return boundaries.cut_around_figures({"sections": [{"blocks": [
            {"t": "fig", "images": [], "caption": []} if b is None else {"t": "p", "runs": [{"t": b[0], "s": ""}], **b[1]} for b in blocks]}]})

    def test_sentence_cut_by_a_figure_and_the_name_of_its_panel(self):
        a, b = ("The box moves by means of", {}), ("its own weight alone.", {})
        self.assertEqual(len(self.cut(a, ("(a) The box", {"cls": "small"}), None, b)), 1)
        self.assertEqual(self.cut(("The box moves.", {}), None, b), [])

    def test_word_cut_at_its_hyphen(self):
        self.assertEqual(len(self.cut(("The box moves under the rain-", {}), ("bows and stops.", {}))), 1)


class KeptLineBreaks(unittest.TestCase):
    def test_wrapped_copyright_lines_are_inside_a_sentence(self):
        # book B's copyright page kept the printed lines of one sentence
        html = ("<p>All rights reserved. No part of this publication may be reproduced,<br/>"
                "stored in a retrieval system, or transmitted, in any form or by any means,<br/>"
                "without the prior permission in writing of Example University Press</p>")
        inside, between = line_breaks([html])
        self.assertEqual(len(inside), 2)
        self.assertEqual(between, [])

    def test_lines_the_book_ends_on_purpose_are_no_broken_sentence(self):
        html = '<p class="noindent set-lines">Look at the made-up thing and all of its many parts<br/>for the purpose of this test</p>'
        self.assertEqual(line_breaks([html]), ([], []))

    def test_formula_drawn_on_a_line_of_its_own_breaks_no_sentence(self):
        html = ('<table><tr><td>Work out the sum of all of the cakes in the shop, as in<br/><svg class="math"><title>x = y</title></svg>'
                "<br/>if the number of cakes in the shop is known to all of them</td></tr></table>")
        self.assertEqual(line_breaks([html]), ([], []))

    def test_line_ending_in_a_little_word_is_inside_a_sentence(self):
        # book B's epigraph attribution broken inside the title of the work
        html = ("<p class=\"attrib\"><em>A. N. Author</em>, 1801, ‘Essai sur "
                "l’art des<br/>machines et la physique’, translated by B. Reader</p>")
        self.assertEqual(len(line_breaks([html])[0]), 1)

    def test_paragraphs_joined_by_a_break_are_between_sentences(self):
        # one publisher copyright: two paragraphs in one <p>
        html = ("<p>© Example-Verlag London 2014, all rights for translation reserved by the publisher.<br/>"
                "The use of general descriptive names in this publication does not imply anything.</p>")
        inside, between = line_breaks([html])
        self.assertEqual((len(inside), len(between)), (0, 1))

    def test_short_set_lines_are_left_alone(self):
        # an address and a signature: each line was set on its own
        address = "<p>Jane Example<br/>Department of Computing<br/>and Information Systems<br/>Australia</p>"
        signature = "<p class=\"signature\">Prof. Carl First,<br/>Prof. Per Second, and<br/>Dr. Lena Öberg</p>"
        self.assertEqual(line_breaks([address, signature]), ([], []))

    def test_title_label_over_title_is_left_alone(self):
        self.assertEqual(line_breaks(["<h1><span class=\"kicker\">Chapter 1</span><br/>Introduction</h1>"]),
                         ([], []))


if __name__ == "__main__":
    unittest.main()


class Coverage(unittest.TestCase):
    """Words the EPUB shows as pictures are not missing text."""

    def setUp(self):
        import pymupdf
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 100), "plain words here run along the line", fontname="tiro", fontsize=10)
        page.insert_text((60, 300), "inside the figure screenshot table names", fontname="tiro", fontsize=10)
        self.pdf = Path(tempfile.mkdtemp()) / "c.pdf"
        doc.save(self.pdf)
        self.params = {"body_size": 10, "header_ymax": 0, "vector_figure_pages": []}
        self.book = epub(body="<p>plain words here run along the line</p>")

    def test_text_inside_a_figure_image_is_not_missing(self):
        # book D p190: tool output shown in Fig. 13.3 counted as 24 lost words
        from pdf2epub.validate import coverage, figure_boxes
        _, before = coverage(self.pdf, self.params, self.book)
        self.assertLess(before, 100)
        fig = {"sections": [{"blocks": [{"t": "fig", "images": [
            {"src": "images/p000-map.png", "page": 0, "box": [40, 280, 360, 320]}]}]}]}
        _, after = coverage(self.pdf, self.params, self.book, figure_boxes(fig))
        self.assertEqual(after, 100)


class FigureNumbering(unittest.TestCase):
    @staticmethod
    def doc(body: str) -> dict:
        fig = lambda n: {"t": "fig", "caption": [{"t": f"Figure 2.{n} A caption.", "s": ""}], "images": []}
        return {"sections": [{"id": "s01", "title": "", "blocks": [fig(2), fig(3), {"t": "p", "runs": [{"t": body, "s": ""}]}],
                              "notes": []}], "stats": {}, "meta": {}}

    def test_number_the_book_never_names_is_a_gap_not_a_lost_caption(self):
        # book F numbers a table 3.1 and its first figure 3.2: "Figure 3.1" was reported missing
        line = next(m for m in content_checks(self.doc("As Figure 2.2 shows."), epub()) if m.startswith("Figure 2"))
        self.assertNotIn("MISSING", line)
        self.assertIn("not in the book [1]", line)

    def test_number_the_text_names_is_missing(self):
        line = next(m for m in content_checks(self.doc("Figure 2.1 A caption left as text."), epub()) if m.startswith("Figure 2"))
        self.assertIn("MISSING [1]", line)
