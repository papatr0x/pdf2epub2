"""Printed line breaks: kept where a line was set on its own (an address, a list in a
cell, a name over a title), dropped where the text only wrapped, and a paragraph of
its own where a long line closed a sentence. Synthetic text only."""

import types
import unittest

import pymupdf

from pdf2epub import boundaries
from pdf2epub.extract import Extractor
from pdf2epub.frontmatter import _groups
from pdf2epub.model import plain
from pdf2epub.textline import page_rows

from synthetic import FONT, LEFT, body, convert


def rows_of(lines: list[tuple[float, float, str]], size: float = 8, width: float = 400):
    """Rows of a page with each (x, y, text) set in ``size``."""
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=600)
    for x, y, text in lines:
        page.insert_text((x, y), text, fontname=FONT, fontsize=size)
    return page, page_rows(page)


class LineBreakKind(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(boundaries.line_break("may be reproduced,", "stored in a system"), "sentence")
        self.assertEqual(boundaries.line_break("Department of Computing", "and Information Systems"), "sentence")
        self.assertEqual(boundaries.line_break("‘Preface sur l’Utilite des", "Mathematiques et la Physique’"),
                         "sentence")
        self.assertEqual(boundaries.line_break(
            "All rights are reserved by the Publisher, whatever the material.", "The use of names"), "paragraph")
        self.assertIsNone(boundaries.line_break("Carl Sagan", "The Demon-Haunted World"))
        self.assertIsNone(boundaries.line_break("Australia", "Printed on acid-free paper"))
        self.assertIsNone(boundaries.line_break("Prerequisites:", "none"))


class CopyrightPage(unittest.TestCase):
    """The copyright page keeps its lines (join_lines off): only where a line was set."""

    def groups(self, lines, right=300):
        _, rows = rows_of([(50, 60 + 10 * k, t) for k, t in enumerate(lines)])
        return [plain(g["runs"]) for g in _groups(rows, join_lines=False, right=right or rows[0].x1 + 1)]

    def test_sentence_running_on_is_joined(self):
        # Tao: "No part of this publication may be reproduced, / stored in a retrieval system, ..."
        out = self.groups(["All rights reserved. No part of this may be reproduced,",
                           "stored in a retrieval system, or transmitted"])
        self.assertEqual(out, ["All rights reserved. No part of this may be reproduced, stored in a retrieval "
                               "system, or transmitted"])

    def test_address_lines_stay_apart_except_where_they_run_on(self):
        # Writing: "Department of Computing / and Information Systems" is one line of the address
        out = self.groups(["Justin Zobel", "Department of Computing", "and Information Systems", "Australia"])
        self.assertEqual(out, ["Justin Zobel\nDepartment of Computing and Information Systems\nAustralia"])

    def test_long_line_closing_a_sentence_ends_a_paragraph(self):
        # Springer: "...reserved by the Publisher, whether ... / The use of general names..." in one <p>
        out = self.groups(["are reserved by the publisher, whatever the material is.",
                           "The use of general names does not imply anything."])
        self.assertEqual(len(out), 2)

    def test_record_field_ending_a_wrapped_line_ends_a_paragraph(self):
        # Tools' CIP record: "Title: ... / Elena Bodrova & Deborah Leong." then "Description: ..."
        out = self.groups(["Title: Tools of the mind : the approach to early childhood /",
                           "Elena Bodrova & Deborah Leong.",
                           "Description: Third edition."], right=None)  # the first line fills the measure
        self.assertEqual(out[0], "Title: Tools of the mind : the approach to early childhood / Elena Bodrova & "
                                 "Deborah Leong.")
        self.assertEqual(len(out), 2)


class TableCell(unittest.TestCase):
    def test_wrapped_sentences_in_a_cell_are_joined(self):
        # Tools p202: "Children play roles ... rules for action. / Children may play several roles at"
        # was kept as a line break, read as the next item of a list in the cell
        lines = ["Children play roles that have specific", "characteristics or rules for action.",
                 "Children may play several roles at", "once."]
        edge = 155 + max(pymupdf.get_text_length(t, fontsize=9) for t in lines) + 6  # 5 pt inside its rules
        doc = pymupdf.open()
        page = doc.new_page(width=300, height=200)
        for y in (20, 40, 100):
            page.draw_line((20, y), (edge, y), width=0.5)
        for x in (20, 150, edge):
            page.draw_line((x, 20), (x, 100), width=0.5)
        page.insert_text((25, 33), "Before", fontname="hebo", fontsize=9)
        page.insert_text((155, 33), "After", fontname="hebo", fontsize=9)
        page.insert_text((25, 53), "Play has no roles", fontsize=9)
        for k, line in enumerate(lines):
            page.insert_text((155, 53 + 12 * k), line, fontsize=9)
        text = " ".join(lines)
        rows = page_rows(page)
        fake = types.SimpleNamespace(stats={}, _strip_runs=Extractor._strip_runs)
        table = Extractor._grid_table(fake, page, pymupdf.Rect(20, 20, edge, 100), rows, set())
        self.assertEqual(plain(table["rows"][1]["cells"][1]),
                         text)


class Attribution(unittest.TestCase):
    def test_attribution_breaking_inside_a_title_is_joined(self):
        # Tao's epigraph: "..., 1729, ‘Preface sur l’Utilite des / Mathematiques et la Physique’"
        words, quote, cur = ("The quotation runs in smaller type, set in from both margins, and says what "
                             "it says " * 4).split(), [], ""
        for w in words:  # justified-left at 8 pt between 80 and 320
            if cur and pymupdf.get_text_length(cur + " " + w, FONT, 8) > 240:
                quote.append((80, cur, 8))
                cur = w
            else:
                cur = (cur + " " + w).strip()
        quote.append((80, cur, 8))
        attrib = ["Fontenelle, 1729, Preface sur Utilite des", "Mathematiques et la Physique"]
        right = max(x + pymupdf.get_text_length(t, FONT, 8) for x, t, _ in quote)
        lines = [(right - pymupdf.get_text_length(t, FONT, 8), t, 8) for t in attrib]
        page = body()[:12] + [(LEFT, None)] + quote + lines + [(LEFT, None)] + body()[:12]
        doc = convert([body()[:40], page])
        found = [plain(b["runs"]) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "attrib"]
        self.assertEqual(found, ["Fontenelle, 1729, Preface sur Utilite des Mathematiques et la Physique"])

    def test_name_over_a_title_keeps_its_break(self):
        quote = [(80, "A short quotation set in smaller type, in from both margins,", 8),
                 (80, "and says what it says in two lines of the column.", 8)]
        right = max(x + pymupdf.get_text_length(t, FONT, 8) for x, t, _ in quote)
        lines = [(right - pymupdf.get_text_length(t, FONT, 8), t, 8) for t in ["Carl Sagan", "The Demon-Haunted World"]]
        page = body()[:12] + [(LEFT, None)] + quote + lines + [(LEFT, None)] + body()[:12]
        doc = convert([body()[:40], page])
        found = [plain(b["runs"]) for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "attrib"]
        self.assertEqual(found, ["Carl Sagan\nThe Demon-Haunted World"])


if __name__ == "__main__":
    unittest.main()


class FigureCrop(unittest.TestCase):
    """A drawing that runs into an edge of its crop was cut there (Experimentation
    Fig. 6.1: the lines up to "Experiment objective" were cut, the label left in the text)."""

    def pix(self, draw):
        doc = pymupdf.open()
        page = doc.new_page(width=100, height=100)
        draw(page)
        return page.get_pixmap(clip=pymupdf.Rect(20, 20, 80, 80))

    def test_line_running_out_of_the_crop(self):
        from pdf2epub.extract import ink_edges
        self.assertEqual(ink_edges(self.pix(lambda p: p.draw_line((50, 50), (50, 5)))), ["top"])

    def test_drawing_inside(self):
        from pdf2epub.extract import ink_edges
        self.assertEqual(ink_edges(self.pix(lambda p: p.draw_rect(pymupdf.Rect(30, 30, 70, 70)))), [])
