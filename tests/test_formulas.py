"""Formulas: set as text where text can say them (a stacked fraction inside a line
becomes "1/2"), drawn where it cannot (a display fraction stays for the equation
image). Synthetic pages only."""

import unittest

import pymupdf

from pdf2epub import boundaries
from pdf2epub.epub import runs_html
from pdf2epub.extract import Extractor
from pdf2epub.textline import Char, Row, build_runs, page_rows
from tests.synthetic import LEFT, body, convert


def fraction_page(num_size: float) -> pymupdf.Page:
    """A line "the sum 1/2 + 1/3 is small" with both fractions stacked over a bar,
    numerator and denominator in ``num_size``."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.insert_text((50, 100), "the sum", fontname="tiro", fontsize=10.5)
    x = 50 + pymupdf.get_text_length("the sum ", "tiro", 10.5)
    for num, den in (("1", "2"), ("1", "3")):
        w = pymupdf.get_text_length(num, "tiro", num_size)
        page.insert_text((x, 95), num, fontname="tiro", fontsize=num_size)
        page.draw_line((x, 97.5), (x + w, 97.5), width=0.48)
        page.insert_text((x, 103 + num_size * 0.6), den, fontname="tiro", fontsize=num_size)
        x += w + 3
        page.insert_text((x, 100), "+" if den == "2" else "is small", fontname="tiro", fontsize=10.5)
        x += pymupdf.get_text_length("+ ", "tiro", 10.5)
    return page


class InlineFractions(unittest.TestCase):
    def test_stacked_fraction_in_a_line_becomes_text(self):
        # Tao p30: "the fact that 1/1 + 1/2 + 1/3 + · · ·" came out "1 3 + · · ·"
        texts = [r.text for r in page_rows(fraction_page(7.9))]
        line = next(t for t in texts if t.startswith("the sum"))
        self.assertIn("1/2", line)
        self.assertIn("1/3", line)
        self.assertEqual(len(texts), 1)

    def test_full_size_fraction_is_left_to_the_display(self):
        texts = [r.text for r in page_rows(fraction_page(10.5))]
        self.assertFalse(any("1/2" in t for t in texts))


class ItalicBeforeExponent(unittest.TestCase):
    def test_parenthesis_gets_italic_correction(self):
        # Tao p34: "(n − 2)²", the italic ")" leaned into the exponent
        html = runs_html([{"t": "(n", "s": "i"}, {"t": " − 2", "s": ""}, {"t": ")", "s": "i"},
                          {"t": "2", "s": "sup"}], "s1")
        self.assertIn('<em class="ic">)</em><sup>2</sup>', html)


def chars(text: str, x: float, base: float, size: float = 10, gap_at: str = "") -> list[Char]:
    """Glyphs of ``text`` side by side; '\ufffd' is a glyph with no character, as the
    PDF gives them. ``gap_at`` leaves a word gap before each of its characters (the
    PDF sets no space there)."""
    out = []
    for c in text:
        if c in gap_at:
            x += 3
        w = 0.5 * size
        out.append(Char(c, x, base - 0.8 * size, x + w, base + 0.2 * size, size, "Times-Roman", 0, base))
        x += w
    return out


def row(cs: list[Char]) -> Row:
    r = Row(cs, (1.0, 0.0))
    r.runs = build_runs(cs)
    return r


class StubMath:
    """What the math passes need of the extractor; images are recorded, not drawn."""
    raw_math: set = set()
    p = {"body_size": 10}

    def __init__(self):
        self.images = []

    def _math_image(self, page, pno, r, cs, others=()):
        self.images.append("".join(c.c for c in cs))
        return {"t": self.images[-1], "s": "math", "src": "images/x.svg"}


class UndecodedGlyphs(unittest.TestCase):
    def test_token_with_undecoded_glyph_is_an_image(self):
        # Writing p134: "low Σ1000" then "i/1000. Nor is it" with no space characters
        line = row(chars("low", 50, 100) + chars("\ufffd1000.Nor", 70, 100, gap_at="N"))
        stub = StubMath()
        runs = Extractor._glyph_runs(stub, None, 0, line)
        self.assertEqual(stub.images, ["\ufffd1000"])
        text = "".join(r["t"] for r in runs if not r.get("src"))
        self.assertNotIn("\ufffd", text)
        self.assertIn("Nor", text)

    def test_line_of_math_takes_its_limits(self):
        # Writing p273: "(c) Σ_{j=1}^{k-1} v_j" came out as "(c) �k−1" and "j=1" apart
        page = pymupdf.open().new_page()
        host = row(chars("(c) \ufffdk−1", 50, 100))
        limit = row(chars("j=1", 70, 106, size=7))
        kinds = {id(host): "item", id(limit): "small"}
        stub = StubMath()
        taken = Extractor._math_lines(stub, page, 0, [host, limit], kinds)
        self.assertEqual(taken, [limit])
        self.assertEqual(host.runs[0]["t"], "(c) ")
        self.assertEqual(stub.images, ["\ufffdk−1j=1"])


class MathLines(unittest.TestCase):
    def test_line_of_math_is_not_prose(self):
        # Tao p73: a full-width equation, then "and so we can expand out Y as"
        eq = {"t": "p", "runs": [{"t": "(A1 − Ai) · (A1 − Ai) = 2 − 2A1 · Ai", "s": ""}]}
        after = {"t": "p", "runs": [{"t": "and so we can expand out Y as", "s": ""}]}
        self.assertFalse(boundaries.suspicious(eq, after))

    def test_lines_all_in_math_type_make_a_display(self):
        # Experimentation p141: "d = ...", "Sd = 27.358", "t0 = 0.39" set at the
        # paragraph indent, one paragraph each
        pages = [body(2) + [(LEFT + 15, "s = 27.358", 10, "symb"), (LEFT + 15, "t = 0.39", 10, "symb")]
                 + body(1)]
        doc = convert(pages)
        kinds = [b["t"] for s in doc["sections"] for b in s["blocks"] if b["t"] != "pb"]
        self.assertIn("eq", kinds)
        self.assertEqual(kinds.count("eq"), 1)


if __name__ == "__main__":
    unittest.main()
