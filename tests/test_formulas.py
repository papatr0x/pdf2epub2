"""Formulas: set as text where text can say them (a stacked fraction inside a line
becomes "1/2"), drawn where it cannot (a display fraction stays for the equation
image). Synthetic pages only."""

import unittest

import pymupdf

from pdf2epub import boundaries
from pdf2epub.epub import runs_html
from pdf2epub.extract import Extractor
from pdf2epub.textline import FLAG_SUBSCRIPT, FLAG_SUPERSCRIPT, Char, Row, _negations, _unstack_scripts, build_runs, page_rows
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
        # book B p30: "the fact that 1/1 + 1/2 + 1/3 + · · ·" came out "1 3 + · · ·"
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
        # book B p34: "(n − 2)²", the italic ")" leaned into the exponent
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
        # book E p134: "low Σ1000" then "i/1000. Nor is it" with no space characters
        line = row(chars("low", 50, 100) + chars("\ufffd1000.Nor", 70, 100, gap_at="N"))
        stub = StubMath()
        runs = Extractor._glyph_runs(stub, None, 0, line)
        self.assertEqual(stub.images, ["\ufffd1000"])
        text = "".join(r["t"] for r in runs if not r.get("src"))
        self.assertNotIn("\ufffd", text)
        self.assertIn("Nor", text)

    def test_line_of_math_takes_its_limits(self):
        # book E p273: "(c) Σ_{j=1}^{k-1} v_j" came out as "(c) �k−1" and "j=1" apart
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
        # book B p73: a full-width equation, then "and so we can expand out Y as"
        eq = {"t": "p", "runs": [{"t": "(A1 − Ai) · (A1 − Ai) = 2 − 2A1 · Ai", "s": ""}]}
        after = {"t": "p", "runs": [{"t": "and so we can expand out Y as", "s": ""}]}
        self.assertFalse(boundaries.suspicious(eq, after))

    def test_lines_all_in_math_type_make_a_display(self):
        # book D p141: "d = ...", "Sd = 27.358", "t0 = 0.39" set at the
        # paragraph indent, one paragraph each
        pages = [body(2) + [(LEFT + 15, "s = 27.358", 10, "symb"), (LEFT + 15, "t = 0.39", 10, "symb")]
                 + body(1)]
        doc = convert(pages)
        kinds = [b["t"] for s in doc["sections"] for b in s["blocks"] if b["t"] != "pb"]
        self.assertIn("eq", kinds)
        self.assertEqual(kinds.count("eq"), 1)



class AccentedMathLetters(unittest.TestCase):
    def test_letter_with_its_accent_merged_is_read(self):
        # book F: "μ̄", "x̂" set as a letter and an accent the extractor merges into one
        # Char of two code points; reading the math fonts crashed on ord() of it
        from pdf2epub.extract import unmapped_math_fonts
        chars = [Char("μ\u0304", 10, 10, 16, 20, 10, "CMMI10", 0), Char("\x00", 20, 10, 26, 20, 10, "CMSY10", 0)]
        row = Row(chars, (1.0, 0.0))
        self.assertEqual(unmapped_math_fonts([row]), {"CMSY10"})


class ScriptsOnTheirOwnLine(unittest.TestCase):
    def test_scripts_set_as_lines_of_their_own_join_their_line(self):
        # book F p481: "x" with "[k]" over "n,t", each script a line of its own in the PDF,
        # came out as rows of their own and broke the paragraph around them
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=200)
        lead = "the method keeps the mean "
        page.insert_text((40, 100), lead + "m", fontsize=10)  # the base font has no "μ"
        x = 40 + pymupdf.get_text_length(lead + "m", fontsize=10)
        page.insert_text((x + 0.5, 96), "[k]", fontsize=7)
        page.insert_text((x + 0.5, 102.5), "n,t", fontsize=7)
        page.insert_text((x + 12, 100), "of each feature in its map", fontsize=10)
        rows = page_rows(page)
        self.assertEqual(len(rows), 1)
        styled = "".join(("^" if r["s"] == "sup" else "_" if r["s"] == "sub" else "") + r["t"] for r in rows[0].runs)
        self.assertIn("m^[k]_n,t", styled.replace(" ", ""))

    def test_short_line_keeps_its_scripts(self):
        # book F p461: an item's last line "x[k]_j,t and y[k]_j,t." is short;
        # its scripts were left as rows of their own and broke the item there
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=200)
        page.insert_text((40, 100), "m", fontsize=10)
        x = 40 + pymupdf.get_text_length("m", fontsize=10)
        page.insert_text((x + 0.5, 96), "[k]", fontsize=7)
        page.insert_text((x + 0.5, 102.5), "j,t", fontsize=7)
        page.insert_text((x + 12, 100), "and its spread S.", fontsize=10)
        self.assertEqual(len(page_rows(page)), 1)

    def test_note_in_the_margin_on_the_line_stays_apart(self):
        # book F p436: a two-word note in small type in the margin, on the baseline of an
        # item's first line, was taken for a script of that line and set inside it
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=200)
        page.insert_text((80, 100), "Just like before, the method makes it possible to add weak links", fontsize=10)
        page.insert_text((20, 100), "SIDE NOTE", fontsize=6)
        self.assertEqual(len(page_rows(page)), 2)

    def test_big_number_beside_a_title_stays_apart(self):
        # a chapter number set large beside its title is no line of running text
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=200)
        page.insert_text((40, 100), "12", fontsize=30)
        page.insert_text((90, 95), "Planning", fontsize=14)
        self.assertEqual(len(page_rows(page)), 2)


class DisplayUnderProse(unittest.TestCase):
    def test_line_of_running_text_above_a_display_stays_text(self):
        # book E p141: "Then x = Σ α_i x_i and y = Σ β_i x_i. For any constants", whole once
        # its sums keep their limits, has a single lowercase word of four letters: the
        # display below grew over it, and with its words was taken for running text
        import tempfile
        from pathlib import Path

        from pdf2epub.analyze import analyze
        from pdf2epub.extract import extract
        from tests.synthetic import FONT, LEADING, RIGHT, SIZE, blocks

        doc = pymupdf.open()
        page, y = doc.new_page(width=400, height=600), 60
        for x, t in body(2):
            page.insert_text((x, y), t, fontname=FONT, fontsize=SIZE)
            y += LEADING
        x = LEFT
        for t, font in [("Then", FONT), (" a ", "symb"), ("and", FONT), (" b ", "symb"), ("For all", FONT),
                        (" a + b = c + d + e + f + g + h + i + j ", "symb"), ("the", FONT)]:
            page.insert_text((x, y), t, fontname=font, fontsize=SIZE)
            x += pymupdf.get_text_length(t, fontname=font, fontsize=SIZE)
        page.insert_text((RIGHT - pymupdf.get_text_length("sum", FONT, SIZE), y), "sum", fontname=FONT, fontsize=SIZE)
        y += LEADING
        page.insert_text((LEFT + 80, y), "a + b = c + d", fontname="symb", fontsize=SIZE)
        y += LEADING
        for x, t in body(1):
            page.insert_text((x, y), t, fontname=FONT, fontsize=SIZE)
            y += LEADING
        pdf = Path(tempfile.mkdtemp()) / "d.pdf"
        doc.save(pdf)
        out, _ = extract(pdf, analyze(pdf)[0], {}, Path(tempfile.mkdtemp()))
        kinds = [k for k, _ in blocks(out)]
        self.assertIn("eq", kinds)
        self.assertTrue(any("Then" in t and "For all" in t for _, t in blocks(out)), blocks(out))



class EquationNumberInTheMargin(unittest.TestCase):
    """book F: "(2.1)" set in the left margin, its equation flush with the text column:
    the number was read as the start of a line of running text and the equation as prose."""

    def convert(self, apart: bool, limit: bool = False) -> dict:
        import tempfile
        from pathlib import Path

        from pdf2epub.analyze import analyze
        from pdf2epub.extract import extract
        from tests.synthetic import FONT, LEADING, SIZE

        doc = pymupdf.open()
        for _ in range(2):
            page, y = doc.new_page(width=400, height=600), 60
            for x, t in body(2) + [(LEFT, "we write")]:
                page.insert_text((x, y), t, fontname=FONT, fontsize=SIZE)
                y += LEADING
            y += LEADING
            if apart:  # the number a line of its own in the PDF
                page.insert_text((14, y), "(2.1)", fontname=FONT, fontsize=SIZE)
                page.insert_text((LEFT, y), "p(a) = b", fontname="symb", fontsize=SIZE)
            elif limit:  # a sum with its limit set under it
                page.insert_text((14, y), "(2.1)", fontname=FONT, fontsize=SIZE)
                page.insert_text((LEFT, y), "p(a) =", fontname="symb", fontsize=SIZE)
                page.insert_text((LEFT + 40, y + 2), "\u2211", fontname="symb", fontsize=16)
                page.insert_text((LEFT + 56, y), "p(a | y) p(y)", fontname="symb", fontsize=SIZE)
                page.insert_text((LEFT + 44, y + 9), "y", fontname="symb", fontsize=7)
            else:  # the number and the equation one line
                page.insert_text((14, y), "(2.1)" + " " * 12 + "p(a) = b", fontname="symb", fontsize=SIZE)
            if limit:  # a second equation right under it, an integral reaching up to the
                # limit "y" under the first one's sum
                y += 20
                page.insert_text((14, y), "(2.2)", fontname=FONT, fontsize=SIZE)
                page.insert_text((LEFT, y), "p(a) =", fontname="symb", fontsize=SIZE)
                page.insert_text((LEFT + 40, y + 6), "\u222b", fontname="symb", fontsize=26)
                page.insert_text((LEFT + 52, y), "b(a) da", fontname="symb", fontsize=SIZE)
            y += 2 * LEADING
            for x, t in body(1):
                page.insert_text((x, y), t, fontname=FONT, fontsize=SIZE)
                y += LEADING
        pdf = Path(tempfile.mkdtemp()) / "e.pdf"
        doc.save(pdf)
        return extract(pdf, analyze(pdf)[0], {}, Path(tempfile.mkdtemp()))[0]

    def check(self, doc: dict, tags: tuple = ("(2.1)",)) -> None:
        eqs = [b for s in doc["sections"] for b in s["blocks"] if b.get("cls") == "eq" or b["t"] == "eq"]
        self.assertEqual([b.get("tag") for b in eqs], list(tags) * 2, eqs)  # one page, then the other
        text = " ".join(" ".join(r["t"] for r in b.get("runs", [])) for s in doc["sections"] for b in s["blocks"])
        for t in tags:
            self.assertNotIn(t, text)  # the number is the equation's tag, not text

    def test_number_starting_the_equation_line(self):
        self.check(self.convert(apart=False))

    def test_number_set_apart_beside_the_equation(self):
        self.check(self.convert(apart=True))

    def test_two_numbered_equations_one_under_the_other(self):
        # book F (2.11)-(2.12): both made one display with the first number only, or the
        # second was dropped: the "y" under the first one's sum, level with the second's
        # integral, counted as running text sharing its line
        self.check(self.convert(apart=False, limit=True), ("(2.1)", "(2.2)"))

    def test_number_goes_on_the_right_of_its_equation(self):
        from pdf2epub.epub import section_html

        html = section_html({"id": "s01", "notes": [], "blocks": [{"t": "p", "cls": "eq", "tag": "(2.1)",
                                                      "runs": [{"t": "p(a) = b", "s": ""}]}]})
        # floated right, it comes first so that it shares the equation's line
        self.assertRegex(html, r'<p class="eq numbered"><span class="eqno">\(2\.1\)</span>'
                               r'<span class="eqbody">p\(a\) = b</span></p>')
        from pdf2epub.epub import CSS
        self.assertIn("p.eq .eqno { float: right", CSS)

    def test_number_is_level_with_the_middle_of_its_equation(self):
        # book F: "(2.2)" sat at the top of a tall equation (a sum with its limit) instead of beside its middle
        from pdf2epub.epub import CSS, section_html

        html = section_html({"id": "s01", "notes": [], "blocks": [
            {"t": "eq", "tag": "(2.2)", "alt": "sum", "img": {"src": "images/e.png", "w": 10, "h": 10, "width_em": 5}},
            {"t": "eq", "alt": "plain", "img": {"src": "images/f.png", "w": 10, "h": 10, "width_em": 5}}]})
        self.assertIn('<p class="eq numbered"><span class="eqno">(2.2)</span><img', html)
        self.assertIn('<p class="eq"><img', html)  # no number: centred as before
        self.assertIn("p.eq.numbered { display: flex; align-items: center; }", CSS)


if __name__ == "__main__":
    unittest.main()


class StackedScripts(unittest.TestCase):
    """A superscript over a subscript, and the gap a slanted letter leaves before its script."""

    @staticmethod
    def chars(spec: list[tuple[str, float, str]]) -> list[Char]:
        flags = {"": 0, "sup": FLAG_SUPERSCRIPT, "sub": FLAG_SUBSCRIPT}
        return [Char(c, x, 0, x + (4 if kind == "" else 3), 10, 10 if kind == "" else 7, "f", flags[kind], 8)
                for c, x, kind in spec]

    def runs(self, spec):
        return [(r["t"], r["s"]) for r in build_runs(_unstack_scripts(self.chars(spec)))]

    def test_superscript_wider_than_the_subscript_under_it_stays_whole(self):
        # book F: "−1" over "t" read "−", "t", a space, "1": the power was cut in two
        got = self.runs([("W", 0, ""), ("−", 5, "sup"), ("t", 5.5, "sub"), (" ", 8.5, ""), ("1", 9, "sup"), ("x", 13, "")])
        self.assertEqual(got, [("W", ""), ("−1", "sup"), ("t", "sub"), ("x", "")])

    def test_script_stays_on_the_slanted_letter_before_it(self):
        got = self.runs([("X", 0, ""), (" ", 4, ""), ("i", 6, "sup"), (" ", 9, ""), ("a", 14, "")])
        self.assertEqual(got, [("X", ""), ("i", "sup"), (" a", "")])

    def test_word_space_before_a_script_is_kept(self):
        got = self.runs([("X", 0, ""), (" ", 4, ""), ("2", 10, "sup")])
        self.assertEqual(got, [("X ", ""), ("2", "sup")])


class StruckRelations(unittest.TestCase):
    def test_slash_set_before_an_equals_sign_makes_not_equal(self):
        # book F: "i ≠ k" read "i", a slash of no width, " = k", and showed as "i = k"
        cs = [Char(c, 10 * k, 0, 10 * k + (0 if c == "\u0338" else 5), 10, 10, "f", 0, 8)
              for k, c in enumerate("i\u0338 = k")]
        self.assertEqual("".join(c.c for c in _negations(cs)), "i ≠ k")

    def test_slash_before_a_letter_is_left_alone(self):
        cs = [Char(c, 10 * k, 0, 10 * k + 5, 10, 10, "f", 0, 8) for k, c in enumerate("a\u0338b")]
        self.assertEqual("".join(c.c for c in _negations(cs)), "a\u0338b")
