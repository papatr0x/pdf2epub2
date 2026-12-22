"""Regression tests for text joining, index links and validation text (standard library only).

Run with: uv run python -m unittest discover tests
"""

import unittest
from pathlib import Path
from collections import Counter

from pdf2epub.epub import index_entry_html, index_terms, link_locators
from pdf2epub.extract import Extractor, _insert_run
from pdf2epub.model import plain


def join_parts(first: str, second: str, compounds: dict) -> str:
    """As join, with the book's hyphenated compounds: their parts count as compound openers."""
    ex = Extractor.__new__(Extractor)
    ex.stats, ex.review = Counter(), {}
    ex.vocab = Counter(compounds)
    ex.compound_parts = Counter(p for w in compounds for p in w.split("-"))
    ex.hyphen_overrides, ex.suffixes, ex.soft_breaks = {}, set(), False
    runs = [{"t": first, "s": ""}]
    ex._append_line_raw(runs, [{"t": second, "s": ""}])
    return plain(runs)


def join(first: str, second: str, vocab: dict | None = None, soft: bool = False) -> str:
    """Text of two consecutive lines joined the way paragraphs are built."""
    ex = Extractor.__new__(Extractor)
    ex.stats, ex.review = Counter(), {}
    ex.vocab, ex.compound_parts = Counter(vocab or {}), Counter()
    ex.hyphen_overrides, ex.suffixes, ex.soft_breaks = {}, set(), soft
    runs = [{"t": first, "s": ""}]
    ex._append_line_raw(runs, [{"t": second, "s": ""}])
    return plain(runs)


class LineJoining(unittest.TestCase):
    def test_hyphen_before_capital_keeps_hyphen_without_space(self):
        self.assertEqual(join("the Austro-", "Hungarian empire"), "the Austro-Hungarian empire")

    def test_hyphen_before_number(self):
        self.assertEqual(join("the post-", "1945 order"), "the post-1945 order")

    def test_dash_inside_a_range_or_a_sentence(self):
        self.assertEqual(join("in 1914–", "18 the"), "in 1914–18 the")
        self.assertEqual(join("unsymmetrical—", "it is"), "unsymmetrical—it is")

    def test_spaced_dash_keeps_its_space(self):
        self.assertEqual(join("a word –", "another"), "a word – another")

    def test_soft_hyphen_is_removed_when_the_book_has_the_word(self):
        self.assertEqual(join("the govern-", "ment fell", {"government": 3}), "the government fell")

    def test_soft_hyphen_always_joins(self):
        self.assertEqual(join("psy\xad", "chologists agree"), "psychologists agree")
        self.assertEqual(join("develop\xad ", "ment of"), "development of")

    def test_real_hyphen_kept_in_a_book_with_soft_breaks(self):
        self.assertEqual(join("a child-", "initiated activity", soft=True), "a child-initiated activity")
        self.assertEqual(join("a child-", "initiated activity", soft=False), "a childinitiated activity")

    def test_unattested_compound_keeps_its_hyphen(self):
        # book D: "meta-|analysts", "nondefect-|prone" were joined into non-words;
        # neither spelling is in the book, but a part is a word of its own
        self.assertEqual(join("the meta-", "analysts agree", {"analysts": 3}), "the meta-analysts agree")
        ex_parts = join_parts("the meta-", "analysts agree", {"meta-analysis": 4})
        self.assertEqual(ex_parts, "the meta-analysts agree")  # "meta" opens other compounds
        self.assertEqual(join("state-of-the-", "art methods", {"art": 1, "the": 50}),
                         "state-of-the-art methods")
        self.assertEqual(join("the ter-", "ritories", {}), "the territories")  # no part known: one word split
        # book D: "ad-|ministrative" in a table cell; "ad" is a word, "ministrative" is not
        self.assertEqual(join_parts("or ad-", "ministrative tasks", {"ad": 2, "post-ad": 1}), "or administrative tasks")

    def test_suspended_hyphen_keeps_its_space(self):
        # book D p220: "both over-|and underestimates" came out "overand"
        self.assertEqual(join("both over-", "and underestimates"), "both over- and underestimates")

    def test_hyphen_followed_by_stray_space(self):
        self.assertEqual(join("the post- ", "1945 order"), "the post-1945 order")

    def test_spaces_after_a_hyphen_in_their_own_run(self):
        ex = Extractor.__new__(Extractor)
        ex.stats, ex.review, ex.hyphen_overrides, ex.suffixes, ex.soft_breaks = Counter(), {}, {}, set(), False
        ex.vocab, ex.compound_parts = Counter({"cross-cultural": 2}), Counter()
        runs = [{"t": "Handbook of cross-", "s": "i"}, {"t": " ", "s": ""}]
        ex._append_line_raw(runs, [{"t": "cultural psychology", "s": "i"}])
        self.assertEqual(plain(runs), "Handbook of cross-cultural psychology")

    def test_url_broken_across_lines(self):
        self.assertEqual(join("see https://", "doi.org/10.1159/000022661"), "see https://doi.org/10.1159/000022661")
        self.assertEqual(join("https://doi.org/10.2307/", "1511311 Akhutina"), "https://doi.org/10.2307/1511311 Akhutina")
        self.assertEqual(join("https://doi.org/10.2307/ ", "1511311"), "https://doi.org/10.2307/1511311")

    def test_plain_lines_get_one_space(self):
        self.assertEqual(join("one line", "and the next"), "one line and the next")


def entry(text: str, level: int = 0) -> dict:
    return {"t": "ix", "level": level, "runs": [{"t": text, "s": ""}]}


class IndexLinks(unittest.TestCase):
    pages = {str(n): f"s.xhtml#page-{n}" for n in range(1, 60)} | {"ix": "s.xhtml#page-ix"}

    def test_numbers_and_ranges_link_to_their_first_page(self):
        html = link_locators("circle theorems 49–50, 57", self.pages)
        self.assertIn('<a href="s.xhtml#page-49">49–50</a>', html)
        self.assertIn('<a href="s.xhtml#page-57">57</a>', html)

    def test_number_inside_the_term_is_not_a_page(self):
        html = link_locators("powers of 2 16–18", self.pages)
        self.assertTrue(html.startswith("powers of 2 <a "))

    def test_heading_ending_in_a_number_is_left_alone(self):
        blocks = [entry("powers of 2"), entry("digit sums 16–18", 1), entry("digits"),
                  entry("powers of 2 16–18", 1), entry("notation 3")]
        terms = index_terms(blocks)
        self.assertEqual(index_entry_html(blocks[0], "s", self.pages, terms), "powers of 2")
        self.assertIn("<a ", index_entry_html(blocks[4], "s", self.pages, terms))

    def test_unknown_page_is_reported(self):
        missing: list[str] = []
        self.assertEqual(link_locators("tables 89", self.pages, missing), "tables 89")
        self.assertEqual(missing, ["89"])

    def test_run_in_sub_entries_and_spaced_ranges(self):
        html = link_locators("functions: characteristics of 25\u200a–\u200a27; concept of 24, 28,30", self.pages)
        self.assertIn('<a href="s.xhtml#page-25">25\u200a–\u200a27</a>;', html)
        self.assertIn('<a href="s.xhtml#page-28">28</a>,<a href="s.xhtml#page-30">30</a>', html)

    def test_number_opening_the_entry_is_not_a_page(self):
        self.assertTrue(link_locators("2, powers of 14–18", self.pages).startswith("2, powers of <a "))

    def test_roman_page(self):
        self.assertIn("page-ix", link_locators("elegance of solutions ix", self.pages))


class PageMarkers(unittest.TestCase):
    def test_marker_splits_a_run_at_the_offset(self):
        runs = [{"t": "abc ", "s": ""}, {"t": "def", "s": "i"}]
        _insert_run(runs, 5, {"t": "", "s": "pb", "n": "7"})
        self.assertEqual([r["t"] for r in runs], ["abc ", "d", "", "ef"])
        self.assertEqual(plain(runs), "abc def")


class HangingLines(unittest.TestCase):
    def row(self, text, x0, x1):
        from types import SimpleNamespace
        return SimpleNamespace(text=text, x0=x0, x1=x1)

    def test_turnover_line_of_an_indented_entry(self):
        from pdf2epub.extract import hangs_under
        r = self.row("Development, Learning, and Education", 102, 294)
        self.assertTrue(hangs_under(84, 415, "d", r, 66, 441, 18))

    def test_next_word_would_have_fit(self):
        from pdf2epub.extract import hangs_under
        r = self.row("and more", 102, 160)
        self.assertFalse(hangs_under(84, 300, "d", r, 66, 441, 18))

    def test_formula_pieces_are_not_joined(self):
        from pdf2epub.extract import hangs_under
        r = self.row("1 + 1 11 = 1 + 6 + 4", 102, 300)
        self.assertFalse(hangs_under(84, 430, "1", r, 66, 441, 18))


class BulletLists(unittest.TestCase):
    def test_bullet_mark_is_removed(self):
        from pdf2epub.extract import _strip_bullet
        runs = [{"t": "◆  Each higher mental function", "s": ""}]
        _strip_bullet(runs)
        self.assertEqual(plain(runs), "Each higher mental function")

    def test_consecutive_bullets_form_one_list_across_a_page(self):
        from pdf2epub.epub import section_html
        item = lambda t: {"t": "p", "cls": "item", "bullet": True, "runs": [{"t": t, "s": ""}]}
        sec = {"id": "s1", "notes": [], "blocks": [
            {"t": "h1", "runs": [{"t": "T", "s": ""}]}, item("one"), {"t": "pb", "n": "7"}, item("two"),
            {"t": "p", "cls": "", "runs": [{"t": "after", "s": ""}]}]}
        html = section_html(sec)
        self.assertEqual(html.count("<ul>"), 1)
        self.assertIn('<li>one<span epub:type="pagebreak"', html)
        self.assertIn("<li>two</li>\n</ul>\n<p>after</p>", html)


class TitlePageAuthors(unittest.TestCase):
    def rows(self, *lines):
        from types import SimpleNamespace
        return [SimpleNamespace(text=t) for t in lines]

    def test_co_authors_named_on_the_title_page(self):
        from pdf2epub.frontmatter import refine_authors
        rows = self.rows("Ways of the Mind", "Third Edition", "Ann Author and Beth Writer")
        self.assertEqual(refine_authors("Ann Author", rows), ["Ann Author", "Beth Writer"])

    def test_single_author_is_kept(self):
        from pdf2epub.frontmatter import refine_authors
        rows = self.rows("Solving Puzzles", "John Sample", "London and New York")
        self.assertEqual(refine_authors("John Sample", rows), ["John Sample"])


def char_row(text: str, x0: float, width: float = 5.0):
    """A row whose characters are set `width` apart from x0."""
    from pdf2epub.textline import Char, Row, build_runs
    chars = [Char(c, x0 + k * width, 0, x0 + (k + 1) * width, 10, 10, "Times-Roman", 0, 10) for k, c in enumerate(text)]
    row = Row(chars, (1.0, 0.0))
    row.runs = build_runs(chars)
    return row


class RunInTerms(unittest.TestCase):
    """book E: "Motivation.  Reviews the topic..." with turnover
    lines indented like a new paragraph; each line became its own paragraph."""

    def spaced(self, term: str, text: str):
        """A row: the term, a wide space, then the text."""
        from pdf2epub.textline import Char, Row, build_runs
        chars = [Char(c, 54 + k * 5, 0, 54 + (k + 1) * 5, 10, 10, "Times-Roman", 0, 10) for k, c in enumerate(term)]
        x = chars[-1].x1 + 12
        chars += [Char(c, x + k * 5, 0, x + (k + 1) * 5, 10, 10, "Times-Roman", 0, 10) for k, c in enumerate(text)]
        row = Row(chars, (1.0, 0.0))
        row.runs = build_runs(chars)
        return row

    def test_term_before_a_wide_space(self):
        from pdf2epub.extract import runin_term
        self.assertEqual(runin_term(self.spaced("Motivation.", "Reviews the topic or problem")), "Motivation.")
        self.assertEqual(runin_term(self.spaced("Knowledgeable?", "Linux is the successor")), "Knowledgeable?")
        self.assertEqual(runin_term(self.spaced("Risk aware? (And not a risk-taker.)", "A parallel test period is not necessary due to")),
                         "Risk aware? (And not a risk-taker.)")

    def test_term_in_another_style_needs_no_stop(self):
        """book E p180: "Record   something...", "Inform   someone...": the term is set in
        bold italic with no full stop; the lines ran together into one paragraph."""
        from pdf2epub.extract import runin_term
        from pdf2epub.textline import Char, Row, build_runs
        term, text = "Record", "something (an event? a decision?), perhaps just for yourself"
        chars = [Char(c, 54 + k * 5, 0, 54 + (k + 1) * 5, 10, 10, "Times-BoldItalic", 6, 10) for k, c in enumerate(term)]
        x = chars[-1].x1 + 12
        chars += [Char(c, x + k * 5, 0, x + (k + 1) * 5, 10, 10, "Times-Roman", 4, 10) for k, c in enumerate(text)]
        row = Row(chars, (1.0, 0.0))
        row.runs = build_runs(chars)
        self.assertEqual(runin_term(row), "Record")
        self.assertEqual(runin_term(self.spaced("Record", text)), "")  # same style, no stop: not a term

    def test_no_term_in_running_text(self):
        from pdf2epub.extract import runin_term
        self.assertEqual(runin_term(char_row("Motivation. Reviews the topic or problem", 54)), "")
        self.assertEqual(runin_term(self.spaced("and so", "on with the text")), "")  # no period, lowercase


class FontAliases(unittest.TestCase):
    def test_scrambled_prefixes_only(self):
        """book E names one font anew in every chapter
        ("Dpwshg…Times-Bold", "Qhwhsb…Times-Bold"); book A's Sabon-Italic and
        Sabon-ItalicOsF share metrics but are two styles."""
        from pdf2epub.textline import _scrambled_twins
        self.assertTrue(_scrambled_twins("DpwshgVxmrdvHhftljFcpwwlTimes-Bold", "QhwhsbFgvywtRfqncxNtpqngTimes-Bold"))
        self.assertFalse(_scrambled_twins("Sabon-Italic", "Sabon-ItalicOsF"))
        self.assertFalse(_scrambled_twins("Times-Bold", "Times-Bold"))

    def test_rows_take_the_merged_name(self):
        import pymupdf
        from pdf2epub.textline import page_rows
        page = pymupdf.open().new_page()
        page.insert_text((72, 72), "Some text", fontname="helv")
        name = page_rows(page)[0].font
        self.assertEqual(page_rows(page, {name: "Body"})[0].font, "Body")


class Descriptions(unittest.TestCase):
    def test_term_whose_text_the_next_line_hangs_under(self):
        from pdf2epub.extract import hang_term
        lead = char_row("Ordinal The ordinal scale ranks the entities", 54)
        self.assertEqual(hang_term(lead, char_row("therefore more powerful", 54 + 8 * 5), 12), "Ordinal")

    def test_formula_lines_are_not_a_description(self):
        from pdf2epub.extract import hang_term
        lead = char_row("Y = (A1 - A1) + (A1 - A2) + more terms here", 54)
        self.assertEqual(hang_term(lead, char_row("+ (A1 - An)", 54 + 4 * 5), 12), "")

    def test_split_runs_at_the_term(self):
        from pdf2epub.extract import split_runs
        head, tail = split_runs([{"t": "Result 1: DBR ", "s": ""}, {"t": "not", "s": "i"}], 9)
        self.assertEqual((plain(head), plain(tail)), ("Result 1:", " DBR not"))


class NoteRefs(unittest.TestCase):
    def test_superscript_without_a_note_is_an_exponent(self):
        from pdf2epub.extract import _demote_refs
        sec = {"blocks": [{"t": "p", "runs": [{"t": "s", "s": ""}, {"t": "2", "s": "ref"}, {"t": "1", "s": "ref"}]}],
               "notes": [{"n": "1", "runs": []}]}
        _demote_refs({"sections": [sec]})
        self.assertEqual([r["s"] for r in sec["blocks"][0]["runs"]], ["", "sup", "ref"])

    def test_repeated_number_out_of_sequence_is_an_exponent(self):
        """book E, ch. 7: "O(n²)" after note 3 was read as a
        second ref to note 2, and in ch. 10 "O(log² n)" inside note 2 itself (duplicate
        id, epubcheck error)."""
        from pdf2epub.extract import _demote_refs
        r = lambda t, s="ref": {"t": t, "s": s}
        runs = [r("x", ""), r("1"), r("2"), r("3"), r("O(n", ""), r("2"), r(")", ""), r("4")]
        in_note = [r("O(log", ""), r("2"), r(" n)", "")]
        notes = [{"n": str(i), "runs": in_note if i == 2 else []} for i in range(1, 5)]
        sec = {"blocks": [{"t": "p", "runs": runs}], "notes": notes}
        _demote_refs({"sections": [sec]})
        self.assertEqual([x["s"] for x in runs], ["", "ref", "ref", "ref", "", "sup", "", "ref"])
        self.assertEqual(in_note[1]["s"], "sup")


class PublisherTitlePage(unittest.TestCase):
    def test_edition_is_not_an_author(self):
        """book E: "Third Edition" under the name was taken as a
        second author."""
        from pdf2epub.frontmatter import split_names
        self.assertEqual(split_names("Third Edition"), [])
        self.assertEqual(split_names("Jane Example"), ["Jane Example"])

    def test_chapter_footer_is_not_a_copyright_page(self):
        """book E: the opening pages of chapters 1 and 2 carry the
        footer "© Example-Verlag London 2014" and were taken as copyright pages (the
        chapters vanished into the front matter)."""
        from pdf2epub.frontmatter import detect
        rows = lambda *lines: [char_row(t, 54) for t in lines]  # noqa: E731
        footer = "© Example-Verlag London 2014"
        pages = [(0, rows("Copyright © 2014 Example", "ISBN 978-0-0000")),
                 (1, rows("Chapter 1", "Introduction", footer)),
                 (2, rows(*["Body text of the chapter goes on here."] * 20))]
        boiler = [r"^©\ Example\-Verlag\ London\ \d+$"]
        roles = detect(pages, 10, "Times-Roman", 12.5, None, boiler)
        self.assertEqual(roles.get("0"), "copyright")
        self.assertNotEqual(roles.get("1"), "copyright")

    def test_names_set_apart_by_bullets(self):
        from pdf2epub.frontmatter import split_names
        self.assertEqual(split_names("Carl First \ufffd Per Second \ufffd Max C. Third"),
                         ["Carl First", "Per Second", "Max C. Third"])


class FrontPages(unittest.TestCase):
    def test_symbol_glyphs_between_names_and_copyright_sign(self):
        from pdf2epub.frontmatter import _symbols
        runs = [{"t": "Carl First ", "s": ""}, {"t": "\ufffd", "s": "sup"}, {"t": " Per Second", "s": ""}]
        _symbols(runs)
        self.assertEqual(plain(runs), "Carl First · Per Second")
        runs = [{"t": "c\ufffd Example 2012", "s": ""}]
        _symbols(runs)
        self.assertEqual(plain(runs), "© Example 2012")

    def test_address_columns_are_read_one_after_the_other(self):
        from pdf2epub.frontmatter import _column_groups
        rows = [char_row("Ann Lee" + " " * 10 + "Bo Kim", 54), char_row("Lund" + " " * 13 + "Malmo", 54)]
        for k, r in enumerate(rows):  # one line under the other
            for c in r.chars:
                c.y0, c.y1 = 10 + 12 * k, 20 + 12 * k
        texts = [plain(g["runs"]) for _, g in sorted(_column_groups(rows, join_lines=False), key=lambda t: t[0])]
        self.assertEqual(texts, ["Ann Lee\nLund", "Bo Kim\nMalmo"])


class BriefContents(unittest.TestCase):
    def test_brief_contents_is_a_contents_page(self):
        # book F: "Brief Contents" (parts and chapters, two pages) before the full
        # "Contents": its first page came out as a chapter with its entries run together,
        # its second, short, as a dedication page in front of the book's navigation
        from pdf2epub.frontmatter import detect

        def page(*lines: str) -> list:
            rows = []
            for k, t in enumerate(lines):
                r = char_row(t, 50)
                for c in r.chars:
                    c.y0, c.y1 = 20 + 14 * k, 30 + 14 * k
                rows.append(r)
            return rows

        heading = page("Brief Contents")[0]
        for c in heading.chars:
            c.size = 16
        pages = [(0, page("A Book Title", "Some Author")),
                 (1, [heading] + page("I Basics 1", "1 Introduction 3", "2 State Estimation 13")[0:3]),
                 (2, page("vi Brief Contents", "16 Planning Under Doubt 547", "17 Exploration 569"))]
        roles = detect(pages, 10, "Times-Roman", 14, None)
        self.assertEqual((roles.get("1"), roles.get("2")), ("contents", "contents"), roles)


class FormulaSvg(unittest.TestCase):
    def test_inline_svg_takes_the_text_colour_and_unique_ids(self):
        import tempfile
        from pdf2epub import epub
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="x" width="9" height="9" viewBox="0 0 9 9">\n'
               '<defs>\n<path id="font_1" d="M0 0"/>\n</defs>\n'
               '<use xlink:href="#font_1" fill="#131413"/>\n<path d="M1 1" fill="#0000ff"/>\n</svg>\n')
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "images").mkdir()
            (Path(d) / "images" / "p001-m0.svg").write_text(svg)
            epub.SVG_ROOT[:] = [Path(d)]
            html = epub.inline_svg("images/p001-m0.svg", "M'", "height: 1em", "math")
        self.assertNotIn("\n", html)
        self.assertIn('fill="currentColor"', html)
        self.assertIn('fill="#0000ff"', html)  # coloured ink keeps its colour
        self.assertNotIn("#131413", html)
        self.assertIn('id="p001-m0-font_1"', html)
        self.assertIn('href="#p001-m0-font_1"', html)
        self.assertNotIn("inkscape", html)


class Tables(unittest.TestCase):
    def test_tex_math_italic_period_and_comma(self):
        from pdf2epub.textline import _tex_math
        self.assertEqual(_tex_math(":", "MT2MIT"), ".")
        self.assertEqual(_tex_math(";", "CMMI10"), ",")
        self.assertEqual(_tex_math(":", "Times-Roman"), ":")

    def test_tex_symbol_font_holds_no_digits(self):
        # book D: the last column of a table, for infinitely many, was headed "1"
        from pdf2epub.textline import _tex_math
        self.assertEqual([_tex_math(c, "MT2SYS") for c in "012"], ["\u2032", "\u221e", "\u2208"])
        self.assertEqual([_tex_math("1", f) for f in ("Symbol", "MT2MIT", "Times-Roman")], ["1", "1", "1"])

    def test_grid_of_lines_is_read_as_a_table(self):
        import types
        import pymupdf
        from pdf2epub.textline import page_rows
        doc = pymupdf.open()
        page = doc.new_page(width=300, height=200)
        for y in (20, 40, 90):  # the frame, the header rule, the foot
            page.draw_line((20, y), (280, y), width=0.5)
        for x in (20, 150, 280):
            page.draw_line((x, 20), (x, 90), width=0.5)
        page.insert_text((25, 33), "Stage", fontname="hebo", fontsize=9)
        page.insert_text((155, 33), "Accomplishments", fontname="hebo", fontsize=9)
        page.insert_text((25, 53), "Infancy", fontsize=9)
        page.insert_text((155, 53), "Attachment", fontsize=9)
        page.insert_text((155, 66), "Object-oriented ", fontsize=9)
        page.insert_text((155, 79), "actions", fontsize=9)
        rows = page_rows(page)
        fake = types.SimpleNamespace(stats={}, _strip_runs=Extractor._strip_runs)
        consumed: set[int] = set()
        table = Extractor._grid_table(fake, page, pymupdf.Rect(20, 20, 280, 90), rows, consumed)
        self.assertIsNotNone(table)
        self.assertTrue(table["rows"][0].get("head"))
        self.assertEqual([plain(c) for c in table["rows"][1]["cells"]],
                         ["Infancy", "Attachment\nObject-oriented actions"])  # an item per line; a wrap joined
        self.assertEqual(len(consumed), len(rows))
        self.assertEqual(table["widths"], [50.0, 50.0])  # as ruled: 130 of 260 points each

    def test_column_widths_as_printed(self):
        from pdf2epub.epub import table_html
        block = {"t": "table", "grid": True, "align": ["l", "l"], "widths": [45.8, 54.2],
                 "rows": [{"cells": [[{"t": "a", "s": ""}], [{"t": "b", "s": ""}]]}]}
        self.assertIn('<colgroup><col style="width: 45.8%"/><col style="width: 54.2%"/></colgroup>',
                      table_html(block, "s1"))

    def test_spanning_header_cells_and_cell_breaks(self):
        from pdf2epub.epub import table_html
        block = {"t": "table", "grid": True, "align": ["l", "l", "l"], "rows": [
            {"head": True, "cells": [[{"t": "Factor A", "s": ""}], [], []], "span": [3, 0, 0]},
            {"cells": [[{"t": "a\nb", "s": ""}], [{"t": "1", "s": ""}], [{"t": "2", "s": ""}]]}]}
        html = table_html(block, "s1")
        self.assertIn('colspan="3"', html)
        self.assertEqual(html.count("<th"), 1)
        self.assertIn("a<br/>b", html)
        self.assertIn('class="data grid"', html)


if __name__ == "__main__":
    unittest.main()
