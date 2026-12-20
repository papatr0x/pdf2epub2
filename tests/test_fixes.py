"""Regression tests for text joining, index links and validation text (standard library only).

Run with: uv run python -m unittest discover tests
"""

import unittest
from collections import Counter

from pdf2epub.epub import index_entry_html, index_terms, link_locators
from pdf2epub.extract import Extractor, _insert_run
from pdf2epub.model import plain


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
        rows = self.rows("Tools of the Mind", "Third Edition", "Elena Bodrova and Deborah Leong")
        self.assertEqual(refine_authors("Elena Bodrova", rows), ["Elena Bodrova", "Deborah Leong"])

    def test_single_author_is_kept(self):
        from pdf2epub.frontmatter import refine_authors
        rows = self.rows("Solving Mathematical Problems", "Terence Tao", "Oxford and New York")
        self.assertEqual(refine_authors("Terence Tao", rows), ["Terence Tao"])


if __name__ == "__main__":
    unittest.main()
