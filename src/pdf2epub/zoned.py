"""Extraction by zones: the page is first split into zones by a layout model (see
``layout``), and each zone is written by what it is.

* text, list items, headings and footnotes become text, with the PDF's own letters;
* formulas, pictures, tables and listings are kept whole: as text when that is sure,
  else as an image of the zone, whose ``origin`` says why it is an image:
  ``image`` (a picture in the PDF), ``drawing`` (line art), ``formula`` (math as set),
  or ``fallback`` (text the converter did not rebuild: listed in the report);
* running heads and feet, and notes set in the margin, are left out.

Nothing here decides what a row *is* from its position and size alone: the zone says it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pymupdf

from pdf2epub import boundaries, frontmatter
from pdf2epub.cover import fit_cover
from pdf2epub.extract import (BIBLIO_TITLE, BULLET, CAPTION_LABEL, EQ_NUMBER, EQ_TAG, INDEX_LOCATOR_END, INDEX_TITLE,
                              MATH_FONT, SUSPENDED, SYMBOL_FONT, TURNED_MIN_ROWS, URL_BREAK, PageReader, Section,
                              _apply_replacements, _cells, _demote_refs, _heading_case, _strip_bullet, book_context,
                              filler_pages, page_labels, render_unrotated, unrotated_rect, vector_snippet)
from pdf2epub.layout import CONTAINERS, FURNITURE, Zone, tidy
from pdf2epub.model import Run, add_run, copy_runs, plain
from pdf2epub.textline import STACKED, Row, build_runs, document_rows
from pdf2epub.vector import page_art

TEXT_KINDS = ("text", "list_item", "footnote", "caption", "document_index", "key_value_region", "form")
HEAD_KINDS = ("section_header", "title")
LOOSE_ACCENT = re.compile(r"[\u00af\u02c6\u02dc\u02d9\u00a8\u02c7]")  # an accent no letter took
NOTE_GOES_ON = re.compile(r"\s*\(Footnote (\d+) continued\)\s*$", re.I)  # over the rest of a note cut by the page
TABLE_GOES_ON = re.compile(r"\s*\(continued\)\s*$", re.I)  # under a table cut by the page: paper only
LISTING_LINE = re.compile(r"\s*(\d{1,3}):\s+(?=\S)")  # how a line of an algorithm opens
STEP = re.compile(r"\s*(?:[\u2717\u2713]\s)?(\d{1,2}\.|\([a-z]\))\s+(?=.*[^\W\d_]{3})")  # a numbered step that says something in words
PANEL = re.compile(r"\s*\([a-z]\)\s*\S")  # "(a) The path": the name of a panel of a figure
ITEM_MARK = re.compile(r"\s*([•◦▪–—*-]|\(?[a-zA-Z0-9]{1,3}[.)])\s")  # how a list item opens
END_MARK = re.compile(r"[.!?:;…][\"'”’)\]]*$")
MARGIN_NUMBER = re.compile(r"\s*(\(\d+(?:\.\d+)*[a-z]?\))\s*")


BIG_SIGNS = re.compile(r"MT\d*EX|CMEX|MathExt", re.I)  # sums, tall brackets, radicals


def spelled(r: Row) -> Row:
    """The line with a fraction that would be drawn in running text written out, "(a + b)/c"."""
    if not any(c.font.startswith(STACKED) for c in r.chars):
        return r
    chars: list = []
    for c in r.chars:
        said = c.font[len(STACKED):] if c.c == "\ufffd" and c.font.startswith(STACKED) else None
        if said is None:
            chars.append(c)
            continue
        step = (c.x1 - c.x0) / len(said)
        chars += [replace(c, c=ch, font="", x0=c.x0 + k * step, x1=c.x0 + (k + 1) * step) for k, ch in enumerate(said)]
    out = Row(chars, r.dir)
    out.runs = build_runs(chars)
    return out


def _trimmed(chars: list) -> list:
    """The characters with no space at either end."""
    while chars and chars[0].c.isspace():
        chars = chars[1:]
    while chars and chars[-1].c.isspace():
        chars = chars[:-1]
    return chars


class Words:
    """Joins the lines of a paragraph: a word cut at the end of a line is made whole, a
    real compound keeps its hyphen. The book's own vocabulary decides."""

    def __init__(self, book: dict, params: dict, overrides: dict, stats: Counter, review: dict):
        self.vocab = Counter(book["vocabulary"])
        self.parts = Counter(part for w in self.vocab if "-" in w for part in w.split("-"))
        self.soft_breaks = book["soft_breaks"]
        self.suffixes = set(params.get("hyphen_suffixes", []))
        self.overrides = {k.lower(): v for k, v in overrides.get("hyphenation", {}).items()}
        self.stats, self.review = stats, review

    def known(self, word: str) -> bool:
        return bool(self.vocab[word.lower()] or self.parts[word.lower()])

    def join(self, a: str, b: str, prev: str, head: str, pno: int | None) -> bool:
        """True: one word, no hyphen. False: a compound, the hyphen stays."""
        last = a.split("-")[-1]
        key = f"{last}-{b}".lower()
        if key in self.overrides:
            return self.overrides[key] == "join"
        if self.soft_breaks:  # the book marks its breaks with soft hyphens: a printed one is real
            self.stats["hyphen_kept"] += 1
            return False
        joined, hyph = self.vocab[(last + b).lower()], self.vocab[key]
        if joined != hyph:
            self.stats["hyphen_auto"] += 1
            return joined > hyph
        opens = last.lower() + "-"
        if b.lower() in self.suffixes or not (self.known(b) or "-" in a or any(w.startswith(opens) for w in self.vocab)):
            self.stats["hyphen_auto"] += 1
            return True
        self.stats["hyphen_review"] += 1
        case = self.review.setdefault(key, {"type": "hyphen", "key": key, "default": "keep", "page": pno,
                                            "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0})
        case["count"] += 1
        return False

    def append(self, runs: list[Run], new: list[Run], pno: int | None = None) -> None:
        new = [dict(r) for r in new]
        for r in new:  # a small raised number is a note's mark
            if r["s"] == "sup" and r["t"].strip().isdigit():
                r["s"], r["t"] = "ref", r["t"].strip()
        if not new:
            return
        if not runs:
            runs.extend(new)
            return
        tail = plain(runs[-2:])
        if re.search(r"[-–—\xad]\s+$", tail) or re.search(URL_BREAK + r"\s+$", tail):
            while len(runs) > 1 and runs[-1]["s"] != "ref" and runs[-1]["t"].isspace():
                runs.pop()
            runs[-1]["t"] = runs[-1]["t"].rstrip()
        prev = whole = runs[-1]["t"]
        if prev in ("-", "–", "—") and len(runs) > 1 and runs[-2]["s"] not in ("ref", "math"):
            whole = runs[-2]["t"] + prev  # the word in italics, its hyphen not
        head = new[0]["t"].lstrip()
        soft = prev.endswith("\xad")
        if soft:
            runs[-1]["t"] = prev[:-1]
            new[0]["t"] = head
        m = None if soft else re.search(r"([^\W\d_]+(?:-[^\W\d_]+)*)-$", whole)
        n = re.match(r"([^\W\d_]+)", head)
        if m and n and head[:1].islower():
            suspended = n.group(1).lower() in SUSPENDED  # "over- and underestimates"
            if not suspended and self.join(m.group(1), n.group(1), whole, head, pno):
                runs[-1]["t"] = prev[:-1]
            new[0]["t"] = (" " if suspended else "") + head
        elif soft or (re.search(r"\w[-–—]$", whole) and head[:1].isalnum()):
            new[0]["t"] = head  # "post-|1945": the mark stays, no space
        elif re.search(URL_BREAK + "$", prev):
            new[0]["t"] = head
        elif not prev.endswith((" ", "\u00a0")) and not head.startswith(" "):
            add_run(runs, " ", runs[-1]["s"] if runs[-1]["s"] not in ("ref", "math") else "")
        for r in new:
            if r["s"] in ("ref", "math"):
                runs.append(r)
            else:
                add_run(runs, r["t"], r["s"])


class Zoned:
    def __init__(self, pdf_path: Path, params: dict, overrides: dict, out_dir: Path,
                 zones: dict[int, list[Zone]], drop_filler: bool = True):
        self.hangs: Counter = Counter()  # how far in the hanging lines of small entries stand
        self.doc = pymupdf.open(pdf_path)
        self.pdf_path, self.p, self.overrides = pdf_path, params, overrides
        self.zones = zones
        self.img_dir = out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        for old in self.img_dir.glob("*.*"):
            old.unlink()
        self.boiler = [re.compile(x) for x in params["boilerplate"]]
        self.caption_re = re.compile(params["caption_regex"])
        self.head_levels = {(h["font"], h["size"]): h["level"] for h in params.get("section_heads", [])}
        self.stats: Counter = Counter()
        self.review: dict[str, dict] = {}
        self.sections = [Section("s00")]
        self.open: dict | None = None  # the paragraph that may still go on
        self.open_full = False  # its last line reached the right margin
        self.pb: str | None = None  # a page number not yet marked
        self.label = ""  # a chapter number waiting for its title
        self.note: dict | None = None
        self.box: str | None = None  # the frame the text being written stands in
        self.boxes: list[tuple[pymupdf.Rect, str]] = []
        self.nested: dict[int, tuple] = {}  # tables with a table or a formula inside a cell: where their parts are
        self.marked: dict[int, Row] = {}  # lines with a cross or a tick drawn before them
        self.hang_off = 0.0
        self.hang_x: dict[int, float] = {}  # where the descriptions of a list of terms hang
        self.fresh = False
        self.note_cut: dict | None = None  # a note the last page left unfinished
        self.attrib_y1 = 0.0  # where the last line saying whose words they are ends
        self.quote_x0 = self.quote_x1 = 0.0  # where the quotation a chapter opens with starts and ends
        self.quote_full = False  # the quotation's last line ran to its right edge: it may go on over the page
        self.item_x = 0.0  # where the words of the list item being written hang
        self.ix_open: tuple[dict | None, float] = (None, 0.0)
        self.ix_turnover: float | None = None  # how far in an index entry's second line starts
        self._bars: dict[int, list[pymupdf.Rect]] = {}  # the thin rules of the page being read
        self.index_rows: list[Row] = []  # the lines of the index page being read
        self.after_display = False  # the last block was a display equation inside a paragraph
        self.labels = page_labels(self.doc, params)
        book = params.get("book")
        self.filler = (set(book["filler_pages"]) if book else filler_pages(self.doc)) if drop_filler else set()

    # ------------------------------------------------------------------ driver
    def run(self) -> tuple[dict, list[dict]]:
        skip = set(self.p.get("skip_pages", [])) | {int(k) for k in self.p.get("front_matter", {})}
        cover = self.p.get("cover_page")
        rows_by_page = dict(enumerate(document_rows(self.pdf_path, self.p.get("font_aliases"))))
        pages = {i: rows for i, rows in rows_by_page.items() if i not in skip and i != cover}
        book = self.p.get("book") or book_context(pages, self.doc)
        self.words = Words(book, self.p, self.overrides, self.stats, self.review)
        self.raw_math = set(book["math_fonts"])
        self.reader = PageReader(self.doc, self.p, self.words, self.img_dir, self.stats)
        front = frontmatter.build_pages(self.doc, rows_by_page, self.p.get("front_matter", {}), self.p["body_size"],
                                        self.p["image_dpi"], self.img_dir)
        for pno, rows in pages.items():
            self._page(pno, rows)
        if self.pb:
            self._emit({"t": "pb", "n": self.pb})
        doc = {"metadata": self.p["metadata"], "cover": self._cover(cover) if cover is not None else None,
               "sections": [s.__dict__ for s in self.sections if s.blocks or s.notes],
               "stats": dict(self.stats), "math_fonts": sorted(self.raw_math)}
        if front:
            doc["front"] = front
        return doc, list(self.review.values())

    def _cover(self, pno: int) -> dict:
        page, path = self.doc[pno], self.img_dir / "cover.jpg"
        kept = self._own_file(page, unrotated_rect(page), [], 0.85)
        if kept:
            data, w, h = kept
            path.write_bytes(data)
        else:
            pix = render_unrotated(page, unrotated_rect(page), self.p["image_dpi"] / 72, 0)
            pix.save(path, jpg_quality=88)  # a cover is a picture: as PNG it weighs several times more
            w, h = pix.width, pix.height
        w, h = fit_cover(path, w, h)
        return {"src": "images/cover.jpg", "w": w, "h": h}

    def _emit(self, block: dict) -> None:
        if self.pb and block["t"] != "pb":
            label, self.pb = self.pb, None
            self.sections[-1].blocks.append({"t": "pb", "n": label})
        if self.box and block["t"] in ("p", "eq"):
            block["box"] = self.box
        self.sections[-1].blocks.append(block)

    # ------------------------------------------------------------------ one page
    def _page(self, pno: int, rows: list[Row]) -> None:
        page = self.doc[pno]
        label = self.labels[pno]
        inline_pb = None
        if label:
            if self.pb:  # the page before had nothing on it
                self._emit({"t": "pb", "n": self.pb})
            self.pb = label
            inline_pb = label
        self.fresh = True  # nothing of this page is written yet
        self.page_lines = [r for r in rows if r.horizontal]
        self.side_caption = self._side_caption(rows)
        if not self._follows(pno):
            self.open = None
        self.boxes: list[tuple[pymupdf.Rect, str]] = []  # frames around running text, with the name of each
        if pno in self.filler:
            self.stats["filler_pages"] += 1
            return
        if self._turned(page, pno, rows):
            return
        rows = [r for r in rows if r.horizontal and r.text.strip() and not any(x.match(r.text.strip()) for x in self.boiler)
                and not frontmatter.BLANK.match(r.text.strip()) and not TABLE_GOES_ON.match(r.text)]  # "This page intentionally left blank"
        zones = tidy(self.zones.get(pno, []))
        if page.rotation:  # the model sees the page as shown; its text is placed on the page as it was before the turn
            for z in zones:
                z.x0, z.y0, z.x1, z.y1 = (z.rect * page.derotation_matrix).normalize()
        self.note_cut, self.note_x0 = None, 1e9
        for r in rows:
            if m := NOTE_GOES_ON.match(r.text):  # what stands under it belongs to that note
                self.note_cut = next((n for sec in reversed(self.sections) for n in reversed(sec.notes)
                                      if n["n"] == m.group(1)), None)
                if self.note_cut is not None:
                    rows = [x for x in rows if x is not r]
                    for z in zones:
                        if z.y0 > r.y0 + 2 and z.kind in ("text", "list_item"):
                            z.kind = "footnote"
                break
        # the chapter's number, set large beside its title, may stand level with the title's
        # second line: it is read first, so that it names this chapter and not the next one
        big = self.p.get("chapter_number_min_size", 1e9)
        for n in [r for r in rows if r.size >= big and r.text.strip().isdigit()]:
            if any(r.size >= self.p.get("heading_min_size", 1e9) and not r.text.strip().isdigit() for r in rows):
                self.label = n.text.strip()
                rows = [r for r in rows if r is not n]
                for z in zones:  # the model may box the numeral as a picture
                    if z.kind == "picture" and z.rect.contains(pymupdf.Point((n.x0 + n.x1) / 2, (n.y0 + n.y1) / 2)) \
                            and z.y1 - z.y0 < 2.5 * (n.y1 - n.y0):
                        z.kind = "inside_picture"
        left, right = self._column(pno, rows, zones)
        self.column_left = left
        numbers, rows = self._margin(rows, left, right, zones)
        art, frames = page_art(page, rows, self.p.get("vector_min_segments", 3))
        frames = frames + art  # a frame with strokes inside (fraction bars, big brackets) counts as line art
        # a block that opens as the book's captions do ("Figure 2.1 ...") is a caption
        numbered: set[int] = set()
        for z in zones:
            if z.kind in ("text", "caption", "list_item"):
                top = min((r for r in rows if z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 and r.x1 > z.x0 and r.x0 < z.x1),
                          key=lambda r: (r.y0, r.x0), default=None)
                if top is not None and self._is_caption(top) \
                        and (z.kind == "caption" or top.size < self.p["body_size"] - 0.4):
                    z.kind = "caption"
                    numbered.add(id(z))
        first_row = lambda z: min((r for r in rows if z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 and r.x1 > z.x0  # noqa: E731
                                   and r.x0 < z.x1), key=lambda r: (r.y0, r.x0))
        heads = [z for z in zones if id(z) in numbered]
        if any(first_row(z).size < self.p["body_size"] - 0.4 for z in heads) and self.open is not None \
                and not END_MARK.search(plain(self.open["runs"]).rstrip()):
            for z in heads:  # a sentence going on with "Table 2.4. ...", under a caption set smaller: text
                if first_row(z).size >= self.p["body_size"] - 0.4:
                    numbered.discard(id(z))
                    z.kind = "text"
        for z in list(zones):  # a caption set in the margin beside its table, boxed with it: parted from it
            if z.kind not in ("table", "picture"):
                continue
            inside = sorted((r for r in rows if z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 and r.x0 >= z.x0 - 3 and r.x1 <= z.x1 + 3),
                            key=lambda r: (r.y0, r.x0))
            cap = next((r for r in inside if self._is_caption(r) and r.x0 < z.x0 + 4 and r.size < self.p["body_size"] - 0.4), None)
            edge = min((r.x0 for r in inside if cap is not None and r.x0 > cap.x0 + 20), default=None)
            if cap is None or edge is None or edge < cap.x1 + 6 or cap.y0 > z.y0 + 2 * self.p["line_pitch"] \
                    or any(c.kind == "caption" and c.y0 < z.y1 and c.y1 > z.y0 and c.x1 <= edge for c in zones):
                continue
            lines = [cap]
            for r in inside:
                if r.y0 > lines[-1].y0 and abs(r.x0 - cap.x0) < 2 and r.y0 - lines[-1].y1 < 0.6 * self.p["line_pitch"]:
                    lines.append(r)
            side = Zone("caption", z.score, cap.x0 - 1, cap.y0 - 1, edge - 4, lines[-1].y1 + 1)
            z.x0 = edge - 2
            zones.append(side)
            numbered.add(id(side))
            self.stats["side_captions_parted"] += 1
        zones = self._whole_tables(page, zones, rows)
        zones = self._caption_parts(zones, numbered, rows)
        zones, rows = self._panel_labels(zones, rows, numbered)
        zones = self._listings(zones, frames, [z for z in zones if id(z) in numbered], rows, pno)
        self._whole_images(page, zones, rows)

        self.nested = {}
        zones = self._nested_tables(page, zones)
        zones = self._figure_parts(zones, rows, [z for z in zones if id(z) in numbered])
        zones = self._hang_lists(rows, zones, left)
        rows = self._split_rows(rows, zones)
        self.marked = {}
        self._marks(page, rows, zones)
        members: dict[int, list[Row]] = {id(z): [] for z in zones}
        loose: list[Row] = []
        for r in rows:
            z = self._zone_of(r, zones)
            if z is not None:
                members[id(z)].append(r)
            elif (f := self._formula_beside(r, zones)) is not None:
                members[id(f)].append(r)  # a row of big brackets or limits reaching out of its formula's box
            elif r.y1 <= self.p["header_ymax"] or r.y0 >= self.p["body_bottom"]:
                self.stats["furniture_rows"] += 1  # a running head or foot the model did not box
            else:
                loose.append(r)
        self.cap_heads: set[int] = set()
        for group in self._small_cap_heads(rows, left, right):
            for mine in members.values():
                mine[:] = [r for r in mine if all(r is not g for g in group)]
            loose = [r for r in loose if all(r is not g for g in group)]
            z = Zone("section_header", 1.0, min(r.x0 for r in group), group[0].y0, max(r.x1 for r in group), group[-1].y1)
            for o in zones:  # the block it was boxed with starts under it
                if o.kind in TEXT_KINDS and o.y0 < z.y1 and o.y0 > z.y0 - 6 and members[id(o)]:
                    o.y0 = min(r.y0 for r in members[id(o)])
            zones = [o for o in zones if members[id(o)] or o.kind in CONTAINERS]
            zones.append(z)
            members[id(z)] = group
            self.cap_heads.add(id(z))
        for group in self._group(loose):  # text the model boxed nowhere: kept, as plain text
            z = Zone("text", 0.0, min(r.x0 for r in group), min(r.y0 for r in group),
                     max(r.x1 for r in group), max(r.y1 for r in group))
            zones.append(z)
            members[id(z)] = group
            self.stats["rows_outside_zones"] += len(group)

        # display type is a heading, whatever the model made of it: on a chapter's opening
        # page it takes the title for a running head and the big number for a picture
        display = self.p.get("heading_min_size", 1e9)
        for z in zones:
            mine = members[id(z)]
            if mine and z.kind not in HEAD_KINDS and all(r.size >= display for r in mine) and (
                    z.kind in FURNITURE or z.kind == "text"
                    or (z.kind == "picture" and z.y1 - z.y0 < 3 * max(r.y1 - r.y0 for r in mine))):
                z.kind = "section_header"
                self.stats["headings_by_type_size"] += 1
        # a block of note-size type at the foot of the page, opening with a small number: a footnote
        note_size, marker = self.p.get("note_size") or 0, self.p.get("note_marker_max_size") or 0
        last_body = max((r.y1 for r in rows if abs(r.size - self.p["body_size"]) < 0.3), default=0)
        for z in zones:
            mine = sorted(members[id(z)], key=lambda r: (r.y0, r.x0))
            if mine and z.kind in ("text", "list_item") and mine[0].y0 > last_body - 1 \
                    and all(r.size <= note_size + 0.3 for r in mine) and note_size < self.p["body_size"] - 0.5 \
                    and re.match(r"\s*\d+\s", mine[0].text) and mine[0].chars[0].size <= marker + 0.2:
                z.kind = "footnote"
        notes = [z for z in zones if z.kind == "footnote"]
        for z in zones:  # a note's next paragraph, that the model took for text
            mine = members[id(z)]
            if mine and z.kind == "text" and min(r.y0 for r in mine) > last_body - 1 and any(
                    n.y0 < z.y0 and z.y0 - n.y1 < 2 * self.p["line_pitch"] and abs(n.x0 - z.x0) < 2 * self.p["para_indent"] for n in notes) \
                    and all(r.size <= note_size + 0.3 for r in mine) and note_size < self.p["body_size"] - 0.5:
                z.kind = "footnote"
        for z in zones:  # a caption is set smaller than the text, or opens as captions do: a
            mine = members[id(z)]  # problem's statement under a drawing is text
            if z.kind == "caption" and id(z) not in numbered and mine \
                    and min(r.size for r in mine) >= self.p["body_size"] - 0.4:
                z.kind = "text"
                self.stats["captions_in_body_type"] += 1
        captions = [z for z in zones if z.kind == "caption"]
        used: set[int] = set()
        for z in zones:  # a label the model called a caption, touching a picture: part of it
            if z.kind not in ("picture", "table", "code"):
                continue
            for c in captions:
                gap = max(c.y0 - z.y1, z.y0 - c.y1)
                if id(c) not in numbered and id(c) not in used and gap < 6 and min(c.x1, z.x1) - max(c.x0, z.x0) > 0:
                    used.add(id(c))
                    z.x0, z.y0, z.x1, z.y1 = min(z.x0, c.x0), min(z.y0, c.y0), max(z.x1, c.x1), max(z.y1, c.y1)
        pitch, small = self.p["line_pitch"], self.p["body_size"] - 2
        for t in zones:  # a word or two in small type beside a picture: its label, drawn with it
            mine = members[id(t)]
            if t.kind != "text" or id(t) in used or not mine or len(mine) > 2 or max(r.size for r in mine) > small \
                    or sum(len(r.text.strip()) for r in mine) > 30:
                continue
            for z in zones:
                if z.kind == "picture" and z.y0 - pitch < (t.y0 + t.y1) / 2 < z.y1 + pitch \
                        and max(z.x0 - t.x1, t.x0 - z.x1) < 6 * self.p["body_size"]:
                    used.add(id(t))
                    z.x0, z.y0, z.x1, z.y1 = min(z.x0, t.x0), min(z.y0, t.y0), max(z.x1, t.x1), max(z.y1, t.y1)
                    self.stats["picture_labels"] += 1
                    break
        cap_of: dict[int, Zone] = {}  # each picture's caption, found before any zone is written:
        for z in self._ordered(zones, left, right):  # one set over its table is not text of its own
            if z.kind in ("picture", "table", "code") and id(z) not in used:
                first = min(members[id(z)], key=lambda r: (r.y0, r.x0), default=None)
                if z.kind == "table" and first is not None and self._is_caption(first):
                    continue  # boxed with its caption: the next one is another table's
                cap = self._caption_for(z, [c for c in captions if id(c) in numbered], used, zones) \
                    or self._caption_for(z, captions, used)
                if cap is not None:
                    used.add(id(cap))
                    cap_of[id(z)] = cap
        named = [r for r in rows + self.panel_rows if any(
            PANEL.match("".join(c.c for c in r.chars[k:k + 6])) for k, c in enumerate(r.chars) if c.c == "(")]
        mates = self._panels(zones, cap_of, used)
        for panels, cap in list(mates.values()):
            whole = pymupdf.Rect(panels[0].rect)
            for p in panels[1:]:
                whole |= p.rect
            if len(panels) > 1 and any(whole.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for r in named):
                # panels with names, (a), (b): one drawing, set out as the page sets them
                one = panels[0]
                one.x0, one.y0, one.x1, one.y1 = whole
                members[id(one)] = [r for p in panels for r in members[id(p)]]
                used.update(id(p) for p in panels[1:])
                del panels[1:]
                self.stats["panels_as_one"] += 1
        drawn: set[int] = set()
        for z in self._ordered(zones, left, right):
            if id(z) in drawn:
                continue
            if id(z) in mates and id(z) not in used:  # the panels of a figure go together, under its caption
                panels, cap = mates[id(z)]
                for k, p in enumerate(panels):
                    drawn.add(id(p))
                    self._picture(page, pno, p, members[id(p)], members[id(cap)] if k == len(panels) - 1 else [], frames)
                continue
            zr = sorted(members[id(z)], key=lambda r: (r.y0, r.x0))
            if z.kind in FURNITURE or id(z) in used:
                continue
            box = next((name for fr, name in self.boxes if z.rect in fr), None)
            if box and self.box and self.fresh and box != self.box:
                # the frame the last page ended in goes on at the top of this one: one box, one paragraph
                self.boxes = [(fr, self.box if name == box else name) for fr, name in self.boxes]
                box = self.box
            if box != self.box:  # a frame opens or closes: so does the paragraph
                self.box, self.open = box, None
            if z.kind == "hang":
                self._hang(page, pno, zr, self.hang_x[id(z)])
                continue
            styled = zr and z.kind in ("text", "list_item") and len(zr) <= 2 and all(
                (r.font, round(r.size, 1)) in self.head_levels for r in zr)
            if (z.kind in HEAD_KINDS or styled) and zr:
                self._heading(z, zr, pno)
            elif z.kind == "formula" and zr:
                self._formula(page, pno, z, zr, rows, numbers)
            elif z.kind in ("table", "code") and zr and INDEX_TITLE.match(self.sections[-1].title.strip()):
                self._text(z, zr, pno, left, right, inline_pb)  # an index page the model took for a table
                inline_pb = None
            elif z.kind in ("picture", "table", "code"):
                cap = cap_of.get(id(z))
                cap_rows = members[id(cap)] if cap is not None else []
                if z.kind == "code" and cap is None and self._steps(page, pno, zr):
                    continue
                if id(z) in self.nested and self._nested_table(page, pno, z, zr, cap_rows):
                    continue
                if z.kind == "picture" or not (self._as_text(page, pno, z, zr, cap_rows, right - left, rows) or (
                        z.kind == "code" and cap is None and self._lines_of_text(page, pno, z, zr, frames, left))):
                    self._picture(page, pno, z, zr, cap_rows, frames)
            elif z.kind == "footnote" and zr:
                self._scrambled(page, pno, zr)
                self._footnote(zr, pno)
            elif zr:
                if z.kind == "text":
                    zr = self._undecoded(page, pno, zr)
                zr = self._formula_lines(page, pno, zr)
                self._scrambled(page, pno, zr)
                self._text(z, zr, pno, left, right, inline_pb)
                inline_pb = None
        self.note = None
        if self.index_rows:
            self._index(self.index_rows, left, right, pno)
            self.index_rows = []

    def _side_caption(self, rows: list[Row]) -> list[Row]:
        """The caption of a plate set sideways: its lines run up or down the page."""
        for r in rows:
            if r.horizontal or abs(r.dir[0]) > 0.01 or not self._is_caption(r):
                continue
            lines, down = [r], r.dir[1] < 0  # reading up the page, the next line stands to the right
            for x in sorted((x for x in rows if x.dir == r.dir and x is not r and abs(x.size - r.size) < 0.3),
                            key=lambda x: x.x0, reverse=not down):
                gap = x.x0 - lines[-1].x1 if down else lines[-1].x0 - x.x1
                start = abs(x.y1 - r.y1) if down else abs(x.y0 - r.y0)
                if -0.5 * r.size < gap < 0.6 * r.size and start < 2:
                    lines.append(x)
            return lines
        return []

    def _turned(self, page: pymupdf.Page, pno: int, rows: list[Row]) -> bool:
        """A page holding a table set sideways and nothing else: read set upright."""
        body = [r for r in rows if r.text.strip() and not (r.horizontal and (
            r.y1 <= self.p["header_ymax"] or r.y0 >= self.p["body_bottom"]))]
        turned = [r for r in body if not r.horizontal]
        if len(turned) < TURNED_MIN_ROWS or len(turned) < 0.9 * len(body):
            return False
        reader = self._reader(page, pno)
        table = reader.turned_table(pno, page, turned)
        if table is None:
            return False  # the layout model's boxes show it as a picture
        was_open = self.open
        self._emit({**table, "origin": "text"})
        self.open = was_open
        self.stats["tables_as_text"] += 1
        return True

    def _caption_parts(self, zones: list[Zone], numbered: set[int], rows: list[Row]) -> list[Zone]:
        """Captions as printed: the lines the model boxed apart under a caption's first are
        part of it; two captions on one line, each over its own table, are two."""
        pitch, small = self.p["line_pitch"], self.p["body_size"] - 0.4

        def lines(z: Zone) -> list[Row]:
            return [r for r in rows if z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 and r.x1 > z.x0 and r.x0 < z.x1]

        for r in rows:  # a caption beside its table that the model boxed nowhere, or only the first line of
            if r.size >= small or not self._is_caption(r) or any(id(z) not in numbered and r.x0 >= z.x0 - 2 and r.x0 < z.x1
                                                                 and z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 for z in zones):
                continue
            c = next((z for z in zones if id(z) in numbered and z.x0 - 3 <= r.x0 < z.x1 and z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2), None)
            table = next((z for z in zones if z.kind == "table" and z.x0 > (c.x1 if c else r.x0 + 40)
                          and z.y0 - pitch < (r.y0 + r.y1) / 2 < z.y0 + 2 * pitch), None)
            if table is None:
                continue
            if c is None:
                c = Zone("caption", table.score, r.x0 - 1, r.y0, table.x0 - 4, r.y1)
                zones.append(c)
                numbered.add(id(c))
            for x in sorted(rows, key=lambda x: x.y0):
                if x.y0 > r.y0 and abs(x.x0 - r.x0) < 3 and x.size < small and x.y0 - c.y1 < 0.5 * pitch and x.y1 > c.y1 \
                        and not any(z is not c and z.kind in TEXT_KINDS and x.x0 >= z.x0 - 3 and x.x0 < z.x1
                                    and z.y0 - 2 <= (x.y0 + x.y1) / 2 <= z.y1 + 2 for z in zones):
                    c.x1, c.y1 = max(c.x1, min(x.x1 + 1, table.x0 - 4)), x.y1
        for c in sorted((z for z in zones if id(z) in numbered), key=lambda z: z.y0):
            for t in sorted((z for z in zones if z.kind == "text"), key=lambda z: z.y0):
                beside = any(z.kind in ("table", "picture", "code") and z.x0 >= max(c.x1, t.x1) - 2
                             and z.y0 < t.y1 and z.y1 > c.y0 for z in zones)
                if beside and abs(t.x0 - c.x0) < 3 and -2 < t.y0 - c.y1 < 0.6 * pitch and all(r.size < small for r in lines(t)):
                    c.x1, c.y1 = max(c.x1, t.x1), t.y1
                    zones = [z for z in zones if z is not t]
        for c in [z for z in zones if id(z) in numbered]:
            own = lines(c)
            if len(own) != 1:
                continue
            chars = own[0].chars
            ink = [k for k, ch in enumerate(chars) if not ch.c.isspace()]
            cut = next((k for j, k in zip(ink, ink[1:]) if chars[k].x0 - chars[j].x1 > own[0].size
                        and self.caption_re.match("".join(ch.c for ch in chars[k:]))), None)
            if cut is None:
                continue
            second = Zone("caption", c.score, chars[cut].x0 - 1, c.y0, max(c.x1, own[0].x1 + 1), c.y1)
            c.x1 = chars[cut].x0 - 4
            zones.append(second)
            numbered.add(id(second))
        return zones

    def _marks(self, page: pymupdf.Page, rows: list[Row], zones: list[Zone]) -> None:
        """Crosses and ticks drawn with strokes before a line ("this is wrong", "this is
        right"): they say how to read it, so they are written before its words."""
        em = self.p["body_size"]
        strokes = [g["rect"] for g in page.get_drawings() if g["type"] == "s" and len(g["items"]) == 1 and g["items"][0][0] == "l"
                   and 0.1 * em < g["rect"].width < 0.9 * em and 0.1 * em < g["rect"].height < 1.1 * em]
        found: list[tuple[str, pymupdf.Rect]] = []
        for a, b in zip(strokes, strokes[1:]):  # the two strokes of a mark are drawn one after the other
            if max(abs(p - q) for p, q in zip(a, b)) < 0.3 and a.width > 0.3 * em:
                found.append(("\u2717", a | b))
            elif abs(a.x1 - b.x0) < 0.3 and abs(a.y1 - b.y1) < 0.3 and b.height > 1.5 * a.height:
                found.append(("\u2713", a | b))
        for sign, box in found:
            mid = (box.y0 + box.y1) / 2
            if any(z.kind == "picture" and z.rect.contains(box) for z in zones):
                continue
            r = min((r for r in rows if r.y0 - 2 <= mid <= r.y1 + 2 and -1 < r.x0 - box.x1 < 2.5 * em),
                    key=lambda r: r.x0, default=None)
            if r is not None and id(r) not in self.marked:
                r.runs = [{"t": sign + " ", "s": ""}] + r.runs
                self.marked[id(r)] = r
                self.stats["drawn_marks"] += 1

    def _figure_parts(self, zones: list[Zone], rows: list[Row], captions: list[Zone]) -> list[Zone]:
        """A figure made of tables and their titles (a program's printed output, set as the
        page's own text) over one caption: one picture, whatever the model made of its parts."""
        body, pitch = self.p["body_size"], self.p["line_pitch"]

        def in_text_type(z: Zone) -> bool:
            return any(r.size >= body - 0.4 for r in rows if z.y0 - 1 <= (r.y0 + r.y1) / 2 <= z.y1 + 1
                       and r.x1 > z.x0 and r.x0 < z.x1)

        for c in captions:
            top = next((r for r in sorted(rows, key=lambda r: (r.y0, r.x0)) if c.y0 - 2 <= (r.y0 + r.y1) / 2 <= c.y1 + 2
                        and r.x1 > c.x0 and r.x0 < c.x1), None)
            if top is None or re.match(r"\s*tab", top.text, re.I):
                continue
            parts: list[Zone] = []
            shown: list[Zone] = []  # captions in the text's own type: of a figure shown as an example
            edge = c.y0
            for z in sorted((z for z in zones if z.y1 <= c.y0 + 2 and z is not c), key=lambda z: -z.y1):
                if z.kind == "caption" and z.y1 > edge - 3 * pitch and in_text_type(z) and not in_text_type(c):
                    shown.append(z)
                elif z.y1 < edge - 3 * pitch or z.kind in FURNITURE or z.kind == "caption" \
                        or (z.kind not in ("picture", "table", "code") and in_text_type(z)):
                    break
                parts.append(z)
                edge = min(edge, z.y0)
            holders = [z for z in parts if z.kind in ("picture", "table", "code")]
            if not holders or (not shown and (len(holders) < 2 or all(z.kind == "picture" for z in parts))):
                continue
            whole = Zone("picture", max(z.score for z in holders), min(z.x0 for z in parts), min(z.y0 for z in parts),
                         max(z.x1 for z in parts), max(z.y1 for z in parts))
            zones = [z for z in zones if not any(z is p for p in parts)] + [whole]
            self.stats["figures_of_parts"] += 1
        return zones

    def _panel_labels(self, zones: list[Zone], rows: list[Row], numbered: set[int]) -> tuple[list[Zone], list[Row]]:
        """The name of a panel ("(a) The path"), set small right over or under it, or a
        title touching its picture: drawn with the picture, whatever the model took it for.
        As text of its own it parts the panels and cuts the sentence running past them."""
        body, pitch = self.p["body_size"], self.p["line_pitch"]
        pictures = [z for z in zones if z.kind == "picture"]
        parts: set[int] = set()
        for t in zones:
            if t.kind not in ("section_header", "caption", "list_item", "text") or id(t) in numbered or t.y1 - t.y0 > 1.3 * pitch:
                continue
            mine = [r for r in rows if t.y0 - 1 <= (r.y0 + r.y1) / 2 <= t.y1 + 1 and r.x1 > t.x0 and r.x0 < t.x1]
            if len(mine) != 1 or mine[0].size > body - 0.4 or (mine[0].font, round(mine[0].size, 1)) in self.head_levels:
                continue
            named = any(PANEL.match("".join(c.c for c in mine[0].chars[k:]))
                        for k, c in enumerate(mine[0].chars) if abs(c.x0 - t.x0) < 6)
            near = [(max(t.y0 - z.y1, z.y0 - t.y1), z) for z in pictures if min(t.x1, z.x1) - max(t.x0, z.x0) > 0]
            gap, z = min(near, key=lambda n: (abs(n[0]), n[1].y0), default=(1e9, None))
            if z is None or not (-0.5 * pitch < gap < (1.2 * pitch if named else 0.3 * pitch)) \
                    or not (named or t.kind == "section_header"):
                continue
            z.x0, z.y0, z.x1, z.y1 = min(z.x0, t.x0), min(z.y0, t.y0), max(z.x1, t.x1), max(z.y1, t.y1)
            parts.add(id(t))
            self.stats["panel_labels"] += 1
        self.panel_rows = []
        if not parts:
            return zones, rows
        labels = [z.rect + (-3, -1, 3, 1) for z in zones if id(z) in parts]
        kept: list[Row] = []
        for r in rows:  # the names of panels side by side are one line of the page: all of it drawn
            chars = [c for c in r.chars if not any(b.contains(pymupdf.Point((c.x0 + c.x1) / 2, (r.y0 + r.y1) / 2)) for b in labels)]
            if len(chars) == len(r.chars):
                kept.append(r)
                continue
            self.panel_rows.append(r)
            if sum(not c.c.isspace() for c in chars) > 2:
                rest = Row(chars, r.dir, r.letterspaced, build_runs(chars))
                z = next((z for z in pictures if PANEL.match(rest.text) and min(rest.x1, z.x1) > max(rest.x0, z.x0)
                          and max(rest.y0 - z.y1, z.y0 - rest.y1) < 1.2 * pitch), None)
                if z is None:
                    kept.append(rest)
                else:  # the name of the panel beside, that the model boxed nowhere
                    z.x0, z.y0, z.x1, z.y1 = min(z.x0, rest.x0), min(z.y0, rest.y0), max(z.x1, rest.x1), max(z.y1, rest.y1)
        return [z for z in zones if id(z) not in parts], kept

    def _hang_lists(self, rows: list[Row], zones: list[Zone], left: float) -> list[Zone]:
        """Terms set at the margin, each with its description hanging from the same place
        ("Apple    A fruit that people eat ..."): the lines of such a list
        make a block of their own, read by lines, whatever boxes the model drew there."""
        body, pitch, indent = self.p["body_size"], self.p["line_pitch"], self.p["para_indent"]
        lines = sorted((r for r in rows if abs(r.size - body) < 0.6), key=lambda r: (r.y0, r.x0))

        def gap(r: Row) -> float | None:  # where the words after the first wide gap start
            ink = [c for c in r.chars if not c.c.isspace()]
            return next((b.x0 for a, b in zip(ink, ink[1:]) if b.x0 - a.x1 > body), None)

        gaps = {id(r): gap(r) for r in lines if abs(r.x0 - left) < 2}
        seen = Counter(round(g) for g in gaps.values() if g is not None and g > left + 3 * indent)
        said = [b for b in self.sections[-1].blocks if b["t"] != "pb"]
        goes_on = left + self.hang_off if said and said[-1].get("cls") == "hang" else None  # a list the page cut
        if goes_on is not None and lines and abs(lines[0].x0 - goes_on) < 1.5:
            seen[round(goes_on)] += 2
        for x, n in seen.most_common():
            alone = n == 1 and sum(abs(r.x0 - x) < 1.5 for r in lines) >= 2  # one term, its words over some lines
            runs: list[list[Row]] = [[]]
            for r in lines:
                term = id(r) in gaps and gaps[id(r)] is not None and abs(gaps[id(r)] - x) < 1.5
                more = abs(r.x0 - x) < 1.5
                over = id(r) in gaps and not term and bool(runs[-1])  # a term too long for its column
                if (term or more or over) and (not runs[-1] or r.y0 - runs[-1][-1].y1 < 0.8 * pitch):
                    runs[-1].append(r)
                elif term or more:
                    runs.append([r])
                else:
                    runs.append([])
            for run in runs:
                while run and not (abs(run[-1].x0 - x) < 1.5 or (gaps.get(id(run[-1])) is not None
                                                                 and abs(gaps[id(run[-1])] - x) < 1.5)):
                    run.pop()  # the paragraph after the list
                terms = sum(1 for r in run if gaps.get(id(r)) is not None and abs(gaps[id(r)] - x) < 1.5)
                cut = goes_on is not None and abs(goes_on - x) < 1.5 and bool(run) and run[0] is lines[0]
                alone_here = alone and terms == 1 and len(run) >= 3 and gaps.get(id(run[0])) is not None
                if (terms < 2 and not cut and not alone_here) or not any(abs(r.x0 - x) < 1.5 for r in run):
                    continue
                hz = Zone("hang", 1.0, left - 1, run[0].y0 - 1, max(r.x1 for r in run) + 1, run[-1].y1 + 1)
                zones = [hz] + [z for z in zones if z.kind in FURNITURE or z.kind == "hang"
                                or min(z.y1, hz.y1) - max(z.y0, hz.y0) < 0.5 * (z.y1 - z.y0)]
                self.hang_x[id(hz)] = x
                self.hang_off = x - left
                self.stats["hang_lists"] += 1
        return zones

    def _hang(self, page: pymupdf.Page, pno: int, rows: list[Row], x: float) -> None:
        def runs_of(chars: list, r: Row) -> list[Run]:
            while chars and chars[-1].c.isspace():
                chars = chars[:-1]
            while chars and chars[0].c.isspace():
                chars = chars[1:]
            part = Row(chars, r.dir, r.letterspaced, build_runs(chars))
            self._scrambled(page, pno, [part])
            return part.runs

        said = [b for b in self.sections[-1].blocks if b["t"] != "pb"]
        cur = said[-1] if said and said[-1].get("cls") == "hang" and self.fresh else None  # one cut by the page
        for r in sorted(rows, key=lambda r: (r.y0, r.x0)):
            if abs(r.x0 - x) < 1.5:
                if cur is None:
                    cur = {"t": "p", "cls": "hang", "runs": []}
                    self._emit(cur)
                self.words.append(cur["runs"], runs_of(r.chars, r), pno)
                continue
            ink = [k for k, c in enumerate(r.chars) if not c.c.isspace()]
            cut = next((k for j, k in zip(ink, ink[1:]) if r.chars[k].x0 - r.chars[j].x1 > self.p["body_size"]
                        and abs(r.chars[k].x0 - x) < 1.5), None)
            cur = {"t": "p", "cls": "hang", "runs": []}
            if cut is not None:
                cur["term"] = runs_of(r.chars[:cut], r)
            self.words.append(cur["runs"], runs_of(r.chars[cut or 0:], r), pno)
            self._emit(cur)
        self.open = None
        self.fresh = False

    def _steps(self, page: pymupdf.Page, pno: int, rows: list[Row]) -> bool:
        """Steps of an algorithm set in words ("2. for ...", "(a) set ..."), whatever the
        model took them for: list items, when text can say every one."""
        if not rows or not all(STEP.match(r.text) for r in rows):
            return False
        if any(self._unmapped(c) for r in rows for c in r.chars):  # a sum in it is drawn in its line
            if len(rows) > 1 or page.rotation or not re.search(r"[^\W\d_]{4}", rows[0].text):
                return False
            rows = self._undecoded(page, pno, rows)
            self._scrambled(page, pno, rows)
        elif not all(self._sayable(page, pno, r) for r in rows):
            return False
        for r in sorted(rows, key=lambda r: r.y0):
            self._emit({"t": "p", "cls": "item", "runs": copy_runs(r.runs), "_x0": r.x0 - self.column_left})
        self.open = None
        self.fresh = False
        return True

    def _lines_of_text(self, page: pymupdf.Page, pno: int, z: Zone, rows: list[Row], frames: list[pymupdf.Rect],
                       left: float) -> bool:
        """Lines of plain text the model took for a listing (a template set line under
        line, a hypothesis and its alternative): written as lines, set in as they stand."""
        body, pitch = self.p["body_size"], self.p["line_pitch"]
        if not rows or page.rotation or any(z.rect in fr for fr in frames) \
                or sum(abs(r.size - body) <= 0.6 for r in rows) <= 0.5 * len(rows) \
                or any(not body - 1.6 < r.size < body + 0.6 or any(self._unmapped(c) and c.font not in self.raw_math for c in r.chars) for r in rows) \
                or any((b.y0 + b.y1) / 2 - (a.y0 + a.y1) / 2 < 0.6 * pitch for a, b in zip(rows, rows[1:])) \
                or any(LISTING_LINE.match(r.text) or "=" in r.text for r in rows):
            return False  # (equations set line under line stay as the page draws them)
        self._scrambled(page, pno, rows)
        self.quote_x0, self.quote_x1 = rows[0].x0, max(r.x1 for r in rows)
        last: Row | None = None
        block: dict = {"t": "p", "set_lines": True, "cls": "quote" if rows[0].x0 > left + 0.5 * self.p["para_indent"] else "noindent", "runs": []}
        for r in rows:
            if last is not None and abs(r.x0 - last.x0) < 1 and r.text.lstrip()[:1].islower() and last.x1 > self.quote_x1 - 2 * body:
                self.words.append(block["runs"], r.runs, pno)  # a sentence among them that fills its line goes on
            else:
                if block["runs"]:
                    add_run(block["runs"], "\n", "")
                block["runs"].extend(copy_runs(r.runs))
            last = r
        self._emit(block)
        self.open = None
        self.fresh = False
        self.stats["listings_read_as_lines"] += 1
        return True

    def _index(self, rows: list[Row], left: float, right: float, pno: int) -> None:
        """The entries of an index page set in two columns. The layout model boxes them
        unevenly (an entry, or half a column), so they are read by lines: each line cut
        at the second column's edge, the left column first; a line set in from its
        column's edge is a sub-entry; a line after one with no page number yet goes on it."""
        mid = (left + right) / 2
        em = self.p["body_size"]
        starts: Counter = Counter()
        for r in rows:
            if r.x0 > mid - 2 * em:
                starts[round(r.x0)] += 1
            for a, b in zip(r.chars, r.chars[1:]):
                if b.x0 - a.x1 > 2 * em and b.x0 > mid - 2 * em and not a.c.isspace() or \
                        (a.c.isspace() and b.x0 - a.x0 > 2 * em and b.x0 > mid - 2 * em):
                    starts[round(b.x0)] += 1
        common = [x for x, n in starts.items() if n >= 3]
        edge_r = min(common or starts or [1e9])
        cols: tuple[list[Row], list[Row]] = ([], [])
        for r in rows:
            for k, chars in enumerate(([c for c in r.chars if c.x0 < edge_r - 1], [c for c in r.chars if c.x0 >= edge_r - 1])):
                while chars and chars[0].c.isspace():
                    chars = chars[1:]
                while chars and chars[-1].c.isspace():
                    chars = chars[:-1]
                if chars:
                    cols[k].append(r if len(chars) == len(r.chars) else Row(chars, r.dir, r.letterspaced, build_runs(chars)))
        for col in cols:
            edge = min((r.x0 for r in col), default=0)
            entry, start = self.ix_open  # the entry the column or the page before ended in may go on
            steps: list[float] = []  # how far in the column's lines start: 0, a sub-entry's, a turnover's
            for off in sorted(r.x0 - edge for r in col):
                if not steps or off - steps[-1] > 1.5:
                    steps.append(off)
            if len(steps) >= 3:  # once seen, the book's way holds for its other index pages
                self.ix_turnover = steps[2] - 0.75
            turnover = self.ix_turnover
            for r in sorted(col, key=lambda r: (r.y0, r.x0)):
                off = r.x0 - edge
                said = plain(entry["runs"]).rstrip() if entry is not None else ""
                if entry is not None and off > start + 0.25 * r.size and (
                        said.endswith((",", ";"))  # its page numbers are not all said yet
                        or ((turnover is None or off >= turnover) and not INDEX_LOCATOR_END.search(said))):
                    self.words.append(entry["runs"], r.runs, pno)  # the entry's own second line, set further in
                    continue
                start = off
                deep = off >= (turnover if turnover is not None else r.size)
                entry = {"t": "ix", "level": 0 if off <= 0.25 * r.size else 2 if deep else 1, "runs": []}
                self.words.append(entry["runs"], r.runs, pno)
                self._emit(entry)
                self.stats["index_entries"] += 1
            self.ix_open = (entry, start)
        self.open = None

    def _column(self, pno: int, rows: list[Row], zones: list[Zone]) -> tuple[float, float]:
        """Left and right edges of the page's text block: where its full lines start and end."""
        body = self.p["body_size"]
        long = [r for r in rows if abs(r.size - body) < 0.6 and r.x1 - r.x0 > 200]
        if not long:  # a page all in small type (a reading list): its own full lines
            long = [r for r in rows if r.size < body and r.x1 - r.x0 > 200]
        lefts, rights = list(self.p["left_margin"].values()), list(self.p["right_margin"].values())
        if not long:
            return min(lefts), max(rights)
        xs, xe = [round(r.x0) for r in long], [round(r.x1) for r in long]
        x0, x1 = max(set(xs), key=xs.count), max(set(xe), key=xe.count)
        return min(lefts, key=lambda v: abs(v - x0)), min(rights, key=lambda v: abs(v - x1))

    def _margin(self, rows: list[Row], left: float, right: float, zones: list[Zone]):
        """Takes out what is set in the margin: equation numbers (kept, for their equation)
        and notes (left out). Returns ([(y, number)], rows)."""
        numbers: list[tuple[float, str, float, float]] = []  # (y, number, x0, x1)
        out: list[Row] = []
        for r in rows:
            mid = (r.y0 + r.y1) / 2
            if (r.x1 < left - 4 or r.x0 > right + 4) and r.size <= self.p["body_size"] + 0.6:
                if EQ_NUMBER.match(r.text.strip()):
                    numbers.append((mid, r.text.strip(), r.x0, r.x1))
                    self.stats["margin_eq_numbers"] += 1
                else:
                    self.stats["margin_notes"] += 1
                continue
            m = MARGIN_NUMBER.match(r.text) if r.x0 < left - 8 else None
            if m:  # the number starts the line of its equation
                rest = r.chars[m.end():]
                while rest and rest[0].c.isspace():
                    rest = rest[1:]
                if rest and rest[0].x0 >= left - 2:
                    numbers.append((mid, m.group(1), r.x0, max(c.x1 for c in r.chars[:m.end()] if not c.c.isspace())))
                    self.stats["margin_eq_numbers"] += 1
                    r.chars = rest
                    r.runs = build_runs(rest)
            out.append(r)
        return numbers, out

    def _is_caption(self, r: Row) -> bool:
        """"Figure 2.1." / "Table 3:", or a bold label then a plain space ("**Table 3.1** The ...")."""
        if self.caption_re.match(r.text.strip()):
            return True
        head = next((x for x in r.runs if x["t"].strip()), None)
        return bool(head and "b" in head["s"] and CAPTION_LABEL.match(head["t"].strip()))

    def _listings(self, zones: list[Zone], frames: list[pymupdf.Rect], captions: list[Zone] = (),
                  rows: list[Row] = (), pno: int = 0) -> list[Zone]:
        """A drawn frame is one zone when its lines are formulas (an algorithm set line by
        line: cut by lines its rows would lose their numbers and their alignment), or when
        a numbered caption names it ("Table 3.1") and the model boxed nothing there."""
        out = list(zones)
        reach = 4 * self.p["line_pitch"] if captions else 0
        for fr in frames:
            inside = [z for z in out if z.rect in fr + (-3, -3, 3, 3)]
            math = [z for z in inside if z.kind == "formula"]
            held = any(z.kind in CONTAINERS and abs(z.rect & fr) > 0.5 * abs(fr) for z in out)
            named = not held and inside and any(
                min(c.x1, fr.x1) - max(c.x0, fr.x0) > 0 and (0 <= c.y0 - fr.y1 < reach or 0 <= fr.y0 - c.y1 < reach)
                for c in captions)
            prose = [z for z in inside if z.kind in ("text", "list_item") and sum(
                1 for r in rows if z.y0 - 2 <= (r.y0 + r.y1) / 2 <= z.y1 + 2 and r.x1 > z.x0 and r.x0 < z.x1) >= 2]
            if not named and not held and prose and len(math) <= 0.5 * len(inside):
                # a statement set in a frame, its formulas displayed: text in a box, not a listing
                self.boxes.append((fr + (-3, -3, 3, 3), f"{pno}-{len(self.boxes)}"))
                continue
            if named or (not held and len(math) >= 2 and len(math) >= 0.5 * len(inside)):
                out = [z for z in out if z not in inside]
                out.append(Zone("code", 1.0, fr.x0, fr.y0, fr.x1, fr.y1))
                self.stats["framed_listings"] += 1
        return sorted(out, key=lambda z: (z.y0, z.x0))

    @staticmethod
    def _zone_of(r: Row, zones: list[Zone]) -> Zone | None:
        rb = pymupdf.Rect(r.bbox)
        marks = [c for c in r.chars if not c.c.isspace()]
        if marks and all(Zoned._unmapped(c) for c in marks):
            rb += (0, rb.height - 2, 0, rb.height)  # a big delimiter hangs below the box the PDF gives it
        best, share = None, 0.0
        for z in zones:
            inter = rb & z.rect
            s = abs(inter) / max(abs(rb), 0.01) if not inter.is_empty else 0.0
            if s > share:
                best, share = z, s
        return best if share >= 0.5 else None

    def _whole_images(self, page: pymupdf.Page, zones: list[Zone], rows: list[Row]) -> None:
        """A picture is the whole image the PDF holds, not the part of it the layout model
        boxed: the model takes words drawn in the image for a heading or a formula and
        leaves them out (book F fig. 11.1 lost its lower strip, and with it its caption,
        left too far below). The box grows over the image where no text of the page lies."""
        body = unrotated_rect(page)
        for info in page.get_image_info():  # an image no box holds (its box lost to a surer one over its caption)
            img = pymupdf.Rect(info["bbox"]) & body
            if img.is_empty or not 0.05 * abs(body) < abs(img) < 0.8 * abs(body) \
                    or any(z.kind in CONTAINERS and abs(z.rect & img) > 0.1 * abs(img) for z in zones) \
                    or any(img.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for r in rows):
                continue
            zones.append(Zone("picture", 0.5, *img))
            self.stats["pictures_no_box_held"] += 1
        for z in zones:
            if z.kind != "picture":
                continue
            for info in page.get_image_info():
                img = pymupdf.Rect(info["bbox"]) & body
                part = img & z.rect
                if img.is_empty or part.is_empty or abs(part) < 0.5 * abs(z.rect) or abs(img) > 0.8 * abs(body):
                    continue
                grown = img | z.rect
                if any(grown.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
                       and not z.rect.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for r in rows):
                    continue
                if abs(grown) > 1.02 * abs(z.rect):
                    self.stats["pictures_grown_to_image"] += 1
                z.x0, z.y0, z.x1, z.y1 = grown.x0, grown.y0, grown.x1, grown.y1
        seen: list[pymupdf.Rect] = []
        for z in [z for z in zones if z.kind == "picture"]:
            if any(abs(z.rect & q) > 0.95 * max(abs(z.rect), abs(q)) for q in seen):
                zones.remove(z)  # two halves of one image, each grown to the whole of it
            else:
                seen.append(z.rect)
        pics = [z.rect for z in zones if z.kind == "picture"]
        for z in zones:  # what the model boxed inside the image is part of the picture
            if z.kind not in CONTAINERS and z.kind != "caption" and any(
                    p.contains(pymupdf.Point((z.x0 + z.x1) / 2, (z.y0 + z.y1) / 2)) for p in pics) \
                    and not any(z.rect.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for r in rows):
                z.kind = "inside_picture"

    @staticmethod
    def _unmapped(c) -> bool:
        """A glyph the PDF gives no character for: a big operator or delimiter of a
        math extension font (a sum, a tall bracket)."""
        return c.c == "\ufffd" or (not c.c.isspace() and bool(SYMBOL_FONT.search(c.font or "")) and "EX" in c.font.upper())

    @staticmethod
    def _stands(g, rows: list[Row]) -> bool:
        """An undecoded sign that stands on the line as its letters do ("Θ", an arrow), not
        a big one hung from above it: it shares its baseline with characters beside it."""
        return any(abs(c.base - g.base) < 0.8 and abs(c.x0 - g.x0) < 6 * g.size for r in rows for c in r.chars
                   if c is not g and not c.c.isspace() and not Zoned._unmapped(c) and c.size > 0.85 * g.size)

    def _undecoded(self, page: pymupdf.Page, pno: int, rows: list[Row]) -> list[Row]:
        """Big operators and delimiters inside a paragraph's line ("Σ_k x_k", "[0; z]")
        have no character to write: each, with what it encloses and its scripts, is drawn
        in the line as the page draws it. Such a glyph hangs below the box the PDF gives
        it, so it belongs to the line its lower edge reaches into."""
        glyphs = [c for r in rows for c in r.chars if self._unmapped(c)]
        if not glyphs or page.rotation:
            return rows
        em = self.p["body_size"]
        full = [r for r in rows if sum(1 for c in r.chars if not c.c.isspace() and not self._unmapped(c)
                                       and c.size >= 0.85 * em) >= 3]
        by_host: dict[int, list] = {}
        level = {id(g) for g in glyphs if self._stands(g, rows)}  # signs of the line's own size ("Θ")
        for g in glyphs:
            ink = (g.y0, g.y1) if id(g) in level else (g.y1 - 2, g.y1 + (g.y1 - g.y0))
            host = max(full, key=lambda r: min(r.y1, ink[1]) - max(r.y0, ink[0]), default=None)
            if host is None or min(host.y1, ink[1]) - max(host.y0, ink[0]) <= 0:
                continue
            by_host.setdefault(id(host), [host]).append(g)
        taken: set[int] = set()
        for host, *gs in by_host.values():
            gs.sort(key=lambda g: g.x0)
            own = [c for c in host.chars if not c.c.isspace() and not self._unmapped(c)]
            top, bottom = min(c.y0 for c in own), max(c.y1 for c in own)  # of the line's own type
            spans: list[list[float]] = []
            for g, before in zip(gs, [None] + gs):  # an opening and a closing bracket make one stretch
                near = 0.1 if id(g) in level or id(before) in level else 5
                if spans and g.x0 - spans[-1][1] < near * em:
                    spans[-1][1] = max(spans[-1][1], g.x1)
                else:
                    spans.append([g.x0, g.x1])
            line = [c for r in rows for c in r.chars
                    if not c.c.isspace() and (self._unmapped(c) or top - 1 <= (c.y0 + c.y1) / 2 <= bottom + 1
                                               or (c.size < 0.85 * em and top - 0.5 * em <= (c.y0 + c.y1) / 2 <= bottom + 0.3 * em))]
            line = [c for c in line if not self._unmapped(c) or any(c is g for g in gs)]
            marks: list[tuple[float, float, list]] = []
            for x0, x1 in spans:
                end, grew = x1, True
                while grew:  # the scripts set right after it (a sum's index, a bracket's power)
                    grew = False
                    for c in line:
                        if c.size < 0.85 * em and end - 0.5 < c.x0 < x1 + 0.35 * em and c.x1 > x1:
                            x1, grew = c.x1, True
                for g in gs:  # a sign set over a letter, or the bar of "↦" at its arrow: one sign with it
                    if id(g) in level and x0 <= g.x0 <= x1:
                        for c in own:
                            if abs(c.base - g.base) < 0.8 and g.x0 - 1 <= c.x0 < (
                                    g.x1 - 0.3 * (g.x1 - g.x0) if g.x1 - g.x0 > 0.5 else g.x0 + 0.35 * em):
                                x0, x1 = min(x0, c.x0), max(x1, c.x1)
                body = [c for c in line if x0 - 0.5 <= (c.x0 + c.x1) / 2 <= x1 + 0.5]
                marks.append((x0, x1, body))
                taken |= {id(c) for c in body}
            chars = [c for c in host.chars if id(c) not in taken]  # as they read: a ligature's "i" stands past the next letter
            runs: list[Run] = []
            at = 0
            for x0, x1, body in marks:
                k = at
                while k < len(chars) and chars[k].x0 < x0:
                    k += 1
                for x in build_runs(chars[at:k]):
                    add_run(runs, x["t"], x["s"])
                stands = any(id(c) in level for c in body)  # a letter of the line: spaced as the page has it
                if runs and not runs[-1]["t"].endswith(" ") and not (
                        stands and k and min((c.x0 for c in body if c.x1 - c.x0 > 0.5), default=x0) - chars[k - 1].x1 < 0.12 * em):
                    add_run(runs, " ", "")
                runs.append(self._math_image(pno, host, x0, x1, top, bottom, body, rows))
                while k < len(chars) and chars[k].c.isspace():
                    k += 1
                if not stands or k == len(chars) or chars[k].x0 - x1 > 0.12 * em:
                    add_run(runs, " ", "")
                at = k
            for x in build_runs(chars[at:]):
                add_run(runs, x["t"], x["s"])
            # the line keeps its place on the page: a sum that opens it is its left edge
            at, order = 0.0, {}
            for c in chars:
                at = order[id(c)] = max(at, c.x0)
            host.chars = sorted(chars + [c for _, _, body in marks for c in body
                                         if top - 1 <= (c.y0 + c.y1) / 2 <= bottom + 1 or self._unmapped(c)],
                                key=lambda c: order.get(id(c), c.x0))
            host.runs = (host.runs[:1] if id(host) in self.marked else []) + runs
            self.stats["math_images"] += len(marks)
        out = []
        for r in rows:
            if id(r) in {id(h[0]) for h in by_host.values()}:
                out.append(r)
                continue
            left = [c for c in r.chars if id(c) not in taken]
            if any(not c.c.isspace() for c in left):
                out.append(r if len(left) == len(r.chars) else Row(left, r.dir, r.letterspaced, build_runs(left)))
        return out

    @staticmethod
    def _reading(chars: list) -> list:
        """A formula's characters as they read, for its name in words: line by line when
        it runs over several, each from left to right with its scripts."""
        text = [c for c in chars if c.base and c.size >= 0.9 * max(x.size for x in chars) and c.c.isalnum()]
        lines: list[float] = []
        for b in sorted(c.base for c in text):
            if not lines or b - lines[-1] > 0.9 * max(c.size for c in text):
                lines.append(b)
        return sorted(chars, key=lambda c: (min(range(len(lines)), key=lambda k: abs(lines[k] - c.base), default=0), c.x0))

    def _math_image(self, pno: int, host: Row, x0: float, x1: float, top: float, bottom: float,
                    body: list, rows: list[Row], signs: list[pymupdf.Rect] = (), tight: bool = False) -> Run:
        em = self.p["body_size"]
        plain_chars = [c for c in body if not self._unmapped(c)]
        tall = plain_chars + [c for c in body if c.c == "\ufffd" and c.font.startswith(STACKED)]
        box = pymupdf.Rect(x0 - 0.5, min([top] + [c.y0 for c in tall]),
                           x1 + 0.5, max([bottom + 1.5] + [c.y1 for c in tall]))
        if tight:  # in a crowded table cell: from the ink's top to its foot, clear of the lines around
            box.y0, box.y1 = top - 0.5, bottom + 0.5
        name = f"p{pno:03d}-m{sum(1 for _ in self.img_dir.glob(f'p{pno:03d}-m*'))}.svg"
        mine = {id(c) for c in body}  # the lines above and below reach into the box: not drawn
        signs = list(signs) + [pymupdf.Rect(c.x0, c.y0, c.x1, c.y1) for c in body if self._unmapped(c)]
        drop = []
        for c in (c for r in rows for c in r.chars):
            if id(c) in mine or not c.base or c.c.isspace() or not box.intersects(pymupdf.Rect(c.x0, c.y0, c.x1, c.y1)):
                continue
            a, b = c.x0 + 0.3 * (c.x1 - c.x0), c.x1 - 0.3 * (c.x1 - c.x0)
            for spot in (pymupdf.Rect(a, c.base - 0.3 * c.size, b, c.base - 0.2 * c.size),
                         pymupdf.Rect(a, c.y0 + 0.5, b, c.y0 + 0.5 + 0.1 * c.size)):
                if not any(spot.intersects(s) for s in signs):  # what the PDF says is a big sign's box
                    drop.append(spot)  # lies over the line above it: the sign would go with that line
                    break
        (self.img_dir / name).write_text(vector_snippet(self.doc, pno, box + (-em, -em, em, em), box, drop))
        base = max((c.base for c in host.chars if c.base), default=box.y1)
        alt = " ".join("".join(c.font[len(STACKED):] if c.c == "\ufffd" and c.font.startswith(STACKED) else " " if self._unmapped(c) else c.c
                               for c in self._reading(body)).split())
        return {"t": alt, "s": "math", "src": f"images/{name}",
                "h": round(box.height / em, 2), "va": round(-(box.y1 - base) / em, 2)}

    @staticmethod
    def _split_rows(rows: list[Row], zones: list[Zone]) -> list[Row]:
        """A line that two blocks of text set side by side share (the two columns of an
        index read as one line across the page) is cut into the part of each block."""
        out: list[Row] = []
        for r in rows:
            mid = (r.y0 + r.y1) / 2
            beside = sorted((z for z in zones if z.kind in TEXT_KINDS + ("picture", "table", "code")
                             and z.y0 - 1 <= mid <= z.y1 + 1 and min(r.x1, z.x1) - max(r.x0, z.x0) > 2), key=lambda z: z.x0)
            if not all(z.kind in TEXT_KINDS for z in beside):  # a caption set beside its figure shares
                beside = beside if any(z.kind == "caption" for z in beside) else []  # a line with the labels
            ink = [c for c in r.chars if not c.c.isspace()]  # boxes that part a line at a plain word space are wrong
            if len(beside) < 2 or any(a.x1 > b.x0 + 2 for a, b in zip(beside, beside[1:])) \
                    or (all(z.kind in ("text", "list_item") for z in beside) and max(
                        (b.x0 - a.x1 for a, b in zip(ink, ink[1:])), default=0) < 0.6 * r.size):
                out.append(r)
                continue
            parts: list[list] = [[] for _ in beside]
            for c in r.chars:
                cx = (c.x0 + c.x1) / 2
                k = min(range(len(beside)), key=lambda i: 0 if beside[i].x0 - 1 <= cx <= beside[i].x1 + 1
                        else min(abs(cx - beside[i].x0), abs(cx - beside[i].x1)))
                parts[k].append(c)
            for chars in parts:
                while chars and chars[0].c.isspace():
                    chars = chars[1:]
                while chars and chars[-1].c.isspace():
                    chars = chars[:-1]
                if chars:
                    out.append(Row(chars, r.dir, r.letterspaced, build_runs(chars)))
        return out

    def _formula_beside(self, r: Row, zones: list[Zone]) -> Zone | None:
        if re.search(r"[^\W\d_]{3}", r.text):
            return None  # words: text, not a piece of a formula
        reach = 0.3 * self.p["line_pitch"]
        return next((z for z in zones if z.kind == "formula" and r.y1 > z.y0 - reach and r.y0 < z.y1 + reach
                     and min(r.x1, z.x1) - max(r.x0, z.x0) > 0), None)

    def _group(self, rows: list[Row]) -> list[list[Row]]:
        groups: list[list[Row]] = []
        for r in sorted(rows, key=lambda r: (r.y0, r.x0)):
            if groups and r.y0 - groups[-1][-1].y1 < 0.8 * self.p["line_pitch"]:
                groups[-1].append(r)
            else:
                groups.append([r])
        return groups

    @staticmethod
    def _ordered(zones: list[Zone], left: float, right: float) -> list[Zone]:
        """Reading order: down the page; where the page runs in two columns (an index),
        the left column of a stretch before its right column."""
        mid = (left + right) / 2
        side = lambda z: "l" if z.x1 < mid + 8 else "r" if z.x0 > mid - 8 else "f"  # noqa: E731
        zs = sorted(zones, key=lambda z: (z.y0, z.x0))
        if sum(side(z) == "l" for z in zs) < 3 or sum(side(z) == "r" for z in zs) < 3:
            return zs
        out: list[Zone] = []
        band: list[Zone] = []
        for z in zs:
            if side(z) == "f":
                out += [b for b in band if side(b) == "l"] + [b for b in band if side(b) == "r"] + [z]
                band = []
            else:
                band.append(z)
        return out + [b for b in band if side(b) == "l"] + [b for b in band if side(b) == "r"]

    # ------------------------------------------------------------------ text
    def _text(self, z: Zone, rows: list[Row], pno: int, left: float, right: float, inline_pb: str | None) -> None:
        indent = self.p["para_indent"]
        kind = z.kind
        title = self.sections[-1].title.strip()
        if INDEX_TITLE.match(title):  # index entries: read by lines at the end of the page
            self.index_rows += rows
            return
        cuts = [k for k, r in enumerate(rows) if k and id(r) in self.marked]
        if cuts:  # each marked line opens an example of its own
            for a, b in zip([0] + cuts, cuts + [len(rows)]):
                part = rows[a:b]
                self._text(Zone(kind, z.score, min(r.x0 for r in part), part[0].y0, max(r.x1 for r in part), part[-1].y1),
                           part, pno, left, right, inline_pb)
            return
        body = self.p["body_size"]
        last = rows[-1]
        if kind == "text" and len(rows) > 1 and not self.box and last.x0 > left + 3 * indent and rows[-2].x1 > right - 2 \
                and abs((last.x0 - left) - (right - last.x1)) < 3 and abs(last.size - body) < 0.6:
            for part in (rows[:-1], rows[-1:]):  # a line set in the middle under the text (an address), boxed with it
                self._text(Zone(kind, z.score, min(r.x0 for r in part), part[0].y0, max(r.x1 for r in part), part[-1].y1),
                           part, pno, left, right, inline_pb)
                inline_pb = None
            return
        said = [x for x in self.sections[-1].blocks if x["t"] != "pb"]
        more = kind == "text" and bool(said) and said[-1].get("cls") in ("item", "item-more") \
            and self.item_x > left + 0.5 * indent and all(r.x0 >= self.item_x - 1 for r in rows)
        signs = not more and bool(said) and said[-1].get("cls") == "quote" and (rows[0].x0 > self.quote_x0 + 4 * indent or (
            rows[0].x0 > self.quote_x0 + 2 * indent and all(abs(r.x1 - self.quote_x1) < 2 for r in rows)))
        opening = all(r.size < body - 0.6 for r in rows) and rows[0].x0 > left + indent \
            and all(x["t"] == "h1" or x.get("cls") in ("quote", "attrib") for x in said)
        inset = len(rows) > 1 and not self.box and all(r.x0 > left + 0.8 * indent for r in rows) \
            and max(r.x1 for r in rows) < right - 0.8 * indent  # set in from both margins, whatever its type
        follows = bool(said) and said[-1].get("cls") == "quote" and not self.box and not signs \
            and abs(rows[0].x0 - self.quote_x0) < 2 and max(r.x1 for r in rows) <= max(self.quote_x1 + 2, right - 0.8 * indent)
        if kind == "text" and said and said[-1].get("cls") == "attrib" and not self.fresh and rows[0].x0 > self.quote_x0 + 2 * indent \
                and rows[0].y0 - self.attrib_y1 < 0.4 * self.p["line_pitch"] \
                and all(abs(r.x1 - self.quote_x1) < 3 for r in rows):
            for r in rows:  # the work, boxed apart from its author's name
                self._credit(said[-1]["runs"], r, pno)
                self.attrib_y1 = r.y1
            return
        marked = bool(BULLET.match(rows[0].text) or ITEM_MARK.match(rows[0].text))
        example = kind == "list_item" and not marked and not self.box and rows[0].x0 > left + indent \
            and all(r.x0 >= rows[0].x0 - 1 for r in rows) and not BIBLIO_TITLE.match(title) \
            and not (bool(said) and said[-1].get("cls") in ("item", "item-more")) \
            and not (self.fresh and self.open is not None and rows[0].text.lstrip()[:1].islower())  # a line to be looked at
        if id(rows[0]) in self.marked and kind in ("text", "list_item") and not marked:
            example, more = True, False
        if example:
            signs = False
        hung = [r for r in rows[1:] if r.x0 > rows[0].x0 + 3]
        hanging = kind == "text" and not self.box and not BIBLIO_TITLE.match(title) and abs(rows[0].x0 - left) < 2 \
            and len(hung) > (len(rows) - len(hung)) * (1 if len(rows) > 2 else 0.5) \
            and all(abs(r.x0 - hung[0].x0) < 1.5 and r.x0 < left + 3 * indent for r in hung) \
            and not END_MARK.search(rows[0].text.rstrip())  # each entry's first line stands out from the rest
        if hanging:
            kind = "list_item"
        if kind in ("text", "list_item") and said and not more and (example or (kind == "text" and (
                signs or opening or inset or follows))):
            # words quoted: those a chapter opens with, set small, or a passage set in from both
            # margins; and under them, far to the right, whose words they are
            if signs:
                whose = rows  # boxed apart from the quotation it signs
            else:
                whose = [r for r in rows[1:] if r.x0 > rows[0].x0 + 4 * indent]
                self.quote_x0, self.quote_x1 = rows[0].x0, max(r.x1 for r in rows)
            for cls, part in (("quote", [r for r in rows if r not in whose]), ("attrib", whose)):
                full, self.quote_full = self.quote_full, bool(part) and cls == "quote" \
                    and part[-1].x1 > max(r.x1 for r in part) - 2 * indent and len(part) > 1
                if part and cls == "quote" and self.fresh and said[-1].get("cls") == "quote" \
                        and (full or part[0].text.lstrip()[:1].islower()
                             or not END_MARK.search(plain(said[-1]["runs"]).rstrip())):
                    if inline_pb and self.pb == inline_pb:  # the page turned inside the passage quoted
                        said[-1]["runs"].append({"t": "", "s": "pb", "n": inline_pb})
                        self.pb = None
                    for r in part:
                        self.words.append(said[-1]["runs"], r.runs, pno)
                    self.fresh = False
                    continue
                if part:
                    block = {"t": "p", "cls": cls, "runs": []}
                    self.attrib_y1 = part[-1].y1
                    lines = cls == "quote" and (self._verse(part) or self._line_by_line(part, left, right))
                    for k, r in enumerate(part):
                        if k and lines:
                            add_run(block["runs"], "\n", "")
                            line: list[Run] = []
                            self.words.append(line, r.runs, pno)  # (a note's mark on it is one)
                            block["runs"].extend(line)
                        elif k and cls == "attrib":
                            self._credit(block["runs"], r, pno)
                        else:
                            self.words.append(block["runs"], r.runs, pno)
                    if lines:
                        block["set_lines"] = True
                    self._emit(block)
            self.open = None
            self.fresh = False
            self.stats["epigraphs"] += 1
            return
        if kind == "text" and all(abs(r.x1 - right) < 2 and r.x0 > left + 0.4 * (right - left) for r in rows) \
                and not END_MARK.search(rows[-1].text.rstrip()) \
                and not any(MATH_FONT.search(c.font or "") for r in rows for c in r.chars):
            again = bool(said) and said[-1].get("cls") == "signature" and not self.fresh
            runs: list[Run] = said[-1]["runs"] if again else []  # lines set flush right under a preface: who signs it
            for r in rows:
                if runs:
                    add_run(runs, "\n", "")
                runs.extend(copy_runs(r.runs))
            if not again:
                self._emit({"t": "p", "cls": "signature", "runs": runs})
            self.open = None
            return
        if kind == "text" and len(rows) >= 2 and not more and not self.box and abs(rows[0].size - body) < 0.6 \
                and all(r.x1 < right - 2 * indent and r.text.strip()[:1].isupper() and r.text.rstrip()[-1:].isalnum()
                        for r in rows) and all(abs(r.x0 - rows[0].x0) < 2 for r in rows) \
                and not BIBLIO_TITLE.match(title):
            # lines set one under another, none filling the measure: who signs, and from where
            runs: list[Run] = []
            if said and said[-1].get("_soft") == pno:
                name = self.sections[-1].blocks.pop()
                runs = [{"t": x["t"], "s": x["s"] or "b"} for x in name["runs"]]
                self.stats["headings"] -= 1
            for r in rows:
                if runs:
                    add_run(runs, "\n", "")
                runs.extend(copy_runs(r.runs))
            self._emit({"t": "p", "cls": "noindent", "runs": runs})
            self.open = None
            self.fresh = False
            self.stats["address_lines"] += 1
            return
        if kind == "text" and len(rows) == 1 and not more and not self.box and rows[0].x0 > left + 3 * indent \
                and abs((rows[0].x0 - left) - (right - rows[0].x1)) < 3 and not END_MARK.search(rows[0].text.rstrip()) \
                and abs(rows[0].size - body) < 0.6:
            block = {"t": "p", "cls": "eq", "runs": []}  # a line set in the middle of the measure (a dedication's names)
            self.words.append(block["runs"], rows[0].runs, pno)
            self._emit(block)
            self.open = None
            self.fresh = False
            return
        if kind == "caption":
            kind = "text"
            cls = "small"
        elif BIBLIO_TITLE.match(title):
            cls = "biblio"
            last = self.sections[-1].blocks[-1] if self.sections[-1].blocks else None
            if last is not None and last.get("cls") == "biblio" and rows[0].x0 > left + 0.5 * indent \
                    and rows[0].y0 < self.p["header_ymax"] + 3 * self.p["line_pitch"]:
                for r in rows:  # an entry that the page break cut: its hanging lines go on
                    self.words.append(last["runs"], r.runs, pno)
                return
        elif kind == "list_item":
            cls = "item"
        elif more:
            cls = "item-more"  # another paragraph of the item above, set in as far as its words
        elif abs(rows[0].size - self.p["body_size"]) > 0.6 and rows[0].size < self.p["body_size"]:
            cls = "small"
        else:
            cls = ""
        # an entry of a reading list, in small type: its first line stands out, or it has only one
        self.entry = "" if z.kind == "caption" or marked or self.box or not all(r.size < body - 0.6 for r in rows) \
            or not -2 < rows[0].x0 - left < 3 * indent else "hangs" if cls == "item" and hung else "line"
        if self.entry == "hangs":
            self.hangs.update(round((r.x0 - left) / 2) for r in hung)
        hang = 2 * self.hangs.most_common(1)[0][0] if self.entry and self.hangs else None
        size = max(r.size for r in rows)
        zone_left = min((r.x0 for r in rows if r.size >= 0.85 * size), default=rows[0].x0)
        for k, r in enumerate(rows):
            indented = r.x0 > max(zone_left, left) + 0.5 * indent if k else r.x0 > left + 0.5 * indent
            if k == 0 and len(rows) > 1 and r.x0 <= min(x.x0 for x in rows[1:]) + 1:
                indented = False  # a block set in as a whole (a problem's statement): no first-line indent
            if k == 0 and self.box:
                indented = False  # text in a frame stands in from the margin as a whole
            script = r.size < 0.85 * size  # a row of sub- or superscripts set off its line
            if script:
                self.stats["script_rows_in_text"] += 1
            starts = (k > 0 and cls == "" and not script and rows[k - 1].size >= 0.85 * size
                      and r.x0 > zone_left + 0.5 * indent)  # a first-line indent
            mark = cls == "item" and r.x0 <= zone_left + 1 and bool(hanging or BULLET.match(r.text) or ITEM_MARK.match(r.text))
            if k > 0 and mark and (hanging or BULLET.match(r.text) or any(x.x0 > zone_left + 3 for x in rows)):
                self._start(r, "item", pno)  # the model boxed two items as one
                self.open_full = r.x1 > right - 2 * indent
                continue
            if k > 0 and hang and cls == "item" and r.x0 - left < hang - 3:
                self._start(r, "item", pno)  # an entry whose author is given by a dash, set in less than hanging lines
                self.open_full = r.x1 > right - 2 * indent
                continue
            if 0 < k < len(rows) - 1 and cls == "item" and not mark and ITEM_MARK.match(rows[0].text) \
                    and r.x0 > zone_left + 3 and abs(rows[k + 1].x0 - r.x0) < 1 and r.text.lstrip()[:1].isupper() \
                    and END_MARK.search(rows[k - 1].text.rstrip()) and self._fits(rows[k - 1], r, right):
                self._start(r, "item-more", pno)  # a line set short, then more hanging lines: the item's next paragraph
                self.open_full = r.x1 > right - 2 * indent
                continue
            if cls == "item" and not mark and k > 0:
                self.item_x = r.x0  # where the item's words hang
            elif cls == "item" and mark and len(rows) == 1:
                gap = next((b.x0 for a, b in zip(r.chars, r.chars[1:]) if a.c.isspace() and not b.c.isspace()), r.x0 + indent)
                self.item_x = gap
            if k == 0:
                goes_on = (self.open is not None and cls == "" and self.open.get("cls", "") in ("", "noindent")
                           and not indented and r.x0 < left + 2 * indent
                           and (self.open_full or not END_MARK.search(plain(self.open["runs"]).rstrip())))
                if cls == "" and self.open is not None and self.open.get("cls") == "item" and self.fresh and not indented \
                        and r.text.lstrip()[:1].islower() and not END_MARK.search(plain(self.open["runs"]).rstrip()):
                    goes_on = True  # the item's sentence ends over the page, where the model saw plain text
                if cls == "item-more" and self.open is not None and self.open.get("cls") in ("item", "item-more") \
                        and self.fresh and not END_MARK.search(plain(self.open["runs"]).rstrip()):
                    goes_on = True  # the item's paragraph the page break cut
                if cls == "item" and self.open is not None and self.open.get("cls") == "item" and self.fresh \
                        and not ITEM_MARK.match(r.text) and not BULLET.match(r.text) and not END_MARK.search(plain(self.open["runs"]).rstrip()):
                    goes_on = True  # a list item the page break cut
                if cls == "item" and self.open is not None and self.fresh and not marked and r.text.lstrip()[:1].islower() \
                        and self.open.get("cls", "") in ("", "noindent") and not END_MARK.search(plain(self.open["runs"]).rstrip()):
                    goes_on = True  # the hanging lines of an entry the page break cut
                if cls in ("", "item-more") and self.open is not None and self.fresh and self.open_full \
                        and self.open.get("cls", "") in ("", "noindent", "item", "item-more") and r.text.lstrip()[:1].islower() \
                        and not END_MARK.search(plain(self.open["runs"]).rstrip()):
                    goes_on = True  # a sentence the page break cut, in a paragraph set in as a whole
                if goes_on and hang and self.open is not None and self.open.get("_entry") and r.x0 - left < hang - 3:
                    goes_on = False  # the page turned between two entries
                if goes_on:
                    if inline_pb and self.pb == inline_pb:  # the page turns inside the paragraph
                        self.open["runs"].append({"t": "", "s": "pb", "n": inline_pb})
                        self.pb = None
                    self._line(self.open["runs"], r, pno, after_pb=bool(inline_pb))
                    self.stats["paragraphs_joined"] += 1
                else:
                    self._start(r, cls or ("" if indented or self._after_heading() else "noindent"), pno)
                self.after_display = False
            elif starts:
                self._start(r, "", pno)
            elif cls == "small" and z.kind == "text" and self._fits(rows[k - 1], r, right) \
                    and all(abs(x.x0 - rows[0].x0) < 1 for x in rows):
                self._start(r, "small", pno)  # a list of short lines in small type, each an entry of its own
            else:
                self._line(self.open["runs"], r, pno)
            self.open_full = r.x1 > right - 2 * indent
            self.fresh = False
        if cls and cls not in ("item", "item-more"):  # a caption ends where its zone ends; an item may go on over the page
            self.open = None

    @staticmethod
    def _fits(a: Row, b: Row, edge: float) -> bool:
        """The first word of line b had room at the end of line a: the break is the author's."""
        word = [c for c in b.chars if not c.c.isspace()][:1]
        for c in b.chars[b.chars.index(word[0]) + 1:] if word else ():
            if c.c.isspace():
                break
            word.append(c)
        return bool(word) and a.x1 + 0.3 * a.size + (word[-1].x1 - word[0].x0) < edge - 0.5 * a.size

    def _verse(self, rows: list[Row]) -> bool:
        """Lines that end where their author ends them: each had room, in the passage's own width, for more."""
        edge = max(r.x1 for r in rows) + rows[0].size
        return len(rows) > 1 and all(r.text.lstrip()[:1].isupper() for r in rows) \
            and all(self._fits(a, b, edge) for a, b in zip(rows, rows[1:]))

    def _line_by_line(self, rows: list[Row], left: float, right: float) -> bool:
        """A template, one phrase to a line ("Compare this / with that / ..."): every line
        had room for more in the column, and half of them even in the passage's own width."""
        widest = max(r.x1 for r in rows)
        pairs = list(zip(rows, rows[1:]))
        return len(rows) > 2 and all(self._fits(a, b, right - max(0, rows[0].x0 - left)) for a, b in pairs) \
            and 2 * sum(self._fits(a, b, widest) for a, b in pairs) >= len(pairs)

    def _credit(self, runs: list[Run], r: Row, pno: int) -> None:
        """The next line of an attribution: the work under its author's name is a line of its
        own; one that runs on ("A Letter on the / Art of Walking") is joined."""
        if boundaries.line_break(plain(runs), r.text):
            self.words.append(runs, r.runs, pno)
        else:
            line: list[Run] = []
            self.words.append(line, r.runs, pno)
            add_run(runs, "\n", "")
            runs.extend(line)

    def _follows(self, pno: int) -> bool:
        """Whether the page comes right after the one before it in the book (an excerpt skips pages)."""
        pages = self.p.get("excerpt_of", {}).get("pages")
        return not pages or pno == 0 or pages[pno] - pages[pno - 1] == 1

    def _after_heading(self) -> bool:
        blocks = [b for b in self.sections[-1].blocks if b["t"] != "pb"]
        return not blocks or blocks[-1]["t"].startswith("h")

    def _start(self, r: Row, cls: str, pno: int) -> None:
        block = {"t": "p", "runs": []}
        if cls and not (cls == "noindent" and self._after_heading()):
            block["cls"] = cls
        if cls == "item":
            block["_x0"] = r.x0 - self.column_left
        if cls in ("item", "small"):
            block["_entry"], block["_in"] = self.entry, r.x0 - self.column_left
        self.words.append(block["runs"], r.runs, pno)
        self._emit(block)
        self.open = block

    def _line(self, runs: list[Run], r: Row, pno: int, after_pb: bool = False) -> None:
        if after_pb and runs and runs[-1]["s"] == "pb":  # join the word across the page mark
            mark = runs.pop()
            before = len(plain(runs))
            self.words.append(runs, r.runs, pno)
            full = plain(runs)
            pos = min(before, len(full))
            while 0 < pos < len(full) and full[pos - 1].isalpha() and full[pos].isalpha():
                pos += 1
            self._insert(runs, pos, mark)
            return
        self.words.append(runs, r.runs, pno)

    @staticmethod
    def _insert(runs: list[Run], pos: int, mark: Run) -> None:
        at = 0
        for k, run in enumerate(runs):
            n = len(run["t"])
            if run["s"] not in ("ref", "math") and at <= pos <= at + n:
                head, tail = run["t"][:pos - at], run["t"][pos - at:]
                runs[k:k + 1] = [x for x in ({"t": head, "s": run["s"]}, mark, {"t": tail, "s": run["s"]})
                                 if x is mark or x["t"]]
                return
            at += n
        runs.append(mark)

    def _small_cap_heads(self, rows: list[Row], left: float, right: float) -> list[list[Row]]:
        """Section heads set in small capitals of the text's own size, in the middle of the
        measure: the model takes them for a line of text or a formula."""
        groups: list[list[Row]] = []
        for r in sorted(rows, key=lambda r: r.y0):
            if r.style_share("sc") <= 0.7 or abs((r.x0 + r.x1) / 2 - (left + right) / 2) > 0.05 * (right - left) \
                    or r.x0 <= left + 2 * self.p["para_indent"] or r.size < 0.85 * self.p["body_size"] \
                    or r.y1 <= self.p["header_ymax"] or r.y0 >= self.p["body_bottom"] or r.text.strip().isdigit() \
                    or r.size >= self.p.get("heading_min_size", 1e9) \
                    or any(x is not r and abs(x.y0 - r.y0) < 3 for x in rows):
                continue
            if groups and r.y0 - groups[-1][-1].y1 < 0.5 * self.p["line_pitch"] and abs(r.size - groups[-1][-1].size) < 0.3:
                groups[-1].append(r)
            else:
                groups.append([r])
        return groups

    def _heading(self, z: Zone, rows: list[Row], pno: int) -> None:
        number_size = self.p.get("chapter_number_min_size", 1e9)
        numbers = [r for r in rows if r.size >= number_size and r.text.strip().isdigit()]
        if numbers:  # the chapter's number, set large beside or above its title
            self.label = numbers[0].text.strip()
            rows = [r for r in rows if r not in numbers]
            if not rows:
                return
        r = max(rows, key=lambda x: x.size)
        text = " ".join(x.text.strip() for x in rows)
        if not any(c.isalpha() for c in text) and id(z) not in self.cap_heads:  # ("1740–1918" heads a part of a list)
            return
        level = self.head_levels.get((r.font, round(r.size, 1))) or (2 if id(z) in self.cap_heads else None)
        big = r.size >= self.p.get("heading_min_size", 1e9)
        if level is None and not big and r.size < self.p["body_size"] + 0.6 and (text.rstrip()[-1:] in (",", ";") or (
                r.style_share("b") < 0.5 and r.style_share("i") < 0.5)):
            self._text(Zone("text", z.score, z.x0, z.y0, z.x1, z.y1), rows, pno, z.x0, z.x1, None)
            return  # body type, not set apart: a line of text the model took for a heading
        runs: list[Run] = []
        for x in rows:
            self.words.append(runs, x.runs, pno)
        self.open = None
        self.stats["headings"] += 1
        if level is not None or not big:  # a section head the book's analysis knows, however large its type
            block = {"t": f"h{level or 3}", "runs": runs}
            if level is None and r.size < self.p["body_size"] + 0.6:
                block["_soft"] = pno  # in body type: a name over the lines that sign a foreword reads as one too
            self._emit(block)
            return
        sec = self.sections[-1]
        content = [b for b in sec.blocks if b["t"] != "pb"]
        if len(content) == 1 and content[0]["t"] == "h1" and content[0].get("_page") == pno:
            self.words.append(content[0]["runs"], runs, pno)  # a part's number over its name: one title in two lines
            sec.title = " ".join(plain(content[0]["runs"]).split())
            return
        sec = Section(f"s{len(self.sections):02d}", title=" ".join(text.split()), label=self.label)
        if self.pb:  # the page number belongs with the chapter it opens
            sec.blocks.append({"t": "pb", "n": self.pb})
            self.pb = None
        self.sections.append(sec)
        self._emit({"t": "h1", "runs": runs, "label": self.label, "_page": pno})
        self.label = ""

    def _footnote(self, rows: list[Row], pno: int) -> None:
        marker = self.p.get("note_marker_max_size") or 0
        if self.note is None:
            self.note, self.note_cut = self.note_cut, None
        for r in rows:
            m = re.match(r"\s*(\d+)\s*", r.text)
            if m and r.chars[0].c.isdigit() and r.chars[0].size <= marker + 0.2:
                runs: list[Run] = []
                pos = 0
                for run in r.runs:
                    t = run["t"]
                    if pos + len(t) > m.end():
                        add_run(runs, t[max(0, m.end() - pos):], run["s"])
                    pos += len(t)
                self.note = {"n": m.group(1), "runs": runs}
                self.note_x0 = r.x0
                self.sections[-1].notes.append(self.note)
                self.stats["notes"] += 1
            elif self.note is not None:
                if r is rows[0] and self.note["runs"] and r.x0 > min([x.x0 for x in rows] + [self.note_x0]) + 3 \
                        and END_MARK.search(plain(self.note["runs"]).rstrip()):
                    add_run(self.note["runs"], "\n", "")  # the note's next paragraph
                    self.note["runs"].extend(copy_runs(r.runs))
                    continue
                self.words.append(self.note["runs"], r.runs, pno)
            else:  # a note with no number: a line of small text
                self._emit({"t": "p", "cls": "small", "runs": copy_runs(r.runs)})

    # ------------------------------------------------------------------ zones kept whole
    def _sayable(self, page: pymupdf.Page, pno: int, r: Row) -> bool:
        """An equation that text can say: one line, every glyph a character, nothing
        stacked over a bar (a fraction) and no script rows of its own."""
        if any(self._unmapped(c) or (c.font or "").upper().startswith("MTEX") or (
                c.font in self.raw_math and (SYMBOL_FONT.search(c.font) or not (c.c.isascii() and c.c.isalnum()))
                and not c.c.isspace()) for c in r.chars):
            return False
        if pno not in self._bars:
            self._bars = {pno: [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
                                if d["rect"].height < 1.5 and d["rect"].width > 2]}
        pitch = self.p["line_pitch"]
        box = pymupdf.Rect(r.x0, r.y0 - 0.4 * pitch, r.x1, r.y1 + 0.4 * pitch)
        return not any(b.intersects(box) and b.x0 >= r.x0 - 2 and b.x1 <= r.x1 + 2 for b in self._bars[pno])

    def _mathy(self, r: Row) -> bool:
        return any(c.c == "\ufffd" or MATH_FONT.search(c.font) or c.font in self.raw_math for c in r.chars)

    def _clear_of(self, region: pymupdf.Rect, mine: list[Row], rows: list[Row]) -> pymupdf.Rect:
        """The region, stopped short of the lines of text above and below that are not its own."""
        own = {id(r) for r in mine}
        top, bottom = min(r.y0 for r in mine), max(r.y1 for r in mine)
        out = pymupdf.Rect(region)
        for r in rows:
            if id(r) in own or r.x1 < region.x0 or r.x0 > region.x1:
                continue
            mid = (r.y0 + r.y1) / 2
            if mid < top:
                base = max((c.base for c in r.chars if c.base), default=r.y1)
                out.y0 = max(out.y0, min(r.y1, base + 0.22 * r.size) + 0.3)
            elif mid > bottom:
                out.y1 = min(out.y1, r.y0 - 0.3)
        return out

    def _formula(self, page: pymupdf.Page, pno: int, z: Zone, mine: list[Row], rows: list[Row],
                 numbers: list[tuple[float, str, float, float]]) -> None:
        number = next((n for n in numbers if z.y0 - 3 <= n[0] <= z.y1 + 3), None)
        tag = number[1] if number else None
        text = " ".join(r.text.strip() for r in mine)
        was_open = self.open
        last = next((b for b in reversed(self.sections[-1].blocks) if b["t"] != "pb"), None)
        if last is not None and last.get("cls") == "quote" and len(mine) == 1 and abs(mine[0].x1 - self.quote_x1) < 3 \
                and mine[0].x0 > self.quote_x0 + 2 * self.p["para_indent"] and not self._mathy(mine[0]):
            block = {"t": "p", "cls": "attrib", "runs": []}  # whose words the quotation is, not a formula
            self.words.append(block["runs"], mine[0].runs, pno)
            self._emit(block)
            self.open = None
            return
        if self._steps(page, pno, mine):
            return
        if sum(id(r) in self.marked for r in mine) and any(self._unmapped(c) for r in mine for c in r.chars):
            shown = self._formula_lines(page, pno, mine, words=True)  # formulas shown as right or wrong: each with its mark
            if all(id(r) in self.marked for r in shown):
                for r in sorted(shown, key=lambda r: r.y0):
                    self._emit({"t": "p", "cls": "quote", "runs": copy_runs(r.runs)})
                self.open = None
                self.after_display = was_open is not None
                return
        lines = sorted(mine, key=lambda r: r.y0)
        if len(lines) > 1 and all(
                self._sayable(page, pno, r) and r.size >= 0.85 * self.p["body_size"] for r in lines) \
                and all(b.y0 >= a.y1 - 2 for a, b in zip(lines, lines[1:])):
            for k, r in enumerate(lines):  # a derivation line under line, each one text can say
                runs = copy_runs(r.runs)
                own = EQ_TAG.search(plain(runs))
                if own:  # "(3)" at the line's end is its number
                    cut = len(plain(runs)) - own.start()
                    while runs and cut:
                        n = min(cut, len(runs[-1]["t"]))
                        runs[-1]["t"], cut = runs[-1]["t"][:len(runs[-1]["t"]) - n], cut - n
                        if not runs[-1]["t"]:
                            runs.pop()
                block = {"t": "p", "cls": "eq", "runs": runs, "origin": "text"}
                if own or (tag and number and r.y0 - 3 <= number[0] <= r.y1 + 3) or (tag and k == len(lines) - 1 and not any(
                        x.y0 - 3 <= number[0] <= x.y1 + 3 for x in lines)):
                    block["tag"] = own.group().strip() if own else tag
                self._emit(block)
                self.stats["equations_as_text"] += 1
            self.open = None
            self.after_display = was_open is not None
            return
        if len(mine) == 1 and self._sayable(page, pno, mine[0]):
            block = {"t": "p", "cls": "eq", "runs": copy_runs(mine[0].runs), "origin": "text"}
            runs = block["runs"]
            m = EQ_TAG.search(runs[-1]["t"]) if runs else None
            if m and len(plain(runs)) > len(m.group(0)) + 2:  # "(3)" at the end of its line: the equation's number
                tag = tag or m.group(0).strip()
                runs[-1]["t"] = runs[-1]["t"][:m.start()].rstrip()
                if not runs[-1]["t"]:
                    runs.pop()
            self.stats["equations_as_text"] += 1
        else:
            region = z.rect
            for r in mine:
                for c in r.chars:  # a big delimiter hangs below the box the PDF gives it: its
                    if c.c.isspace():  # box would bring the line above into the drawing
                        continue
                    drop = c.y1 - c.y0 - 2 if self._unmapped(c) else 0
                    region |= pymupdf.Rect(c.x0, c.y0 + drop, c.x1, c.y1 + (drop + 2 if drop else 0))
            whole = self._over_fractions(page, region, mine)
            region = self._clear_of((region + (-2, -2, 2, 2)) & unrotated_rect(page), mine, rows)
            if whole.y1 > region.y1:  # down to the type of the next line at most
                own = {id(r) for r in mine}
                region.y1 = max(region.y1, min([whole.y1] + [c.y0 for r in rows if id(r) not in own for c in r.chars
                                                            if not c.c.isspace() and not self._unmapped(c) and c.y0 > region.y1 - 3
                                                            and c.x1 > region.x0 and c.x0 < region.x1]))
            if number:  # the number is written beside the image: it is not drawn in it a second time
                if number[3] <= min(r.x0 for r in mine):
                    region.x0 = max(region.x0, number[3] + 1)
                elif number[2] >= max(r.x1 for r in mine):
                    region.x1 = min(region.x1, number[2] - 1)
            name = f"p{pno:03d}-eq{sum(1 for _ in self.img_dir.glob(f'p{pno:03d}-eq*'))}"
            zoom = max(self.p["image_dpi"], 300) / 72
            if page.rotation == 0:
                m = self.p["body_size"]
                path = self.img_dir / f"{name}.svg"
                path.write_text(vector_snippet(self.doc, pno, region + (-m, -m, m, m), region))
            else:
                path = self.img_dir / f"{name}.png"
                render_unrotated(page, region, zoom, 0).save(path)
            block = {"t": "eq", "alt": " ".join(text.replace("\ufffd", " ").split()), "origin": "formula",
                     "img": {"src": f"images/{path.name}", "box": [round(v, 1) for v in region],
                             "w": round(region.width * zoom),
                             "h": round(region.height * zoom), "width_em": round(region.width / self.p["body_size"], 2)}}
            self.stats["equation_images"] += 1
        if tag:
            block["tag"] = tag
        self._emit(block)
        self.open = None  # the text after a display is a block of its own, set flush left
        self.after_display = was_open is not None

    def _reader(self, page: pymupdf.Page, pno: int) -> PageReader:
        """The reader of tables and of math fonts whose text the PDF scrambles, set on this page."""
        self.reader.at, self.reader.raw_math, self.reader.near = (page, pno), self.raw_math, self.page_lines
        return self.reader

    def _scrambled(self, page: pymupdf.Page, pno: int, rows: list[Row]) -> None:
        """Signs of a math font the PDF gives the wrong characters for ("D" for "="), or
        none at all: each stretch of them in a line of text is drawn as the page draws it."""
        if page.rotation:
            return
        for r in rows:
            unread = any("\ufffd" in x["t"] for x in r.runs if x["s"] != "math")
            mark = r.runs[:1] if id(r) in self.marked else []
            before = r.runs
            if any(c.font in self.raw_math and not c.c.isspace() and (unread or not self._unmapped(c))
                   and (SYMBOL_FONT.search(c.font) or not (c.c.isascii() and c.c.isalnum())) for c in r.chars):
                r.runs = self._reader(page, pno).math_runs(page, pno, r)
            elif unread:  # in a word too: a letter of a name the PDF gives no character for
                r.runs = self._reader(page, pno).glyph_runs(page, pno, r)
            if mark and r.runs is not before:
                r.runs = mark + r.runs

    def _over_fractions(self, page: pymupdf.Page, box: pymupdf.Rect, rows: list[Row]) -> pymupdf.Rect:
        """The box of a formula, grown to hold its small fractions whole: their characters
        were moved into the line ("(a)/(b)"), so their boxes no longer say where they stand."""
        if not any("/" in r.text for r in rows):
            return box
        reach, grown = 0.85 * self.p["body_size"], pymupdf.Rect(box)
        for d in page.get_drawings():
            bar = d["rect"]
            if bar.height < 1.5 and bar.width > 2 and box.x0 <= bar.x0 and bar.x1 <= box.x1 + 2 and box.y0 < bar.y0 < box.y1:
                grown.y0, grown.y1 = min(grown.y0, bar.y0 - reach), max(grown.y1, bar.y1 + reach)
        return grown

    def _formula_lines(self, page: pymupdf.Page, pno: int, rows: list[Row], words: bool = False) -> list[Row]:
        """List items or examples that are a formula and nothing else, with signs the PDF
        gives no character for (a sum, tall brackets): the PDF scatters their pieces over
        several lines, so each formula is drawn whole after its marker."""
        def opens(r: Row) -> bool:
            return id(r) in self.marked or bool(ITEM_MARK.match(r.text))

        heads = [r for r in rows if opens(r)]
        if page.rotation or not heads or not any(self._unmapped(c) for r in rows for c in r.chars):
            return rows

        def ink(c) -> tuple[float, float]:  # a big sign hangs below the box the PDF gives it
            hangs = self._unmapped(c) and not self._stands(c, rows)
            return (c.y1 - 2, c.y1 + (c.y1 - c.y0)) if hangs else (c.y0, c.y1)

        def middle(r: Row) -> float:
            spans = [ink(c) for c in r.chars if not c.c.isspace()]
            return (min(a for a, _ in spans) + max(b for _, b in spans)) / 2

        parts: dict[int, list[Row]] = {id(h): [h] for h in heads}
        for r in rows:
            if not opens(r):
                parts[id(min(heads, key=lambda h: abs((h.y0 + h.y1) / 2 - middle(r))))].append(r)
        gone: set[int] = set()
        for h in heads:
            mine = parts[id(h)]
            chars = [c for r in mine for c in r.chars if not c.c.isspace()]
            if not any(self._unmapped(c) for c in chars) or (
                    not words and any(re.search(r"[^\W\d_]{4}", r.text) for r in mine)):
                continue
            mark = None if id(h) in self.marked else ITEM_MARK.match(h.text)
            lead = h.chars[:mark.end()] if mark else []
            body = [c for c in chars if not any(c is x for x in lead)]
            if not body:
                continue
            box = self._over_fractions(page, pymupdf.Rect(
                min(c.x0 for c in body), min(ink(c)[0] for c in body),
                max(c.x1 for c in body), max(ink(c)[1] for c in body)), mine)
            image = self._math_image(pno, h, box.x0, box.x1, box.y0, box.y1, body, rows)
            h.runs = (h.runs[:1] if id(h) in self.marked else build_runs(lead)) + [image]
            self.stats["math_images"] += 1
            gone |= {id(r) for r in mine if r is not h}
        return [r for r in rows if id(r) not in gone]

    def _as_text(self, page: pymupdf.Page, pno: int, z: Zone, mine: list[Row], cap_rows: list[Row], width: float,
                 page_rows: list[Row] = ()) -> bool:
        """A table or a listing written as text, when its lines say all of it: a ruled
        table set in columns (PageReader does that part),
        or a few plain lines of figures. False: it stays a drawing of itself."""
        if not mine or page.rotation or any(pymupdf.Rect(i["bbox"]).intersects(z.rect) for i in page.get_image_info()):
            return False
        lines = sorted(mine, key=lambda r: (r.y0, r.x0))
        body = self.p["body_size"]
        if not cap_rows and len(lines) <= 4 and all(
                self._sayable(page, pno, r) and r.size >= 0.85 * body and not any(x["s"] in ("sup", "sub") for x in r.runs)
                and not re.search(r"[^\W\d_]|=", r.text) for r in lines) \
                and all(b.y0 >= a.y1 - 2 for a, b in zip(lines, lines[1:])):
            was_open = self.open
            for r in lines:  # figures listed over a line or two: "1, 2, 4, 8, ..."
                self._emit({"t": "p", "cls": "eq", "runs": copy_runs(r.runs), "origin": "text"})
                self.stats["equations_as_text"] += 1
            self.open = None
            self.after_display = was_open is not None
            return True
        if self._listing(page, pno, z, lines, cap_rows):
            return True
        if not cap_rows and (len(lines) > 1 or z.kind == "code") and all(self._sayable(page, pno, r) and (
                "=" in r.text and (z.kind == "table" or any(x["s"][:3] == "sub" for x in r.runs))
                or re.fullmatch(r"[a-z]{2,5}", r.text.strip())) for r in lines) \
                and all(b.y0 >= a.y1 - 2 for a, b in zip(lines, lines[1:])):
            self._formula(page, pno, z, mine, list(page_rows), [])  # equations under one another, their signs in line
            return True
        if z.kind != "table":
            return False  # a listing has lines, not columns
        if self._stacked_table(page, pno, z, lines, cap_rows):
            return True
        self._reader(page, pno)
        caption: list[Run] = []
        for r in sorted(cap_rows, key=lambda r: (r.y0, r.x0)):
            self.words.append(caption, r.runs, pno)
        table, rest = None, []
        try:  # a table ruled between its rows and set in columns
            found = self.reader.tables(page, lines, width)
            taken = {id(r) for d in found for r in d.rows}
            rest = [r for r in lines if id(r) not in taken]
            if len(found) == 1 and len(taken) >= 0.8 * len(lines) and not any(r.y0 > found[0].y0 for r in rest):
                table = found[0].block  # one table holding the zone's lines: nothing is lost
                caption = list(table.get("caption") or []) + caption
        except Exception:  # noqa: BLE001  (a table it cannot read stays a drawing)
            self.stats["tables_unread"] += 1
        if table is None:
            rest = []
            try:  # a table drawn as a grid of lines: the lines give its cells
                table = self.reader.grid_table(page, z.rect + (-2, -2, 2, 2), page_rows, set())
            except Exception:  # noqa: BLE001
                self.stats["tables_unread"] += 1
        if table is None:
            return False
        for r in rest:  # a line over the table that is none of its rows
            self._text(Zone("text", z.score, z.x0, z.y0, z.x1, z.y1), [r], pno, z.x0, z.x1, None)
        was_open = self.open
        table["caption"], table["origin"] = caption, "text"
        self._emit(table)
        self.open = was_open  # a table floats: the paragraph around it goes on
        self.stats["tables_as_text"] += 1
        return True

    def _whole_tables(self, page: pymupdf.Page, zones: list[Zone], rows: list[Row]) -> list[Zone]:
        """A table the model boxed only down to some line of it reaches to its bottom rule:
        the next one as long as the two over and under its headings."""
        if page.rotation:
            return zones
        bars = sorted((d["rect"] for d in page.get_drawings() if d["rect"].height < 1.5 and d["rect"].width > 100),
                      key=lambda q: q.y0)
        for z in [z for z in zones if z.kind == "table"]:
            mine = [q for q in bars if abs(q.x0 - z.x0) < 4 and abs(q.x1 - z.x1) < 4 and q.y0 > z.y0 - 6]
            if len(mine) < 3 or not mine[1].y0 < z.y1 < mine[2].y0 - 6:
                continue
            end = mine[2].y0
            between = [r for r in rows if z.y1 < (r.y0 + r.y1) / 2 < end]
            if not between or any(r.size > self.p["body_size"] - 0.4 or r.x0 < z.x0 - 3 or r.x1 > z.x1 + 3 for r in between) \
                    or any(o is not z and o.kind in ("caption", "table", "picture") and z.y1 - 2 < o.y0 < end for o in zones):
                continue
            z.y1 = end
            zones = [o for o in zones if o is z or not (z.y0 - 2 <= (o.y0 + o.y1) / 2 <= z.y1 and o.x0 > z.x0 - 4 and o.x1 < z.x1 + 4)]
            self.stats["tables_reached_down"] += 1
        return zones

    def _stacked_table(self, page: pymupdf.Page, pno: int, z: Zone, lines: list[Row], cap_rows: list[Row]) -> bool:
        """A ruled table with formulas of several levels in its cells (a fraction, a sum with
        its limits), or whose cells hang their second lines. The PDF gives the pieces of such
        a formula as lines of their own: each goes back to the line it stands on, and there
        the formula alone is drawn. A line set in under its cell's first goes on with it; one
        set at the cell's edge opens an entry of its own."""
        if not self.raw_math:
            return False
        wide = 0.9 * (max(r.x1 for r in lines) - min(r.x0 for r in lines))
        rules = sorted({round(d["rect"].y0, 0): d["rect"] for d in page.get_drawings() if d["rect"].height < 1.5
                        and d["rect"].width >= wide and z.y0 - 6 < d["rect"].y0 < z.y1 + 6}.values(), key=lambda q: q.y0)
        if len(rules) != 3:
            return False
        head = [r for r in lines if rules[0].y0 - 1 < (r.y0 + r.y1) / 2 < rules[1].y0]
        body = [r for r in lines if rules[1].y0 < (r.y0 + r.y1) / 2 and r.y0 < rules[2].y0]
        if not head or not body or len(head) + len(body) < len(lines):
            return False
        edges = sorted(a for a, _, _ in _cells(min(head, key=lambda r: r.y0), 0.45))
        if len(edges) < 2:
            return False
        col = lambda c: sum(c.x0 >= e - 2 for e in edges[1:])  # noqa: E731
        ink = lambda c: not c.c.isspace()  # noqa: E731

        def said(r: Row) -> bool:
            return bool(re.search(r"[^\W\d_]{4}", r.text))

        maths = lambda r: all(c.font in self.raw_math or c.style in ("i", "sup", "sub") for c in r.chars if ink(c))  # noqa: E731
        hosts = [r for r in body if col(r.chars[0]) == 0 or (said(r) and not (len(edges) > 2 and maths(r)))]

        def level(r: Row) -> list[tuple[float, float]]:  # a big sign hangs below the box the PDF gives it
            return [(c.y1 - 2, 2 * c.y1 - c.y0) if BIG_SIGNS.search(c.font) else (c.y0, c.y1) for c in r.chars if ink(c)]

        def shared(a: Row, b: Row) -> float:  # how much height two lines share; less than nothing: the gap between
            return max(min(q[1], p[1]) - max(q[0], p[0]) for p in level(a) for q in level(b))

        def crossed(r: Row, h: Row) -> bool:
            """The line has letters of its own right where the piece stands: the piece is over or under it."""
            bases = Counter(round(c.base, 1) for c in h.chars if ink(c) and col(c)) or Counter([0.0])
            base = bases.most_common(1)[0][0]
            return any(abs(c.base - base) < 1 and any(min(c.x1, p.x1) - max(c.x0, p.x0) > 0.3 for p in r.chars if ink(p))
                       for c in h.chars if ink(c))

        # a line of words of another column's cell on the same height is no line of its own either
        for r in sorted(hosts, key=lambda r: r.x0, reverse=True):
            if col(r.chars[0]) and any(h is not r and col(h.chars[0]) == 0 and max(map(col, h.chars)) != col(r.chars[0])
                                       and shared(r, h) > 0.4 * (r.y1 - r.y0) for h in hosts):
                hosts = [h for h in hosts if h is not r]
        if not hosts:
            return False
        group: dict[int, list[Row]] = {id(h): [h] for h in hosts}
        owner = {id(h): h for h in hosts}
        free = [r for r in body if id(r) not in owner]
        while free:  # the piece that shares most with a line, or with a piece already on it, goes first
            _, best, r, h = max(((not crossed(r, g[0]), shared(r, m), r, g[0]) for r in free for g in group.values()
                                 for m in g if shared(r, m) > -0.6 * self.p["line_pitch"]),
                                key=lambda t: t[:2], default=(False, float("-inf"), None, None))
            if best < -0.6 * self.p["line_pitch"]:
                return False
            group[id(h)].append(r)
            owner[id(r)] = h
            free = [x for x in free if x is not r]
        n = len(edges)
        first = {k: min((c.x0 for h in hosts for c in h.chars if ink(c) and col(c) == k), default=edges[k]) for k in range(n)}
        hangs = n == 2 and any(col(h.chars[0]) == 1 and h.x0 > first[1] + 4 for h in hosts)
        if not hangs and all(len(g) == 1 for g in group.values()):
            return False  # nothing here that the usual reader of tables does not read
        reader = self._reader(page, pno)

        def cell(h: Row, k: int) -> list[Run]:
            own = _trimmed([c for c in h.chars if col(c) == k])
            pieces = [c for r in group[id(h)][1:] for c in r.chars if ink(c) and col(c) == k]
            over = lambda c: any(min(c.x1, p.x1) - max(c.x0, p.x0) > 0.2 for p in pieces)  # noqa: E731
            math = lambda c: c.font in self.raw_math or over(c)  # noqa: E731
            if not pieces:
                return build_runs(own) if not any(c.font in self.raw_math for c in own) \
                    else reader.math_runs(page, pno, Row(own, h.dir)) if own else []
            runs: list[Run] = []
            marks = sorted([c for c in own if ink(c)] + pieces, key=lambda c: c.x0)
            stretch: list[list] = []
            last = None
            for c in marks:  # the words of the line part one formula from the next
                piece = any(c is p for p in pieces)
                kind = piece or math(c)
                if stretch and stretch[-1][0] == kind:
                    stretch[-1][1].append(c)
                else:
                    stretch.append([kind, [c]])
            for kind, cs in stretch:
                held = [c for c in cs if any(c is p for p in pieces)]
                x0, x1 = min(c.x0 for c in cs), max(c.x1 for c in cs)
                script = kind and last is not None and cs[0].size < 0.8 * last.size and cs[0].x0 - last.x1 < 0.2 * last.size
                last = cs[-1]
                if runs and not script and not (not kind and cs[0].c in ",.;:)"):  # a comma stands right after its formula
                    add_run(runs, " ", "")
                if held:
                    tops = [height(c) for c in cs]
                    bars = [d["rect"] for d in page.get_drawings() if d["rect"].x0 > x0 - 1 and d["rect"].x1 < x1 + 1
                            and min(t for t, _ in tops) - 3 < d["rect"].y0 and d["rect"].y1 < max(b for _, b in tops) + 3]
                    runs.append(self._math_image(pno, h, x0, x1, min([t for t, _ in tops] + [q.y0 for q in bars]),
                                                 max([b for _, b in tops] + [q.y1 for q in bars]), cs, lines, signs, True))
                    self.stats["math_images"] += 1
                    continue
                part = [c for c in own if x0 - 0.1 <= (c.x0 + c.x1) / 2 <= x1 + 0.1]
                for x in (reader.math_runs(page, pno, Row(part, h.dir)) if kind else build_runs(part)):
                    runs.append(x) if x["s"] == "math" else add_run(runs, x["t"], x["s"])
            return runs

        def height(c) -> tuple[float, float]:  # where its ink is
            if BIG_SIGNS.search(c.font):
                return c.y1 - 2, 2 * c.y1 - c.y0
            return max(c.y0, c.base - 0.75 * c.size), min(c.y1, c.base + 0.27 * c.size)

        # tall signs by the boxes the PDF gives them; one side of a bracket may be coded as a space
        signs = [pymupdf.Rect(ch["bbox"]) for b in page.get_text("rawdict", clip=z.rect)["blocks"] for ln in b.get("lines", [])
                 for s in ln["spans"] if BIG_SIGNS.search(s["font"]) for ch in s["chars"]]
        rows: list[dict] = []
        cells: list[list[Run]] = [[] for _ in edges]
        for r in sorted(head, key=lambda r: (r.y0, r.x0)):
            for k in range(n):
                part = [c for c in r.chars if col(c) == k]
                if any(map(ink, part)):
                    self.words.append(cells[k], build_runs(_trimmed(part)), pno)
        rows.append({"head": True, "cells": cells})
        right = max(h.x1 for h in hosts)
        before: Row | None = None
        for h in sorted(hosts, key=lambda h: h.y0):
            cells = [cell(h, k) for k in range(n)]
            alone = n == 2 and before is not None and not plain(cells[0]).strip()
            text = plain(cells[1]).lstrip() if n == 2 else ""
            if alone and len(rows) > 1 and (h.x0 > first[1] + 4 or (before.x1 > right - 3 and text[:1].islower()
                                                                     and cells[1][0]["s"] != "math")):
                self.words.append(rows[-1]["cells"][1], cells[1], pno)
            else:
                rows.append({"cells": cells, "rule": False})
            before = h
        caption: list[Run] = []
        for r in sorted(cap_rows, key=lambda r: (r.y0, r.x0)):
            self.words.append(caption, r.runs, pno)
        was_open = self.open
        self._emit({"t": "table", "rows": rows, "align": ["l"] * n, "caption": caption, "origin": "text"})
        self.open = was_open
        self.stats["tables_as_text"] += 1
        self.stats["stacked_tables"] += 1
        return True

    def _nested_tables(self, page: pymupdf.Page, zones: list[Zone]) -> list[Zone]:
        """A ruled table with another ruled table inside one of its cells: the model boxes
        its head and the inner table, and takes the rest for text of the page. The rules of
        the outer one, all of one length, say where it ends."""
        if page.rotation:
            return zones
        rules: dict[tuple, list[float]] = {}
        for d in page.get_drawings():
            r = d["rect"]
            if r.height < 1.5 and r.width > 50:
                rules.setdefault((round(r.x0), round(r.x1)), []).append(r.y0)
        for z in [z for z in zones if z.kind == "table"]:
            for (x0, x1), ys in rules.items():
                ys = sorted(set(round(y, 1) for y in ys))
                top = next((k for k, y in enumerate(ys) if abs(y - z.y0) < 6), None)
                if top is None or top + 2 >= len(ys) or abs(x0 - z.x0) > 6 or abs(x1 - z.x1) > 6:
                    continue
                head, end = ys[top + 1], ys[top + 2]
                inner = next(((a, b, min(q), max(q)) for (a, b), v in rules.items() if a > x0 + 6 and b <= x1 and b - a < x1 - x0 - 12
                              and len(q := [y for y in v if head < y < end]) >= 3), None)
                if inner is None or head > z.y1 or end < z.y1 + self.p["line_pitch"] \
                        or any(c.kind == "caption" and z.y0 < (c.y0 + c.y1) / 2 < end for c in zones):
                    continue
                parts = [q for q in zones if q is not z and ys[top] - 2 < (q.y0 + q.y1) / 2 < end]
                shown = [(q.x0, q.y0, q.x1, q.y1) for q in parts if q.kind == "formula"]
                z.y1 = end
                self.nested[id(z)] = (head, [(inner[0], inner[2], inner[1], inner[3])] + shown)
                zones = [q for q in zones if not any(q is p for p in parts)]
                break
        return zones

    def _nested_table(self, page: pymupdf.Page, pno: int, z: Zone, mine: list[Row], cap_rows: list[Row]) -> bool:
        """Such a table in two columns, written as one: its words are text, and the table or
        the formula inside a cell is drawn there, between the lines it stands between."""
        head, shown = self.nested[id(z)]
        top = [r for r in mine if (r.y0 + r.y1) / 2 < head]
        if len(top) != 1:
            return False
        cells = [c for c in top[0].chars if not c.c.isspace()]
        cuts = [b.x0 for a, b in zip(cells, cells[1:]) if b.x0 - a.x1 > 2 * b.size]
        if len(cuts) != 1:
            return False
        cut = cuts[0] - 1

        def side(r: Row, right: bool) -> list:
            chars = [c for c in r.chars if (c.x0 >= cut) == right]
            while chars and chars[0].c.isspace():
                chars = chars[1:]
            while chars and chars[-1].c.isspace():
                chars = chars[:-1]
            return chars

        def part(r: Row) -> int | None:
            return next((k for k, b in enumerate(shown) if b[1] - 2 <= (r.y0 + r.y1) / 2 <= b[3] + 2 and side(r, True)
                         and not side(r, False)), None)

        table: list[list[list[Run]]] = [[build_runs(side(top[0], False)), build_runs(side(top[0], True))]]
        drawn: set[int] = set()
        broke = False
        for r in mine:
            if r is top[0]:
                continue
            k = part(r)
            if k is not None:
                if k in drawn:
                    continue
                drawn.add(k)
                group = [x for x in mine if part(x) == k]
                body = [c for x in group for c in x.chars if not c.c.isspace()]
                x0, y0, x1, y1 = shown[k]
                image = self._math_image(pno, r, min([x0] + [c.x0 for c in body]), max([x1] + [c.x1 for c in body]),
                                         min([y0] + [c.y0 for c in body]), max(y1, max(c.y1 for c in body if not self._unmapped(c))),
                                         body, mine)
                if len(table) < 2:
                    return False
                add_run(table[-1][1], "\n", "")
                table[-1][1].append(image)
                broke = True
                continue
            name, said = side(r, False), side(r, True)
            if name:
                table.append([[], []])
                broke = False
            if len(table) < 2:
                return False
            for col, chars in ((0, name), (1, said)):
                if chars:
                    row = Row(chars, r.dir, r.letterspaced, build_runs(chars))
                    self._scrambled(page, pno, [row])
                    if broke and col:
                        add_run(table[-1][1], "\n", "")
                        table[-1][1].extend(copy_runs(row.runs))
                        broke = False
                    else:
                        self.words.append(table[-1][col], row.runs, pno)
        caption: list[Run] = []
        for r in sorted(cap_rows, key=lambda r: (r.y0, r.x0)):
            self.words.append(caption, r.runs, pno)
        was_open = self.open
        self._emit({"t": "table", "rows": [{"head": True, "cells": table[0]}] + [{"cells": c, "rule": False} for c in table[1:]], "align": ["l", "l"], "caption": caption, "origin": "text"})
        self.open = was_open
        self.stats["tables_as_text"] += 1
        return True

    def _listing(self, page: pymupdf.Page, pno: int, z: Zone, lines: list[Row], cap_rows: list[Row]) -> bool:
        """An algorithm set as numbered lines ("1:  Algorithm ...", "2:      for all x do"),
        written as those lines, each as far in as the page sets it. Only when text can say
        every line: one with a tall sign, a fraction or a matrix keeps the listing a drawing."""
        body = self.p["body_size"]
        out: list[dict] = []
        for r in map(spelled, lines):
            if r.size < 0.85 * body or not self._sayable(page, pno, r) or LOOSE_ACCENT.search(r.text):
                return False  # (a bar or a hat set apart from its letter: the line would lose it)
            m = LISTING_LINE.match(r.text)
            if m and int(m.group(1)) == len(out) + 1:
                runs, cut = copy_runs(r.runs), len(m.group(0))
                while runs and cut:  # the line's number comes off its words
                    n = min(cut, len(runs[0]["t"]))
                    runs[0]["t"], cut = runs[0]["t"][n:], cut - n
                    if not runs[0]["t"]:
                        runs.pop(0)
                colon = next(k for k, c in enumerate(r.chars) if c.c == ":")
                first = next((c for c in r.chars[colon + 1:] if not c.c.isspace()), None)
                if first is None or not runs:
                    return False
                out.append({"n": f"{m.group(1)}:", "x": first.x0, "runs": runs, "_y": r.y1})
            elif out and not m and r.y0 - out[-1]["_y"] < 0.8 * self.p["line_pitch"]:
                self.words.append(out[-1]["runs"], r.runs, pno)  # the line runs on
                out[-1]["_y"] = r.y1
            else:
                return False
        if len(out) < 2:
            return False
        edge = min(line["x"] for line in out)
        for line in out:
            line["indent"] = round((line.pop("x") - edge) / body, 1)
            del line["_y"]
        caption: list[Run] = []
        for r in sorted(cap_rows, key=lambda r: (r.y0, r.x0)):
            self.words.append(caption, r.runs, pno)
        was_open = self.open
        self._emit({"t": "fig", "caption": caption, "origin": "text", "kind": "listing", "images": [], "lines": out})
        self.open = was_open  # it floats, as a figure does
        self.stats["listings_as_text"] += 1
        return True

    def _panels(self, zones: list[Zone], cap_of: dict[int, Zone], used: set[int]) -> dict[int, tuple[list[Zone], Zone]]:
        """Pictures standing together with no text between them, and one caption for all:
        each picture's id -> (the panels in reading order, their caption)."""
        pitch = self.p["line_pitch"]
        out: dict[int, tuple[list[Zone], Zone]] = {}
        others = [z for z in zones if z.kind not in FURNITURE and z.kind != "picture" and id(z) not in used]
        free = [z for z in zones if z.kind == "picture" and id(z) not in cap_of and id(z) not in used]
        for z in [z for z in zones if z.kind == "picture" and id(z) in cap_of]:
            cap, group, box = cap_of[id(z)], [z], z.rect
            grown = True
            while grown:
                grown = False
                for p in free:
                    whole = box | p.rect
                    if any(p is g for g in group) or (p.y0 < cap.y1 and p.y1 > cap.y0) or (p.y0 > cap.y1) != (z.y0 > cap.y1) \
                            or max(p.y0 - box.y1, box.y0 - p.y1, p.x0 - box.x1, box.x0 - p.x1) > 3 * pitch \
                            or any(whole.contains(pymupdf.Point((o.x0 + o.x1) / 2, (o.y0 + o.y1) / 2)) for o in others) \
                            or any(c is not cap and (whole & c.rect).get_area() > 0 for c in cap_of.values()):
                        continue
                    group.append(p)
                    box, grown = whole, True
            if len(group) < 2:
                continue
            lines: list[list[Zone]] = []
            for p in sorted(group, key=lambda p: p.y1):  # panels side by side end level, whatever their labels add on top
                if lines and p.y0 < lines[-1][0].y1 - 0.5 * (p.y1 - p.y0):
                    lines[-1].append(p)
                else:
                    lines.append([p])
            panels = [p for line in lines for p in sorted(line, key=lambda p: p.x0)]
            for p in panels:
                out[id(p)] = (panels, cap)
        return out

    def _caption_for(self, z: Zone, captions: list[Zone], used: set[int], zones: list[Zone] = ()) -> Zone | None:
        """The caption nearest the zone, above or below it. With `zones`, a caption farther
        than a few lines still counts while no running text lies between the two (only
        the picture's own labels do)."""
        pitch = self.p["line_pitch"]
        best, gap = None, 1e9
        for c in captions:
            below = c.y0 >= z.y1 - 2
            d = c.y0 - z.y1 if below else z.y0 - c.y1
            if id(c) not in used and c.x1 <= z.x0 + 2 and z.y0 - pitch < c.y0 < z.y1 and gap > 0:
                best, gap = c, 0.0  # set in the margin beside it, from its top down
                continue
            if id(c) in used or (min(c.x1, z.x1) - max(c.x0, z.x0) <= 0 and not (zones and below and d < 1.5 * pitch)):
                continue  # (a numbered caption right under a narrow picture may start at the margin)
            lo, hi = (z.y1, c.y0) if below else (c.y1, z.y0)
            clear = bool(zones) and d < 12 * pitch and not any(
                k.kind in ("text", "list_item", "picture", "table", "code", "formula") and k is not z
                and lo - 2 <= (k.y0 + k.y1) / 2 <= hi + 2 for k in zones)
            if -2 <= d < gap and (d < 4 * pitch or clear):
                best, gap = c, d
        return best

    def _own_file(self, page: pymupdf.Page, region: pymupdf.Rect, rows: list[Row], share: float = 0.9) -> tuple | None:
        """The JPEG the PDF holds, when it is all a region shows: drawing it again only
        makes it larger and less sharp. Text or lines over it, a turn, a cut or a colour
        space readers do not know need it drawn."""
        infos = [i for i in page.get_image_info(xrefs=True) if abs(pymupdf.Rect(i["bbox"]) & region) > 0.01 * abs(region)]
        if len(infos) != 1 or page.rotation or not infos[0]["xref"]:
            return None
        box = pymupdf.Rect(infos[0]["bbox"])
        a, b, c, d, _, _ = infos[0]["transform"]
        if b or c or a <= 0 or d <= 0 or abs(box & region) < 0.97 * abs(box) or abs(box & region) < share * abs(region):
            return None
        if any(box.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for r in rows) \
                or any(pymupdf.Rect(g["rect"]).intersects(box + (3, 3, -3, -3)) for g in page.get_drawings()):
            return None
        img = self.doc.extract_image(infos[0]["xref"])
        if not img or img["ext"] not in ("jpeg", "jpg") or img.get("smask") or img.get("colorspace") not in (1, 3) \
                or re.search(r"Separation|DeviceN", img.get("cs-name", "")):
            return None
        return img["image"], img["width"], img["height"]

    def _picture(self, page: pymupdf.Page, pno: int, z: Zone, mine: list[Row], cap_rows: list[Row],
                 frames: list[pymupdf.Rect]) -> None:
        region = (z.rect + (-2, -2, 2, 2)) & unrotated_rect(page)
        if region.width < 12 or region.height < 12:
            return  # an ornament
        raster = any(pymupdf.Rect(i["bbox"]).intersects(region) and abs(pymupdf.Rect(i["bbox"]) & region) > 0.3 * abs(region)
                     for i in page.get_image_info())
        if z.kind == "picture":
            origin = "image" if raster else "drawing"
        else:  # a table or a listing: text in the PDF, kept as a picture of itself for now
            origin = "fallback"
            self.stats[f"fallback_{z.kind}"] += 1
        caption: list[Run] = []
        turn = 0
        if self.side_caption:  # a plate set sideways: shown upright, its caption as text under it
            turn = 90 if self.side_caption[0].dir[1] < 0 else -90
            for c in self.side_caption:
                if c.x0 > (region.x0 + region.x1) / 2:
                    region.x1 = min(region.x1, c.x0 - 1)
                else:
                    region.x0 = max(region.x0, c.x1 + 1)
            for r in self.page_lines:  # the page's own foot or head, across the plate's side
                if r.x1 - r.x0 > 0.3 * region.width:
                    if r.y0 >= self.p["body_bottom"]:
                        region.y1 = min(region.y1, r.y0 - 1)
                    elif r.y1 <= self.p["header_ymax"]:
                        region.y0 = max(region.y0, r.y1 + 1)
            if not cap_rows:
                for r in self.side_caption:
                    self.words.append(caption, r.runs, pno)
                self.side_caption = []
        for r in sorted(cap_rows, key=lambda r: (r.y0, r.x0)):
            self.words.append(caption, r.runs, pno)
        # a photograph stays a photograph (JPEG): as PNG it weighs several times more. Text
        # kept as a picture of itself (aligned equations, a listing) is drawn as the page
        # draws it, in vectors: sharp at any size, and in the reader's own text colour
        vector = origin == "fallback" and not raster and page.rotation == 0
        ext = "svg" if vector else "jpg" if origin == "image" else "png"
        name = f"p{pno:03d}-fig{sum(1 for _ in self.img_dir.glob(f'p{pno:03d}-fig*'))}.{ext}"
        zoom = self.p["image_dpi"] / 72
        if vector:
            m = self.p["body_size"]
            (self.img_dir / name).write_text(vector_snippet(self.doc, pno, region + (-m, -m, m, m), region))
            size = {"w": round(region.width * zoom), "h": round(region.height * zoom),
                    "width_em": round(region.width / self.p["body_size"], 2)}
        elif ext == "jpg" and not turn and (kept := self._own_file(page, region, self.page_lines)):
            data, w, h = kept
            (self.img_dir / name).write_bytes(data)
            size = {"w": w, "h": h}
            self.stats["images_as_in_the_pdf"] += 1
        else:
            pix = render_unrotated(page, region, zoom, turn)
            if ext == "jpg":
                pix.save(self.img_dir / name, jpg_quality=88)
            else:
                pix.save(self.img_dir / name)
            size = {"w": pix.width, "h": pix.height}
        was_open = self.open
        image = {"src": f"images/{name}", **size, "page": pno, "box": [round(v, 1) for v in region]}
        last = self.sections[-1].blocks[-1] if self.sections[-1].blocks else None
        if last is not None and last["t"] == "fig" and not last["caption"] and last["images"] and last["images"][0]["page"] == pno \
                and last["kind"] == z.kind == "picture":
            last["images"].append(image)  # panels (a), (b) of one figure: one block, under its one caption
            last["caption"] = caption
            if origin != last["origin"]:
                last["origin"] = "image" if "image" in (origin, last["origin"]) else origin
            self.stats["figure_panels_joined"] += 1
            return
        self._emit({"t": "fig", "caption": caption, "origin": origin, "kind": z.kind, "images": [image]})
        self.open = was_open  # a figure floats: the paragraph around it goes on
        self.stats[f"figures_{origin}"] += 1


def extract(pdf_path: Path, params: dict, overrides: dict, out_dir: Path, zones: dict[int, list[Zone]],
            drop_filler: bool = True) -> tuple[dict, list[dict]]:
    doc, review = Zoned(pdf_path, params, overrides, out_dir, zones, drop_filler).run()
    for sec in doc["sections"]:
        soft = Counter(plain(b["runs"]).strip() for b in sec["blocks"] if "_soft" in b)
        parent = None  # the numbered item that lettered ones set in further belong to
        for b in sec["blocks"]:
            at = b.pop("_x0", None)
            if b["t"] in ("h1", "h2", "h3", "h4"):
                parent = None
            if at is None:
                continue
            text = plain(b["runs"])
            if re.match(r"\s*(?:[\u2717\u2713]\s*)?\d+[.)]", text):
                parent = at
            elif parent is not None and re.match(r"\s*\((?:[a-z]|[ivx]+)\)", text) and at > parent + 0.3 * params["para_indent"]:
                b["sub"] = True
        run: list[dict] = []
        for b in sec["blocks"] + [{"t": "end"}]:  # entries standing together, one of them with hanging lines: a reading list
            if b.get("_entry") and b.get("cls") in ("item", "small"):
                run.append(b)
            elif b["t"] != "pb":
                if any(x["_entry"] == "hangs" for x in run) and len(run) > 1:
                    for x in run:
                        x["cls"] = "biblio"
                        if x["_in"] > 0.3 * params["para_indent"]:  # another title by the author above it
                            x["sub"] = True
                run = []
        for b in sec["blocks"]:
            b.pop("_entry", None)
            b.pop("_in", None)
        for b in sec["blocks"]:  # "Given", "Task", again and again in a chapter: labels in the text, not its sections
            if "_soft" in b and soft[plain(b["runs"]).strip()] > 1:
                b.update(t="p", cls="noindent")
            b.pop("_page", None)
            b.pop("_soft", None)
    _apply_replacements(doc, overrides.get("text_replace", []))
    pages = params.get("excerpt_of", {}).get("pages")
    boundaries.apply(doc, overrides.get("boundaries", {}), (lambda pno: pages[pno]) if pages else None)
    for sec in doc["sections"]:
        for b in sec["blocks"]:  # an unordered list: the reader draws the mark
            if b.get("cls") == "item" and BULLET.match(plain(b["runs"])):
                b["bullet"] = True
                _strip_bullet(b["runs"])
    _demote_refs(doc)
    review += _heading_case(doc, overrides.get("heading_case", {}))
    return doc, review
