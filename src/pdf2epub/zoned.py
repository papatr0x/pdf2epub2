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
from pathlib import Path

import pymupdf

from pdf2epub import boundaries, frontmatter
from pdf2epub.extract import (SYMBOL_FONT, BIBLIO_TITLE, CAPTION_LABEL, EQ_NUMBER, INDEX_LOCATOR_END, INDEX_TITLE, MATH_FONT, SUSPENDED, URL_BREAK, Section, _apply_replacements,
                              _demote_refs, _heading_case, book_context, filler_pages, page_labels,
                              render_unrotated, unrotated_rect, vector_snippet)
from pdf2epub.layout import CONTAINERS, FURNITURE, Zone, tidy
from pdf2epub.model import Run, add_run, copy_runs, plain
from pdf2epub.textline import Row, build_runs, document_rows
from pdf2epub.vector import page_art

TEXT_KINDS = ("text", "list_item", "footnote", "caption", "document_index", "key_value_region", "form")
HEAD_KINDS = ("section_header", "title")
END_MARK = re.compile(r"[.!?:;…][\"'”’)\]]*$")
MARGIN_NUMBER = re.compile(r"\s*(\(\d+(?:\.\d+)*[a-z]?\))\s*")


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
        prev = runs[-1]["t"]
        head = new[0]["t"].lstrip()
        soft = prev.endswith("\xad")
        if soft:
            runs[-1]["t"] = prev[:-1]
            new[0]["t"] = head
        m = None if soft else re.search(r"([^\W\d_]+(?:-[^\W\d_]+)*)-$", prev)
        n = re.match(r"([^\W\d_]+)", head)
        if m and n and head[:1].islower():
            suspended = n.group(1).lower() in SUSPENDED  # "over- and underestimates"
            if not suspended and self.join(m.group(1), n.group(1), prev, head, pno):
                runs[-1]["t"] = prev[:-1]
            new[0]["t"] = (" " if suspended else "") + head
        elif soft or (re.search(r"\w[-–—]$", prev) and head[:1].isalnum()):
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
        page = self.doc[pno]
        pix = render_unrotated(page, unrotated_rect(page), self.p["image_dpi"] / 72, 0)
        pix.save(self.img_dir / "cover.png")
        return {"src": "images/cover.png", "w": pix.width, "h": pix.height}

    def _emit(self, block: dict) -> None:
        if self.pb and block["t"] != "pb":
            label, self.pb = self.pb, None
            self.sections[-1].blocks.append({"t": "pb", "n": label})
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
        if pno in self.filler:
            self.stats["filler_pages"] += 1
            return
        rows = [r for r in rows if r.horizontal and r.text.strip() and not any(x.match(r.text.strip()) for x in self.boiler)]
        zones = tidy(self.zones.get(pno, []))
        left, right = self._column(pno, rows, zones)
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
        zones = self._listings(zones, frames, [z for z in zones if id(z) in numbered])
        self._whole_images(page, zones, rows)

        rows = self._split_rows(rows, zones)
        mid = (left + right) / 2  # where each column of a two-column page starts (an index)
        texts = [z for z in zones if z.kind in TEXT_KINDS]
        self.col_edges = (mid, min((z.x0 for z in texts if z.x1 < mid + 8), default=left),
                          min((z.x0 for z in texts if z.x0 > mid - 8), default=mid))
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
        for z in self._ordered(zones, left, right):
            zr = sorted(members[id(z)], key=lambda r: (r.y0, r.x0))
            if z.kind in FURNITURE or id(z) in used:
                continue
            styled = zr and z.kind in ("text", "list_item") and len(zr) <= 2 and all(
                (r.font, round(r.size, 1)) in self.head_levels for r in zr)
            if (z.kind in HEAD_KINDS or styled) and zr:
                self._heading(z, zr, pno)
            elif z.kind == "formula" and zr:
                self._formula(page, pno, z, zr, rows, numbers)
            elif z.kind in ("picture", "table", "code"):
                cap = self._caption_for(z, [c for c in captions if id(c) in numbered], used, zones) \
                    or self._caption_for(z, captions, used)
                if cap is not None:
                    used.add(id(cap))
                self._picture(page, pno, z, zr, members[id(cap)] if cap is not None else [], frames)
            elif z.kind == "footnote" and zr:
                self._footnote(zr, pno)
            elif zr:
                if z.kind == "text":
                    zr = self._undecoded(page, pno, zr)
                self._text(z, zr, pno, left, right, inline_pb)
                inline_pb = None
        self.note = None
        if self.index_rows:
            self._index(self.index_rows, left, right, pno)
            self.index_rows = []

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
            entry: dict | None = None
            for r in sorted(col, key=lambda r: (r.y0, r.x0)):
                if entry is not None and not INDEX_LOCATOR_END.search(plain(entry["runs"])) and r.x0 - edge >= 4:
                    self.words.append(entry["runs"], r.runs, pno)  # the entry's own second line
                    continue
                entry = {"t": "ix", "level": 0 if r.x0 - edge < 4 else 2, "runs": []}
                self.words.append(entry["runs"], r.runs, pno)
                self._emit(entry)
                self.stats["index_entries"] += 1
        self.open = None

    def _column(self, pno: int, rows: list[Row], zones: list[Zone]) -> tuple[float, float]:
        """Left and right edges of the page's text block: where its full lines start and end."""
        body = self.p["body_size"]
        long = [r for r in rows if abs(r.size - body) < 0.6 and r.x1 - r.x0 > 200]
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

    def _listings(self, zones: list[Zone], frames: list[pymupdf.Rect], captions: list[Zone] = ()) -> list[Zone]:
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
        for g in glyphs:
            ink = (g.y1 - 2, g.y1 + (g.y1 - g.y0))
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
            for g in gs:  # an opening and a closing bracket make one stretch
                if spans and g.x0 - spans[-1][1] < 5 * em:
                    spans[-1][1] = max(spans[-1][1], g.x1)
                else:
                    spans.append([g.x0, g.x1])
            line = [c for r in rows for c in r.chars
                    if not c.c.isspace() and (self._unmapped(c) or top - 1 <= (c.y0 + c.y1) / 2 <= bottom + 1
                                               or (c.size < 0.85 * em and top - 0.5 * em <= (c.y0 + c.y1) / 2 <= bottom + 0.3 * em))]
            line = [c for c in line if not self._unmapped(c) or any(c is g for g in gs)]
            marks: list[tuple[float, float, list]] = []
            for x0, x1 in spans:
                grew = True
                while grew:  # the scripts set right after it (a sum's index, a bracket's power)
                    grew = False
                    for c in line:
                        if c.size < 0.85 * em and x1 - 0.5 < c.x0 < x1 + 0.35 * em and c.x1 > x1:
                            x1, grew = c.x1, True
                body = [c for c in line if x0 - 0.5 <= (c.x0 + c.x1) / 2 <= x1 + 0.5]
                marks.append((x0, x1, body))
                taken |= {id(c) for c in body}
            chars = sorted((c for c in host.chars if id(c) not in taken), key=lambda c: c.x0)
            runs: list[Run] = []
            at = 0
            for x0, x1, body in marks:
                k = at
                while k < len(chars) and chars[k].x0 < x0:
                    k += 1
                for x in build_runs(chars[at:k]):
                    add_run(runs, x["t"], x["s"])
                if runs and not runs[-1]["t"].endswith(" "):
                    add_run(runs, " ", "")
                runs.append(self._math_image(pno, host, x0, x1, top, bottom, body, rows))
                while k < len(chars) and chars[k].c.isspace():
                    k += 1
                add_run(runs, " ", "")
                at = k
            for x in build_runs(chars[at:]):
                add_run(runs, x["t"], x["s"])
            # the line keeps its place on the page: a sum that opens it is its left edge
            host.chars = sorted(chars + [c for _, _, body in marks for c in body
                                         if top - 1 <= (c.y0 + c.y1) / 2 <= bottom + 1 or self._unmapped(c)],
                                key=lambda c: c.x0)
            host.runs = runs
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

    def _math_image(self, pno: int, host: Row, x0: float, x1: float, top: float, bottom: float,
                    body: list, rows: list[Row]) -> Run:
        em = self.p["body_size"]
        plain_chars = [c for c in body if not self._unmapped(c)]
        box = pymupdf.Rect(x0 - 0.5, min([top] + [c.y0 for c in plain_chars]),
                           x1 + 0.5, max([bottom + 1.5] + [c.y1 for c in plain_chars]))
        name = f"p{pno:03d}-m{sum(1 for _ in self.img_dir.glob(f'p{pno:03d}-m*'))}.svg"
        mine = {id(c) for c in body}  # the lines above and below reach into the box: not drawn
        drop = [pymupdf.Rect(c.x0 + 0.3 * (c.x1 - c.x0), c.base - 0.3 * c.size, c.x1 - 0.3 * (c.x1 - c.x0), c.base - 0.2 * c.size)
                for r in rows for c in r.chars if id(c) not in mine and c.base and not c.c.isspace()
                and box.intersects(pymupdf.Rect(c.x0, c.y0, c.x1, c.y1))]
        (self.img_dir / name).write_text(vector_snippet(self.doc, pno, box + (-em, -em, em, em), box, drop))
        base = max((c.base for c in host.chars if c.base), default=box.y1)
        alt = " ".join("".join(" " if self._unmapped(c) else c.c for c in sorted(body, key=lambda c: c.x0)).split())
        return {"t": alt, "s": "math", "src": f"images/{name}",
                "h": round(box.height / em, 2), "va": round(-(box.y1 - base) / em, 2)}

    @staticmethod
    def _split_rows(rows: list[Row], zones: list[Zone]) -> list[Row]:
        """A line that two blocks of text set side by side share (the two columns of an
        index read as one line across the page) is cut into the part of each block."""
        out: list[Row] = []
        for r in rows:
            mid = (r.y0 + r.y1) / 2
            beside = sorted((z for z in zones if z.kind in TEXT_KINDS and z.y0 - 1 <= mid <= z.y1 + 1
                             and min(r.x1, z.x1) - max(r.x0, z.x0) > 2), key=lambda z: z.x0)
            if len(beside) < 2 or any(a.x1 > b.x0 + 2 for a, b in zip(beside, beside[1:])):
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
        elif abs(rows[0].size - self.p["body_size"]) > 0.6 and rows[0].size < self.p["body_size"]:
            cls = "small"
        else:
            cls = ""
        size = max(r.size for r in rows)
        zone_left = min((r.x0 for r in rows if r.size >= 0.85 * size), default=rows[0].x0)
        for k, r in enumerate(rows):
            indented = r.x0 > max(zone_left, left) + 0.5 * indent if k else r.x0 > left + 0.5 * indent
            script = r.size < 0.85 * size  # a row of sub- or superscripts set off its line
            if script:
                self.stats["script_rows_in_text"] += 1
            starts = (k > 0 and cls == "" and not script and rows[k - 1].size >= 0.85 * size
                      and r.x0 > zone_left + 0.5 * indent)  # a first-line indent
            if k == 0:
                goes_on = (self.open is not None and cls == "" and self.open.get("cls", "") in ("", "noindent")
                           and not indented and r.x0 < left + 2 * indent
                           and (self.open_full or not END_MARK.search(plain(self.open["runs"]).rstrip())))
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
            else:
                self._line(self.open["runs"], r, pno)
            self.open_full = r.x1 > right - 2 * indent
        if cls:  # a caption or an item ends where its zone ends
            self.open = None

    def _after_heading(self) -> bool:
        blocks = [b for b in self.sections[-1].blocks if b["t"] != "pb"]
        return not blocks or blocks[-1]["t"].startswith("h")

    def _start(self, r: Row, cls: str, pno: int) -> None:
        block = {"t": "p", "runs": []}
        if cls and not (cls == "noindent" and self._after_heading()):
            block["cls"] = cls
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
        if not any(c.isalpha() for c in text):
            return
        level = self.head_levels.get((r.font, round(r.size, 1)))
        big = r.size >= self.p.get("heading_min_size", 1e9)
        if level is None and not big and r.size < self.p["body_size"] + 0.6 and r.style_share("b") < 0.5 \
                and r.style_share("i") < 0.5:
            self._text(Zone("text", z.score, z.x0, z.y0, z.x1, z.y1), rows, pno, z.x0, z.x1, None)
            return  # body type, not set apart: a line of text the model took for a heading
        runs: list[Run] = []
        for x in rows:
            self.words.append(runs, x.runs, pno)
        self.open = None
        self.stats["headings"] += 1
        if not big:
            self._emit({"t": f"h{level or 3}", "runs": runs})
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
                self.sections[-1].notes.append(self.note)
                self.stats["notes"] += 1
            elif self.note is not None:
                self.words.append(self.note["runs"], r.runs, pno)
            else:  # a note with no number: a line of small text
                self._emit({"t": "p", "cls": "small", "runs": copy_runs(r.runs)})

    # ------------------------------------------------------------------ zones kept whole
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
        if len(mine) == 1 and not self._mathy(mine[0]) and "\ufffd" not in text:
            block = {"t": "p", "cls": "eq", "runs": copy_runs(mine[0].runs), "origin": "text"}
        else:
            region = z.rect
            for r in mine:
                for c in r.chars:  # a big delimiter hangs below the box the PDF gives it: its
                    if c.c.isspace():  # box would bring the line above into the drawing
                        continue
                    drop = c.y1 - c.y0 - 2 if self._unmapped(c) else 0
                    region |= pymupdf.Rect(c.x0, c.y0 + drop, c.x1, c.y1 + (drop + 2 if drop else 0))
            region = self._clear_of((region + (-2, -2, 2, 2)) & unrotated_rect(page), mine, rows)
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

    def _caption_for(self, z: Zone, captions: list[Zone], used: set[int], zones: list[Zone] = ()) -> Zone | None:
        """The caption nearest the zone, above or below it. With `zones`, a caption farther
        than a few lines still counts while no running text lies between the two (only
        the picture's own labels do)."""
        pitch = self.p["line_pitch"]
        best, gap = None, 1e9
        for c in captions:
            if id(c) in used or min(c.x1, z.x1) - max(c.x0, z.x0) <= 0:
                continue
            below = c.y0 >= z.y1 - 2
            d = c.y0 - z.y1 if below else z.y0 - c.y1
            lo, hi = (z.y1, c.y0) if below else (c.y1, z.y0)
            clear = bool(zones) and d < 12 * pitch and not any(
                k.kind in ("text", "list_item", "picture", "table", "code", "formula") and k is not z
                and lo - 2 <= (k.y0 + k.y1) / 2 <= hi + 2 for k in zones)
            if -2 <= d < gap and (d < 4 * pitch or clear):
                best, gap = c, d
        return best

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
        else:
            pix = render_unrotated(page, region, zoom, 0)
            if ext == "jpg":
                pix.save(self.img_dir / name, jpg_quality=88)
            else:
                pix.save(self.img_dir / name)
            size = {"w": pix.width, "h": pix.height}
        was_open = self.open
        image = {"src": f"images/{name}", **size, "page": pno, "box": [round(v, 1) for v in region]}
        last = self.sections[-1].blocks[-1] if self.sections[-1].blocks else None
        if last is not None and last["t"] == "fig" and not last["caption"] and last["images"][0]["page"] == pno \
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
        for b in sec["blocks"]:
            b.pop("_page", None)
    _apply_replacements(doc, overrides.get("text_replace", []))
    pages = params.get("excerpt_of", {}).get("pages")
    boundaries.apply(doc, overrides.get("boundaries", {}), (lambda pno: pages[pno]) if pages else None)
    _demote_refs(doc)
    review += _heading_case(doc, overrides.get("heading_case", {}))
    return doc, review
