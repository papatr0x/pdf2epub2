"""What stage 2 (``zoned.py``) reads pages with: the book's context (vocabulary, page
labels, filler pages), the reader of tables and formulas, and the last passes over the
document model (``document.json``).

Output structure::

    {"metadata": {...}, "cover": {"src": "images/cover.jpg", "w": 1086, "h": 1700},
     "sections": [{"id", "title", "label", "blocks": [...], "notes": [...]}]}

Block types: ``h1`` / ``h2`` / ``h3`` / ``h4`` (runs), ``p`` (runs, cls), ``fig`` (images, caption).
Ambiguous decisions (line-end hyphens not resolvable from the book's own
vocabulary, letter-spaced rows...) are collected in ``review.json``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from pdf2epub.model import Run, add_run, plain
from pdf2epub.textline import Char, Row, build_runs, document_rows, page_rows

INDEX_LOCATOR_END = re.compile(r"(\d|\b[ivxlc]+)\s*$")  # an index line ending with its page numbers
INK_ASCENT, INK_DESCENT = 0.9, 0.3  # of a math glyph, in ems from its baseline
CAPTION_GAP_EM = 3  # a wider gap in a caption line ends the caption's text
TURNED_MIN_ROWS = 15  # turned lines on a page that make a sideways table
FILLER_REPEATS = 3  # textless pages sharing one picture before it counts as filler
SOFT_BREAKS_MIN = 20  # line-end soft hyphens that show the book marks its word breaks that way
URL_BREAK = r"(https?:|www\.)\S*[/.\-_]"  # a web address broken at the end of a line
BIBLIO_TITLE = re.compile(r"^(references|bibliography|works cited|sources|literature)$", re.I)
INDEX_TITLE = re.compile(r"^(general |subject )?index$", re.I)
EQ_TAG = re.compile(r"\(\d+\)\s*$")
EQ_NUMBER = re.compile(r"^\(\d+(\.\d+)*[a-z]?\)$")  # "(2.1)", set in the margin beside its equation
MATH_FONT = re.compile(r"^(MT(SYN|MI|EX)|MT2(B?MIT|SY.|EX.)|CM(MI|SY|EX)|MSAM|MSBM|Symbol|MathematicalPi)", re.I)
SYMBOL_FONT = re.compile(r"SY|EX", re.I)  # math symbols / big operators: no character is what it shows
CAPTION_LABEL = re.compile(r"(?:Illustration|Figure|Fig\.|Map|Plate|Table|Chart|Diagram|Exhibit|Box)"
                           r"\s+(?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?$")  # a bold caption label, alone in its run ("Table B.5")
BULLET = re.compile(r"\s*[•◦▪‣◆♦●■]\s")  # the mark of an unordered list item


WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")


PAGE_LABEL = re.compile(r"^(\d+|[ivxlc]+)$")


def page_labels(doc: pymupdf.Document, params: dict) -> list[str]:
    """Printed page number of every PDF page ("" when unknown).

    PDF page labels when the file has them; otherwise the offset between PDF page
    index and the numbers printed in the running heads, taken by majority vote.
    """
    n = len(doc)
    labels = [doc[i].get_label() or "" for i in range(n)]
    labels = [lb if PAGE_LABEL.match(lb) else "" for lb in labels]
    if sum(bool(lb) for lb in labels) > n / 2:
        return labels
    votes: Counter = Counter()
    for i, rows in enumerate(document_rows(Path(doc.name), params.get("font_aliases"))):
        for r in rows:
            if r.horizontal and r.y1 <= params["header_ymax"]:
                m = re.match(r"^(\d+)\b|\b(\d+)$", r.text.strip())
                if m:
                    votes[int(m.group(1) or m.group(2)) - i] += 1
    if not votes:
        return [""] * n
    offset = votes.most_common(1)[0][0]
    return [str(i + offset) if i + offset >= 1 else "" for i in range(n)]


def _cells(r: Row, gap_em: float) -> list[tuple[float, float, list]]:
    """Split a row at horizontal gaps wider than gap_em (in ems): (x0, x1, chars)."""
    out, cur = [], []
    chars = [c for c in r.chars if not c.c.isspace()]
    for a, b in zip(chars, chars[1:] + [None]):
        cur.append(a)
        if b is None or b.x0 - a.x1 > gap_em * r.size:
            out.append((cur[0].x0, cur[-1].x1, cur))
            cur = []
    # put the spaces back between words of a cell
    full = []
    for a, b, cs in out:
        full.append((a, b, [c for c in r.chars if a - 0.1 <= (c.x0 + c.x1) / 2 <= b + 0.1]))
    return full


@dataclass
class Display:
    """A block laid out apart from running text (display equation, signature)."""
    y0: float
    kind: str
    rows: list[Row]
    block: dict
    bottom: float = 0.0  # a table's bottom rule

    @property
    def x0(self) -> float:
        return min(r.x0 for r in self.rows)


@dataclass
class Section:
    id: str
    title: str = ""
    label: str = ""
    blocks: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)


def unrotated_rect(page: pymupdf.Page) -> pymupdf.Rect:
    """Page area in the unrotated coordinates used by text and image extraction."""
    return pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)


def render_unrotated(page: pymupdf.Page, clip: pymupdf.Rect, zoom: float, rotate: int) -> pymupdf.Pixmap:
    """Render a region given in unrotated coordinates, ignoring the page's /Rotate,
    then turn it by `rotate` degrees (taken from the caption's reading direction)."""
    original = page.rotation
    page.set_rotation(0)
    try:
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom).prerotate(rotate), clip=clip)
    finally:
        page.set_rotation(original)


def vector_snippet(doc: pymupdf.Document, pno: int, keep: pymupdf.Rect, view: pymupdf.Rect,
                   drop: list[pymupdf.Rect] = ()) -> str:
    """The region `view` of a page as SVG, glyphs drawn as paths: everything outside
    `keep` is removed first, so the file holds only what the region shows; so are the
    glyphs at the points of `drop` (the lines around a formula set close to it)."""
    tmp = pymupdf.open()
    tmp.insert_pdf(doc, from_page=pno, to_page=pno)
    page = tmp[0]
    full = page.mediabox
    keep = keep & full
    for out in (pymupdf.Rect(full.x0, full.y0, full.x1, keep.y0), pymupdf.Rect(full.x0, keep.y1, full.x1, full.y1),
                pymupdf.Rect(full.x0, keep.y0, keep.x0, keep.y1), pymupdf.Rect(keep.x1, keep.y0, full.x1, keep.y1)):
        if not out.is_empty:
            page.add_redact_annot(out)
    for r in drop:
        page.add_redact_annot(r)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    page.set_cropbox(view & full)
    return page.get_svg_image(text_as_path=True)


def _same_lines(rows: list[Row]) -> list[Row]:
    """Rows that share a line, as one row each."""
    out: list[Row] = []
    for r in sorted(rows, key=lambda r: (r.y0, r.x0)):
        prev = out[-1] if out else None
        if prev is not None and abs(prev.y0 - r.y0) < 1 and abs(prev.y1 - r.y1) < 1 and r.x0 > prev.x1:
            merged = Row(prev.chars + r.chars, prev.dir)
            merged.runs = build_runs(merged.chars)
            out[-1] = merged
        else:
            out.append(r)
    return out


def _strip_bullet(runs: list[Run]) -> None:
    """Drop the bullet mark and the space after it from the start of an item."""
    while runs and not runs[0]["t"].strip():
        runs.pop(0)
    if runs:
        runs[0]["t"] = BULLET.sub("", runs[0]["t"], count=1).lstrip()
        if not runs[0]["t"]:
            runs.pop(0)
            if runs:
                runs[0]["t"] = runs[0]["t"].lstrip()


SUSPENDED = {"and", "or", "nor"}  # after a line-end hyphen: a suspended compound ("pre- and post-test")


def _word_fits(line: list[Char], nxt: list[Char], right: float) -> bool:
    """Would the next line's first word have fitted at the end of this line, before
    ``right``? If not, the line only wrapped: the text goes on ("...for action. /
    Players may take..."); if it would, the break was meant (one item per line)."""
    ink = [c for c in line if not c.c.isspace()]
    rest = [c for c in nxt if not c.c.isspace()]
    if not ink or not rest:
        return True
    word = []
    for c in nxt[next(k for k, c in enumerate(nxt) if not c.c.isspace()):]:
        if c.c.isspace():
            break
        word.append(c)
    space = 0.25 * ink[-1].size
    return ink[-1].x1 + space + (word[-1].x1 - word[0].x0) <= right + 0.5


def unmapped_math_fonts(rows) -> set[str]:
    """Math fonts whose text the PDF scrambles (no ToUnicode map: "D" for "=", control
    characters for minus signs), told by the control characters they yield."""
    return {c.font for r in rows for c in r.chars
            if MATH_FONT.search(c.font)
            and any((ord(ch) < 32 and ch not in "\t\n") or ch == "\ufffd" for ch in c.c)}  # "μ̄": letter + accent


def filler_pages(doc: pymupdf.Document) -> set[int]:
    """Pages with no text whose only picture (a publisher's logo, an ornament) recurs on
    other such pages: the print layout's way of filling a blank page."""
    textless: dict[int, set[int]] = {}
    for pno, page in enumerate(doc):
        if pno and not page.get_text().strip():
            xrefs = {i["xref"] for i in page.get_image_info(xrefs=True)}
            if len(xrefs) == 1:
                textless[pno] = xrefs
    seen = Counter(x for xrefs in textless.values() for x in xrefs)
    return {pno for pno, xrefs in textless.items() if seen[next(iter(xrefs))] >= FILLER_REPEATS}


def book_context(all_rows: dict[int, list[Row]], doc: pymupdf.Document | None = None) -> dict:
    """What the whole book says that a page alone does not: its words (for line-end
    hyphens), whether it marks word breaks with soft hyphens, which math fonts it sets
    without text, and its filler pages. An excerpt carries this as params["book"]."""
    vocab: Counter = Counter()  # without line-end hyphenation fragments
    for rows in all_rows.values():
        continued = False
        for r in rows:
            text = r.text.strip()
            if continued:  # first token is the tail of a hyphenated word
                text = text.split(" ", 1)[1] if " " in text else ""
            continued = text.endswith("-")
            if continued:
                text = text[: text.rfind(" ") + 1] if " " in text else ""
            vocab.update(w.lower() for w in WORD.findall(text))
    # a book that marks its word breaks with soft hyphens prints "-" only where the word has one
    soft = sum(r.text.rstrip().endswith("\xad") for rows in all_rows.values() for r in rows)
    return {"vocabulary": dict(vocab), "soft_breaks": soft >= SOFT_BREAKS_MIN,
            "math_fonts": sorted(unmapped_math_fonts(r for rows in all_rows.values() for r in rows)),
            "filler_pages": sorted(filler_pages(doc)) if doc is not None else []}


class PageReader:
    """Reads the tables of a page and the formulas set in its lines."""

    def __init__(self, doc: pymupdf.Document, params: dict, words, img_dir: Path, stats: Counter):
        self.doc, self.p, self.words, self.img_dir, self.stats = doc, params, words, img_dir, stats
        self.caption_re = re.compile(params["caption_regex"])
        self.at: tuple = (None, 0)  # the page being read, and its number
        self.raw_math: set | bool = set()  # math fonts whose characters the PDF scrambles
        self.near: list[Row] = []  # the lines around a formula drawn from the page
        self.math_images = 100000  # clear of the names the zones give their pictures

    def tables(self, page: pymupdf.Page, free: list[Row], width: float) -> list["Display"]:
        """Ruled tables: rows split into aligned columns, with horizontal rules across them."""
        pitch = self.p["line_pitch"]
        rules = sorted((pymupdf.Rect(d["rect"]) for d in page.get_drawings()
                        if d["rect"].height <= 1.5 and d["rect"].width >= 30), key=lambda r: r.y0)
        multi = [r for r in sorted(free, key=lambda r: r.y0) if len(_cells(r, 0.8)) >= 2
                 and not self._is_caption(r)]  # "Table 7.3   Goal definition framework" is no row
        def framed(a: Row, b: Row) -> bool:
            """Both lines sit between one top rule and one bottom rule, none between them
            (a booktabs table whose one-cell lines, "Part I. Background", leave gaps)."""
            span = lambda ru: ru.x0 <= min(a.x0, b.x0) + 6 and ru.x1 >= max(a.x1, b.x1) - 6  # noqa: E731
            tops = [ru for ru in rules if span(ru) and ru.y0 < a.y0]
            if not tops or not any(span(ru) and ru.y0 > b.y1 for ru in rules):
                return False
            frame = tops[-1]
            between = [ru for ru in rules if a.y1 < ru.y0 < b.y0]
            # at most the rule under the header, as wide as the frame (a narrower one
            # belongs to a table set inside a cell)
            return len(between) <= 1 and all(abs(ru.x0 - frame.x0) < 6 and abs(ru.x1 - frame.x1) < 6
                                             and ru.y0 - frame.y0 < 3 * pitch for ru in between)  # under a header
        groups: list[list[Row]] = []
        for r in multi:
            gap = r.y0 - groups[-1][-1].y1 if groups else None
            if gap is not None and (gap < 1.2 * pitch or framed(groups[-1][-1], r)):
                groups[-1].append(r)
            else:
                groups.append([r])
        out = []
        for g in groups:
            x0, x1 = min(r.x0 for r in g), max(r.x1 for r in g)
            beside = [r for r in free if g[0].y0 - 1 <= r.y0 <= g[-1].y1 and not self._is_caption(r)]
            def fits(ru: pymupdf.Rect) -> bool:  # the rule spans the table, one-cell lines and all
                inside = [r for r in beside if r.x0 >= ru.x0 - 6 and r.x1 <= ru.x1 + 6]
                a, b = min([x0] + [r.x0 for r in inside]), max([x1] + [r.x1 for r in inside])
                return ru.x0 <= x0 + 6 and ru.x1 >= x1 - 6 and ru.width < 1.3 * (b - a) + 30
            own = [ru for ru in rules if fits(ru)
                   and g[0].y0 - 3 * pitch <= ru.y0 <= g[-1].y1 + pitch]  # room for a header above
            caps = [r.y0 for r in free if self._is_caption(r) and r.y0 < g[0].y0]
            own = [ru for ru in own if not any(ru.y0 < y for y in caps)]  # the table above ends there
            size = sorted(r.size for r in g)[len(g) // 2]
            above = [ru for ru in rules if ru.y0 < g[0].y0 and ru not in own and fits(ru)]
            if own and above and not any(above[-1].y0 < y for y in caps) and all(  # a header line of one cell
                    r.size <= size + 0.3 for r in free if above[-1].y0 < r.y0 < g[0].y0) \
                    and g[0].y0 - above[-1].y0 < 6 * pitch:
                own.append(above[-1])
            below = [ru for ru in rules if ru.y0 > g[-1].y1 and ru.x0 <= x0 + 6 and ru.x1 >= x1 - 6]
            if own and below and below[0] not in own and all(  # one-cell lines run on to the bottom rule
                    r.size <= size + 0.3 for r in free if g[-1].y1 < r.y0 < below[0].y0) \
                    and not any(g[-1].y1 < ru.y0 < below[0].y0 for ru in rules):  # no table set between
                own.append(below[0])
            closed = any(ru.y0 < g[0].y0 for ru in own) and any(ru.y0 > g[-1].y1 for ru in own)
            if len(g) < (2 if closed else 3) or not own:  # a header and one row, between rules
                continue
            top, bottom = min(ru.y0 for ru in own), max(ru.y0 for ru in own)
            rx0, rx1 = min(ru.x0 for ru in own), max(ru.x1 for ru in own)
            g = sorted({id(r): r for r in g + [r for r in free if top < r.y0 and r.y1 < bottom + 1
                        and r.x0 >= min(x0, rx0) - 6 and r.x1 <= max(x1, rx1) + 6
                        and not self._is_caption(r)]}.values(), key=lambda r: r.y0)
            if not g:
                continue
            pieces = g  # the page's own rows, which the table takes off the page
            g = _same_lines(g)  # pieces of one line set far apart ("Factor B      Factor B")
            inner = [ru.y0 for ru in own if g[0].y1 < ru.y0 < g[-1].y0]
            head_end = inner[0] if inner else g[0].y0 - 1
            for y in inner[1:]:  # a header of several lines, each ruled off (spanning heads)
                if y - head_end <= 3 * pitch and 1 <= len({round(r.y0) for r in g if head_end < r.y0 < y}) <= 2 \
                        and len({round(r.y0) for r in g if r.y1 <= y + 1}) <= 5 and any(r.y0 > y for r in g):
                    head_end = y
                else:
                    break
            head = [r for r in g if r.y1 <= head_end + 1]
            body = [r for r in g if r.y1 > head_end + 1]
            table = self._columns(head, body, inner)
            if table is not None:
                side = self._side_caption(free, g, min(x0, rx0), top) or self._caption_above(free, g, top)
                if side:
                    table["caption"] = self._lines_runs(side)
                prev = out[-1] if out else None
                if prev is not None and not side and abs(prev.bottom - top) < 1.5 \
                        and len(prev.block["rows"][0]["cells"]) == len(table["rows"][0]["cells"]):
                    # a part of the table above, set off by its rules ("Construct validity")
                    for k, row in enumerate(table["rows"]):
                        row.pop("head", None)
                        row["rule"] = row.get("rule") or k == 0
                        prev.block["rows"].append(row)
                    prev.rows.extend(g)
                    prev.bottom = bottom
                    continue
                out.append(Display(min(r.y0 for r in g + side), "table", pieces + side, table, bottom))
        return out

    def _side_caption(self, free: list[Row], table: list[Row], x0: float, top: float) -> list[Row]:
        """A caption set in the margin beside a table ("Table 2.1 Design type and / qualitative
        vs. quantitative / data in ..."), level with its top rule."""
        beside = sorted((r for r in free if r.x1 < x0 - 6 and top - self.p["line_pitch"] <= r.y0 <= table[-1].y1),
                        key=lambda r: r.y0)
        start = next((k for k, r in enumerate(beside) if self._is_caption(r)), None)
        if start is None or start > 0:
            return []
        lines = [beside[0]]
        for r in beside[1:]:
            if r.y0 - lines[-1].y1 > 0.8 * r.size or self._is_caption(r):
                break
            lines.append(r)
        return lines

    def _caption_above(self, free: list[Row], table: list[Row], top: float) -> list[Row]:
        """A caption set right above the table's top rule ("Table 1 Structure of the book")."""
        pitch = self.p["line_pitch"]
        lines: list[Row] = []
        edge = top + 1
        while len(lines) < 4:  # a caption may run over a few lines
            above = [r for r in free if r not in table and r not in lines and edge - 1.5 * pitch < r.y1 <= edge]
            if not above:
                break
            line = max(above, key=lambda r: r.y1)
            lines.insert(0, line)
            if self._is_caption(line):
                return lines
            edge = line.y0 + 1
        return []

    def _lines_runs(self, lines: list[Row]) -> list[Run]:
        runs = [dict(r) for r in lines[0].runs]
        for r in lines[1:]:
            self.words.append(runs, r.runs)
        self._strip_runs(runs)
        return runs

    def _columns(self, head: list[Row], body: list[Row], inner: list[float]) -> dict | None:
        spans: list[list[float]] = []
        for a, b, _ in sorted((c for r in body for c in _cells(r, 0.8)), key=lambda c: c[0]):
            if spans and a <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        if len(spans) < 2:
            return None
        bounds = [(p[1] + q[0]) / 2 for p, q in zip(spans, spans[1:])]
        col = lambda x: sum(x > b for b in bounds)  # noqa: E731
        def cells_of(r: Row, gap: float) -> list | None:
            row: list[list] = [[] for _ in spans]
            for a, b, chars in _cells(r, gap):
                row[col((a + b) / 2)].extend(chars)
            return row
        rows, x0s, x1s = [], [[] for _ in spans], [[] for _ in spans]
        def runs_of(chars: list, r: Row) -> list:
            if self.raw_math and any(self._unmapped(c) for c in chars):
                return self.math_runs(*self.at, Row(chars, r.dir))
            return build_runs(chars)
        def wraps(prev: dict | None, cells: list) -> bool:
            """The line only carries on cells of the line above: first cell empty, the
            others empty or going on in lower case under text."""
            words = [plain(c) for c in cells]
            if any(x["s"] == "math" for c in cells for x in c):
                return False  # a line of a formula stacked in its cell, not wrapped text
            return bool(prev) and not words[0].strip() and all(
                not w.strip() or (w.lstrip()[:1].islower() and plain(prev["cells"][k]).strip())
                for k, w in enumerate(words))
        def join(prev: dict, cells: list) -> None:
            for k, c in enumerate(cells):
                if c:  # as lines of a paragraph join: "ad-|ministrative" is one word
                    self.words.append(prev["cells"][k], c)
        centres = [(a + b) / 2 for a, b in spans]
        def head_cells(r: Row) -> tuple[list, list[int]]:
            """A header line's cells; one set over several columns, centred between them
            ("Factor A" over all, "Treatment A1" over two), spans them."""
            found = _cells(r, 0.45)
            own: dict[int, list] = {}
            wide: list[tuple[float, list, float, float]] = []
            for a, b, chars in found:
                c, j = (a + b) / 2, col((a + b) / 2)
                lo = bounds[j - 1] if j else float("-inf")
                hi = bounds[j] if j < len(bounds) else float("inf")
                left = [k for k, (sa, _) in enumerate(spans) if abs(a - sa) < 3]  # set flush with a column
                right = [k for k, (_, sb) in enumerate(spans) if abs(b - sb) < 3]
                if a >= lo - 4 and b <= hi + 4 or len(found) == len(spans):
                    own.setdefault(j, []).extend(chars)  # within its column
                elif left or right:
                    own.setdefault((left or right)[0], []).extend(chars)  # wider than its column
                else:
                    wide.append((c, chars, a, b))
            cells: list[list] = [[] for _ in spans]
            span = [1] * len(spans)
            free_cols = [j for j in range(len(spans)) if j not in own]
            parts: dict[int, list[int]] = {}
            for j in free_cols:  # the columns under a spanning cell
                lo = bounds[j - 1] if j else float("-inf")  # the column's room, out to its bounds
                hi = bounds[j] if j < len(bounds) else float("inf")
                under = [w for w, (_, _, a, b) in enumerate(wide) if min(b, hi) - max(a, lo) > 2]
                if under:
                    parts.setdefault(min(under, key=lambda w: abs(wide[w][0] - centres[j])), []).append(j)
            if len(found) == 1 and wide:  # the line's only heading, over the whole table
                parts = {0: list(free_cols)}
            for w in range(len(wide)):
                if w not in parts:  # over no free column: its text joins the nearest column's
                    j = min(range(len(spans)), key=lambda j: abs(centres[j] - wide[w][0]))
                    own.setdefault(j, []).extend(wide[w][1])
            for w, cols in parts.items():
                cols = sorted(cols)
                if len(cols) > 1 and any(cols[i + 1] != cols[i] + 1 for i in range(len(cols) - 1)):
                    cols = [cols[0]]  # not side by side: no span
                cells[cols[0]] = runs_of(wide[w][1], r)
                span[cols[0]] = cols[-1] - cols[0] + 1
                for j in cols[1:]:
                    span[j] = 0
            for j, chars in own.items():
                cells[j] = runs_of(chars, r)
            return cells, span
        last: Row | None = None
        for r in head:
            cells, span = head_cells(r)
            above = rows[-1] if rows else None
            under = above is not None and last is not None and not above.get("span") \
                and not any(last.y1 < y < r.y0 for y in inner) and r.y0 - last.y1 < 0.5 * r.size \
                and all(plain(c).strip() for c, d in zip(above["cells"], cells) if plain(d).strip())
            last = r
            if above is not None and not above.get("span") and (wraps(above, cells) or under):
                join(above, cells)  # "Revised / version", "Degrees of / freedom (DF)"
                continue
            rows.append({"head": True, "cells": cells} | ({"span": span} if any(n != 1 for n in span) else {}))
        lines: list[tuple[dict, Row, list]] = []  # body rows with their line and cell chars
        crowded = [r for r in body if len({col((a + b) / 2) for a, b, _ in _cells(r, 0.8)}) < len(_cells(r, 0.8))]
        if 3 * len(crowded) >= max(len(body), 3):
            return None  # many lines with two cells in one column: not a grid
        for r in body:  # a few (a formula's pieces in a cell) join up in their column
            found = _cells(r, 0.8)
            for a, b, _ in found:
                x0s[col((a + b) / 2)].append(a)
                x1s[col((a + b) / 2)].append(b)
            rule = any(prev.y1 < y < r.y0 for y in inner for prev in body if prev is not r and prev.y1 < r.y0) \
                and any(abs(y - r.y0) < self.p["line_pitch"] for y in inner)
            raw = cells_of(r, 0.8)
            cells = [runs_of(c, r) for c in raw]
            prev = rows[-1] if rows and not rows[-1].get("head") else None
            if not rule and wraps(prev, cells):
                join(prev, cells)  # a cell's text wrapped onto this line
                continue
            rows.append({"cells": cells, "rule": rule})
            lines.append((rows[-1], r, raw))
        if self.raw_math:
            self._stack_formulas(lines)
            rows = [row for row in rows if row.get("cells") is not None]
        spread = lambda v: max(v) - min(v) if v else 0  # noqa: E731
        def wordy(k: int) -> bool:  # sentences that fill the column end at its right edge too
            said = [plain(row["cells"][k]).split() for row in rows if k < len(row["cells"]) and row["cells"][k]]
            return bool(said) and sum(map(len, said)) > 5 * len(said)
        align = ["r" if spread(b) + 1 < spread(a) and not wordy(k) else "l" for k, (a, b) in enumerate(zip(x0s, x1s))]
        return {"t": "table", "rows": rows, "align": align}

    def _stack_formulas(self, lines: list[tuple[dict, Row, list]]) -> None:
        """A formula stacked over several lines of a cell (a fraction, a sum's limits)
        comes out as rows of formula pieces with the first cell empty: draw the cell's
        lines as one formula, in the row whose formula stands above or below them."""
        pitch = self.p["line_pitch"]
        def piece(row: dict) -> bool:
            words = " ".join(x["t"] for c in row["cells"] for x in c if x["s"] != "math").split()
            return (not plain(row["cells"][0]).strip() and len(words) < 3
                    and any(x["s"] == "math" for c in row["cells"] for x in c))
        def extent(k: int) -> tuple[float, float]:  # full glyph boxes: a radical reaches its line
            chars = [c for col in lines[k][2] for c in col if not c.c.isspace()] or lines[k][1].chars
            return min(c.y0 for c in chars), max(c.y1 for c in chars)
        owner: dict[int, int] = {}
        for k, (row, r, _) in enumerate(lines):
            if not piece(row):
                continue
            lo, hi = extent(k)
            best = None
            for j in range(len(lines)):  # the line the formula stands on: the most shared height
                if piece(lines[j][0]):
                    continue
                a, b = extent(j)
                score = min(b, hi) - max(a, lo)  # overlap, or minus the gap between them
                if score > -0.5 * pitch and (best is None or score > best[0]):
                    best = (score, j)
            if best:
                owner[k] = best[1]
        page, pno = self.at
        for j in set(owner.values()):
            group = [j] + [k for k, o in owner.items() if o == j]
            row, line, raw = lines[j]
            for col in range(1, len(raw)):
                if any(lines[k][2][col] for k in group if k != j):
                    chars = [c for k in group for c in lines[k][2][col]]
                    row["cells"][col] = [self._math_image(page, pno, Row(chars, line.dir), chars)]
        for k in owner:
            lines[k][0]["cells"] = None

    @staticmethod
    def _strip_runs(runs: list[Run]) -> None:
        if runs and runs[0]["s"] != "ref":
            runs[0]["t"] = runs[0]["t"].lstrip()
        if runs and runs[-1]["s"] != "ref":
            runs[-1]["t"] = runs[-1]["t"].rstrip()

    def _unmapped(self, c: Char) -> bool:
        """A character of a math font that the PDF gives no true Unicode for: every symbol
        of a symbol font, the punctuation of a math italic one (its letters are right)."""
        if c.font not in self.raw_math or c.c == " ":
            return False
        return bool(SYMBOL_FONT.search(c.font)) or not (c.c.isascii() and c.c.isalnum())  # "ˇ" is β

    def glyph_runs(self, page: pymupdf.Page, pno: int, r: Row) -> list[Run]:
        """The row's runs, with each token holding a glyph the PDF gives no character for
        ("Θ(g(n))", "Σ", "→" in book E) shown as a small image of that token."""
        chars, runs, k = r.chars, [], 0
        while k < len(chars):
            j = k + 1  # a token ends at a space, or at a gap the PDF leaves without one
            while j < len(chars) and chars[j].c.isspace() == chars[k].c.isspace() \
                    and (chars[k].c.isspace() or chars[j].x0 - chars[j - 1].x1 < 0.2 * r.size):
                j += 1
            token = chars[k:j]
            if any(c.c == "\ufffd" for c in token):
                a, b = 0, len(token)  # the token's own punctuation after it stays text
                while b > a + 1 and token[b - 1].c in ".,;:" and token[b - 2].c != "\ufffd":
                    b -= 1
                runs.append(self._math_image(page, pno, r, token[a:b], [r]))
                for x in build_runs(token[b:]):
                    add_run(runs, x["t"], x["s"])
                if j < len(chars) and not chars[j].c.isspace():
                    add_run(runs, " ", "")
            else:
                for x in build_runs(token):
                    add_run(runs, x["t"], x["s"])
                if j < len(chars) and not chars[j].c.isspace() and not token[-1].c.isspace():
                    add_run(runs, " ", "")
            k = j
        return runs

    def math_runs(self, page: pymupdf.Page, pno: int, r: Row) -> list[Run]:
        """The row's runs, with each stretch of scrambled math shown as a small image."""
        chars, runs, k = r.chars, [], 0
        while k < len(chars):
            if chars[k].font not in self.raw_math:
                j = k
                while j < len(chars) and chars[j].font not in self.raw_math:
                    j += 1
                for x in build_runs(chars[k:j]):
                    add_run(runs, x["t"], x["s"])
                k = j
                continue
            j = k  # a stretch of math: its characters, and the spaces between them
            while j < len(chars) and (chars[j].font in self.raw_math
                                      or (chars[j].c == " " and j + 1 < len(chars) and chars[j + 1].font in self.raw_math)):
                j += 1
            seg = chars[k:j]
            lead = len(seg) - len("".join(c.c for c in seg).lstrip())
            body = seg[lead:]
            while body and body[-1].c == " ":
                body = body[:-1]
            if lead:
                add_run(runs, " ", "")
            if any(self._unmapped(c) for c in body):
                runs.append(self._math_image(page, pno, r, body))
            else:
                for x in build_runs(body):
                    add_run(runs, x["t"], x["s"])
            if len(body) + lead < len(seg):
                add_run(runs, " ", "")
            k = j
        return runs

    def _formula(self, page: pymupdf.Page, pno: int, keep: pymupdf.Rect, view: pymupdf.Rect, name: str,
                 drop: list[pymupdf.Rect] = ()) -> Path:
        """A formula as set: vector glyphs (SVG) drawn later in the text's own colour, so
        it reads on any background; a picture where the page is turned."""
        if page.rotation == 0:
            path = self.img_dir / f"{name}.svg"
            m = self.p["body_size"]  # room for big glyphs (radicals, sums) whose boxes reach out
            path.write_text(vector_snippet(self.doc, pno, (keep | view) + (-m, -m, m, m), view, drop))
            return path
        path = self.img_dir / f"{name}.png"
        render_unrotated(page, view, max(self.p["image_dpi"], 300) / 72, 0).save(path)
        return path

    def _math_image(self, page: pymupdf.Page, pno: int, r: Row, chars: list[Char],
                    others: list[Row] = ()) -> Run:
        def ink(c: Char) -> pymupdf.Rect:  # the font's full height reaches into the lines around
            if not c.base or SYMBOL_FONT.search(c.font) and "EX" in c.font.upper():
                return pymupdf.Rect(c.x0, c.y0, c.x1, c.y1)  # big delimiters and radicals
            return pymupdf.Rect(c.x0, max(c.y0, c.base - INK_ASCENT * c.size), c.x1,
                                min(c.y1, c.base + INK_DESCENT * c.size))
        marks = [c for c in chars if not c.c.isspace()] or chars  # a space's box may stand taller
        box = ink(marks[0])
        for c in marks[1:]:
            box |= ink(c)
        box = (box + (-0.5, -0.5, 0.5, 0.5)) & unrotated_rect(page)
        keep = pymupdf.Rect(marks[0].x0, marks[0].y0, marks[0].x1, marks[0].y1)
        for c in marks[1:]:
            keep |= pymupdf.Rect(c.x0, c.y0, c.x1, c.y1)
        mine = {id(c) for c in chars}
        own = [pymupdf.Rect(c.x0, c.y0, c.x1, c.y1) for c in marks]
        drop = [pymupdf.Rect(m_.x0 + 0.3 * (m_.x1 - m_.x0), m_.base - 0.3 * m_.size, m_.x1 - 0.3 * (m_.x1 - m_.x0), m_.base - 0.2 * m_.size)
                for o in others for m_ in o.chars
                if id(m_) not in mine and m_.base and not m_.c.isspace()
                and box.intersects(pymupdf.Rect(m_.x0, m_.y0, m_.x1, m_.y1))]
        for m_ in (m_ for o in self.near for m_ in o.chars):  # the tails of the line above, the heads of the one below
            if not m_.base or m_.c.isspace() or abs(m_.base - r.chars[0].base) < 0.6 * m_.size \
                    or not box.intersects(pymupdf.Rect(m_.x0, m_.y0, m_.x1, m_.y1)):
                continue
            spot = pymupdf.Rect(m_.x0 + 0.3 * (m_.x1 - m_.x0), m_.base - 0.3 * m_.size,
                                m_.x1 - 0.3 * (m_.x1 - m_.x0), m_.base - 0.2 * m_.size)
            if not any(spot.intersects(q) for q in own):
                drop.append(spot)
        path = self._formula(page, pno, keep | box, box, f"p{pno:03d}-m{self.math_images}", drop)
        self.math_images += 1
        self.stats["math_images"] += 1
        em = self.p["body_size"]
        base = max((c.base for c in chars if c.base), default=box.y1)
        alt = " ".join("".join(" " if self._unmapped(c) else c.c for c in chars).split())
        return {"t": alt, "s": "math", "src": f"images/{path.name}",
                "h": round(box.height / em, 2), "va": round(-(box.y1 - base) / em, 2)}

    def _is_caption(self, r: Row) -> bool:
        """'Figure 2.1.' / 'Table 3:' — or a bold label alone, then a plain space
        ('**Fig. 1.1** An illustration', as one publisher sets them)."""
        if self.caption_re.match(r.text.strip()):
            return True
        head = next((x for x in r.runs if x["t"].strip()), None)
        return bool(head and "b" in head["s"] and CAPTION_LABEL.match(head["t"].strip()))

    @staticmethod
    def _caption_part(r: Row) -> list[Run]:
        """A side caption's line, without a figure label level with it ("A histogram   25%")."""
        cells = _cells(r, CAPTION_GAP_EM) if r.horizontal else []
        return build_runs(cells[0][2]) if len(cells) > 1 else r.runs

    def _caption(self, rows: list[Row], k: int, consumed: set[int]) -> list[Run]:
        cap = rows[k]
        runs = [dict(r) for r in self._caption_part(cap)]
        consumed.add(k)
        last = cap
        for j in range(k + 1, len(rows)):
            r = rows[j]
            if cap.horizontal and r.horizontal and j not in consumed and r.x0 > cap.x1 + cap.size \
                    and r.y0 - last.y1 <= 0.8 * cap.size:
                continue  # a label of the figure beside a side caption, not its next line
            if (j in consumed or r.dir != cap.dir or abs(r.size - cap.size) > 0.3
                    or self._is_caption(r)):
                break
            gap = (r.y0 - last.y1) if cap.horizontal else abs(r.x0 - last.x1)
            if gap > 0.8 * cap.size:
                break
            self.words.append(runs, self._caption_part(r))
            consumed.add(j)
            last = r
        self._strip_runs(runs)
        return runs

    def turned_table(self, pno: int, page: pymupdf.Page, rows: list[Row]) -> dict | None:
        """A table set sideways (a landscape page), read from its turned lines, with its
        turned caption. None when they are not a table that can be read."""
        used: set[int] = set()
        cap = next((k for k, r in enumerate(rows) if self._is_caption(r)), None)
        caption = self._caption(rows, cap, used) if cap is not None else []
        rest = [r for k, r in enumerate(rows) if k not in used]
        region = pymupdf.Rect(rest[0].bbox)
        for r in rest[1:]:
            region |= pymupdf.Rect(r.bbox)
        table = self._turned_table(pno, page, (region + (-4, -4, 4, 4)) & unrotated_rect(page))
        if table is not None:
            if not table.get("caption") and caption:
                table["caption"] = caption
            self.stats["turned_tables"] += 1
        return table

    def _turned_table(self, pno: int, page: pymupdf.Page, region: pymupdf.Rect) -> dict | None:
        """The sideways region set upright on a page of its own, and read as a ruled table there."""
        for turn in (-90, 90):
            tmp = pymupdf.open()
            upright = tmp.new_page(width=region.height, height=region.width)
            upright.show_pdf_page(upright.rect, self.doc, pno, clip=region, rotate=turn)
            rows = [r for r in page_rows(upright) if r.horizontal  # not lines the clip cuts through
                    and pymupdf.Rect(r.bbox) in upright.rect + (-1, -1, 1, 1)]
            if len(rows) < TURNED_MIN_ROWS // 3:
                continue
            raw, at = self.raw_math, getattr(self, "at", None)
            self.raw_math = False  # no formula pictures from the borrowed page
            try:
                found = self.tables(upright, rows, upright.rect.width)
            finally:
                self.raw_math, self.at = raw, at
            if len(found) == 1 and len(found[0].rows) >= 0.6 * len(rows):
                return found[0].block
            return None
        return None

    def grid_table(self, page: pymupdf.Page, region: pymupdf.Rect, rows: list[Row],
                    consumed: set[int]) -> dict | None:
        """A drawing made only of horizontal and vertical lines, with text in its boxes, is a
        table set as a grid: the lines give its columns and rows; a cell's lines join where
        they only wrap and keep their breaks between items."""
        drawn = [d for d in page.get_drawings()  # a rule has no height: pad it, or it meets nothing
                 if (pymupdf.Rect(d["rect"]) + (-1, -1, 1, 1)).intersects(region + (-2, -2, 2, 2))]
        if not drawn or any(i[0] not in ("l", "re") for d in drawn for i in d["items"]):
            return None
        flat = [pymupdf.Rect(d["rect"]) for d in drawn]
        hs = [r for r in flat if r.height <= 1.5 and r.width >= 20]
        vs = [r for r in flat if r.width <= 1.5 and r.height >= 8]
        if len(hs) + len(vs) < len(flat) or len(hs) < 3 or len(vs) < 2:
            return None  # other marks than ruling
        def cluster(vals: list[float]) -> list[float]:
            out: list[float] = []
            for v in sorted(vals):
                if not out or v - out[-1] > 2:
                    out.append(v)
            return out
        xs = cluster([r.x0 for r in vs] + [min(r.x0 for r in hs), max(r.x1 for r in hs)])
        ys = cluster([r.y0 for r in hs])
        if len(xs) < 3 or len(ys) < 3:
            return None
        grid = pymupdf.Rect(xs[0], ys[0], xs[-1], ys[-1])
        inside = [k for k, r in enumerate(rows) if r.horizontal and pymupdf.Rect(r.bbox).intersects(grid)]
        if not inside:
            return None
        if any(k not in consumed and k not in inside and r.horizontal
               and pymupdf.Rect(r.bbox).intersects(region) for k, r in enumerate(rows)):
            return None  # text around the ruling: a picture with boxes in it, not a table
        ncol, nrow = len(xs) - 1, len(ys) - 1
        cell_lines: list[list[list[list[Char]]]] = [[[] for _ in range(ncol)] for _ in range(nrow)]
        for k in sorted(inside, key=lambda k: rows[k].y0):
            r = rows[k]
            mid = (r.y0 + r.y1) / 2
            band = next((i for i in range(nrow) if ys[i] <= mid <= ys[i + 1]), None)
            if band is None:
                continue
            parts: dict[int, list[Char]] = {}
            for c in r.chars:
                cx = (c.x0 + c.x1) / 2
                col = next((j for j in range(ncol) if xs[j] <= cx <= xs[j + 1]), None)
                if col is not None:
                    parts.setdefault(col, []).append(c)
            for col, chars in parts.items():
                if "".join(c.c for c in chars).strip():
                    cell_lines[band][col].append(chars)
        # each column's measure: its right rule, less the padding the text keeps from its left rule
        pads = [min((chars[0].x0 for band in cell_lines for chars in band[j] if chars), default=xs[j]) - xs[j]
                 for j in range(ncol)]
        col_right = [xs[j + 1] - max(pads[j], 0) for j in range(ncol)]
        out_rows = []
        for i in range(nrow):
            cells = []
            for j in range(ncol):
                runs: list[Run] = []
                lines = cell_lines[i][j]
                for n, chars in enumerate(lines):
                    text = "".join(c.c for c in chars)
                    for x in build_runs([c for c in chars]):
                        add_run(runs, x["t"], x["s"])
                    if n + 1 < len(lines):  # a wrapped line keeps the space it broke at, or goes on in lower case
                        nxt = "".join(c.c for c in lines[n + 1]).lstrip()
                        wrapped = text != text.rstrip() or text.rstrip().endswith("-") or nxt[:1].islower() \
                            or not _word_fits(chars, lines[n + 1], col_right[j])
                        if text.rstrip().endswith("-") and wrapped:
                            runs[-1]["t"] = runs[-1]["t"].rstrip()
                        elif wrapped:
                            runs[-1]["t"] = runs[-1]["t"].rstrip() + " "
                        else:
                            runs[-1]["t"] = runs[-1]["t"].rstrip()
                            add_run(runs, "\n", "")  # the next item of a list in the cell
                self._strip_runs(runs)
                cells.append(runs)
            if any(plain(c).strip() for c in cells):
                out_rows.append({"cells": cells})
        if len(out_rows) < 2:
            return None
        first = [c for chars in (l for row in cell_lines[0] for l in row) for c in chars if not c.c.isspace()]
        if first and all(c.flags & 16 or "bold" in c.font.lower() for c in first):
            out_rows[0]["head"] = True  # a header in bold
        consumed.update(inside)
        self.stats["grid_tables"] = self.stats.get("grid_tables", 0) + 1
        span = xs[-1] - xs[0]  # column widths as printed, so readers need not guess them
        widths = [round(100 * (xs[j + 1] - xs[j]) / span, 1) for j in range(ncol)]
        return {"t": "table", "rows": out_rows, "align": ["l"] * ncol, "grid": True, "widths": widths}


def _demote_refs(node: object, numbers: frozenset | None = None) -> None:
    """Superscript digits that no footnote of their section answers are exponents ("s²"),
    not note refs."""
    if isinstance(node, dict):
        if "notes" in node and "blocks" in node:
            numbers = frozenset(n["n"] for n in node["notes"])
            _demote_repeated_refs(node["blocks"], node["notes"])
        if node.get("s") == "ref" and numbers is not None and node["t"] not in numbers:
            node["s"] = "sup"
        for v in node.values():
            _demote_refs(v, numbers)
    elif isinstance(node, list):
        for v in node:
            _demote_refs(v, numbers)


def _ref_runs(node: object, out: list[dict]) -> list[dict]:
    if isinstance(node, dict):
        if node.get("s") == "ref":
            out.append(node)
        for v in node.values():
            _ref_runs(v, out)
    elif isinstance(node, list):
        for v in node:
            _ref_runs(v, out)
    return out


def _demote_repeated_refs(blocks: list[dict], notes: list[dict]) -> None:
    """A note number met twice in a section ("…ambiguity.²" and "O(n²)" after note 3,
    or "O(log² n)" in note 2 itself): the one that falls in the run of notes is the
    ref, the others are exponents."""
    refs = _ref_runs([blocks, notes], [])
    nums = [int(r["t"]) if r["t"].isdigit() else None for r in refs]
    seen: dict[int, list[int]] = {}
    for i, n in enumerate(nums):
        if n is not None:
            seen.setdefault(n, []).append(i)
    for n, where in seen.items():
        if len(where) < 2:
            continue
        def fits(i: int) -> int:
            return (i > 0 and nums[i - 1] == n - 1) + (i + 1 < len(nums) and nums[i + 1] == n + 1)
        keep = max(where, key=lambda i: (fits(i), -i))
        for i in where:
            if i != keep:
                refs[i]["s"] = "sup"


def _heading_case(doc: dict, cases: dict[str, str]) -> list[dict]:
    """Small-caps headings come out lowercase ('the hitler time'); restoring the
    capitals of proper nouns needs judgement, so it goes to review/overrides."""
    review = []
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            if b["t"] != "h2" or b.get("style") == "sized":
                continue
            text = " ".join(plain(b["runs"]).split())
            if not any(ch.isalpha() for ch in text) or any(ch.isupper() for ch in text):
                continue
            fixed = cases.get(text)
            if fixed is None:
                fixed = text[:1].upper() + text[1:]
                review.append({"type": "heading_case", "key": text, "default": fixed, "section": sec["title"]})
            b["runs"] = [{"t": fixed, "s": "sc"}]
    return review


def _apply_replacements(doc: dict, rules: list[dict]) -> None:
    """Model/hand fixes: [{"find": "...", "replace": "..."}] applied inside runs."""
    if not rules:
        return
    for sec in doc["sections"]:
        all_runs = [b.get("runs") or b.get("caption") or [] for b in sec["blocks"]]
        all_runs += [n["runs"] for n in sec["notes"]]
        for runs in all_runs:
            for run in runs:
                for rule in rules:
                    run["t"] = run["t"].replace(rule["find"], rule["replace"])


