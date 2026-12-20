"""Stage 2: turn PDF pages into a reflowable document model (``document.json``).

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

from pdf2epub import frontmatter
from pdf2epub.model import Run, add_run, copy_runs, plain
from pdf2epub.textline import Row, build_runs, document_rows
from pdf2epub.vector import figure_regions, is_label, page_art

PROSE_WORD = re.compile(r"(?<!\S)[a-z]{4,}[,.;:]?(?!\S)")
BOX_LABEL = re.compile(r"\s*(Exercise|Problem|Example|Theorem|Lemma|Proposition|Corollary|Definition|Remark|Note)\s+\d+(\.\d+)*\b", re.I)
INDEX_LOCATOR_END = re.compile(r"(\d|\b[ivxlc]+)\s*$")  # an index line ending with its page numbers
FILLER_REPEATS = 3  # textless pages sharing one picture before it counts as filler
SOFT_BREAKS_MIN = 20  # line-end soft hyphens that show the book marks its word breaks that way
URL_BREAK = r"(https?:|www\.)\S*[/.\-_]"  # a web address broken at the end of a line
BIBLIO_TITLE = re.compile(r"^(references|bibliography|works cited|sources|literature)$", re.I)
INDEX_TITLE = re.compile(r"^(general |subject )?index$", re.I)
EQ_TAG = re.compile(r"\(\d+\)\s*$")
MATH_FONT = re.compile(r"^(MT(SYN|MI|EX)|CM(MI|SY|EX)|MSAM|MSBM|Symbol|MathematicalPi)", re.I)
PAREN_ITEM = re.compile(r"\s*\(")  # an item marker in parentheses, which a reference can look like
ITEM_START = re.compile(r"\s*(?:[•◦▪‣◆♦●■]|\((?:[a-z]|[ivx]{1,4}|\d{1,2})\))\s")
BULLET = re.compile(r"\s*[•◦▪‣◆♦●■]\s")  # the mark of an unordered list item
TAB_ITEM = re.compile(r"\s*(?:\d{1,2}|[a-z])\.?\t")  # "1.<tab>", "a.<tab>": the tab sets the hanging indent


def is_item(r: Row) -> bool:
    """Does the row open a list item ("• ...", "(a) ...", "1.<tab>...")?"""
    return bool(ITEM_START.match(r.text) or TAB_ITEM.match("".join(c.c for c in r.chars)))

WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")


@dataclass
class Figure:
    y: float
    images: list[dict]
    caption: list[Run]
    number: str = ""
    y1: float = 0.0  # bottom edge, so that text above and below it is not split by its gap


def _content(blocks: list[dict]) -> list[dict]:
    """Blocks without page-break markers (which sit between any two blocks)."""
    return [b for b in blocks if b["t"] != "pb"]


def _insert_run(runs: list[Run], pos: int, run: Run) -> None:
    """Insert a run at a character offset of the runs' text, splitting a run if needed."""
    at = 0
    for k, r in enumerate(runs):
        if pos <= at + len(r["t"]):
            cut = pos - at
            if 0 < cut < len(r["t"]):
                runs[k:k + 1] = [dict(r, t=r["t"][:cut]), run, dict(r, t=r["t"][cut:])]
            else:
                runs.insert(k + (cut > 0), run)
            return
        at += len(r["t"])
    runs.append(run)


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
    for i, rows in enumerate(document_rows(Path(doc.name))):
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


def hangs_under(x0: float, x1: float, last: str, r: Row, left: float, right: float,
                indent: float) -> bool:
    """A line set deeper than the indented line above it (x0..x1, ending in `last`), which
    it goes on from: "Chapter 4: ... of Child / Development, ...". That line opened its
    paragraph indented, no sentence ends on it, and this line's first word would not fit there."""
    if not (x0 > left + 0.5 * indent and r.x0 > x0 + 0.5 * indent):
        return False
    words = r.text.split()
    if not (last.isalpha() or last in ",:;") or not re.match(r"[^\W\d_]{2}", words[0] if words else ""):
        return False  # words on both sides: not the pieces of a display formula
    per_char = (r.x1 - r.x0) / max(len(r.text), 1)
    return bool(words) and x1 + per_char * (len(words[0]) + 1) > right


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


class Extractor:
    def __init__(self, pdf_path: Path, params: dict, overrides: dict, out_dir: Path,
                 drop_filler: bool = False):
        self.doc = pymupdf.open(pdf_path)
        self.pdf_path = pdf_path
        self.p = params
        self.overrides = overrides
        self.out_dir = out_dir
        self.img_dir = out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        for old in self.img_dir.glob("*.*"):  # images are regenerated on every run
            old.unlink()
        self.caption_re = re.compile(params["caption_regex"])
        self.boiler_re = [re.compile(x) for x in params["boilerplate"]]
        self.boiler_styles = {(s["font"], s["size"]) for s in params.get("boilerplate_styles", [])}
        self.head_levels = {(h["font"], h["size"]): h["level"] for h in params.get("section_heads", [])}
        self.hyphen_overrides = {k.lower(): v for k, v in overrides.get("hyphenation", {}).items()}
        self.suffixes = set(params.get("hyphen_suffixes", []))
        self.review: dict[str, dict] = {}
        self.stats: Counter = Counter()
        # flow state
        self.sections = [Section("s00")]
        self.cur: dict | None = None  # open paragraph block
        self.cur_meta: dict = {}
        self.pending_figs: list[dict] = []
        self.pending_label, self.pending_label_page = "", -1
        self.last_note: dict | None = None
        self.after_break = False  # next body paragraph follows a quote/figure
        self.prev_row: tuple | None = None  # (page, y1, x1, right, size, last char) of the last body row
        self.fig_spans: list[tuple[float, float]] = []  # vertical extent of this page's figures
        self.item_x: float | None = None  # x0 of the open list item's marker
        self._index_tail = ""  # text of the last index line read
        self.page_labels = page_labels(self.doc, self.p)
        self.filler_pages = filler_pages(self.doc) if drop_filler else set()
        self.pb_inline: str | None = None  # page number to mark where the open paragraph continues
        self.pb_block: str | None = None  # page number to mark before the next block
        self.open_box: tuple[str, int] | None = None  # (box id, page) of a box reaching the page foot

    # ------------------------------------------------------------------ driver
    def run(self) -> tuple[dict, list[dict]]:
        skip = set(self.p.get("skip_pages", []))
        cover = self.p.get("cover_page")
        front_roles = self.p.get("front_matter", {})
        skip |= {int(p) for p in front_roles}  # front pages are laid out apart (or dropped)
        rows_by_page = dict(enumerate(document_rows(self.pdf_path)))
        all_rows = {i: rows for i, rows in rows_by_page.items() if i not in skip and i != cover}
        self.vocab = self._vocabulary(all_rows)
        self.compound_parts = Counter(part for w, n in self.vocab.items() if "-" in w for part in w.split("-"))
        # a book that marks its word breaks with soft hyphens prints "-" only where the word has one
        soft = sum(r.text.rstrip().endswith("\xad") for rows in all_rows.values() for r in rows)
        self.soft_breaks = soft >= SOFT_BREAKS_MIN
        cover_src = self._save_cover(cover) if cover is not None else None
        front = frontmatter.build_pages(self.doc, rows_by_page, front_roles, self.p["body_size"],
                                        self.p["image_dpi"], self.img_dir)
        for i, rows in all_rows.items():
            self._page(i, rows)
        self._close_para()
        if self.pb_block:
            self._emit({"t": "pb", "n": self.pb_block})
        self._flush_figs()
        sections = [s for s in self.sections if s.blocks or s.notes]
        doc = {
            "metadata": self.p["metadata"],
            "cover": cover_src,
            "sections": [s.__dict__ for s in sections],
            "stats": dict(self.stats),
        }
        if front:
            doc["front"] = front
        return doc, list(self.review.values())

    def _vocabulary(self, all_rows: dict[int, list[Row]]) -> Counter:
        """Word counts from the book itself, without line-end hyphenation fragments."""
        vocab: Counter = Counter()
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
        return vocab

    # ------------------------------------------------------------------ pages
    def _page(self, pno: int, rows: list[Row]) -> None:
        page = self.doc[pno]
        label = self.page_labels[pno]
        if label:  # the printed page starts here: mark it (epub:type="pagebreak")
            if self.pb_inline or self.pb_block:  # a page with nothing on it
                self._emit({"t": "pb", "n": self.pb_inline or self.pb_block})
                self.pb_inline = self.pb_block = None
            if self.cur is not None:
                self.pb_inline = label
            else:
                self.pb_block = label
        if pno in self.filler_pages:
            self.stats["filler_pages"] += 1  # a blank page with only the publisher's logo
            return
        rows = [r for r in rows if not self._is_boilerplate(r)]
        figures, consumed = self._figures(pno, page, rows)
        rows = [r for k, r in enumerate(rows) if k not in consumed]
        dropped = [r for r in rows if not r.horizontal]
        if dropped:
            self.stats["dropped_vertical_rows"] += len(dropped)
        rows = [r for r in rows if r.horizontal]

        left = self._margin(pno, rows, "left")
        right = self._margin(pno, rows, "right")
        body_rows = [r for r in rows if self._kind_size(r) == "body"]
        last_body_y = max((r.y1 for r in body_rows), default=0)

        frames = page_art(page, rows, self.p.get("vector_min_segments", 3))[1]
        self.fig_spans = [(f.y, max(f.y, f.y1)) for f in figures]
        box_of = {}
        for r in rows:
            for k, fr in enumerate(frames):
                if pymupdf.Rect(r.bbox) in fr + (-2, -2, 2, 2):
                    box_of[id(r)] = k
        margins = {}  # text inside a box is measured against the box's own text edges
        for k in range(len(frames)):
            inside = [r for r in rows if box_of.get(id(r)) == k]
            if inside:
                margins[k] = (min(r.x0 for r in inside), max(r.x1 for r in inside))

        items: list[tuple[float, str, object]] = [(f.y, "fig", f) for f in figures]
        kinds = {id(r): self._classify(r, left, right, last_body_y) for r in rows}
        for r in self._body_quotes(rows, kinds, left, right, box_of):
            kinds[id(r)] = "small"  # laid out like a quotation in small type
        if BIBLIO_TITLE.match(self._page_title(rows, kinds)):
            left = min((r.x0 for r in rows if kinds[id(r)] == "body"), default=left)
            for r in rows:  # entries with a hanging indent, as in a bibliography in small type
                if kinds[id(r)] == "body":
                    kinds[id(r)] = "small"
        for blk in self._display_blocks(pno, page, rows, kinds, left, right, box_of):
            items.append((blk.y0, blk.kind, blk))
            for r in blk.rows:
                kinds[id(r)] = None
        for r in rows:
            if kinds[id(r)] is not None:
                items.append((r.y0, kinds[id(r)], r))
        items.sort(key=lambda t: (t[0], t[2].x0 if isinstance(t[2], Row) else 0))

        pitch = self.p["line_pitch"]
        box_ids = {k: f"{pno}-{k}" for k in range(len(frames))}
        for k, fr in enumerate(frames):
            # a box split by a page break continues at the top of the next page
            if self.open_box and self.open_box[1] == pno - 1 and fr.y0 < self.p["header_ymax"] + 2 * pitch:
                first = min((r for r in rows if box_of.get(id(r)) == k), key=lambda r: r.y0, default=None)
                if first is None or not BOX_LABEL.match(first.text):  # "Exercise 2.6" opens a new box
                    box_ids[k] = self.open_box[0]
        self.open_box = next(((box_ids[k], pno) for k, fr in enumerate(frames)
                              if fr.y1 > self.p["body_bottom"] - 2 * pitch), None)

        if self._index_page(items):
            for _, kind, obj in items:
                if kind == "h1":
                    self._on_h1(obj, left, right, pno)
            self._index_rows([r for r in rows if kinds.get(id(r)) != "h1"], left, right)
            return

        k = 0
        while k < len(items):
            _, kind, obj = items[k]
            first = obj.rows[0] if isinstance(obj, Display) else obj
            box = box_of.get(id(first)) if isinstance(first, Row) else None
            box_id = box_ids[box] if box is not None else None
            if self.cur is not None and self.cur.get("box") != box_id:
                self._close_para()  # never join text across a box edge
            l, r_ = margins.get(box, (left, right))
            if kind == "small":  # consecutive small rows are laid out as a group
                group = [obj]
                while k + 1 < len(items) and items[k + 1][1] == "small" \
                        and box_of.get(id(items[k + 1][2])) == box:
                    k += 1
                    group.append(items[k][2])
                self._small_group(group, l, r_, pno)
            else:
                getattr(self, f"_on_{kind}")(obj, l, r_, pno)
            if box_id and self.cur is not None:
                self.cur.setdefault("box", box_id)
            if box_id and isinstance(obj, Display):
                obj.block.setdefault("box", box_id)
            k += 1

    def _body_quotes(self, rows: list[Row], kinds: dict, left: float, right: float,
                     box_of: dict) -> list[Row]:
        """Block quotations set in body type: two or more consecutive lines indented on
        both sides (same left edge inside the text block, right edge short of the margin),
        plus a flush-right source line under them."""
        indent, pitch = self.p["para_indent"], self.p["line_pitch"]
        body = sorted((r for r in rows if kinds[id(r)] == "body" and id(r) not in box_of), key=lambda r: r.y0)
        quoted: list[Row] = []
        k = 0
        while k < len(body):
            first = body[k]
            run = [first]
            above = body[k - 1] if k else None
            # lines hanging under a list item ("2. Take an example... / and discuss...") continue it
            under_item = above is not None and is_item(above) and first.y0 - above.y1 < 0.6 * pitch
            if left + 0.5 * indent < first.x0 < left + 3 * indent and not is_item(first):
                while k + len(run) < len(body):
                    nxt = body[k + len(run)]
                    if abs(nxt.x0 - first.x0) > 1 or nxt.y0 - run[-1].y1 > 0.6 * pitch:
                        break
                    run.append(nxt)
            edge = max(r.x1 for r in run)
            if len(run) >= 2 and not under_item and edge < right - 0.5 * indent \
                    and all(abs(r.x1 - edge) < 2 for r in run[:-1]):
                quoted += run
                nxt = body[k + len(run)] if k + len(run) < len(body) else None
                if nxt is not None and abs(nxt.x1 - edge) < 2 and nxt.x0 > first.x0 + 4 * nxt.size \
                        and nxt.y0 - run[-1].y1 < 0.6 * pitch:
                    quoted.append(nxt)  # "(Robbins, 2005, p. 140)"
                    run.append(nxt)
            k += len(run)
        return quoted

    def _page_title(self, rows: list[Row], kinds: dict) -> str:
        """Title of the section this page belongs to: a chapter title on the page, else
        the title of the section that is open."""
        heads = [r.text for r in rows if kinds.get(id(r)) == "h1"]
        return (heads[0] if heads else (self.sections[-1].title if self.sections else "")).strip()

    def _index_page(self, items: list) -> bool:
        """A page of the back-of-book index (the section titled "Index")."""
        heads = [obj.text for _, kind, obj in items if kind == "h1"]
        title = heads[0] if heads else (self.sections[-1].title if self.sections else "")
        return bool(INDEX_TITLE.match(title.strip()))

    def _index_rows(self, rows: list[Row], left: float, right: float) -> None:
        """Index entries set in two columns: split rows that the two columns share, read
        the left column then the right, and take the entry level from the indent
        (entry, sub-entry, or turnover line continuing the entry above)."""
        mid = (left + right) / 2
        cols: list[list[Row]] = [[], []]
        for r in rows:
            for side in (0, 1):
                chars = [c for c in r.chars if ((c.x0 + c.x1) / 2 >= mid) == bool(side)]
                while chars and chars[0].c.isspace():
                    chars.pop(0)
                while chars and chars[-1].c.isspace():
                    chars.pop()
                if chars:
                    piece = Row(chars, r.dir)
                    piece.runs = build_runs(chars)
                    cols[side].append(piece)
        if self.pb_block:
            self._emit({"t": "pb", "n": self.pb_block})
            self.pb_block = None
        blocks = self._section().blocks
        for col in cols:
            col.sort(key=lambda r: r.y0)
            if not col:
                continue
            origin = min(r.x0 for r in col)
            pitch = sorted(b.y0 - a.y0 for a, b in zip(col, col[1:]))[len(col) // 2 - 1] if len(col) > 2 else 0
            prev_y = None
            for r in col:
                off = r.x0 - origin
                gap = prev_y is not None and pitch and r.y0 - prev_y > 1.5 * pitch
                prev_y = r.y0
                content = _content(blocks)
                last = content[-1] if content and content[-1]["t"] == "ix" else None
                deep = off > 0.75 * r.size
                # the deepest indent is either a turnover line or a sub-sub-entry: an entry
                # line that already ended with its page numbers is not continued
                if deep and last is not None and not gap and not INDEX_LOCATOR_END.search(self._index_tail):
                    self._append_line_raw(last["runs"], copy_runs(r.runs))  # turnover line ("self-|regulation")
                    self._index_tail = r.text
                    continue
                self._index_tail = r.text
                level = 2 if deep else (1 if off > 0.25 * r.size else 0)
                block = {"t": "ix", "level": level, "runs": copy_runs(r.runs)}
                if gap and level == 0:
                    block["gap"] = True  # blank line between letter groups
                blocks.append(block)

    def _is_boilerplate(self, r: Row) -> bool:
        if (r.font, r.size) in self.boiler_styles:
            return True
        text = r.text.strip()
        if any(rx.match(text) for rx in self.boiler_re):
            return True
        if frontmatter.BLANK.match(text):
            return True  # "This page intentionally left blank"
        if r.horizontal and r.y1 <= self.p["header_ymax"]:
            return True  # running head + page number
        if re.fullmatch(r"\d+|[ivxlc]+", text) and r.y0 > self.p["body_bottom"] + 0.5 * self.p["line_pitch"]:
            return True  # page number at the foot of chapter openings
        return False

    def _margin(self, pno: int, rows: list[Row], side: str) -> float:
        body = [r for r in rows if self._kind_size(r) == "body"]
        key = "even" if pno % 2 == 0 else "odd"
        default = self.p[f"{side}_margin"][key]
        if len(body) < 5:
            return default
        values = [round(r.x0) if side == "left" else round(r.x1) for r in body]
        best = Counter(values).most_common(1)[0][0]
        return best if abs(best - default) < 3 * self.p["para_indent"] else default

    def _kind_size(self, r: Row) -> str:
        if abs(r.size - self.p["body_size"]) <= 0.6:
            return "body"
        return "other"

    def _classify(self, r: Row, left: float, right: float, last_body_y: float) -> str:
        p = self.p
        text = r.text.strip()
        note_size = p.get("note_size")
        if note_size and abs(r.size - note_size) <= 0.4 and r.y0 >= last_body_y - 1:
            return "note"
        if re.fullmatch(r"\d+", text) and r.size >= p["chapter_number_min_size"]:
            return "chapnum"
        level = self.head_levels.get((r.font, r.size))
        if level and any(ch.isalpha() for ch in text):
            return f"h{level}"  # a section heading style (set mid-page, see analyze)
        if r.size >= p["heading_min_size"]:
            return "h1"
        center_off = abs((r.x0 + r.x1) / 2 - (left + right) / 2)
        if (
            center_off < 0.05 * (right - left)
            and r.x0 > left + 2 * p["para_indent"]
            and r.size >= 0.85 * p["body_size"]
            and (r.style_share("sc") > 0.7 or r.style_share("b") > 0.7)
        ):
            return "h2"
        if self._kind_size(r) == "body":
            return "body"
        return "small"

    # ------------------------------------------------------------------ flow
    def _section(self) -> Section:
        return self.sections[-1]

    def _emit(self, block: dict) -> None:
        if self.pb_block and block["t"] != "pb":
            label, self.pb_block = self.pb_block, None
            self._section().blocks.append({"t": "pb", "n": label})
        self._section().blocks.append(block)

    def _close_para(self) -> None:
        if self.cur is not None:
            self._strip_runs(self.cur["runs"])
            self._emit(self.cur)
            self.cur = None
            if self.pb_inline:  # the paragraph ended with the previous page
                self.pb_block, self.pb_inline = self.pb_inline, None
            self._flush_figs()

    def _flush_figs(self) -> None:
        for f in self.pending_figs:
            self._emit(f)
            self.after_break = True
        self.pending_figs = []

    def _on_eq(self, d: "Display", *_: object) -> None:
        self._close_para()
        self._emit(d.block)
        self.after_break = True

    _on_signature = _on_eq

    def _display_blocks(self, pno: int, page: pymupdf.Page, rows: list[Row], kinds: dict,
                        left: float, right: float, box_of: dict) -> list["Display"]:
        """Display equations and flush-right blocks (signatures): body-size rows set well
        inside the text block, grouped while they touch vertically."""
        indent, pitch = self.p["para_indent"], self.p["line_pitch"]
        free = [r for r in rows if kinds[id(r)] in ("body", "small") and id(r) not in box_of
                and r.horizontal and not is_item(r)]
        tables = self._tables(page, free, right - left)
        in_table = {id(r) for t in tables for r in t.rows}
        free = [r for r in free if id(r) not in in_table]
        # lines hanging under a list item, or ending a word split at the line above, are not displays
        flow = sorted((r for r in rows if kinds[id(r)] == "body"), key=lambda r: r.y0)
        held: set[int] = set()
        for above, r in zip(flow, flow[1:]):
            continues = (is_item(above) or re.search(r"[\xad-]\s*$", above.text)
                         or hangs_under(above.x0, above.x1, above.text.rstrip()[-1:], r, left, right, indent)
                         or (id(above) in held and abs(r.x0 - above.x0) < 1))  # the item's next lines
            if r.y0 - above.y1 < 0.6 * pitch and continues:
                held.add(id(r))
        seeds = [r for r in free if kinds[id(r)] == "body" and r.x0 > left + 2 * indent and id(r) not in held]
        strokes = [pymupdf.Rect(d["rect"]) + (0, -0.5, 0, 0.5) for d in page.get_drawings()
                   if d["rect"].height <= 1.5 and d["rect"].width < 0.9 * (right - left)]
        groups: list[list[Row]] = []
        for r in sorted(seeds, key=lambda r: r.y0):
            if groups and r.y0 < max(g.y1 for g in groups[-1]) + 0.5 * pitch:
                groups[-1].append(r)
            else:
                groups.append([r])
        taken = {id(r) for g in groups for r in g}
        for g in groups:  # grow: stacked numerators/denominators, sub/superscript rows, bars
            for _ in range(3):
                region = pymupdf.Rect(g[0].bbox)
                for r in g[1:]:
                    region |= pymupdf.Rect(r.bbox)
                for st in strokes:
                    if st.intersects(region + (0, -0.4 * pitch, 0, 0.4 * pitch)) \
                            and st.x0 >= region.x0 - 2 * indent and st.x1 <= region.x1 + 2 * indent:
                        region |= st
                for r in free:
                    if id(r) not in taken and (r.x0 > left + 2 * indent or r.x1 < right - 2 * indent
                                               or not PROSE_WORD.search(r.text)) \
                            and pymupdf.Rect(r.bbox).intersects(
                                region + (-2 * indent, -0.3 * pitch, 2 * indent, 0.3 * pitch)):
                        g.append(r)
                        taken.add(id(r))
            g.sort(key=lambda r: (r.y0, r.x0))
        out = list(tables)
        for k, g in enumerate(groups):
            members = {id(r) for r in g}
            top, bottom = min(r.y0 for r in g), max(r.y1 for r in g)
            if any(id(r) not in members and min(r.y1, bottom) - max(r.y0, top) > 0.4 * (r.y1 - r.y0)
                   for r in rows):
                continue  # shares its line with running text: inline math, not a display
            text = " ".join(r.text.strip() for r in g)
            if len(PROSE_WORD.findall(text)) >= 4 and not all(abs(r.x1 - right) < 2 for r in g):
                continue  # an inline fraction split off running text
            letters = sum(c.isalpha() for c in text) / max(len(text.replace(" ", "")), 1)
            if all(abs(r.x1 - right) < 2 for r in g) and letters > 0.6 and not EQ_TAG.search(text) \
                    and not any(MATH_FONT.search(c.font) for r in g for c in r.chars):
                runs: list[Run] = []
                for r in g:  # flush-right lines keep their breaks
                    if runs:
                        add_run(runs, "\n", "")
                    runs.extend(copy_runs(r.runs))
                out.append(Display(g[0].y0, "signature", g, {"t": "p", "cls": "signature", "runs": runs}))
                continue
            region = pymupdf.Rect(g[0].bbox)
            for r in g[1:]:
                region |= pymupdf.Rect(r.bbox)
            bars = [st for st in strokes if st.intersects(region + (0, -0.4 * pitch, 0, 0.4 * pitch))
                    and st.x0 >= region.x0 - 2 * indent and st.x1 <= region.x1 + 2 * indent]
            for st in bars:
                region |= st
            simple = (len(g) == 1 and not bars and "\ufffd" not in text
                      and not any(c.font.startswith("MTEX") or c.c == "\ufffd" for c in g[0].chars))
            if simple:
                block = {"t": "p", "cls": "eq", "runs": copy_runs(g[0].runs)}
                runs = block["runs"]
                m = EQ_TAG.search(runs[-1]["t"]) if runs else None
                if m:  # "(3)": the equation number sits at the right margin
                    block["tag"] = m.group(0).strip()
                    runs[-1]["t"] = runs[-1]["t"][:m.start()].rstrip()
                    if not runs[-1]["t"]:
                        runs.pop()
                out.append(Display(g[0].y0, "eq", g, block))
                continue
            region = (region + (-3, -3, 3, 3)) & unrotated_rect(page)
            pix = render_unrotated(page, region, max(self.p["image_dpi"], 300) / 72, 0)
            path = self.img_dir / f"p{pno:03d}-eq{k}.png"
            pix.save(path)
            alt = " ".join(text.replace("\ufffd", " ").split())
            img = {"src": f"images/{path.name}", "w": pix.width, "h": pix.height,
                   "width_em": round(region.width / self.p["body_size"], 2)}
            out.append(Display(g[0].y0, "eq", g, {"t": "eq", "img": img, "alt": alt}))
            self.stats["equation_images"] += 1
        return out

    _on_table = _on_eq

    def _tables(self, page: pymupdf.Page, free: list[Row], width: float) -> list["Display"]:
        """Ruled tables: rows split into aligned columns, with horizontal rules across them."""
        pitch = self.p["line_pitch"]
        rules = sorted((pymupdf.Rect(d["rect"]) for d in page.get_drawings()
                        if d["rect"].height <= 1.5 and d["rect"].width >= 30), key=lambda r: r.y0)
        multi = [r for r in sorted(free, key=lambda r: r.y0) if len(_cells(r, 0.8)) >= 2]
        groups: list[list[Row]] = []
        for r in multi:
            if groups and r.y0 - groups[-1][-1].y1 < 1.2 * pitch:
                groups[-1].append(r)
            else:
                groups.append([r])
        out = []
        for g in groups:
            x0, x1 = min(r.x0 for r in g), max(r.x1 for r in g)
            own = [ru for ru in rules if ru.x0 <= x0 + 6 and ru.x1 >= x1 - 6 and ru.width < 1.2 * (x1 - x0) + 20
                   and g[0].y0 - 3 * pitch <= ru.y0 <= g[-1].y1 + pitch]  # room for a header above
            if len(g) < 3 or not own:
                continue
            top, bottom = min(ru.y0 for ru in own), max(ru.y0 for ru in own)
            rx0, rx1 = min(ru.x0 for ru in own), max(ru.x1 for ru in own)
            g = sorted({id(r): r for r in g + [r for r in free if top < r.y0 and r.y1 < bottom + 1
                        and r.x0 >= min(x0, rx0) - 6 and r.x1 <= max(x1, rx1) + 6]}.values(), key=lambda r: r.y0)
            inner = [ru.y0 for ru in own if g[0].y1 < ru.y0 < g[-1].y0]
            head_end = inner[0] if inner else g[0].y0 - 1
            head = [r for r in g if r.y1 <= head_end + 1]
            body = [r for r in g if r.y1 > head_end + 1]
            table = self._columns(head, body, inner)
            if table is not None:
                out.append(Display(g[0].y0, "table", g, table))
        return out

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
        for r in head:
            rows.append({"head": True, "cells": [build_runs(c) for c in cells_of(r, 0.45)]})
        for r in body:
            found = _cells(r, 0.8)
            if len({col((a + b) / 2) for a, b, _ in found}) < len(found):
                return None  # two cells in one column: not a clean grid
            for a, b, _ in found:
                x0s[col((a + b) / 2)].append(a)
                x1s[col((a + b) / 2)].append(b)
            rule = any(prev.y1 < y < r.y0 for y in inner for prev in body if prev is not r and prev.y1 < r.y0) \
                and any(abs(y - r.y0) < self.p["line_pitch"] for y in inner)
            rows.append({"cells": [build_runs(c) for c in cells_of(r, 0.8)], "rule": rule})
        spread = lambda v: max(v) - min(v) if v else 0  # noqa: E731
        align = ["r" if spread(b) + 1 < spread(a) else "l" for a, b in zip(x0s, x1s)]
        return {"t": "table", "rows": rows, "align": align}

    def _on_fig(self, f: Figure, *_: object) -> None:
        block = {"t": "fig", "images": f.images, "caption": f.caption, "number": f.number}
        self.stats["figures"] += 1
        if self.cur is not None:
            self.pending_figs.append(block)  # keep the paragraph whole; place figure after it
        else:
            self._emit(block)
            self.after_break = True

    def _on_chapnum(self, r: Row, left: float, right: float, pno: int) -> None:
        self._close_para()
        sec = self._section()
        content = _content(sec.blocks)
        if len(content) == 1 and content[0]["t"] == "h1" and content[0].get("_page") == pno \
                and not sec.label:
            sec.label = content[0]["label"] = r.text.strip()  # number set beside the title
            return
        self.pending_label, self.pending_label_page = r.text.strip(), pno

    def _on_h1(self, r: Row, left: float, right: float, pno: int) -> None:
        self._close_para()
        sec = self._section()
        content = _content(sec.blocks)
        last = content[-1] if content else None
        if last and last["t"] == "h1" and last.get("_page") == pno and len(content) == 1:
            self._append_line(last["runs"], r.runs)  # multi-line title
            sec.title = plain(last["runs"]).strip()
            return
        if not any(ch.isalpha() for ch in r.text):
            self._small_group([r], left, right, pno)  # big stray glyph (diagram label, logo)
            return
        label = self.pending_label if self.pending_label_page == pno else ""  # else a stray glyph/logo
        sec = Section(f"s{len(self.sections):02d}", title=r.text.strip(), label=label)
        self.sections.append(sec)
        self.pending_label = ""
        self.last_note = None
        self._emit({"t": "h1", "runs": copy_runs(r.runs), "label": sec.label, "_page": pno})
        self.after_break = False

    def _on_h2(self, r: Row, left: float, right: float, pno: int, tag: str = "h2") -> None:
        self._close_para()
        self._flush_figs()
        blocks = _content(self._section().blocks)
        last = blocks[-1] if blocks else None
        if (last and last["t"] == tag and last.get("_page") == pno
                and r.y0 - last["_y1"] < 0.8 * self.p["line_pitch"] + max(r.size - self.p["body_size"], 0)):
            self._append_line(last["runs"], r.runs)  # heading wrapped over two lines
            last["_y1"] = r.y1
            return
        block = {"t": tag, "runs": copy_runs(r.runs), "_page": pno, "_y1": r.y1}
        if (r.font, r.size) in self.head_levels:
            block["style"] = "sized"  # set in its own size and face, flush left (not small caps)
        self._emit(block)
        self.after_break = False

    def _on_h3(self, r: Row, left: float, right: float, pno: int) -> None:
        self._on_h2(r, left, right, pno, "h3")

    def _on_h4(self, r: Row, left: float, right: float, pno: int) -> None:
        self._on_h2(r, left, right, pno, "h4")

    def _on_body(self, r: Row, left: float, right: float, pno: int) -> None:
        offset = r.x0 - left
        indented = 0.5 * self.p["para_indent"] <= offset <= 3 * self.p["para_indent"]
        gap = self._gap_before(r, pno)
        above = self.prev_row
        self.prev_row = (pno, r.y1, r.x1, right, r.size, r.text.rstrip()[-1:], r.x0)
        # "(8) as it did with (7)": a reference that a full line of running text wraps onto
        # is not a list item (those follow a short line, a gap, or stand indented)
        wrapped = (PAREN_ITEM.match(r.text) and self.cur is not None and self.cur["cls"] in ("", "noindent")
                   and not gap and not indented and above is not None
                   and above[2] >= above[3] - 2 * above[4] and above[5] not in ".:;!?")
        if is_item(r) and not wrapped:  # "• ..." / "(a) ..." opens a list item
            self._close_para()
            self.cur = {"t": "p", "cls": "item", "runs": self._refs(copy_runs(r.runs))}
            if BULLET.match(plain(self.cur["runs"])):  # an unordered list: the reader draws the mark
                self.cur["bullet"] = True
                _strip_bullet(self.cur["runs"])
            self.item_x = r.x0
            return
        if self.cur is not None and self.cur["cls"] == "item":
            if not gap and self.item_x is not None and r.x0 > self.item_x + 0.3 * self.p["para_indent"]:
                self._append_line(self.cur["runs"], r.runs, pno)  # hanging continuation
                return
            self._close_para()
            self.item_x = None
            self.after_break = True
        if self.cur is not None and self.cur["cls"] in ("", "noindent") and not indented and not gap:
            self._append_line(self.cur["runs"], r.runs, pno)
            return
        if self.cur is not None and not gap and above is not None and above[0] == pno \
                and hangs_under(above[6], above[2], above[5], r, left, right, self.p["para_indent"]):
            self._append_line(self.cur["runs"], r.runs, pno)  # "Chapter 4: ... of Child / Development..."
            return
        self._close_para()
        content = _content(self._section().blocks)
        prev = content[-1]["t"] if content else "h1"
        cls = "" if indented or prev in ("h1", "h2", "h3", "h4") else ("noindent" if self.after_break or gap else "")
        self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
        if gap and not self.after_break and prev not in ("h1", "h2", "h3", "h4"):
            self.cur["space"] = True  # a blank line above it in the PDF: keep the separation
        self.after_break = False

    def _gap_before(self, r: Row, pno: int) -> bool:
        """A blank line above this row on the same page (not explained by a figure)."""
        if self.prev_row is None or self.prev_row[0] != pno:
            return False
        y1 = self.prev_row[1]
        if r.y0 - y1 < 0.6 * self.p["line_pitch"]:
            return False
        if not any(y1 - 2 <= fy0 and fy1 <= r.y0 + 2 for fy0, fy1 in self.fig_spans):
            return True
        # a figure fills the gap: the paragraph goes on around it, unless the line above
        # it ended the paragraph (short and closed by punctuation)
        _, _, x1, right, size, last = self.prev_row[:6]
        return x1 < right - 2 * size and last in ".:!?"

    def _small_group(self, rows: list[Row], left: float, right: float, pno: int) -> None:
        """Quotes, verse, bibliographies, lists: smaller type, item breaks from geometry."""
        attrib: set[int] = set()
        for k in range(1, len(rows)):
            edge = max(r.x1 for r in rows[:k])
            quoted = min(r.x0 for r in rows[:k]) > left + 0.5 * self.p["para_indent"]  # an indented quotation
            if (quoted and self._attribution(rows[k], rows[k - 1], edge)) \
                    or (k - 1 in attrib and abs(rows[k].x1 - rows[k - 1].x1) < 2 * rows[k].size
                        and rows[k].x0 > rows[0].x0 + 4 * rows[k].size):
                attrib.add(k)  # a long attribution wraps onto more flush-right lines
        if attrib and max(attrib) < len(rows) - 1 and min(attrib) > 0:
            # an epigraph set directly above other small type (e.g. a bibliography)
            cut = max(attrib) + 1
            self._small_group(rows[:cut], left, right, pno)
            self._small_group(rows[cut:], left, right, pno)
            return
        main = [r for k, r in enumerate(rows) if k not in attrib]
        min_x = min(r.x0 for r in main)
        if len(main) > 1 and min_x > left + 0.5 * self.p["para_indent"]:
            # a block quote may be indented on the right too: measure against its own edge
            right = min(right, max(r.x1 for r in main))
        after_full = [r.x0 - min_x for prev, r in zip(main, main[1:]) if not self._short(prev, right)]
        hanging = bool(after_full) and sorted(after_full)[len(after_full) // 2] > 0.3 * self.p["para_indent"]
        cont_x = min_x + (sorted(after_full)[len(after_full) // 2] if hanging else 0)
        cls = "biblio" if hanging else ("quote" if min_x > left + 0.5 * self.p["para_indent"] else "small")
        prev: Row | None = None
        for k, r in enumerate(rows):
            if k in attrib:
                if k - 1 in attrib and self.cur is not None:  # keep the source's own line breaks
                    add_run(self.cur["runs"], "\n", "")
                    self.cur["runs"].extend(self._refs(copy_runs(r.runs)))
                    prev = r
                    continue
                self._close_para()  # "— Author", set flush right under a quotation
                self.cur = {"t": "p", "cls": "attrib", "runs": self._refs(copy_runs(r.runs))}
                prev = r
                continue
            if hanging:
                new = r.x0 < cont_x - 3
            else:
                new = r.x0 > min_x + 0.5 * self.p["para_indent"]
            if prev is not None and self._short(prev, right):
                new = True
            if prev is None and not (self.cur is not None and self.cur["cls"] == cls and not new):
                new = True
            if new:
                self._close_para()
                self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
            else:
                self._append_line(self.cur["runs"], r.runs, pno)
            prev = r
        self.after_break = cls == "quote"

    @staticmethod
    def _attribution(r: Row, prev: Row, edge: float) -> bool:
        """A source line under a quotation: flush with the quote's right edge, starting well
        right of the line above, and short or opening with the author's name in italics."""
        italic = bool(r.runs) and "i" in r.runs[0]["s"]
        indent = (2 if italic else 4) * r.size
        return (r.x0 > prev.x0 + indent and r.x1 > edge - 2 * r.size
                and (len(r.text.split()) <= 8 or italic))

    def _short(self, r: Row, right: float) -> bool:
        return r.x1 < right - 2 * r.size

    def _on_note(self, r: Row, left: float, right: float, pno: int) -> None:
        first = r.chars[0]
        marker_max = self.p.get("note_marker_max_size") or 0
        m = re.match(r"\s*(\d+)\s*", r.text)
        if m and first.c.isdigit() and first.size <= marker_max + 0.2:
            runs = list(r.runs)
            cut = m.end()
            out: list[Run] = []
            pos = 0
            for run in runs:
                t = run["t"]
                if pos + len(t) <= cut:
                    pos += len(t)
                    continue
                add_run(out, t[max(0, cut - pos):], run["s"])
                pos += len(t)
            self.last_note = {"n": m.group(1), "runs": out}
            self._section().notes.append(self.last_note)
            self.stats["notes"] += 1
        elif self.last_note is not None:
            self._append_line(self.last_note["runs"], r.runs, pno)
        else:
            self._small_group([r], left, right, pno)

    def _refs(self, runs: list[Run]) -> list[Run]:
        for run in runs:
            if run["s"] == "sup" and run["t"].strip().isdigit():
                run["s"], run["t"] = "ref", run["t"].strip()
                self.stats["note_refs"] += 1
        return runs

    # ------------------------------------------------------------------ text joining
    def _append_line(self, runs: list[Run], new: list[Run], pno: int | None = None) -> None:
        if self.pb_inline and self.cur is not None and runs is self.cur["runs"]:
            label, self.pb_inline = self.pb_inline, None
            old = plain(runs)
            self._append_line_raw(runs, new, pno)
            full = plain(runs)
            pos = len(old) if full.startswith(old) else len(old) - 1  # a line-end hyphen was removed
            while 0 < pos < len(full) and full[pos - 1].isalpha() and full[pos].isalpha():
                pos += 1  # the word split across the page break stays whole before the marker
            _insert_run(runs, pos, {"t": "", "s": "pb", "n": label})
            return
        self._append_line_raw(runs, new, pno)

    def _append_line_raw(self, runs: list[Run], new: list[Run], pno: int | None = None) -> None:
        new = self._refs([dict(r) for r in new])
        if not runs:
            runs.extend(new)
            return
        tail = plain(runs[-2:])
        if re.search(r"[-–—\xad]\s+$", tail) or re.search(URL_BREAK + r"\s+$", tail):  # stray spaces after a line-end mark
            while len(runs) > 1 and runs[-1]["s"] != "ref" and runs[-1]["t"].isspace():
                runs.pop()  # (the spaces may form a run of their own, after an italic title)
            runs[-1]["t"] = runs[-1]["t"].rstrip()
        prev = runs[-1]["t"]
        head = new[0]["t"].lstrip()
        if prev.endswith("\xad"):  # a soft hyphen marks where the typesetter split the word
            runs[-1]["t"] = prev[:-1]
            new[0]["t"] = head
            self.stats["hyphen_soft"] += 1
        m = None if prev.endswith("\xad") else re.search(r"([^\W\d_]+(?:-[^\W\d_]+)*)-$", prev)
        n = re.match(r"([^\W\d_]+)", head)
        if m and n and head[:1].islower():
            joined = self._dehyphenate(m.group(1), n.group(1), prev, head, pno)
            if joined:
                runs[-1]["t"] = prev[:-1]
            new[0]["t"] = head
        elif prev.endswith("\xad") or (re.search(r"\w[-–—]$", prev) and head[:1].isalnum()):
            new[0]["t"] = head  # "Austro-|Hungarian", "post-|1945", "1914–|18": the mark stays, no space
        elif re.search(URL_BREAK + "$", prev):
            new[0]["t"] = head  # a URL broken after "/" or "." goes on without a space
        elif not prev.endswith((" ", " ")) and not head.startswith(" "):
            add_run(runs, " ", runs[-1]["s"] if runs[-1]["s"] != "ref" else "")
        for r in new:
            if r["s"] == "ref":
                runs.append(r)
            else:
                add_run(runs, r["t"], r["s"])

    def _dehyphenate(self, a: str, b: str, prev: str, head: str, pno: int | None) -> bool:
        """True = join without hyphen; False = keep the hyphen (real compound)."""
        last_a = a.split("-")[-1]
        key = f"{last_a}-{b}".lower()
        if key in self.hyphen_overrides:
            return self.hyphen_overrides[key] == "join"
        if self.soft_breaks:
            self.stats["hyphen_kept"] += 1  # "child-|initiated": a real hyphen (breaks are soft hyphens)
            return False
        joined, hyph = self.vocab[(last_a + b).lower()], self.vocab[key]
        if joined != hyph:
            self.stats["hyphen_auto"] += 1
            return joined > hyph
        if b.lower() in self.suffixes or not (self._known(last_a) or self._known(b)):
            self.stats["hyphen_auto"] += 1  # 'agree-|ments', 'adu-|lation': soft hyphen
            self.review.setdefault(key, {  # informational: joined word not attested in the book
                "type": "hyphen_info", "key": key, "joined": last_a + b, "page": pno,
                "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
            })["count"] += 1
            return True
        self.stats["hyphen_review"] += 1
        case = self.review.setdefault(key, {
            "type": "hyphen", "key": key, "default": "join", "page": pno,
            "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
        })
        case["count"] += 1
        return True

    def _known(self, word: str) -> bool:
        """A word of the book, alone or as part of a hyphenated compound (quasi-, co-, non-)."""
        return bool(self.vocab[word.lower()] or self.compound_parts[word.lower()])

    @staticmethod
    def _strip_runs(runs: list[Run]) -> None:
        if runs and runs[0]["s"] != "ref":
            runs[0]["t"] = runs[0]["t"].lstrip()
        if runs and runs[-1]["s"] != "ref":
            runs[-1]["t"] = runs[-1]["t"].rstrip()

    # ------------------------------------------------------------------ figures
    def _figures(self, pno: int, page: pymupdf.Page, rows: list[Row]) -> tuple[list[Figure], set[int]]:
        consumed: set[int] = set()
        captions = [k for k, r in enumerate(rows) if self.caption_re.match(r.text.strip())]
        figures: list[Figure] = []
        figures.extend(self._vector_figures(pno, page, rows, captions, consumed))
        infos = self._raster_infos(page)
        used: set[int] = set()
        for cap_k in captions:
            if cap_k in consumed:
                continue
            cap = rows[cap_k]
            above = [k for k, info in enumerate(infos) if k not in used and self._above(info["box"], cap)]
            if not above:
                continue
            used.update(above)
            rotate = self._rotation(cap)
            files = [self._save_image(page, infos[k], infos[k]["box"], f"p{pno:03d}-{k}", rotate) for k in above]
            figures.append(Figure(min(infos[k]["box"].y0 for k in above), files, self._caption(rows, cap_k, consumed),
                                  y1=max(max(infos[k]["box"].y1 for k in above), cap.y1)))
        for k, info in enumerate(infos):  # images without caption
            if k not in used:
                figures.append(Figure(info["box"].y0, [self._save_image(page, info, info["box"], f"p{pno:03d}-{k}")], [],
                                      y1=info["box"].y1))
        for f in figures:
            num = re.match(r"\s*\S+\s+(\d+(?:\.\d+)*[a-z]?)", plain(f.caption))  # "3", "2.1"
            f.number = num.group(1) if num else ""
        return figures, consumed

    def _caption(self, rows: list[Row], k: int, consumed: set[int]) -> list[Run]:
        cap = rows[k]
        runs = [dict(r) for r in cap.runs]
        consumed.add(k)
        last = cap
        for j in range(k + 1, len(rows)):
            r = rows[j]
            if (j in consumed or r.dir != cap.dir or abs(r.size - cap.size) > 0.3
                    or self.caption_re.match(r.text.strip())):
                break
            gap = (r.y0 - last.y1) if cap.horizontal else abs(r.x0 - last.x1)
            if gap > 0.8 * cap.size:
                break
            self._append_line(runs, r.runs)
            consumed.add(j)
            last = r
        self._strip_runs(runs)
        return runs

    def _raster_infos(self, page: pymupdf.Page) -> list[dict]:
        min_side = self.p["raster_min_size"]
        infos = []
        for info in page.get_image_info(xrefs=True):
            box = pymupdf.Rect(info["bbox"]) & unrotated_rect(page)
            if box.width >= min_side and box.height >= min_side:
                infos.append({**info, "box": box})
        return infos

    @staticmethod
    def _rotation(cap: Row) -> int:
        """Degrees to rotate a figure so that its caption reads left-to-right."""
        if cap.horizontal:
            return 0
        return 90 if cap.dir[1] < 0 else -90

    @staticmethod
    def _above(box: pymupdf.Rect, cap: Row) -> bool:
        """Is the image on the caption's 'upper' side (in the caption's own orientation)?"""
        if cap.horizontal:
            return box.y1 <= cap.y0 + 2
        if cap.dir[1] < 0:  # text reads bottom-to-top: its top points left
            return box.x1 <= cap.x0 + 2
        return box.x0 >= cap.x1 - 2

    def _save_image(self, page: pymupdf.Page, info: dict, box: pymupdf.Rect, name: str, rotate: int = 0) -> dict:
        xref = info.get("xref", 0)
        a, b, c, d, _, _ = info["transform"]
        if xref and not rotate and b == 0 and c == 0 and a > 0 and d > 0:
            img = self.doc.extract_image(xref)
            if img and img["ext"] in ("jpeg", "jpg", "png") and not img.get("smask"):
                ext = "jpg" if img["ext"] in ("jpeg", "jpg") else "png"
                path = self.img_dir / f"{name}.{ext}"
                path.write_bytes(img["image"])
                return {"src": f"images/{path.name}", "w": img["width"], "h": img["height"]}
        zoom = self.p["image_dpi"] / 72
        pix = render_unrotated(page, box, zoom, rotate)
        path = self.img_dir / f"{name}.jpg"
        path.write_bytes(pix.tobytes("jpeg", jpg_quality=90))
        return {"src": f"images/{path.name}", "w": pix.width, "h": pix.height}

    def _vector_figures(self, pno: int, page: pymupdf.Page, rows: list[Row],
                        captions: list[int], consumed: set[int]) -> list[Figure]:
        regions = figure_regions(page, rows, self.p.get("vector_min_segments", 3))
        figures = []
        for k, region in enumerate(regions):
            caption: list[Run] = []
            cap_k = self._figure_caption(region, rows, captions, consumed, single=len(regions) == 1)
            cap_row = rows[cap_k] if cap_k is not None else None
            if cap_k is not None:
                caption = self._caption(rows, cap_k, consumed)
            for _ in range(2):  # labels inside/around the drawing belong to the figure
                for j, r in enumerate(rows):
                    if j in consumed:
                        continue
                    rb = pymupdf.Rect(r.bbox)
                    if (rb.intersects(region + (-6, -6, 6, 6)) and not self._is_body_text(r, region)) \
                            or (r.horizontal and is_label(r, region, self.p["body_size"])):
                        region |= rb
                        consumed.add(j)
            region = (region + (-4, -4, 4, 4)) & unrotated_rect(page)
            rotate = self._rotation(cap_row) if cap_row is not None else 0
            zoom = self.p["image_dpi"] / 72
            pix = render_unrotated(page, region, zoom, rotate)
            path = self.img_dir / f"p{pno:03d}-map{k or ''}.png"
            pix.save(path)
            figures.append(Figure(region.y0, [{"src": f"images/{path.name}", "w": pix.width, "h": pix.height}],
                                  caption, y1=region.y1))
        return figures

    def _figure_caption(self, region: pymupdf.Rect, rows: list[Row], captions: list[int],
                        consumed: set[int], single: bool) -> int | None:
        free = [k for k in captions if k not in consumed]
        if single:
            return free[0] if free else None  # e.g. a map with a rotated caption beside it
        below = [k for k in free if rows[k].horizontal and 0 <= rows[k].y0 - region.y1 < 3 * self.p["line_pitch"]]
        return min(below, key=lambda k: rows[k].y0) if below else None

    def _is_body_text(self, r: Row, region: pymupdf.Rect) -> bool:
        return r.horizontal and self._kind_size(r) == "body" and not pymupdf.Rect(r.bbox) in region

    def _save_cover(self, pno: int) -> dict | None:
        page = self.doc[pno]
        infos = sorted(page.get_image_info(xrefs=True), key=lambda x: -abs(pymupdf.Rect(x["bbox"])))
        if not infos:
            return None
        return self._save_image(page, infos[0], pymupdf.Rect(infos[0]["bbox"]) & unrotated_rect(page), "cover")


def extract(pdf_path: Path, params: dict, overrides: dict, out_dir: Path,
            drop_filler: bool = False) -> tuple[dict, list[dict]]:
    doc, review = Extractor(pdf_path, params, overrides, out_dir, drop_filler).run()
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            b.pop("_page", None)
            b.pop("_y1", None)
    _apply_replacements(doc, overrides.get("text_replace", []))
    _demote_refs(doc)
    review += _heading_case(doc, overrides.get("heading_case", {}))
    return doc, review


def _demote_refs(node: object, has_notes: bool = True) -> None:
    """In a section without footnotes, superscript digits are exponents, not note refs."""
    if isinstance(node, dict):
        if "notes" in node and "blocks" in node:
            has_notes = bool(node["notes"])
        if node.get("s") == "ref" and not has_notes:
            node["s"] = "sup"
        for v in node.values():
            _demote_refs(v, has_notes)
    elif isinstance(node, list):
        for v in node:
            _demote_refs(v, has_notes)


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
