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

from pdf2epub import boundaries, frontmatter
from pdf2epub.model import Run, add_run, copy_runs, plain
from pdf2epub.textline import Char, Row, build_runs, document_rows, page_rows
from pdf2epub.vector import figure_regions, is_label, page_art

BIG_OPERATORS = "∑∏∫∮⋃⋂⨁⨂√"
PROSE_WORD = re.compile(r"(?<!\S)[a-z]{4,}[,.;:]?(?!\S)")
BOX_LABEL = re.compile(r"\s*(Exercise|Problem|Example|Theorem|Lemma|Proposition|Corollary|Definition|Remark|Note)\s+\d+(\.\d+)*\b", re.I)
INDEX_LOCATOR_END = re.compile(r"(\d|\b[ivxlc]+)\s*$")  # an index line ending with its page numbers
TERM = re.compile(r"[A-Z][\w./-]*(?: [\w./-]+)*:?")  # "Nominal", "Pred. Size", "Result 1:"
HANG_MAX, HANG_TERM_WORDS = 0.4, 4  # a description's term: where its text may start, its length
INK_ASCENT, INK_DESCENT = 0.9, 0.3  # of a math glyph, in ems from its baseline
CAPTION_GAP_EM = 3  # a wider gap in a caption line ends the caption's text
TURNED_MIN_ROWS = 15  # turned lines on a page that make a sideways table
FILLER_REPEATS = 3  # textless pages sharing one picture before it counts as filler
SOFT_BREAKS_MIN = 20  # line-end soft hyphens that show the book marks its word breaks that way
URL_BREAK = r"(https?:|www\.)\S*[/.\-_]"  # a web address broken at the end of a line
KICKER = re.compile(r"^(chapter|part|appendix|lecture|book|section)\s+[\w.]+$", re.I)  # a title's label line
BIBLIO_TITLE = re.compile(r"^(references|bibliography|works cited|sources|literature)$", re.I)
INDEX_TITLE = re.compile(r"^(general |subject )?index$", re.I)
EQ_TAG = re.compile(r"\(\d+\)\s*$")
EQ_NUMBER = re.compile(r"^\(\d+(\.\d+)*[a-z]?\)$")  # "(2.1)", set in the margin beside its equation
MATH_FONT = re.compile(r"^(MT(SYN|MI|EX)|MT2(B?MIT|SY.|EX.)|CM(MI|SY|EX)|MSAM|MSBM|Symbol|MathematicalPi)", re.I)
SYMBOL_FONT = re.compile(r"SY|EX", re.I)  # math symbols / big operators: no character is what it shows
PAREN_ITEM = re.compile(r"\s*\(")  # an item marker in parentheses, which a reference can look like
ITEM_START = re.compile(r"\s*(?:[•◦▪‣◆♦●■]|\((?:[a-z]|[ivx]{1,4}|\d{1,2})\))\s")
CAPTION_LABEL = re.compile(r"(?:Illustration|Figure|Fig\.|Map|Plate|Table|Chart|Diagram|Exhibit|Box)"
                           r"\s+(?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?$")  # a bold caption label, alone in its run ("Table B.5")
NUM_ITEM = re.compile(r"\s*\d{1,2}\.\s+[A-Z]")  # "1. Analysis: ..."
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
    table: dict | None = None  # a sideways table read as a table, shown in place of the picture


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


def render_without(page: pymupdf.Page, clip: pymupdf.Rect, zoom: float, rotate: int,
                   hide: list[pymupdf.Rect]) -> pymupdf.Pixmap:
    """render_unrotated, with the text in `hide` (unrotated) removed first: page furniture
    such as a publisher's download stamp printed across a figure."""
    if not hide:
        return render_unrotated(page, clip, zoom, rotate)
    tmp = pymupdf.open()
    tmp.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
    copy = tmp[0]
    copy.set_rotation(0)
    for r in hide:
        copy.add_redact_annot(r)
    copy.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    return render_unrotated(copy, clip, zoom, rotate)


EDGE_VECTORS = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}


def image_to_page_edges(grow: dict[str, float], rotate: int) -> dict[str, float]:
    """Edges named on the rendered image (turned by `rotate`) as edges of the page."""
    m = pymupdf.Matrix(1, 1).prerotate(rotate)
    out: dict[str, float] = {}
    for page_edge, (x, y) in EDGE_VECTORS.items():
        v = pymupdf.Point(x, y) * m
        image_edge = next(e for e, (a, b) in EDGE_VECTORS.items() if round(v.x) == a and round(v.y) == b)
        if image_edge in grow:
            out[page_edge] = grow[image_edge]
    return out


def widen(region: pymupdf.Rect, grow: dict[str, float], blockers: list[pymupdf.Rect],
          page: pymupdf.Rect) -> pymupdf.Rect:
    """Move the named edges out by their points, stopping short of any blocker (body
    text, page furniture) met on the way and of the page edge."""
    r = pymupdf.Rect(region)
    over_x = [b for b in blockers if b.x1 > r.x0 and b.x0 < r.x1]  # above or below the region
    over_y = [b for b in blockers if b.y1 > r.y0 and b.y0 < r.y1]  # beside it
    if "top" in grow:
        r.y0 = max([r.y0 - grow["top"], page.y0] + [b.y1 + 1 for b in over_x if b.y1 <= region.y0])
    if "bottom" in grow:
        r.y1 = min([r.y1 + grow["bottom"], page.y1] + [b.y0 - 1 for b in over_x if b.y0 >= region.y1])
    if "left" in grow:
        r.x0 = max([r.x0 - grow["left"], page.x0] + [b.x1 + 1 for b in over_y if b.x1 <= region.x0])
    if "right" in grow:
        r.x1 = min([r.x1 + grow["right"], page.x1] + [b.x0 - 1 for b in over_y if b.x0 >= region.x1])
    return r


def furniture_in(furniture: list[tuple[pymupdf.Rect, pymupdf.Rect]], clip: pymupdf.Rect) -> list[pymupdf.Rect]:
    """What to redact of the furniture glyphs that reach into `clip`."""
    return [middle for box, middle in furniture if box.intersects(clip)]


def has_ink(page: pymupdf.Page, clip: pymupdf.Rect, hide: list[pymupdf.Rect]) -> bool:
    """Whether anything is drawn in `clip` (unrotated), the `hide` text left out."""
    pix = render_without(page, clip, 2, 0, hide)
    if pix.n > 3 or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix) if pix.n > 3 else pymupdf.Pixmap(pix, 0)
    return min(pix.samples) < 200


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


def hang_term(lead: Row, r: Row, indent: float) -> str:
    """The term of a description set with a hanging indent: the first line starts at the
    margin ("Nominal The nominal scale ...") and the next starts under its text ("The")."""
    if r.x0 < lead.x0 + 2 * indent or r.x0 > lead.x0 + HANG_MAX * (lead.x1 - lead.x0) \
            or not r.text.strip()[:1].isalpha():
        return ""  # words, not the pieces of a formula ("Y = ... / + ...")
    return term_at(lead, r.x0)


RUNIN_TERM_WORDS = 8  # "Evidence that claims correspond to facts."


def _shared_edge(ends: list[float], column: float, size: float) -> float | None:
    """The right edge a set-in block's lines are justified to: one that three lines
    reach (within 1.5 pt), or two with none beyond it. Else the widest line when
    there are two, or when it nearly fills the column (a passage wrapping short of
    it). None for ragged lines well short of the column: a template or list set line
    by line, whose widest line is no measure ("Analyze ... / for the purpose of ...")."""
    near = {e: [x for x in ends if abs(x - e) < 1.5] for e in ends}
    for e, group in sorted(near.items(), key=lambda kv: (-len(kv[1]), -kv[0])):
        if len(group) >= 3 or (len(group) == 2 and max(ends) < max(group) + 1.5):
            return max(group)
    widest = max(ends)
    if len(ends) <= 2 or column - widest < 4 * size:
        return widest
    return None


SUSPENDED = {"and", "or", "nor"}  # after a line-end hyphen: a suspended compound ("pre- and post-test")
CROP_STEP = 12.0  # points a cut edge of a figure's crop moves out per round
CROP_ROUNDS = 3
EDGE_INK = 0.5  # an edge darker over more of its length is a frame or a rule, not a cut


def ink_edges(pix: pymupdf.Pixmap) -> list[str]:
    """The edges of a rendered crop (as seen on the image) that ink runs into: some of
    the edge's pixels are dark, but not most of them (a frame drawn along it)."""
    gray = pix if pix.n == 1 else pymupdf.Pixmap(pymupdf.csGRAY, pix if not pix.alpha else pymupdf.Pixmap(pix, 0))
    w, h, s, st = gray.width, gray.height, gray.samples, gray.stride
    def share(points) -> float:
        points = list(points)
        return sum(s[y * st + x] < 160 for x, y in points) / max(len(points), 1)
    edges = {"top": share((x, 0) for x in range(w)), "bottom": share((x, h - 1) for x in range(w)),
             "left": share((0, y) for y in range(h)), "right": share((w - 1, y) for y in range(h))}
    return [e for e, v in edges.items() if 0 < v < EDGE_INK]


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


def runin_term(row: Row) -> str:
    """The term of a run-in description: a few words at the start of the line, closed by
    a period (or "?", or a parenthesis) or set in another style than the text, then a
    wide space before the text ("Motivation.   Reviews the topic...", "Knowledgeable?
    “Linux is...", "Record   something...")."""
    ink = [c for c in row.chars if not c.c.isspace()]
    for a, b in zip(ink, ink[1:]):
        if b.x0 - a.x1 > 0.8 * a.size:
            term = "".join(c.c for c in row.chars if c.x1 <= a.x1 + 0.1).strip()
            words = term.split()
            styled = {c.flags for c in ink if c.x1 <= a.x1 + 0.1} != {b.flags}  # "Record   something..."
            ok = (term[-1:] in ".?!)" or styled) and 0 < len(words) <= RUNIN_TERM_WORDS and term[:1].isupper()
            return term if ok else ""
        if a.x1 > row.x0 + 0.5 * (row.x1 - row.x0):
            break
    return ""


def term_at(lead: Row, x: float) -> str:
    """The words of `lead` before the word that starts at x, if they make a term."""
    chars = lead.chars
    for k in range(1, len(chars)):
        if chars[k - 1].c.isspace() and not chars[k].c.isspace() and abs(chars[k].x0 - x) < 1.5:
            term = "".join(c.c for c in chars[:k]).strip()
            return term if TERM.fullmatch(term) and len(term.split()) <= HANG_TERM_WORDS else ""
    return ""


def split_runs(runs: list[Run], n: int) -> tuple[list[Run], list[Run]]:
    """The runs of the first n characters, and the rest."""
    head, tail = [], []
    for x in runs:
        if n <= 0:
            tail.append(dict(x))
        elif len(x["t"]) <= n or x.get("s") in ("ref", "math"):
            head.append(dict(x))
            n -= len(x["t"])
        else:
            head.append({**x, "t": x["t"][:n]})
            tail.append({**x, "t": x["t"][n:]})
            n = 0
    return head, tail


def split_at_rules(page: pymupdf.Page, rows: list[Row], pitch: float) -> list[Row]:
    """A line that runs from a side caption into a ruled table beside it ("data in empirical
    strategies   Survey  Fixed  Both") is two lines: the caption's and the table's."""
    rules = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
             if d["rect"].height <= 1.5 and d["rect"].width >= 30]
    if not rules:
        return rows
    out = []
    for r in rows:
        near = [ru for ru in rules if r.horizontal and ru.y0 - 2 * pitch <= r.y0 <= ru.y0 + 30 * pitch
                and r.x0 < ru.x0 - 4 < r.x1]
        cut = min((ru.x0 for ru in near), default=None)
        if cut is None:
            out.append(r)
            continue
        cut -= 4
        left = [c for c in r.chars if (c.x0 + c.x1) / 2 < cut]
        right = [c for c in r.chars if (c.x0 + c.x1) / 2 >= cut]
        gap = min((c.x0 for c in right if not c.c.isspace()), default=cut) - \
            max((c.x1 for c in left if not c.c.isspace()), default=cut)
        if gap < 1.5 * r.size:  # no gutter at the table's edge: one line of text
            out.append(r)
            continue
        for part in (left, right):
            while part and part[0].c.isspace():
                part.pop(0)
            while part and part[-1].c.isspace():
                part.pop()
            if part:
                piece = Row(part, r.dir)
                piece.runs = build_runs(part)
                out.append(piece)
    return out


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


class Extractor:
    near: list[Row] = []  # the page's lines, when the zoned engine draws a formula through this one

    def __init__(self, pdf_path: Path, params: dict, overrides: dict, out_dir: Path,
                 drop_filler: bool = True):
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
        self.crop_overrides: dict[str, dict[str, float]] = overrides.get("figure_crop", {})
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
        self.lead: tuple | None = None  # (page, first row) of the open paragraph
        self.hang_x = 0.0  # where the open description's text lines start
        self.lead_left = 0.0
        self.note_page = -2  # the last page with footnotes
        self.book_pages = self.p.get("excerpt_of", {}).get("pages")  # excerpt page -> book page
        self.last_book_page: int | None = None
        self.item_tail: tuple | None = None  # a line after an item's short last line, taken as its turnover
        self.hung: Row | None = None  # the last line that went on a paragraph hanging under its first
        self.term_x = 0.0  # where the open description's term starts
        self.last_body: tuple | None = None  # (page, row) of the last body line
        self.closed: tuple | None = None  # (block, first row, left) of the last paragraph closed
        self._index_tail = ""  # text of the last index line read
        self.page_labels = page_labels(self.doc, self.p)
        book = self.p.get("book")  # an excerpt carries what its whole book says (see excerpts.py)
        self.filler_pages = (set(book["filler_pages"]) if book else filler_pages(self.doc)) if drop_filler else set()
        self.pb_inline: str | None = None  # page number to mark where the open paragraph continues
        self.pb_block: str | None = None  # page number to mark before the next block
        self.open_box: tuple[str, int] | None = None  # (box id, page) of a box reaching the page foot

    # ------------------------------------------------------------------ driver
    def run(self) -> tuple[dict, list[dict]]:
        skip = set(self.p.get("skip_pages", []))
        cover = self.p.get("cover_page")
        front_roles = self.p.get("front_matter", {})
        skip |= {int(p) for p in front_roles}  # front pages are laid out apart (or dropped)
        rows_by_page = dict(enumerate(document_rows(self.pdf_path, self.p.get("font_aliases"))))
        all_rows = {i: rows for i, rows in rows_by_page.items() if i not in skip and i != cover}
        book = self.p.get("book") or book_context(all_rows)
        self.vocab = Counter(book["vocabulary"])
        self.compound_parts = Counter(part for w, n in self.vocab.items() if "-" in w for part in w.split("-"))
        self.soft_breaks = book["soft_breaks"]
        self.raw_math = set(book["math_fonts"])
        self.at: tuple = (None, 0)
        self.math_images = 0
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
            "math_fonts": sorted(self.raw_math),  # their glyphs are drawn: validation counts them so
        }
        if front:
            doc["front"] = front
        return doc, list(self.review.values())

    # ------------------------------------------------------------------ pages
    def _page(self, pno: int, rows: list[Row]) -> None:
        page = self.doc[pno]
        label = self.page_labels[pno]
        book_pno = self.book_pages[pno] if self.book_pages else pno
        if self.cur is not None and self.last_book_page is not None and book_pno - self.last_book_page > 1:
            self._close_para()  # an excerpt sets far pages side by side: no text runs from one to the other
        self.last_book_page = book_pno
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
        # page furniture to keep out of figure renders, glyph by glyph and only the middle
        # of each: a stamp may brush a figure's own labels, and any touch removes a glyph
        # (glyph box, the middle of it to redact)
        self.furniture = [(pymupdf.Rect(c.x0, c.y0, c.x1, c.y1),
                           pymupdf.Rect(c.x0 + 0.3 * (c.x1 - c.x0), c.y0 + 0.3 * (c.y1 - c.y0),
                                        c.x1 - 0.3 * (c.x1 - c.x0), c.y1 - 0.3 * (c.y1 - c.y0)))
                          for r in rows if self._is_boilerplate(r) for c in r.chars if not c.c.isspace()]
        self.furniture_lines = [pymupdf.Rect(r.bbox) for r in rows if self._is_boilerplate(r)]
        rows = [r for r in rows if not self._is_boilerplate(r)]
        rows = split_at_rules(page, rows, self.p["line_pitch"])
        self.at = (page, pno)  # for formulas met later in the page (table cells)
        for r in rows:
            if self.raw_math and any(self._unmapped(c) for c in r.chars):
                r.runs = self._math_runs(page, pno, r)  # formulas whose text the PDF scrambles
            elif "\ufffd" in r.text:
                r.runs = self._glyph_runs(page, pno, r)
        rows = self._split_side_captions(page, rows)
        figures, consumed = self._figures(pno, page, rows)
        rows = [r for k, r in enumerate(rows) if k not in consumed]
        dropped = [r for r in rows if not r.horizontal]
        if dropped:
            self.stats["dropped_vertical_rows"] += len(dropped)
        rows = [r for r in rows if r.horizontal]

        left = self._margin(pno, rows, "left")
        right = self._margin(pno, rows, "right")
        rows = self._margin_numbers(rows, left, right)
        body_rows = [r for r in rows if self._kind_size(r) == "body"]
        last_body_y = max((r.y1 for r in body_rows), default=0)
        last_body_y = self._notes_top(pno, rows, last_body_y)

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
        displays = self._display_blocks(pno, page, rows, kinds, left, right, box_of)
        for k, (bl, br) in margins.items():  # a box's own displays ("Problem 3.3" sets equation (12))
            inside = [r for r in rows if box_of.get(id(r)) == k]
            displays += self._display_blocks(pno, page, inside, kinds, bl, br, {}, f"b{k}")
        for blk in displays:
            items.append((blk.y0, blk.kind, blk))
            for r in blk.rows:
                kinds[id(r)] = None
        for r in rows:  # a margin number whose row made no display goes back into its text
            if getattr(r, "eqno", None) and kinds[id(r)] is not None and hasattr(r, "eqno_chars"):
                r.chars = r.eqno_chars
                r.runs = build_runs(r.chars)
                r.eqno = None
                self.stats["margin_eq_numbers_kept_in_text"] += 1
        for r in self._math_lines(page, pno, rows, kinds):
            kinds[id(r)] = None  # the pieces of a line of math: in its image
        for r in self._stacked_scripts(page, pno, rows, kinds):
            kinds[id(r)] = None  # limits set over and under a line's operator: in its math image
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
                if self._in_margin(group, l, r_):
                    self.stats["margin_notes"] += len(group)  # a note beside the text: left out
                else:
                    self._small_group(group, l, r_, pno)
            else:
                getattr(self, f"_on_{kind}")(obj, l, r_, pno)
                if kind == "body" and self.cur is not None:
                    self._track(obj, pno, r_)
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
                    # (the first line may sit a hair deeper: 67.7 then 66.5)
                    if abs(nxt.x0 - first.x0) > 1.5 or nxt.y0 - run[-1].y1 > 0.6 * pitch:
                        break
                    run.append(nxt)
            edge = max(r.x1 for r in run)
            # a short line only ends one passage of the run ("...slow / and required too
            # much memory." then the next example); the full lines set the right edge
            full = [r for r in run[:-1] if abs(r.x1 - edge) < 2]
            if len(run) >= 2 and not under_item and full and edge < right - 0.5 * indent:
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

    def _notes_top(self, pno: int, rows: list[Row], last_body_y: float) -> float:
        """Where the page's footnotes begin: at the first note-size line below the text that
        opens with a note's number, or that goes on with a note of the page before. Small type
        below the text without them (a table, a figure's labels) is not a note."""
        size, marker_max = self.p.get("note_size"), self.p.get("note_marker_max_size") or 0
        if not size:
            return last_body_y
        below = sorted((r for r in rows if abs(r.size - size) <= 0.4 and r.y0 >= last_body_y - 1), key=lambda r: r.y0)
        for r in below:
            if self._is_caption(r):
                break  # a table or figure set below the text
            first = r.chars[0]
            if (first.c.isdigit() and first.size <= marker_max + 0.2) or self.note_page == pno - 1:
                self.note_page = pno
                return r.y0
        return float("inf")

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

    def _make_hang(self, block: dict, term: str) -> bool:
        if not plain(block["runs"]).startswith(term):
            return False
        block["term"], block["runs"] = split_runs(block["runs"], len(term))
        self._strip_runs(block["term"])
        self._strip_runs(block["runs"])
        block["cls"] = "hang"
        return True

    def _hang_one_liner(self, block: dict, lead: Row, left: float) -> None:
        """A description of one line, beside others: its text starts where theirs do."""
        if block.get("cls") in ("", "noindent") and "term" not in block and abs(lead.x0 - left - self.term_x) < 1.5 \
                and len(plain(block["runs"]).strip()) <= len(lead.text.strip()) + 1:
            term = term_at(lead, left + self.hang_x)
            if term:
                self._make_hang(block, term)

    def _content_tail(self) -> dict | None:
        content = _content(self._section().blocks)
        return content[-1] if content else None

    def _track(self, r: Row, pno: int, right: float) -> None:
        """Where the open paragraph's text came from: its first and last line (page,
        x0, y0, x1, y1), the right edge of its widest line and of its column, and its
        line count; enough to tell a line the typesetter wrapped from one set short."""
        box = [pno, round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)]
        self.cur.setdefault("_first", box)
        self.cur["_last"] = box
        self.cur["_lines"] = self.cur.get("_lines", 0) + 1
        self.cur["_right"] = round(max(self.cur.get("_right", 0), r.x1), 1)
        self.cur["_column"] = round(right, 1)

    def _close_para(self) -> None:
        if self.cur is not None:
            self.closed = (self.cur, self.lead[1], self.lead_left) if self.lead is not None else None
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
                        left: float, right: float, box_of: dict, tag: str = "") -> list["Display"]:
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
                         or hang_term(above, r, indent)  # a description's text, under its term's line
                         or (id(above) in held and abs(r.x0 - above.x0) < 1))  # the item's next lines
            if r.y0 - above.y1 < 0.6 * pitch and continues:
                held.add(id(r))
        def mathy(r: Row) -> bool:  # set in math fonts, or holding glyphs the PDF does not decode
            return any(c.c == "\ufffd" or MATH_FONT.search(c.font) or c.font in self.raw_math for c in r.chars)

        def all_math(r: Row) -> bool:
            marks = [c for c in r.chars if not c.c.isspace()]
            return len(marks) >= 2 and all(c.c == "\ufffd" or MATH_FONT.search(c.font) or c.font in self.raw_math
                                           or not c.c.isalpha() for c in marks) \
                and any(MATH_FONT.search(c.font) or c.font in self.raw_math for c in marks)
        def full_text(r: Row) -> bool:
            """A line across the whole measure with words set in the text's own font
            ("Then x = Σ α_i x_i and y = ... For any constants"): running text."""
            if r.x0 > left + 2 * indent or r.x1 < right - 2 * indent:  # an indented quotation too
                return False
            words, cur = 0, 0
            for c in r.chars + [None]:
                if c is not None and c.c.isalpha() and not (MATH_FONT.search(c.font) or c.font in self.raw_math):
                    cur += 1
                else:
                    words += cur >= 3
                    cur = 0
            return words >= 3

        # a row with its equation number in the margin is a display, small as its scripts may make it
        seeds = [r for r in free if id(r) not in held and (
            (kinds[id(r)] == "body" and (r.x0 > left + 2 * indent or (r.x0 > left + 0.5 * indent and all_math(r))))
            or (getattr(r, "eqno", None) and kinds[id(r)] is not None))]
        strokes = [pymupdf.Rect(d["rect"]) + (0, -0.5, 0, 0.5) for d in page.get_drawings()
                   if d["rect"].height <= 1.5 and d["rect"].width < 0.9 * (right - left)]
        groups: list[list[Row]] = []
        for r in sorted(seeds, key=lambda r: r.y0):
            numbered = getattr(r, "eqno", None) and any(getattr(q, "eqno", None) for q in groups[-1]) \
                if groups else False  # a second number: the next equation starts here
            if groups and r.y0 < max(g.y1 for g in groups[-1]) + 0.5 * pitch and not numbered:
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
                math_group = any(mathy(r) for r in g)
                for r in free:
                    words = len(PROSE_WORD.findall(r.text))
                    prose = (r.x0 <= left + 2 * indent and words >= 3) or full_text(r) or (math_group and (
                        words >= 2 or (not mathy(r) and len(re.findall(r"[^\W\d_]{4,}", r.text)) >= 2)))
                    if id(r) not in taken and not prose \
                            and (r.x0 > left + 2 * indent or r.x1 < right - 2 * indent
                                 or not PROSE_WORD.search(r.text)
                                 or (mathy(r) and len(PROSE_WORD.findall(r.text)) < 2)) \
                            and pymupdf.Rect(r.bbox).intersects(
                                region + (-2 * indent, -0.3 * pitch, 2 * indent, 0.3 * pitch)):
                        g.append(r)
                        taken.add(id(r))
            g.sort(key=lambda r: (r.y0, r.x0))
        groups = [part for g in groups for part in _by_number(g)]
        out = list(tables)
        for k, g in enumerate(groups):
            members = {id(r) for r in g}
            top, bottom = min(r.y0 for r in g), max(r.y1 for r in g)
            x0, x1 = min(r.x0 for r in g), max(r.x1 for r in g)
            if any(id(r) not in taken and min(r.y1, bottom) - max(r.y0, top) > 0.4 * (r.y1 - r.y0)
                   and r.x0 < x1 + 2 * indent and r.x1 > x0 - 2 * indent
                   and re.search(r"[^\W\d_]{3}", r.text)  # words, not a limit of the sum above ("y")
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
                      and not any(c.font.startswith("MTEX") or c.c == "\ufffd" or self._unmapped(c)
                                  for c in g[0].chars))
            if simple:
                block = {"t": "p", "cls": "eq", "runs": copy_runs(g[0].runs)}
                runs = block["runs"]
                m = EQ_TAG.search(runs[-1]["t"]) if runs else None
                if m:  # "(3)": the equation number sits at the right margin
                    block["tag"] = m.group(0).strip()
                    runs[-1]["t"] = runs[-1]["t"][:m.start()].rstrip()
                    if not runs[-1]["t"]:
                        runs.pop()
                number = next((r.eqno for r in g if getattr(r, "eqno", None)), None)
                if number:
                    block["tag"] = number
                out.append(Display(g[0].y0, "eq", g, block))
                continue
            region = (region + (-3, -3, 3, 3)) & unrotated_rect(page)
            for r in rows:  # the padding stops short of the text lines above and below
                if id(r) in members or r.x1 < region.x0 or r.x0 > region.x1:
                    continue
                mid = (r.y0 + r.y1) / 2
                if mid < top:  # down to its descenders (a tall integral may reach into its box)
                    base = max((c.base for c in r.chars if c.base), default=r.y1)
                    region.y0 = max(region.y0, min(r.y1, base + 0.22 * r.size) + 0.3)
                elif mid > bottom:
                    region.y1 = min(region.y1, r.y0 - 0.3)
            path = self._formula(page, pno, region, region, f"p{pno:03d}-eq{tag}{k}")
            zoom = max(self.p["image_dpi"], 300) / 72
            alt = " ".join(text.replace("\ufffd", " ").split())
            img = {"src": f"images/{path.name}", "w": round(region.width * zoom), "h": round(region.height * zoom),
                   "width_em": round(region.width / self.p["body_size"], 2)}
            block = {"t": "eq", "img": img, "alt": alt}
            number = next((r.eqno for r in g if getattr(r, "eqno", None)), None)
            if number:
                block["tag"] = number
            out.append(Display(g[0].y0, "eq", g, block))
            self.stats["equation_images"] += 1
        return out

    _on_table = _on_eq

    def _tables(self, page: pymupdf.Page, free: list[Row], width: float) -> list["Display"]:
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
            self._append_line(runs, r.runs)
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
                return self._math_runs(*self.at, Row(chars, r.dir))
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
                    self._append_line_raw(prev["cells"][k], c)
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

    def _on_fig(self, f: Figure, *_: object) -> None:
        # a table read off a drawing goes where its picture would: after the paragraph it interrupts
        block = f.table or {"t": "fig", "images": f.images, "caption": f.caption, "number": f.number}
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
            if not last.get("kicker") and KICKER.match(plain(last["runs"]).strip()):
                # "Chapter 1" set on its own line above the title: keep the line and its size
                last["kicker"] = round(min(last.get("_size", r.size) / r.size, 1.0), 2)
                add_run(last["runs"], "\n", "")
                last["runs"].extend(copy_runs(r.runs))
            else:
                self._append_line(last["runs"], r.runs)  # multi-line title
            sec.title = " ".join(plain(last["runs"]).split())
            return
        if not any(ch.isalpha() for ch in r.text):
            self._small_group([r], left, right, pno)  # big stray glyph (diagram label, logo)
            return
        label = self.pending_label if self.pending_label_page == pno else ""  # else a stray glyph/logo
        sec = Section(f"s{len(self.sections):02d}", title=r.text.strip(), label=label)
        self.sections.append(sec)
        self.pending_label = ""
        self.last_note = None
        self._emit({"t": "h1", "runs": copy_runs(r.runs), "label": sec.label, "_page": pno, "_size": r.size})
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

    def _runin_goes_on(self, above: Row, left: float, right: float) -> bool:
        """Whether an indented line goes on from a run-in description: the line above is
        one of its lines (its first starts at the margin with the term) and is full."""
        if above.x1 < right - 2 * above.size:
            return False  # a short line ends the item
        if self.cur["cls"] == "runin":
            return True
        first = self.lead[1] if self.lead is not None else None
        return (first is above and self.cur["cls"] in ("", "noindent") and abs(above.x0 - left) < 1.5
                and bool(runin_term(above)))

    def _on_body(self, r: Row, left: float, right: float, pno: int) -> None:
        offset = r.x0 - left
        indented = 0.5 * self.p["para_indent"] <= offset <= 3 * self.p["para_indent"]
        gap = self._gap_before(r, pno)
        above = self.prev_row
        self.prev_row = (pno, r.y1, r.x1, right, r.size, r.text.rstrip()[-1:], r.x0)
        line_above, self.last_body = self.last_body, (pno, r)
        # "(8) as it did with (7)": a reference that a full line of running text wraps onto
        # is not a list item (those follow a short line, a gap, or stand indented)
        wrapped = (PAREN_ITEM.match(r.text) and self.cur is not None and self.cur["cls"] in ("", "noindent")
                   and not gap and not indented and above is not None
                   and above[2] >= above[3] - 2 * above[4] and above[5] not in ".:;!?")
        # "1. Analysis: ..." opens a numbered item after a lead-in ("... context:"), a blank
        # line, a figure or table, or another item; inside a running paragraph a line may
        # well begin "2. ..." ("... see Chapter / 2. The ...")
        numbered = (NUM_ITEM.match(r.text) and not indented
                    and (gap or self.cur is None or self.after_break or (above is not None and above[5] == ":")
                         or self.cur["cls"] == "item"
                         # at the top of a page, after a sentence closed at the foot of the one before
                         or (above is not None and above[0] != pno and above[5] in ".!?")))
        if (is_item(r) or numbered) and not wrapped:  # "• ..." / "(a) ..." opens a list item
            self._close_para()
            self.cur = {"t": "p", "cls": "item", "runs": self._refs(copy_runs(r.runs))}
            self.item_tail = None
            if BULLET.match(plain(self.cur["runs"])):  # an unordered list: the reader draws the mark
                self.cur["bullet"] = True
                _strip_bullet(self.cur["runs"])
            self.item_x = r.x0
            return
        if self.cur is not None and self.cur["cls"] in ("item", "item-more"):
            if not gap and self.item_x is not None and r.x0 > self.item_x + 0.3 * self.p["para_indent"]:
                ended = above is not None and above[0] == pno and above[2] < above[3] - 2 * above[4] \
                    and above[5] in ".:;!?"  # the line above was set short: the item may end there
                if ended:  # kept with the item unless the next line goes back to the margin
                    self.item_tail = (len(plain(self.cur["runs"])), r, self.cur.get("_last"), self.cur.get("_lines"))
                elif self.item_tail is not None and line_above is not None and line_above[1] is self.item_tail[1]:
                    # its second line hangs too: another paragraph of the item ("To make peer
                    # tutoring work, ..." under its bullet), set apart, in the item's measure
                    tail = self.item_tail
                    self.item_tail = None
                    head, rest = split_runs(self.cur["runs"], tail[0])
                    if plain(rest).strip():
                        bullet = self.cur.get("bullet")
                        self.cur["runs"] = head
                        self.cur["_last"], self.cur["_lines"] = tail[2], tail[3]
                        self._close_para()
                        self.cur = {"t": "p", "cls": "item-more", "runs": rest}
                        if bullet:
                            self.cur["bullet"] = True
                        self._strip_runs(rest)
                        self._track(tail[1], pno, right)
                self._append_line(self.cur["runs"], r.runs, pno)  # hanging continuation
                return
            tail = self.item_tail
            self.item_tail = None
            if tail is not None and not gap and line_above is not None and line_above[0] == pno \
                    and line_above[1] is tail[1] and abs(offset) < 1.5:
                # "...are simulated. / [indent] The H0 hypothesis is tested ... / presented in...":
                # a paragraph after the list, its first line taken for the item's turnover
                head, rest = split_runs(self.cur["runs"], tail[0])
                self.cur["runs"] = head
                self.cur["_last"], self.cur["_lines"] = tail[2], tail[3]
                self._close_para()
                self.item_x = None
                self.cur = {"t": "p", "cls": "", "runs": rest}
                self._strip_runs(rest)
                self._track(tail[1], pno, right)
                self._append_line(self.cur["runs"], r.runs, pno)
                return
            self._close_para()
            self.item_x = None
            self.after_break = True
        if self.cur is not None and self.cur["cls"] == "hang":
            if not gap and abs(r.x0 - left - self.hang_x) < 1.5:
                self._append_line(self.cur["runs"], r.runs, pno)  # the description goes on
                return
            self._close_para()  # the next term, back at the margin
        if self.cur is not None and self.cur["cls"] in ("", "noindent") and not gap and line_above is not None \
                and line_above[0] == pno:
            first = line_above[1]
            term = hang_term(first, r, self.p["para_indent"])
            if term and self.lead is not None and self.lead[1] is not first:
                # the term's line was taken as the paragraph above going on: part them
                text = plain(self.cur["runs"])
                if text.endswith(first.text.strip()) and text[:-len(first.text.strip())].rstrip()[-1:] in ".:;!?":
                    head, tail = split_runs(self.cur["runs"], len(text) - len(first.text.strip()))
                    self.cur["runs"] = head
                    self._close_para()
                    self.cur = {"t": "p", "cls": "noindent", "runs": tail}
                    self._track(first, pno, right)
                    self.lead, self.lead_left = (pno, first), left
                else:
                    term = ""
            if term and self._make_hang(self.cur, term):
                self.hang_x = r.x0 - left  # pages mirror their margins
                self.term_x = first.x0 - left
                if self.closed is not None and self._content_tail() is self.closed[0]:
                    self._hang_one_liner(*self.closed)  # a one-line description just above
                self._append_line(self.cur["runs"], r.runs, pno)
                return
        if self.cur is not None and not gap and line_above is not None and line_above[0] == pno \
                and abs(offset - self.p["para_indent"]) < 1.5 and self._runin_goes_on(line_above[1], left, right):
            self.cur["cls"] = "runin"  # "Motivation.  Reviews ... / the work.": turnover lines indented
            self._append_line(self.cur["runs"], r.runs, pno)
            return
        runin_after_short = (line_above is not None and line_above[0] == pno and abs(offset) < 1.5
                             and line_above[1].x1 < right - 2 * r.size
                             and line_above[1].text.rstrip()[-1:] in ".:;!?" and bool(runin_term(r)))
        if self.cur is not None and self.cur["cls"] in ("", "noindent") and not indented and not gap \
                and not runin_after_short:  # "...components: / Motivation.  Reviews...": a new item
            self._append_line(self.cur["runs"], r.runs, pno)
            return
        if self.cur is not None and not gap and above is not None and above[0] == pno \
                and hangs_under(above[6], above[2], above[5], r, left, right, self.p["para_indent"]):
            self._append_line(self.cur["runs"], r.runs, pno)  # "Chapter 4: ... of Child / Development..."
            self.hung = r
            return
        if self.cur is not None and not gap and line_above is not None and line_above[0] == pno \
                and self.hung is line_above[1] and abs(r.x0 - self.hung.x0) < 1 \
                and above[2] >= above[3] - 2 * above[4]:
            # the hanging lines go on under each other while each fills the measure
            # ("– Update. For each ... / ... / ... the mean / x[k] and ...")
            self._append_line(self.cur["runs"], r.runs, pno)
            self.hung = r
            return
        self._close_para()
        content = _content(self._section().blocks)
        prev = content[-1]["t"] if content else "h1"
        cls = "" if indented or prev in ("h1", "h2", "h3", "h4") else ("noindent" if self.after_break or gap else "")
        self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
        self.lead = (pno, r)  # the paragraph's first line: a term, if the next hangs under its text
        self.lead_left = left
        if self.closed is not None and self.closed[0].get("cls") == "hang":
            self._hang_one_liner(self.cur, r, left)  # the next description, maybe a line long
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

    def _in_margin(self, rows: list[Row], left: float, right: float) -> bool:
        """Small type set wholly outside the text block, beside it ("KEYWORD" in the
        outer margin, level with a line of the paragraph it names)."""
        gap = 0.5 * self.p["para_indent"]
        return all(r.x1 < left - gap for r in rows) or all(r.x0 > right + gap for r in rows)

    def _margin_numbers(self, rows: list[Row], left: float, right: float) -> list[Row]:
        """Equation numbers set in the margin beside their equation ("(2.1)  p(X = x)"):
        taken off the row, whole or as its first word, and kept on the equation's row
        (``eqno``), which is a display however far it is indented."""
        out: list[Row] = []
        loose: list[Row] = []
        for r in rows:
            ink = [k for k, c in enumerate(r.chars) if not c.c.isspace()]
            if not ink:
                out.append(r)
                continue
            end = ink[0]  # the first word: up to a space or a gap
            while end + 1 < len(r.chars) and not r.chars[end + 1].c.isspace() \
                    and r.chars[end + 1].x0 - r.chars[end].x1 < 0.25 * r.size:
                end += 1
            word = "".join(c.c for c in r.chars[ink[0]:end + 1])
            outside = r.chars[end].x1 < left - 2 or r.chars[ink[0]].x0 > right + 2
            if not (EQ_NUMBER.match(word) and outside):
                out.append(r)
            elif not any(not c.c.isspace() for c in r.chars[end + 1:]):
                loose.append(r)  # the number alone: its equation is a row of its own
            else:
                rest = r.chars[end + 1:]
                while rest and rest[0].c.isspace():
                    rest = rest[1:]
                r.eqno_chars = r.chars  # put back should the row be no display after all
                r.chars = rest
                r.runs = build_runs(rest)
                r.eqno = word
                out.append(r)
        for n in loose:  # beside the row it is level with
            mid = (n.y0 + n.y1) / 2
            near = [r for r in out if r.horizontal and r.y0 - 2 <= mid <= r.y1 + 2 and not getattr(r, "eqno", None)]
            if near:
                min(near, key=lambda r: abs((r.y0 + r.y1) / 2 - mid)).eqno = n.text.strip()
            else:
                out.append(n)
        numbered = sum(1 for r in out if getattr(r, "eqno", None))
        if numbered:
            self.stats["margin_eq_numbers"] += numbered
        return out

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
        column = right  # before a quotation narrows it to its own edge
        min_x = min(r.x0 for r in main)
        if len(main) > 1 and min_x > left + 0.5 * self.p["para_indent"]:
            # a block quote may be indented on the right too: measure against its own edge
            edge = _shared_edge([r.x1 for r in main], right, main[0].size)
            if edge is not None:
                right = min(right, edge)
        after_full = [r.x0 - min_x for prev, r in zip(main, main[1:]) if not self._short(prev, right)]
        hanging = bool(after_full) and sorted(after_full)[len(after_full) // 2] > 0.3 * self.p["para_indent"]
        cont_x = min_x + (sorted(after_full)[len(after_full) // 2] if hanging else 0)
        cls = "biblio" if hanging else ("quote" if min_x > left + 0.5 * self.p["para_indent"] else "small")
        prev: Row | None = None
        for k, r in enumerate(rows):
            if k in attrib:
                if k - 1 in attrib and self.cur is not None:  # keep the source's own line breaks
                    if boundaries.line_break(rows[k - 1].text, r.text) == "sentence":
                        self._append_line(self.cur["runs"], r.runs, pno)  # "‘Essai sur l’art des / machines…’"
                    else:
                        add_run(self.cur["runs"], "\n", "")  # "Carl Sagan / The Demon-Haunted World"
                        self.cur["runs"].extend(self._refs(copy_runs(r.runs)))
                    self._track(r, pno, column)
                    prev = r
                    continue
                self._close_para()  # "— Author", set flush right under a quotation
                self.cur = {"t": "p", "cls": "attrib", "runs": self._refs(copy_runs(r.runs))}
                self._track(r, pno, column)
                prev = r
                continue
            if hanging:
                new = r.x0 < cont_x - 3
            else:
                new = r.x0 > min_x + 0.5 * self.p["para_indent"]
            if prev is not None and self._short(prev, right):
                new = True
            if prev is not None and r.y0 - prev.y1 > 0.4 * r.size:
                new = True  # extra space between two passages ("Access is fast, ..." twice)
            if prev is None and not (self.cur is not None and self.cur["cls"] == cls and not new):
                new = True
            if new:
                self._close_para()
                self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
            else:
                self._append_line(self.cur["runs"], r.runs, pno)
            self._track(r, pno, column)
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
            suspended = n.group(1).lower() in SUSPENDED  # "over- and underestimates"
            joined = not suspended and self._dehyphenate(m.group(1), n.group(1), prev, head, pno)
            if joined:
                runs[-1]["t"] = prev[:-1]
            new[0]["t"] = (" " if suspended else "") + head
        elif prev.endswith("\xad") or (re.search(r"\w[-–—]$", prev) and head[:1].isalnum()):
            new[0]["t"] = head  # "Austro-|Hungarian", "post-|1945", "1914–|18": the mark stays, no space
        elif re.search(URL_BREAK + "$", prev):
            new[0]["t"] = head  # a URL broken after "/" or "." goes on without a space
        elif not prev.endswith((" ", " ")) and not head.startswith(" "):
            add_run(runs, " ", runs[-1]["s"] if runs[-1]["s"] not in ("ref", "math") else "")
        for r in new:
            if r["s"] in ("ref", "math"):  # runs that carry more than text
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
        opens = last_a.lower() + "-"
        if b.lower() in self.suffixes or not (self._known(b) or "-" in a or any(w.startswith(opens) for w in self.vocab)):
            self.stats["hyphen_auto"] += 1  # 'agree-|ments', 'adu-|lation': soft hyphen
            self.review.setdefault(key, {  # informational: joined word not attested in the book
                "type": "hyphen_info", "key": key, "joined": last_a + b, "page": pno,
                "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
            })["count"] += 1
            return True
        # neither spelling in the book, and what follows the hyphen is a word of its own
        # ("ad-|ministrative" is no compound), or what precedes it opens compounds elsewhere
        # in the book ("meta-analysis", so "meta-|analysts"), or a compound goes on: keep it.
        # A kept hyphen reads ("sub-groups", "break-down"); a wrong join does not
        # ("metaanalysts", "nondefectprone", "stateoftheart")
        self.stats["hyphen_review"] += 1
        case = self.review.setdefault(key, {
            "type": "hyphen", "key": key, "default": "keep", "page": pno,
            "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
        })
        case["count"] += 1
        return False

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
    def _split_side_captions(self, page: pymupdf.Page, rows: list[Row]) -> list[Row]:
        """A caption set beside a drawing shares its first line with the drawing's top labels
        ("Fig. 13.5 Defect coverage      User   Designer"): part the line at the wide gap
        before the drawing, so that the labels stay with it."""
        art = [pymupdf.Rect(d["rect"]) + (-1, -1, 1, 1) for d in page.get_drawings()]
        if not art:
            return rows
        out: list[Row] = []
        for r in rows:
            if not (r.horizontal and self._is_caption(r)):
                out.append(r)
                continue
            ink = [i for i, c in enumerate(r.chars) if not c.c.isspace()]  # a space may span the gap
            cut = next((i for i, j in zip(ink[1:], ink) if r.chars[i].x0 - r.chars[j].x1 > 2 * r.size), None)
            if cut is not None:
                rest = r.chars[cut:]
                r_chars = r.chars[:cut]
                while r_chars and r_chars[-1].c.isspace():
                    r_chars = r_chars[:-1]
                pad = 2 * r.size  # a label sits on or beside the drawing ("y" by an axis)
                band = pymupdf.Rect(rest[0].x0 - pad, r.y0 - pad, max(c.x1 for c in rest) + pad, r.y1 + pad)
                if any(a.intersects(band) for a in art):
                    for chars in (r_chars, rest):
                        part = Row(chars, r.dir)
                        part.runs = build_runs(chars)
                        out.append(part)
                    continue
            out.append(r)
        return out

    def _figures(self, pno: int, page: pymupdf.Page, rows: list[Row]) -> tuple[list[Figure], set[int]]:
        consumed: set[int] = set()
        captions = [k for k, r in enumerate(rows) if self._is_caption(r)]
        figures: list[Figure] = []
        infos = self._raster_infos(page)
        used: set[int] = set()  # pictures taken: drawn into a vector figure, or saved below
        figures.extend(self._vector_figures(pno, page, rows, captions, consumed, infos, used))
        figures.extend(self._turned_blocks(pno, page, rows, captions, consumed))  # after: labels go with drawings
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
            num = re.match(r"\s*\S+\s+((?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?)", plain(f.caption))  # "3", "2.1", "B.5"
            f.number = num.group(1) if num else ""
        return figures, consumed

    def _unmapped(self, c: Char) -> bool:
        """A character of a math font that the PDF gives no true Unicode for: every symbol
        of a symbol font, the punctuation of a math italic one (its letters are right)."""
        if c.font not in self.raw_math or c.c == " ":
            return False
        return bool(SYMBOL_FONT.search(c.font)) or not (c.c.isascii() and c.c.isalnum())  # "ˇ" is β

    def _glyph_runs(self, page: pymupdf.Page, pno: int, r: Row) -> list[Run]:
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

    def _math_runs(self, page: pymupdf.Page, pno: int, r: Row) -> list[Run]:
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

    def _math_lines(self, page: pymupdf.Page, pno: int, rows: list[Row], kinds: dict) -> list[Row]:
        """A line that is all math, with glyphs the PDF does not decode ("(c) Σ_{j=1}^{k-1}
        v_j < x ≤ Σ_{j=1}^k v_j", an exercise of book E p273), which the PDF hands over
        as several rows: its limits, scripts and big delimiters. They make one image on
        the line; a list item's mark stays text. Returns the rows taken in."""
        def content(r: Row) -> int:
            """Where the math starts: after an item's mark and the plain words before it
            ("3. (Summation.) Set sum ← Σ…")."""
            k, chars, first, words = 0, r.chars, True, 0
            while k < len(chars) and words <= 3:
                while k < len(chars) and chars[k].c.isspace():
                    k += 1
                e = k
                while e < len(chars) and not chars[e].c.isspace():
                    e += 1
                word = chars[k:e]
                plain_word = sum(c.c.isalpha() for c in word) >= 2 and not any(
                    c.c == "\ufffd" or MATH_FONT.search(c.font) or c.font in self.raw_math
                    or not (c.c.isalnum() or c.c in "().,:;") for c in word)
                mark = first and (is_item(r) or re.fullmatch(r"\(?\w{1,3}[.)]", "".join(c.c for c in word)))
                if not (plain_word or mark):
                    return k
                k, first, words = e, False, words + (not mark)
            return len(chars)  # running text, not a line of math
        if not any("\ufffd" in r.text for r in rows):
            return []
        def piece(s_: Row) -> bool:
            return s_.horizontal and kinds.get(id(s_)) in ("body", "small") and not is_item(s_) \
                and not PROSE_WORD.search(s_.text) and s_.size <= 1.05 * self.p["body_size"]
        lines = [r for r in rows if r.horizontal and kinds.get(id(r)) in ("body", "item", "small")
                 and r.size >= 0.9 * self.p["body_size"] and content(r) < len(r.chars)
                 and sum(c.c.isalnum() for c in r.chars[content(r):]) >= 2
                 and not PROSE_WORD.search("".join(c.c for c in r.chars[content(r):]))]
        bars = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
                if d["rect"].height <= 1.2 and 2 < d["rect"].width < 120]
        hosts = lines
        def start(h: Row) -> float:  # a big delimiter may open the line a little to the left
            k = content(h)
            return max(h.chars[k - 1].x1 if k else h.x0 - h.size, h.chars[k].x0 - h.size)
        owner: dict[int, Row] = {}
        for s_ in rows:
            if s_ in hosts or not piece(s_):
                continue
            mid = (s_.y0 + s_.y1) / 2
            for b in bars:  # a numerator or denominator goes with the line of its bar
                if b.x0 < s_.x1 and b.x1 > s_.x0 and (0 <= s_.y0 - b.y1 < 0.8 * s_.size
                                                       or 0 <= b.y0 - s_.y1 < 0.8 * s_.size):
                    mid = b.y0
                    break
            near = [(abs(mid - (h.y0 + h.y1) / 2), h) for h in hosts
                    if h.y0 - 0.6 * h.size < mid < h.y1 + 0.6 * h.size
                    and s_.x0 >= start(h) and s_.x0 < h.x1 + 6 * h.size]
            if near:
                owner[id(s_)] = min(near, key=lambda t: t[0])[1]
        taken: list[Row] = []
        for h in hosts:
            pieces = [s_ for s_ in rows if owner.get(id(s_)) is h]
            if "\ufffd" not in h.text and not any("\ufffd" in s_.text for s_ in pieces):
                continue  # decoded math: text says it
            k = content(h)
            body = [c for c in h.chars[k:]] + [c for s_ in pieces for c in s_.chars if not c.c.isspace()]
            runs: list[Run] = []
            for x in build_runs(h.chars[:k]):
                add_run(runs, x["t"], x["s"])
            runs.append(self._math_image(page, pno, h, body, rows))
            h.runs = runs
            taken += pieces
        return taken

    def _stacked_scripts(self, page: pymupdf.Page, pno: int, rows: list[Row], kinds: dict) -> list[Row]:
        """Limits stacked over and under a line's big operator ("Σ" with "n" above and
        "i=1" below, book E p135) come out as rows of their own, scattered into the
        text. Where a line has such small rows right above or below it, the math around
        them, with them, becomes one inline image on that line (text cannot say a sum
        with its limits). Returns the rows taken in."""
        taken: list[Row] = []
        hosts = [r for r in rows if r.horizontal and kinds.get(id(r)) in ("body", "item")
                 and len(r.text.strip()) > 3]
        def gap(s: Row, h: Row) -> float | None:  # how far a small row sits over or under a line
            if not (s is not h and s.horizontal and kinds.get(id(s)) in ("small", "body")
                    and s.size < 0.85 * h.size and len(s.text.strip()) <= 8 and not PROSE_WORD.search(s.text)
                    and s.x0 >= h.x0 - 2 and s.x1 <= h.x1 + 2):
                return None
            for d in (h.y0 - s.y1, s.y0 - h.y1):
                if -0.35 * h.size <= d < 0.25 * h.size:
                    return abs(d + 0.35 * h.size)
            return None
        bars = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
                if d["rect"].height <= 1.2 and 2 < d["rect"].width < 120]
        def anchored(s_: Row, h: Row) -> bool:
            """Over or under a big operator of the line, or a fraction bar set in it."""
            ops = any(c.x1 > s_.x0 - 1 and c.x0 < s_.x1 + 1 and (c.c in BIG_OPERATORS or c.c == "\ufffd"
                                                                  or (MATH_FONT.search(c.font) and "EX" in c.font.upper()))
                      for c in h.chars)
            bar = any(h.y0 < b.y0 < h.y1 and b.x1 > s_.x0 and b.x0 < s_.x1 for b in bars)
            return ops or bar
        best: dict[int, Row] = {}
        for s_ in rows:
            found = [(g, h) for h in hosts if (g := gap(s_, h)) is not None and anchored(s_, h)]
            if found:
                best[id(s_)] = min(found, key=lambda t: t[0])[1]
        for h in hosts:
            near = [s_ for s_ in rows if best.get(id(s_)) is h]
            if not near:
                continue
            chars = h.chars
            def prose(k: int) -> bool:  # a plain word of two letters or more: text, not math
                a = k
                while a > 0 and chars[a - 1].c.isalpha():
                    a -= 1
                b = k
                while b + 1 < len(chars) and chars[b + 1].c.isalpha():
                    b += 1
                word = chars[a:b + 1]
                return len(word) >= 2 and all(c.c.isalpha() and c.style in ("", "b") for c in word) \
                    and not any(MATH_FONT.search(c.font) or c.font in self.raw_math for c in word)
            spans = []
            for sat in near:
                inside = [k for k, c in enumerate(chars) if c.x1 > sat.x0 - 1 and c.x0 < sat.x1 + 1]
                if not inside:
                    continue
                a, b = min(inside), max(inside)
                while a > 0 and not prose(a - 1) and not (chars[a - 1].c == " " and a > 1 and prose(a - 2)):
                    a -= 1
                while b + 1 < len(chars) and not prose(b + 1) \
                        and not (chars[b + 1].c == " " and b + 2 < len(chars) and prose(b + 2)):
                    b += 1
                spans.append([a, b, [sat]])
            if not spans:
                continue
            spans.sort(key=lambda sp: (sp[0], sp[1]))
            merged = [spans[0]]
            for sp in spans[1:]:
                if sp[0] <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], sp[1])
                    merged[-1][2] += sp[2]
                else:
                    merged.append(sp)
            if is_item(h):  # the item's mark stays text
                lead = len(h.text) - len(h.text.lstrip())
                mark = next((k for k in range(lead, len(chars)) if chars[k].c == " "), 0)
                for sp in merged:
                    sp[0] = max(sp[0], mark + 1)
            runs: list[Run] = []
            at = 0
            for a, b, sats in merged:
                while a <= b and chars[a].c == " ":
                    a += 1
                for x in build_runs(chars[at:a]):
                    add_run(runs, x["t"], x["s"])
                body = chars[a:b + 1] + [c for s_ in sats for c in s_.chars if not c.c.isspace()]
                runs.append(self._math_image(page, pno, h, body))
                at = b + 1
            for x in build_runs(chars[at:]):
                add_run(runs, x["t"], x["s"])
            h.runs = runs
            for _, _, sats in merged:
                taken += sats
        return taken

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
            self._append_line(runs, self._caption_part(r))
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

    def _turned_blocks(self, pno: int, page: pymupdf.Page, rows: list[Row], captions: list[int],
                       consumed: set[int]) -> list[Figure]:
        """A table set sideways (a landscape page): its turned lines, shown as an image turned
        to read across, with its turned caption as the caption."""
        turned = [k for k, r in enumerate(rows) if not r.horizontal and k not in consumed]
        if len(turned) < TURNED_MIN_ROWS:
            return []
        cap_k = next((k for k in captions if k in turned), None)
        caption = self._caption(rows, cap_k, consumed) if cap_k is not None else []
        rest = [k for k in turned if k not in consumed]
        region = pymupdf.Rect(rows[rest[0]].bbox)
        for k in rest[1:]:
            region |= pymupdf.Rect(rows[k].bbox)
        consumed.update(turned)
        lead = rows[cap_k] if cap_k is not None else rows[rest[0]]
        region = (region + (-4, -4, 4, 4)) & unrotated_rect(page)
        table = self._turned_table(pno, page, region)
        if table is not None:
            if not table.get("caption") and caption:
                table["caption"] = caption
            self.stats["turned_tables"] += 1
            return [Figure(region.y0, [], table.get("caption", []), y1=region.y1, table=table)]
        pix = render_unrotated(page, region, self.p["image_dpi"] / 72, self._rotation(lead))
        path = self.img_dir / f"p{pno:03d}-turned.png"
        pix.save(path)
        self.stats["turned_tables"] += 1
        return [Figure(region.y0, [{"src": f"images/{path.name}", "w": pix.width, "h": pix.height,
                                    "page": pno, "box": [round(v, 1) for v in region]}],
                       caption, y1=region.y1)]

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
                found = self._tables(upright, rows, upright.rect.width)
            finally:
                self.raw_math, self.at = raw, at
            if len(found) == 1 and len(found[0].rows) >= 0.6 * len(rows):
                return found[0].block
            return None
        return None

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
            # spot colours (Separation, DeviceN) and CMYK come out wrong as raw files: render those
            plain_cs = img and img.get("colorspace") in (1, 3) and not re.search(
                r"Separation|DeviceN", img.get("cs-name", ""))
            if img and plain_cs and img["ext"] in ("jpeg", "jpg", "png") and not img.get("smask"):
                ext = "jpg" if img["ext"] in ("jpeg", "jpg") else "png"
                path = self.img_dir / f"{name}.{ext}"
                path.write_bytes(img["image"])
                return {"src": f"images/{path.name}", "w": img["width"], "h": img["height"]}
        zoom = self.p["image_dpi"] / 72
        pix = render_unrotated(page, box, zoom, rotate)
        path = self.img_dir / f"{name}.jpg"
        path.write_bytes(pix.tobytes("jpeg", jpg_quality=90))
        return {"src": f"images/{path.name}", "w": pix.width, "h": pix.height}

    def _vector_figures(self, pno: int, page: pymupdf.Page, rows: list[Row], captions: list[int],
                        consumed: set[int], infos: list[dict], used: set[int]) -> list[Figure]:
        regions = figure_regions(page, rows, self.p.get("vector_min_segments", 3))
        # a picture that line art is drawn over (boxes and arrows on a shaded backdrop) is
        # one figure with it: render them together, and the pieces join up
        changed = bool(regions)
        while changed:
            changed = False
            for k, info in enumerate(infos):
                hit = [j for j, rg in enumerate(regions) if k not in used and info["box"].intersects(rg + (-6, -6, 6, 6))]
                if hit:
                    joined = info["box"] | regions[hit[0]]
                    for j in hit[1:]:
                        joined |= regions[j]
                    regions = [rg for j, rg in enumerate(regions) if j not in hit] + [joined]
                    used.add(k)
                    changed = True
        # panels of one figure (charts and output tables side by side or stacked) have no
        # running text between them: the box around two of them holds no body line
        body = [pymupdf.Rect(r.bbox) for r in rows if r.horizontal and self._kind_size(r) == "body"
                and len(r.text.split()) >= 4]
        cap_ys = [rows[k].y0 for k in captions]
        merged = True
        while merged:
            merged = False
            for i in range(len(regions)):
                for j in range(i + 1, len(regions)):
                    box = regions[i] | regions[j]
                    upper, lower = sorted((regions[i], regions[j]), key=lambda rg: rg.y0)
                    # a caption in the gap between them (below one, or beside the next) parts them
                    parted = any(upper.y1 - 2 <= y <= lower.y0 + 2 for y in cap_ys)
                    if not parted and not any(b.intersects(box) and not b.intersects(regions[i])
                                              and not b.intersects(regions[j]) for b in body):
                        regions[i] = box
                        del regions[j]
                        merged = True
                        break
                if merged:
                    break
        regions.sort(key=lambda rg: (rg.y0, rg.x0))
        figures = []
        for k, region in enumerate(regions):
            caption: list[Run] = []
            cap_k = self._figure_caption(region, rows, captions, consumed, single=len(regions) == 1)
            cap_row = rows[cap_k] if cap_k is not None else None
            if cap_k is not None:
                caption = self._caption(rows, cap_k, consumed)
            grown = True
            while grown:  # labels inside/around the drawing belong to the figure, and the
                grown = False  # lines stacked on them (a chart's three-line title)
                for j, r in enumerate(rows):
                    if j in consumed:
                        continue
                    rb = pymupdf.Rect(r.bbox)
                    if (rb.intersects(region + (-6, -6, 6, 6)) and not self._is_body_text(r, region)) \
                            or (r.horizontal and is_label(r, region, self.p["body_size"])):
                        region |= rb
                        consumed.add(j)
                        grown = True
            tabled = not caption or re.match(r"\s*table\b", plain(caption), re.I)  # not a figure's grid
            grid = self._grid_table(page, region, rows, consumed) \
                if tabled and (cap_row is None or cap_row.horizontal) else None
            if grid is not None:  # a table drawn as a grid of lines: a table, not a picture
                if caption:
                    grid["caption"] = caption
                figures.append(Figure(region.y0, [], caption, y1=region.y1, table=grid))
                continue
            region = (region + (-4, -4, 4, 4)) & unrotated_rect(page)
            rotate = self._rotation(cap_row) if cap_row is not None else 0
            path = self.img_dir / f"p{pno:03d}-map{k or ''}.png"
            if path.name in self.crop_overrides:  # the crop was found cut: widen it as asked
                region = self._widen_crop(page, region, self.crop_overrides[path.name], rotate, rows)
            zoom = self.p["image_dpi"] / 72
            hide = furniture_in(self.furniture, region)
            pix = render_without(page, region, zoom, rotate, hide)
            for _ in range(CROP_ROUNDS):  # a drawing that runs into an edge of its crop was cut there
                cut = ink_edges(pix)
                if not cut or path.name in self.crop_overrides:
                    break
                reach = widen(region, image_to_page_edges({e: CROP_STEP for e in cut}, rotate), [],
                              unrotated_rect(page))
                labels = [j for j, r in enumerate(rows) if j not in consumed and r.horizontal
                          and pymupdf.Rect(r.bbox).intersects(reach) and not self._is_body_text(r, region)
                          and self._kind_size(r) != "body"]
                for j in labels:  # a label the lines run up to ("Experiment objective" over its arrows)
                    consumed.add(j)
                wider = region | pymupdf.Rect(rows[labels[0]].bbox) if labels else region
                for j in labels[1:]:
                    wider |= pymupdf.Rect(rows[j].bbox)
                if labels:
                    wider = (wider + (-4, -4, 4, 4)) & unrotated_rect(page)
                else:
                    wider = self._widen_crop(page, region, {e: CROP_STEP for e in cut}, rotate, rows)
                if wider == region:
                    break  # nothing beyond the edge: the ink only reaches it
                region = wider
                hide = furniture_in(self.furniture, region)
                pix = render_without(page, region, zoom, rotate, hide)
            pix.save(path)
            figures.append(Figure(region.y0, [{"src": f"images/{path.name}", "w": pix.width, "h": pix.height,
                                               "page": pno, "box": [round(v, 1) for v in region]}],
                                  caption, y1=region.y1))
        return figures

    def _widen_crop(self, page: pymupdf.Page, region: pymupdf.Rect, grow: dict[str, float], rotate: int,
                    rows: list[Row]) -> pymupdf.Rect:
        """Widen a figure's crop on the edges asked (named on the image), but only where
        the strip gained holds ink: a blank strip means the edge cut nothing."""
        # any text outside the figure stops an edge: body, captions (its own too), furniture
        blockers = [pymupdf.Rect(r.bbox) for r in rows if not pymupdf.Rect(r.bbox).intersects(region)]
        blockers += self.furniture_lines
        wide = widen(region, image_to_page_edges(grow, rotate), blockers, unrotated_rect(page))
        out = pymupdf.Rect(region)
        gap = 1  # a stroke right on the edge bleeds into the strip when rendered
        for strip, side in ((pymupdf.Rect(wide.x0, wide.y0, wide.x1, region.y0 - gap), "y0"),
                            (pymupdf.Rect(wide.x0, region.y1 + gap, wide.x1, wide.y1), "y1"),
                            (pymupdf.Rect(wide.x0, region.y0, region.x0 - gap, region.y1), "x0"),
                            (pymupdf.Rect(region.x1 + gap, region.y0, wide.x1, region.y1), "x1")):
            if strip.width > 0.5 and strip.height > 0.5 and has_ink(page, strip, furniture_in(self.furniture, strip)):
                setattr(out, side, getattr(wide, side))
        if out != region:
            self.stats["crops_widened"] += 1
        return out

    def _grid_table(self, page: pymupdf.Page, region: pymupdf.Rect, rows: list[Row],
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

    def _figure_caption(self, region: pymupdf.Rect, rows: list[Row], captions: list[int],
                        consumed: set[int], single: bool) -> int | None:
        free = [k for k in captions if k not in consumed]
        if single:
            return free[0] if free else None  # e.g. a map with a rotated caption beside it
        pitch = self.p["line_pitch"]
        side = lambda k: rows[k].horizontal and (rows[k].x1 <= region.x0 + 4 or rows[k].x0 >= region.x1 - 4)  # noqa: E731
        # a caption set beside the figure, level with its top (one publisher's side captions)
        level = [k for k in free if side(k) and abs(rows[k].y0 - region.y0) <= pitch]
        if level:
            return level[0]
        below = [k for k in free if rows[k].horizontal and 0 <= rows[k].y0 - region.y1 < 3 * pitch]
        if below:
            return min(below, key=lambda k: rows[k].y0)
        beside = [k for k in free if side(k) and region.y0 - 4 <= rows[k].y0 <= (region.y0 + region.y1) / 2]
        return min(beside, key=lambda k: rows[k].y0) if beside else None

    def _is_body_text(self, r: Row, region: pymupdf.Rect) -> bool:
        return r.horizontal and self._kind_size(r) == "body" and not pymupdf.Rect(r.bbox) in region

    def _save_cover(self, pno: int) -> dict | None:
        page = self.doc[pno]
        infos = sorted(page.get_image_info(xrefs=True), key=lambda x: -abs(pymupdf.Rect(x["bbox"])))
        if not infos:
            return None
        box = pymupdf.Rect(infos[0]["bbox"]) & unrotated_rect(page)
        # more than the one picture shows: a second picture drawn over it (the title set
        # as a masked image), or text: the cover is the whole page, rendered
        over = [i for i in infos[1:] if pymupdf.Rect(i["bbox"]).intersects(box)]
        if over or page.get_text("text").strip():
            return self._save_image(page, {"transform": (0, 0, 0, 0, 0, 0)}, unrotated_rect(page), "cover")
        return self._save_image(page, infos[0], box, "cover")


def extract(pdf_path: Path, params: dict, overrides: dict, out_dir: Path,
            drop_filler: bool = True) -> tuple[dict, list[dict]]:
    doc, review = Extractor(pdf_path, params, overrides, out_dir, drop_filler).run()
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            b.pop("_page", None)
            b.pop("_y1", None)
            b.pop("_size", None)
    _apply_replacements(doc, overrides.get("text_replace", []))
    pages = params.get("excerpt_of", {}).get("pages")
    boundaries.apply(doc, overrides.get("boundaries", {}), (lambda pno: pages[pno]) if pages else None)
    _demote_refs(doc)
    review += _heading_case(doc, overrides.get("heading_case", {}))
    return doc, review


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


def _by_number(group: list[Row]) -> list[list[Row]]:
    """A display holding several numbered equations, one part per number: each row goes
    with the number nearest it, splitting halfway between the numbered rows."""
    numbered = [r for r in group if getattr(r, "eqno", None)]
    if len(numbered) < 2:
        return [group]
    mids = [(r.y0 + r.y1) / 2 for r in numbered]
    cuts = [(a + b) / 2 for a, b in zip(mids, mids[1:])]
    parts: list[list[Row]] = [[] for _ in numbered]
    for r in group:
        mid = (r.y0 + r.y1) / 2
        parts[sum(mid > c for c in cuts)].append(r)
    return [p for p in parts if p]
