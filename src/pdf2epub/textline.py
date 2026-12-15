"""Rebuild visual text rows from PyMuPDF ``rawdict`` output.

Works at character level to fix typical LaTeX/PDF artefacts:
- spacing accents emitted as separate glyphs (``¨O`` -> ``Ö``, ``´e`` -> ``é``),
- fake spaces inserted before raised accent glyphs (``SP ¨O`` -> ``SPÖ``),
- ligatures (``ﬁ`` -> ``fi``),
- letter-spaced text (``S T U A RT`` -> ``STUART``),
- several PDF "lines" sharing one baseline (merged into one row).
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import pymupdf

from pdf2epub.model import Run, add_run, plain

ACCENTS = {
    "¨": "̈", "´": "́", "`": "̀", "ˆ": "̂", "˜": "̃",
    "ˇ": "̌", "¸": "̧", "˘": "̆", "˙": "̇", "˚": "̊",
    "˛": "̨", "˝": "̋", "¯": "̄",
}
DOTLESS = {"ı": "i", "ȷ": "j"}
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
SMALL_CAPS_FONT = re.compile(r"(SC|SmallCaps|-Caps)$|SC[-_]|SmCp", re.IGNORECASE)

WORD_GAP = 0.1  # glyph gap (fraction of font size) that means a missing word space
FLAG_SUPERSCRIPT = 1
FLAG_ITALIC = 2
FLAG_BOLD = 16


@dataclass
class Char:
    c: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    flags: int

    @property
    def style(self) -> str:
        if self.flags & FLAG_SUPERSCRIPT:
            return "sup"
        if self.flags & FLAG_BOLD or "Bold" in self.font:
            return "b"
        if self.flags & FLAG_ITALIC or "Italic" in self.font or "Oblique" in self.font:
            return "i"
        if SMALL_CAPS_FONT.search(self.font):
            return "sc"
        return ""


@dataclass
class Row:
    """One visual line of text."""

    chars: list[Char]
    dir: tuple[float, float]
    letterspaced: bool = False
    runs: list[Run] = field(default_factory=list)
    # geometry derived from `chars`, computed on first use; reset whenever `chars` is replaced
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "chars" and "_cache" in self.__dict__:
            self._cache.clear()
        object.__setattr__(self, name, value)

    @property
    def horizontal(self) -> bool:
        return abs(self.dir[0] - 1) < 0.05 and abs(self.dir[1]) < 0.05

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        box = self._cache.get("bbox")
        if box is None:
            cs = [c for c in self.chars if c.c != " "] or self.chars
            box = (min(c.x0 for c in cs), min(c.y0 for c in cs), max(c.x1 for c in cs), max(c.y1 for c in cs))
            self._cache["bbox"] = box
        return box

    x0 = property(lambda self: self.bbox[0])
    y0 = property(lambda self: self.bbox[1])
    x1 = property(lambda self: self.bbox[2])
    y1 = property(lambda self: self.bbox[3])

    @property
    def text(self) -> str:
        return plain(self.runs)

    @property
    def size(self) -> float:
        """Dominant font size (by number of non-space characters)."""
        if "size" not in self._cache:
            self._cache["size"] = _dominant([round(c.size, 1) for c in self.chars if not c.c.isspace()] or [0.0])
        return self._cache["size"]

    @property
    def font(self) -> str:
        if "font" not in self._cache:
            self._cache["font"] = _dominant([c.font for c in self.chars if not c.c.isspace()] or [""])
        return self._cache["font"]

    def style_share(self, style: str) -> float:
        glyphs = [c for c in self.chars if not c.c.isspace()]
        return sum(c.style == style for c in glyphs) / len(glyphs) if glyphs else 0.0


def _dominant(values: list) -> object:
    return statistics.mode(values)


_DOCUMENT_ROWS: dict[tuple, list[list[Row]]] = {}


def document_rows(pdf_path: Path) -> list[list[Row]]:
    """Rows of every page of the PDF, computed once per process and file version.

    The stages that run in one process (analyze, extract, validate) share them;
    callers must treat them as read-only.
    """
    st = pdf_path.stat()
    key = (str(pdf_path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _DOCUMENT_ROWS:
        _DOCUMENT_ROWS.clear()  # keep a single PDF in memory
        with pymupdf.open(pdf_path) as doc:
            _DOCUMENT_ROWS[key] = [page_rows(page) for page in doc]
    return _DOCUMENT_ROWS[key]


def page_rows(page: pymupdf.Page) -> list[Row]:
    """Return the page's visual rows, sorted top to bottom."""
    raw = page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP)
    lines: list[Row] = []
    for block in raw["blocks"]:
        for line in block.get("lines", []):
            chars = [
                Char(ch["c"], *ch["bbox"], span["size"], span["font"], span["flags"])
                for span in line["spans"]
                for ch in span["chars"]
            ]
            direction = tuple(line["dir"])
            chars = _drop_fake_spaces(_merge_accents(chars, direction), direction)
            if any(not c.c.isspace() for c in chars):
                lines.append(Row(chars, direction))
    rows = _merge_same_baseline([r for r in lines if r.horizontal]) + [r for r in lines if not r.horizontal]
    for row in rows:
        row.letterspaced = _fix_letterspacing(row)
        row.runs = _build_runs(row.chars)
    rows.sort(key=lambda r: (round(r.y0), r.x0))
    return rows


def _span(c: Char, direction: tuple[float, float]) -> tuple[float, float]:
    """Extent of a glyph along the writing direction (works for rotated text)."""
    dx, dy = direction
    proj = [x * dx + y * dy for x in (c.x0, c.x1) for y in (c.y0, c.y1)]
    return min(proj), max(proj)


def _merge_accents(chars: list[Char], direction: tuple[float, float]) -> list[Char]:
    drop: set[int] = set()
    for i, acc in enumerate(chars):
        if acc.c not in ACCENTS:
            continue
        a0, a1 = _span(acc, direction)
        best, best_overlap = None, 0.3 * (a1 - a0)
        for j in (i - 1, i + 1, i + 2):
            if 0 <= j < len(chars) and j not in drop and chars[j].c.isalpha():
                b0, b1 = _span(chars[j], direction)
                overlap = min(a1, b1) - max(a0, b0)
                if overlap >= best_overlap:
                    best, best_overlap = j, overlap
        if best is None:
            continue
        base = chars[best]
        composed = unicodedata.normalize("NFC", DOTLESS.get(base.c, base.c) + ACCENTS[acc.c])
        chars[best] = replace(base, c=composed)
        drop.add(i)
    return [c for k, c in enumerate(chars) if k not in drop]


def _drop_fake_spaces(chars: list[Char], direction: tuple[float, float]) -> list[Char]:
    """Drop spaces whose following glyph starts at (or before) the space itself, and add
    the spaces some PDFs omit (words separated only by a positioning gap)."""
    out: list[Char] = []
    for k, c in enumerate(chars):
        if c.c == " ":
            nxt = next((n for n in chars[k + 1:] if n.c != " "), None)
            s0, s1 = _span(c, direction)
            if nxt is not None and _span(nxt, direction)[0] < s0 + 0.35 * max(s1 - s0, 0.1):
                continue
            if out and out[-1].c == " ":
                continue
        elif out and out[-1].c != " ":
            prev = out[-1]
            gap = _span(c, direction)[0] - _span(prev, direction)[1]
            if gap > WORD_GAP * min(prev.size, c.size):
                out.append(replace(prev, c=" ", flags=prev.flags & ~FLAG_SUPERSCRIPT))
        out.append(c)
    return out


def _merge_same_baseline(rows: list[Row]) -> list[Row]:
    rows = sorted(rows, key=lambda r: ((r.y0 + r.y1) / 2, r.x0))
    merged: list[Row] = []
    for row in rows:
        yc = (row.y0 + row.y1) / 2
        target = next(
            (m for m in reversed(merged[-4:])
             if abs((m.y0 + m.y1) / 2 - yc) < 0.35 * max(m.size, row.size)
             and (row.x0 >= m.x1 - 0.5 or row.x1 <= m.x0 + 0.5)),
            None,
        )
        if target is None:
            merged.append(row)
            continue
        left, right = (target, row) if row.x0 >= target.x1 - 0.5 else (row, target)
        chars = list(left.chars)
        gap = right.x0 - left.x1
        if gap > 0.15 * left.size and chars[-1].c != " " and right.chars[0].c != " ":
            last = chars[-1]
            chars.append(replace(last, c=" ", x0=last.x1, x1=right.x0, flags=last.flags & ~FLAG_SUPERSCRIPT))
        target.chars = chars + right.chars
    return merged


def _fix_letterspacing(row: Row) -> bool:
    """Rebuild word spaces of letter-spaced rows from glyph gaps."""
    tokens = "".join(c.c for c in row.chars).split()
    if len(tokens) < 4 or sum(len(t) == 1 for t in tokens) / len(tokens) < 0.6:
        return False
    glyphs = [c for c in row.chars if c.c != " "]
    gaps = [b.x0 - a.x1 for a, b in zip(glyphs, glyphs[1:])]
    median = statistics.median(gaps)
    threshold = max(median * 1.8, median + 0.8 * statistics.median(c.size for c in glyphs) * 0.25)
    chars: list[Char] = [glyphs[0]]
    for gap, g in zip(gaps, glyphs[1:]):
        if gap > threshold:
            chars.append(replace(g, c=" ", x0=chars[-1].x1, x1=g.x0))
        chars.append(g)
    row.chars = chars
    return True


def _build_runs(chars: list[Char]) -> list[Run]:
    runs: list[Run] = []
    for c in chars:
        add_run(runs, c.c.translate(LIGATURES), "" if c.c.isspace() else c.style)
    for r in runs:  # small-caps digits are just old-style figures
        if r["s"] == "sc" and not any(ch.isalpha() for ch in r["t"]):
            r["s"] = ""
    merged: list[Run] = []
    for k, r in enumerate(runs):
        # a single space between two runs of the same style belongs to that style ("de facto")
        if r["t"].isspace() and 0 < k < len(runs) - 1 and runs[k - 1]["s"] == runs[k + 1]["s"]:
            add_run(merged, r["t"], runs[k - 1]["s"])
        else:
            add_run(merged, r["t"], r["s"])
    return merged
