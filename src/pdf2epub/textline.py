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
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import pymupdf

from pdf2epub.model import Run, add_run, plain

ACCENTS = {
    "¨": "̈", "´": "́", "`": "̀", "ˆ": "̂", "˜": "̃",
    "ˇ": "̌", "¸": "̧", "˘": "̆", "˙": "̇", "˚": "̊",
    "˛": "̨", "˝": "̋", "¯": "̄",
}
UNDER = {"˜": "\u0330", "¯": "\u0331"}  # the same marks set under a letter, on a line of their own
DOTLESS = {"ı": "i", "ȷ": "j"}
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
# control characters are layout (a tab after a list number, a leader before a page number
# in a contents page, a stray line feed) and XML forbids most: they become spaces
CONTROLS = {k: " " for k in range(32)}
SMALL_CAPS_FONT = re.compile(r"(SC|SmallCaps|-Caps)$|SC[-_]|SmCp", re.IGNORECASE)

SCRIPT_SHIFT = 0.1  # baseline shift (fraction of glyph size) that means sup/sub
MATH_SYMBOLS = set("()[]{}=+−×÷≥≤<>/|·±∓≠≈→⇒∑∏∫√")
MATH_GAP = 0.17  # the same between two letters of a math font, which stand looser
MATH_LETTERS = re.compile(r"MT\d*MI|CMMI|MathItalic|MTMI", re.I)
WORD_GAP = 0.1  # glyph gap (fraction of font size) that means a missing word space
FLAG_SUPERSCRIPT = 1
FLAG_ITALIC = 2
FLAG_BOLD = 16
FLAG_SUBSCRIPT = 1 << 20  # ours, not MuPDF's: set by _script_shifts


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
    base: float = 0.0  # baseline y (origin), meaningful for horizontal rows

    @property
    def style(self) -> str:
        if self.flags & FLAG_SUPERSCRIPT:
            return "sup"
        if self.flags & FLAG_SUBSCRIPT:
            return "sub"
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


def document_rows(pdf_path: Path, aliases: dict[str, str] | None = None) -> list[list[Row]]:
    """Rows of every page of the PDF, computed once per process and file version.

    The stages that run in one process (analyze, extract, validate) share them;
    callers must treat them as read-only. ``aliases``: the font names to merge, as
    params.json keeps them (an excerpt merges them as its whole book did); found in
    the PDF when not given.
    """
    st = pdf_path.stat()
    key = (str(pdf_path.resolve()), st.st_size, st.st_mtime_ns,
           None if aliases is None else tuple(sorted(aliases.items())))
    if key not in _DOCUMENT_ROWS:
        _DOCUMENT_ROWS.clear()  # keep a single PDF in memory
        with pymupdf.open(pdf_path) as doc:
            aliases = font_aliases(doc) if aliases is None else aliases
            _DOCUMENT_ROWS[key] = [page_rows(page, aliases) for page in doc]
    return _DOCUMENT_ROWS[key]


DESCRIPTOR_KEYS = ("Flags", "ItalicAngle", "StemV", "FontBBox", "Ascent", "Descent", "CapHeight", "XHeight")


def _descriptor(doc: pymupdf.Document, xref: int) -> tuple | None:
    """A font's metrics as its descriptor gives them (Type 0 fonts: their descendant's)."""
    kind, val = doc.xref_get_key(xref, "DescendantFonts")
    if kind == "array":
        m = re.search(r"(\d+) 0 R", val)
        xref = int(m.group(1)) if m else xref
    elif kind == "xref":
        m = re.search(r"(\d+) 0 R", doc.xref_object(int(val.split()[0])))
        xref = int(m.group(1)) if m else xref
    kind, val = doc.xref_get_key(xref, "FontDescriptor")
    if kind != "xref":
        return None
    fd = int(val.split()[0])
    return tuple(doc.xref_get_key(fd, k)[1] for k in DESCRIPTOR_KEYS)


def _scrambled_twins(a: str, b: str) -> bool:
    """'DpwshgVxmrdv…Times-Bold' and 'QhwhsbFgvywt…Times-Bold': one font name behind
    prefixes of the same length (not 'Sabon-Italic' and 'Sabon-ItalicOsF')."""
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n >= 4 and len(a) == len(b) and a != b


def font_aliases(doc: pymupdf.Document) -> dict[str, str]:
    """Text font names that stand for one same font, mapped to the first met.

    Some PDFs (one publisher's, chapter by chapter) give the same embedded font a new
    scrambled prefix in every chapter; the styles found by name (body text, headings)
    then hold for one chapter only. Fonts whose descriptors match in every metric and
    whose names differ only in such a prefix are one font."""
    first: dict[tuple, list[tuple[str, str]]] = {}
    aliases: dict[str, str] = {}
    done: set[str] = set()
    for page in doc:
        for xref, _ext, _type, basefont, _name, _enc in page.get_fonts():
            if basefont in done:
                continue
            done.add(basefont)
            full = basefont.split("+", 1)[-1]
            text_name = basefont[:31].split("+", 1)[-1]  # MuPDF keeps 31 characters of a name
            desc = _descriptor(doc, xref)
            if desc is None or not any(desc):
                continue
            seen = first.setdefault(desc, [])
            twin = next((t for f, t in seen if _scrambled_twins(f, full)), None)
            if twin is not None and twin != text_name:
                aliases[text_name] = twin
            else:
                seen.append((full, text_name))
    return aliases


TEX_MATH_ITALIC = re.compile(r"^(MT2B?MIT|CMMI|CMBX?MI)", re.I)
TEX_MI_PUNCT = {":": ".", ";": ","}  # math italic sets its period and comma at these codes


TEX_SYMBOLS = re.compile(r"^(?:MT2SY|MTSYN?|CMSY)", re.I)
TEX_SY_DIGITS = {"0": "\u2032", "1": "\u221e", "2": "\u2208", "3": "\u220b"}  # ′ ∞ ∈ ∋: this font holds no digits


def _tex_math(c: str, font: str) -> str:
    if c == "\u20d7":  # a vector's arrow: readers' fonts show a box for it, so it is drawn with its letter
        return "\ufffd"
    if TEX_SYMBOLS.match(font):
        return TEX_SY_DIGITS.get(c, c)
    return TEX_MI_PUNCT.get(c, c) if TEX_MATH_ITALIC.match(font) else c


def page_rows(page: pymupdf.Page, aliases: dict[str, str] | None = None) -> list[Row]:
    """Return the page's visual rows, sorted top to bottom (font names through
    ``aliases``, see font_aliases)."""
    raw = page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP)
    aliases = aliases or {}
    lines: list[Row] = []
    for block in raw["blocks"]:
        for line in block.get("lines", []):
            chars = [
                Char(_tex_math(ch["c"], span["font"]), *ch["bbox"], span["size"],
                     aliases.get(span["font"], span["font"]), span["flags"], ch["origin"][1])
                for span in line["spans"]
                for ch in span["chars"]
            ]
            direction = tuple(line["dir"])
            chars = _drop_fake_spaces(_merge_accents(chars, direction), direction)
            if any(not c.c.isspace() for c in chars):
                lines.append(Row(chars, direction))
    lines = _marks_under(lines)
    _inline_fractions(page, lines)
    lines = [r for r in lines if any(not c.c.isspace() for c in r.chars)]
    rows = _merge_same_baseline([r for r in lines if r.horizontal]) + [r for r in lines if not r.horizontal]
    for row in rows:
        if row.horizontal:
            row.chars = _implicit_spaces(_negations(_struck_letters(row.chars)))
            _script_shifts(row)
        row.letterspaced = _fix_letterspacing(row)
        row.runs = _build_runs(row.chars)
    rows.sort(key=lambda r: (round(r.y0), r.x0))
    return rows


STACKED = "stacked:"  # font name of the one sign that stands for a fraction drawn as set, with its text
INLINE_FRACTION = 0.85  # numerator and denominator smaller than the line's text by this


def _inline_fractions(page: pymupdf.Page, lines: list[Row]) -> None:
    """A fraction stacked inside a line of text (book B p30: "the fact that 1/1 + 1/2 + 1/3
    + · · · + (1/p − 1) = 0") becomes "1/2" on the line, at the bar's place: its small
    numerator and denominator, set above and below a short bar, would otherwise scatter
    into the line and the rows around it. A display fraction, set at full size, is left
    to the display equations."""
    chars = [(row, c) for row in lines if row.horizontal for c in row.chars if not c.c.isspace()]
    if not chars:
        return
    bars = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
            if d["rect"].height <= 1.2 and 2 < d["rect"].width < 40]
    for bar in bars:
        y = (bar.y0 + bar.y1) / 2
        line = [c for _, c in chars if c.y0 < y < c.y1 and not bar.x0 - 1 <= (c.x0 + c.x1) / 2 <= bar.x1 + 1
                and abs((c.x0 + c.x1) / 2 - (bar.x0 + bar.x1) / 2) < 60]
        if not line:
            continue
        small = INLINE_FRACTION * max(c.size for c in line)  # a display fraction is set at full size
        within = [(row, c) for row, c in chars if bar.x0 - 1 <= (c.x0 + c.x1) / 2 <= bar.x1 + 1 and c.size <= small]
        num = [(row, c) for row, c in within if y - 1.2 * c.size < c.base <= y + 1]
        den = [(row, c) for row, c in within if y - 1 <= c.y0 + 0.2 * (c.y1 - c.y0) and c.base < y + 1.5 * c.size
               and all(c is not n for _, n in num)]
        if not num or not den:
            continue
        near = [c for _, c in num + den] + line
        if any(ch == "\ufffd" or ord(ch) < 32 for c in near for ch in c.c):
            continue  # math the PDF scrambles: left to the formula images
        host = max((c for c in line), key=lambda c: c.size)
        top = sorted((c for _, c in num), key=lambda c: c.x0)
        bottom = sorted((c for _, c in den), key=lambda c: c.x0)
        for row, c in num + den:
            row.chars = [x for x in row.chars if x is not c]
        def part(cs: list[Char]) -> str:  # "n(n + 1) + 1" over "2" reads "(n(n + 1) + 1)/2"
            t = "".join(c.c for c in cs).strip()
            return f"({t})" if re.search(r"[\s+\-−±×·=<>]", t) else t
        text = part(top) + "/" + part(bottom)
        hrow = next(row for row, c in chars if c is host)
        if any("((" in p or (p[0] == "(" and "(" in p[1:] and p[1:-1] == "".join(c.c for c in cs).strip())
               for p, cs in ((part(top), top), (part(bottom), bottom))):  # brackets in brackets: drawn as set
            box = [c for _, c in num + den]
            hrow.chars = sorted(hrow.chars + [Char("\ufffd", bar.x0, min(c.y0 for c in box), bar.x1, max(c.y1 for c in box),
                                                   host.size, STACKED + text, host.flags & ~FLAG_SUPERSCRIPT, host.base)],
                                key=lambda c: c.x0)
            chars = [(row, c) for row in lines if row.horizontal for c in row.chars if not c.c.isspace()]
            continue
        step = (bar.x1 - bar.x0) / len(text)
        made = [Char(ch, bar.x0 + k * step, host.y0, bar.x0 + (k + 1) * step, host.y1, host.size,
                     (top + bottom)[min(k, len(top + bottom) - 1)].font if ch != "/" else host.font,
                     host.flags & ~FLAG_SUPERSCRIPT, host.base)
                for k, ch in enumerate(text)]
        hrow.chars = sorted(hrow.chars + made, key=lambda c: c.x0)
        chars = [(row, c) for row in lines if row.horizontal for c in row.chars if not c.c.isspace()]


def _struck_letters(chars: list[Char]) -> list[Char]:
    """TeX's Polish "Ł" (book A): an "L" with the stroke of another font, which has no
    character of its own, printed over it."""
    out = list(chars)
    for bar in [c for c in chars if c.c == "\ufffd" and "CMR" in c.font]:
        for k, c in enumerate(out):
            if c.c in ("L", "l") and abs(c.base - bar.base) < 0.5 and bar.x0 >= c.x0 - 1 \
                    and min(c.x1, bar.x1) - max(c.x0, bar.x0) > 0.5 * min(c.x1 - c.x0, bar.x1 - bar.x0):
                out[k] = replace(c, c="Ł" if c.c == "L" else "ł")
                out = [x for x in out if x is not bar and not (x.c.isspace() and abs(x.x0 - bar.x0) < 0.1 and x.font == bar.font)]
                break
    return out


def _negations(chars: list[Char]) -> list[Char]:
    """Typeset math strikes a relation out with a slash of no width set before it
    ("i", slash, "=" for "i ≠ k"): written after the sign, as Unicode wants it, the
    two make the struck sign; left before, the slash fell on the letter in front."""
    out: list[Char] = []
    k = 0
    while k < len(chars):
        c = chars[k]
        j = k + 1
        while c.c == "\u0338" and j < len(chars) and chars[j].c.isspace():
            j += 1
        if c.c == "\u223c" and k + 1 < len(chars) and chars[k + 1].c == "=" and abs(chars[k + 1].x0 - c.x0) < 0.1 * c.size:
            out.append(replace(c, c="\u2245", y1=chars[k + 1].y1))  # a tilde set over an equals sign: "≅"
            k += 2
            continue
        if c.c == "\u0338" and j < len(chars):
            struck = unicodedata.normalize("NFC", chars[j].c + "\u0338")
            if len(struck) == 1:
                if j > k + 1 and out and not out[-1].c.isspace():
                    out.append(chars[k + 1])  # the space that stood between letter and sign
                out.append(replace(chars[j], c=struck))
                k = j + 1
                continue
        out.append(c)
        k += 1
    return out


def _implicit_spaces(chars: list[Char]) -> list[Char]:
    """Typeset math spaces its symbols by position only ("f(3) ≥ f(f(2)) + 1" has no
    space characters): turn a clear gap between two glyphs into a space."""
    out: list[Char] = []
    for c in chars:
        if out and not c.c.isspace() and not out[-1].c.isspace() \
                and c.x0 - out[-1].x1 > 0.2 * max(c.size, out[-1].size):
            last = out[-1]
            out.append(replace(last, c=" ", x0=last.x1, x1=c.x0, flags=last.flags & ~FLAG_SUPERSCRIPT))
        out.append(c)
    return out


def _script_shifts(row: Row) -> None:
    """Set superscript/subscript flags from geometry: a glyph smaller than the row's text
    whose baseline sits above (sup) or below (sub) the row baseline. MuPDF's own flag is
    unreliable in math (it marks full-size operators) and never marks subscripts."""
    size = row.size
    ink = [c for c in row.chars if not c.c.isspace()]
    tall = [c for c in ink if c.size > 1.25 * size and c.c.isalnum()]
    if len(tall) > 1:  # more small letters than others ("SS" with "Treatment" under it): they are the script
        foot = statistics.median(c.base for c in tall)
        off = [foot - c.base for c in ink if abs(c.size - size) < 0.1]
        if all(0.1 * size < abs(x) < size for x in off) and all(abs(c.base - foot) < 0.5 for c in tall):
            size = statistics.median(c.size for c in tall)
    main = [c for c in ink if c.size >= 0.9 * size]
    if not main:
        return
    ref = statistics.median(c.base for c in main)
    chars = []
    for c in row.chars:
        flags = c.flags & ~(FLAG_SUPERSCRIPT | FLAG_SUBSCRIPT)
        if not c.c.isspace() and c.size < 0.9 * size:
            shift = ref - c.base
            if shift > SCRIPT_SHIFT * c.size:
                flags |= FLAG_SUPERSCRIPT
            elif shift < -SCRIPT_SHIFT * c.size:
                flags |= FLAG_SUBSCRIPT
        chars.append(c if flags == c.flags else replace(c, flags=flags))
    for k in range(1, len(chars) - 1):  # a power inside a subscript may come up to the line itself
        a, c, b = chars[k - 1:k + 2]
        if c.size < 0.75 * size and not c.c.isspace() and c.style not in ("sup", "sub") and a.style == b.style == "sub":
            chars[k] = replace(c, flags=c.flags | FLAG_SUBSCRIPT)
    row.chars = _unstack_scripts(chars)


def _unstack_inner(run: list[Char]) -> list[Char]:
    """The same within one script: its own scripts, smaller, above and below its line."""
    big = max(c.size for c in run)
    out: list[Char] = []
    k = 0
    while k < len(run):
        end = k
        while end < len(run) and not run[end].c.isspace() and run[end].size < 0.87 * big:
            end += 1
        if end == k:
            out.append(run[k])
            k += 1
            continue
        part, foot = run[k:end], next((c.base for c in reversed(out) if not c.c.isspace()), None)
        if foot is not None:
            up = [c for c in part if c.base < foot - 0.05 * big]
            part = up + [c for c in part if all(c is not u for u in up)]
        out += part
        k = end
    return out


def _unstack_scripts(chars: list[Char]) -> list[Char]:
    """A superscript set over a subscript on the same glyph ("x" with "[k]" over "n,t")
    comes out interleaved, both being read left to right: each stretch of script glyphs
    is put back as the superscript, then the subscript. The gaps inside such a stack are
    no word spaces (the wider script reaches past the other one: "−1" over "t" read
    "−", "t", " ", "1"), nor is the small gap a slanted letter leaves before its script."""
    def script(c: Char) -> bool:
        return c.style in ("sup", "sub")

    out: list[Char] = []
    k = 0
    while k < len(chars):
        c = chars[k]
        if c.c.isspace() and out and not out[-1].c.isspace() and not script(out[-1]) and k + 1 < len(chars) \
                and script(chars[k + 1]) and chars[k + 1].x0 - out[-1].x1 < 0.45 * out[-1].size:
            k += 1  # "X [i]": the script belongs to the letter before it
            continue
        if not script(c):
            out.append(c)
            k += 1
            continue
        end = k
        while end < len(chars) and (script(chars[end]) or (
                chars[end].c.isspace() and end + 1 < len(chars) and script(chars[end + 1]))):
            end += 1
        run = chars[k:end]
        marks = [x for x in run if not x.c.isspace()]
        if len({x.style for x in marks}) == 1:  # a stack within the script ("δ" with "2" over "rot")
            run = _unstack_inner(run)
        if len({x.style for x in marks}) == 2:  # a stack: its inner gaps are not spaces
            out += [x for x in marks if x.style == "sup"] + [x for x in marks if x.style == "sub"]
        else:
            out += run
        k = end
    return out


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


def _marks_under(lines: list[Row]) -> list[Row]:
    """An accent alone on its line, under a letter of the line above ("u" with a tilde
    below): it goes on its letter. Left as a line, it cuts the paragraph in two."""
    out = []
    for r in lines:
        own = [c for c in r.chars if not c.c.isspace()]
        host = None
        if r.horizontal and len(own) == 1 and own[0].c in UNDER:
            m = own[0]
            host = next(((h, k) for h in lines if h is not r and h.horizontal for k, c in enumerate(h.chars)
                         if c.c.isalpha() and 0.4 * m.size < m.y0 - c.y0 < 1.2 * m.size
                         and min(m.x1, c.x1) - max(m.x0, c.x0) > 0.6 * min(m.x1 - m.x0, c.x1 - c.x0)), None)
        if host is None:
            out.append(r)
            continue
        h, k = host
        h.chars[k] = replace(h.chars[k], c=h.chars[k].c + UNDER[own[0].c])
    return out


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
            loose = prev.font == c.font and all(x.c.isalpha() or x.c == "/" for x in (prev, c)) and MATH_LETTERS.search(c.font)  # "min" set as three variables
            if gap > (MATH_GAP if loose else WORD_GAP) * min(prev.size, c.size):
                out.append(replace(prev, c=" ", flags=prev.flags & ~FLAG_SUPERSCRIPT))
        out.append(c)
    return out


def _merge_same_baseline(rows: list[Row]) -> list[Row]:
    """Join pieces of one visual line that the PDF split into separate lines.

    Pieces match when their bbox centres or their baselines agree (a superscript makes a
    piece taller, so its centre moves while its baseline does not). A lone radical sign
    sits above its line and joins the line it overlaps. Pieces may interleave
    horizontally (e.g. "side length √2" split around the radical); their characters are
    merged in reading order as long as none overlap. Passes repeat until nothing joins:
    a line made whole by its scripts may then match a piece it could not before.
    """
    while True:
        before = len(rows)
        rows = _merge_pass(rows)
        if len(rows) == before:
            return rows


def _merge_pass(rows: list[Row]) -> list[Row]:
    rows = sorted(rows, key=lambda r: ((r.y0 + r.y1) / 2, r.x0))
    merged: list[Row] = []
    for row in rows:
        target = next((m for m in reversed(merged[-4:]) if _same_line(m, row)), None)
        if target is None:
            merged.append(row)
            continue
        target.chars = _join_chars(target, row)
    # a radical may have been compared before its line was whole: attach the leftovers
    for rad in [m for m in merged if _radical_only(m)]:
        line = next((m for m in merged if m is not rad and not _radical_only(m) and _same_line(m, rad)), None)
        if line is not None:
            line.chars = _join_chars(line, rad)
            merged.remove(rad)
    return merged


def _same_line(m: Row, row: Row) -> bool:
    size = max(m.size, row.size)
    if size >= 1.3 * min(m.size, row.size) and not _scripts_of(m, row):  # not a big chapter number
        return False
    if _radical_only(m) or _radical_only(row):
        rad, line = (m, row) if _radical_only(m) else (row, m)
        return _radicand(rad, line)
    else:
        aligned = (abs((m.y0 + m.y1) / 2 - (row.y0 + row.y1) / 2) < 0.35 * size
                   or abs(_baseline(m) - _baseline(row)) < 0.15 * size
                   or _scripts_of(m, row))
    if not aligned:
        return False
    if row.x0 >= m.x1 - 0.5 or row.x1 <= m.x0 + 0.5:
        return True
    ink = lambda r: [c for c in r.chars if not c.c.isspace()]  # noqa: E731
    # a subscript set under a superscript ("x" with "[k]" over "n,t", "σ²" over "x") shares
    # only its horizontal extent: two script-size glyphs one above the other do not collide
    # (full-size ones do: a display's numerator over its denominator is no line)
    def collide(a: Char, b: Char) -> bool:
        if min(a.x1, b.x1) - max(a.x0, b.x0) <= 0.3 * min(a.x1 - a.x0, b.x1 - b.x0, 1e9) + 0.01:
            return False
        scripts = max(a.size, b.size) < 0.9 * size
        return not scripts or min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5 * min(a.y1 - a.y0, b.y1 - b.y0)

    hits = [(a, b) for a in ink(m) for b in ink(row) if collide(a, b)]
    if hits and abs(_baseline(m) - _baseline(row)) < 0.05 * size and all(max(a.size, b.size) < 0.9 * size for a, b in hits):
        # two halves of one line that meet at a pile of scripts ("D" with primes over primes)
        return min(m.x1, row.x1) - max(m.x0, row.x0) < size
    return not hits


def _scripts_of(m: Row, row: Row) -> bool:
    """Is one of the two pieces the scripts of the other, a line of running text? The PDF
    may set sub- and superscripts as lines of their own ("x[k]" with "n,t" below it, book F
    p481): smaller type lying within the text line's band. A big chapter number beside
    its title is no running text (a few characters at most; "x and y." is)."""
    big, small = (m, row) if m.size >= row.size else (row, m)
    if big.size > 2 * small.size or sum(not c.c.isspace() for c in big.chars) < 6:
        return False
    if not (small.y0 >= big.y0 - 0.1 * big.size and small.y1 <= big.y1 + 0.25 * big.size):
        return False
    if small.x1 < big.x0 - 0.5 * big.size or small.x0 > big.x1 + 0.5 * big.size:
        return False  # set apart beside the line, not on it: a note in the margin ("SIDE NOTE")
    # a script overlaps the band of its line's letters; the limits of a sum ("n" over
    # "Σ", "i=1" under it) sit wholly above or below it and stay rows of their own
    text = [c for c in big.chars if not c.c.isspace() and abs(c.size - big.size) < 0.1 * big.size]
    if not text:
        return False
    top = statistics.median(c.y0 for c in text)
    bottom = statistics.median(c.y1 for c in text)
    ink = [c for c in small.chars if not c.c.isspace()]
    return bool(ink) and all(min(c.y1, bottom) - max(c.y0, top) >= 0.4 * (c.y1 - c.y0) for c in ink)


def _radicand(rad: Row, line: Row) -> bool:
    """Each radical sign is followed, right under its top, by a character of the line."""
    signs = [c for c in rad.chars if c.c == "√"]
    return all(any(abs(c.x0 - s.x1) < 1.5 and s.y0 - 1 < c.y0 < s.y1 for c in line.chars if not c.c.isspace())
               for s in signs)


def _radical_only(r: Row) -> bool:
    return all(c.c in "√ " for c in r.chars)


def _baseline(r: Row) -> float:
    bases = [round(c.base, 1) for c in r.chars if not c.c.isspace()]
    return Counter(bases).most_common(1)[0][0] if bases else (r.y0 + r.y1) / 2


def _join_chars(a: Row, b: Row) -> list[Char]:
    if b.x0 >= a.x1 - 0.5 or b.x1 <= a.x0 + 0.5:  # side by side: keep each piece intact
        left, right = (a, b) if b.x0 >= a.x1 - 0.5 else (b, a)
        chars = list(left.chars)
        gap = right.x0 - left.x1
        if gap > 0.15 * left.size and chars[-1].c != " " and right.chars[0].c != " ":
            last = chars[-1]
            chars.append(replace(last, c=" ", x0=last.x1, x1=right.x0, flags=last.flags & ~FLAG_SUPERSCRIPT))
        return chars + right.chars
    out: list[Char] = []
    order: dict[int, float] = {}
    for piece in (a, b):  # as each piece reads: a ligature's "i" may be boxed past the letter after it
        at = float("-inf")
        for c in piece.chars:
            at = order[id(c)] = max(at, c.x0) if at - c.x0 < 0.5 * c.size else c.x0
    for c in sorted(a.chars + b.chars, key=lambda c: (order[id(c)], c.c.isspace())):
        if c.c.isspace():
            if out and not out[-1].c.isspace():
                out.append(c)
            continue
        if out and not out[-1].c.isspace() and c.x0 - out[-1].x1 > 0.15 * c.size \
                and abs(c.base - out[-1].base) < 0.1 * c.size:  # no space before an exponent
            last = out[-1]
            out.append(replace(last, c=" ", x0=last.x1, x1=c.x0, flags=last.flags & ~FLAG_SUPERSCRIPT))
        out.append(c)
    while out and out[-1].c.isspace():
        out.pop()
    return out


def _fix_letterspacing(row: Row) -> bool:
    """Rebuild word spaces of letter-spaced rows from glyph gaps."""
    tokens = "".join(c.c for c in row.chars).split()
    if len(tokens) < 4 or sum(len(t) == 1 for t in tokens) / len(tokens) < 0.6:
        return False
    glyphs = [c for c in row.chars if c.c != " "]
    if sum(c.c in MATH_SYMBOLS for c in glyphs) > 0.15 * len(glyphs):
        return False  # symbols set apart (a formula like "f(3) ≥ f(f(2)) + 1"), not spaced letters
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


def build_runs(chars: list[Char]) -> list[Run]:
    return _build_runs(chars)


def _build_runs(chars: list[Char]) -> list[Run]:
    runs: list[Run] = []
    over: Char | None = None  # the script that the next, smaller one hangs from
    deep = ""
    for c in chars:
        t = c.c.translate(LIGATURES).translate(CONTROLS)
        s = "" if t.isspace() else c.style
        if s not in ("sup", "sub"):
            if t == "_" and over is not None and c.size < 1.05 * over.size:
                s = over.style  # an underscore between two scripts is one of them
            elif not t.isspace():
                over, deep = None, ""
        elif over is None or s != over.style or c.size > 0.95 * over.size:
            over, deep = c, ""
        elif c.size < 0.87 * over.size:  # a script of a script: "x" with "j", and "i" under the "j"
            deep = "sup" if c.base < over.base - 0.05 * over.size else "sub"
            s = f"{s}>{deep}"
        add_run(runs, t, s)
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
