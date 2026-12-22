"""Synthetic PDFs for end-to-end tests: text set line by line with pymupdf, run
through analyze and extract. No page of any real book is used."""

import tempfile
from pathlib import Path

import pymupdf

from pdf2epub.analyze import analyze
from pdf2epub import zoned
from pdf2epub.layout import Zone
from pdf2epub.model import plain

FONT, SIZE, LEADING = "tiro", 10, 12
LEFT, RIGHT, INDENT = 50, 350, 15
FILL = ("Plain body text fills each line of the page from the left margin to the right one so that "
        "the measure of the column is clear to anyone who reads it with care and patience. ")


def wrap(text: str, indent: float = INDENT, left: float = LEFT, right: float = RIGHT) -> list[tuple[float, str]]:
    """A paragraph set justified-left in the column: (x, line) pairs, the first
    line indented by ``indent``."""
    out, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        room = right - left - (indent if not out else 0)
        if cur and pymupdf.get_text_length(trial, FONT, SIZE) > room:
            out.append(cur)
            cur = w
        else:
            cur = trial
    lines = out + [cur]
    return [(left + (indent if i == 0 else 0), t) for i, t in enumerate(lines)]


def body(paragraphs: int = 3) -> list[tuple[float, str]]:
    """Ordinary paragraphs, so that analyze finds the body type and margins."""
    out: list[tuple[float, str]] = []
    for _ in range(paragraphs):
        out += wrap(FILL * 3)
    return out


def make_pdf(pages: list[list[tuple]]) -> Path:
    """Pages 400x600, each a list of (x, text), (x, text, size) or (x, text, size, font) lines set one
    leading apart; a line of None text leaves a blank line."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=400, height=600)
        y = 60
        for x, text, *rest in lines:  # (x, text[, size[, font]])
            if text is not None:
                page.insert_text((x, y), text, fontname=rest[1] if len(rest) > 1 else FONT,
                                 fontsize=rest[0] if rest else SIZE)
            y += LEADING
    path = Path(tempfile.mkdtemp()) / "synthetic.pdf"
    doc.save(path)
    return path


def zone(kind: str, first: float, last: float, x0: float = LEFT - 2, x1: float = RIGHT + 2, score: float = 0.9) -> Zone:
    """A box, as the layout model gives them, around lines `first`..`last` of a page of make_pdf."""
    return Zone(kind, score, x0, 60 + LEADING * first - 9, x1, 60 + LEADING * last + 3)


def convert(pages: list[list[tuple]], overrides: dict | None = None, params_extra: dict | None = None,
            zones: dict[int, list[Zone]] | None = None) -> dict:
    """`zones`: the boxes of each page; text in none of them is boxed by its lines."""
    pdf = make_pdf(pages)
    params, _ = analyze(pdf)
    params.update(params_extra or {})
    doc, _ = zoned.extract(pdf, params, overrides or {}, Path(tempfile.mkdtemp()), zones or {})
    return doc


def blocks(doc: dict) -> list[tuple[str, str]]:
    """(class, text) of each block, page markers left out."""
    return [(b.get("cls", b["t"]), " ".join(plain(b.get("runs", [])).split()))
            for s in doc["sections"] for b in s["blocks"] if b["t"] != "pb"]
