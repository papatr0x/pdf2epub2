"""Vector figures: group a page's line art into figure regions.

A figure is a cluster of nearby drawing paths with enough segments. Not figures:
the page background, purely horizontal strokes (rules, fraction bars), and frames
(line art that encloses a whole sentence of text, e.g. a boxed problem statement).
Shared by analyze (which pages have figures), extract (rendering) and validate
(text inside figures is not expected in the EPUB text).
"""

from __future__ import annotations

import pymupdf

from pdf2epub.textline import Row

CLUSTER_GAP = 6.0   # points between paths that still belong to one figure
ROW_GAP = 60.0      # side-by-side drawings (A -> B) closer than this form one figure
FRAME_WORDS = 4     # a row with this many words inside simple line art makes it a frame
FRAME_MAX_SEGMENTS = 12  # a box is a handful of strokes; maps and diagrams have more


def _segments(d: dict) -> int:
    return sum(4 if it[0] in ("re", "qu") else 1 for it in d["items"])


def _band(d: dict) -> pymupdf.Rect | None:
    """Area painted by a shading: a fill without outline, or a very thick stroke."""
    rect = pymupdf.Rect(d["rect"])
    width = d.get("width") or 0
    if d.get("color") is not None and width > 3:
        half = width / 2
        return rect + ((0, -half, 0, half) if rect.height < rect.width else (-half, 0, half, 0))
    if d.get("color") is None and d.get("fill") is not None:
        return rect
    return None


def _ink(d: dict) -> tuple[pymupdf.Rect, int, bool]:
    """(painted box, segment count, is a thin horizontal stroke) of a line-art path."""
    rect = pymupdf.Rect(d["rect"])
    # a straight line has a zero-width box, which pymupdf treats as empty: give it some body
    # several parallel lines in one path (e.g. l1, l2, l3 of a diagram) are line art, not a rule
    return rect + (-0.5, -0.5, 0.5, 0.5), _segments(d), _horizontal_only(d) and rect.height <= 2


def _horizontal_only(d: dict) -> bool:
    if d["rect"].height <= 1.5:
        return True
    return all(it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 for it in d["items"])


def _is_background(d: dict, page_area: float) -> bool:
    if abs(d["rect"]) >= 0.9 * page_area:
        return True
    fill = d.get("fill")
    return d.get("color") is None and fill is not None and min(fill) > 0.97  # white patch


def figure_regions(page: pymupdf.Page, rows: list[Row], min_segments: int) -> list[pymupdf.Rect]:
    """Bounding boxes (drawings only, without labels) of the page's line-art figures."""
    return page_art(page, rows, min_segments)[0]


def page_art(page: pymupdf.Page, rows: list[Row],
             min_segments: int) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """(figures, frames): line-art figure boxes, and boxes drawn around text."""
    area = abs(page.rect)
    paths = [d for d in page.get_drawings() if not _is_background(d, area)]
    bands = [b for b in (_band(d) for d in paths) if b is not None]
    boxed = [_ink(d) for d in paths if _band(d) is None]
    near = lambda a, b: (a + (-CLUSTER_GAP, -CLUSTER_GAP, CLUSTER_GAP, CLUSTER_GAP)).intersects(b)  # noqa: E731
    clusters = _merge([(r, n) for r, n, horiz in boxed if not horiz], near)
    # horizontal strokes (axes, bases) join a figure they touch, but never start one:
    # on their own they are rules or fraction bars
    strokes = [(r, n) for r, n, horiz in boxed if horiz]
    changed = True
    while changed:
        changed = False
        for k, (rect, n) in enumerate(clusters):
            for sr in [st for st in strokes if near(rect, st[0])]:
                rect, n = rect | sr[0], n + sr[1]
                strokes.remove(sr)
                changed = True
            clusters[k] = (rect, n)
    clusters = _merge(clusters, near)
    pieces = [rect for rect, _ in clusters]
    clusters = _merge(clusters, _same_row)
    def encloses_text(rect: pymupdf.Rect) -> bool:
        return any(sum(any(c.isalpha() for c in w) for w in r.text.split()) >= FRAME_WORDS
                   and pymupdf.Rect(r.bbox) in rect + (-2, -2, 2, 2) for r in rows if r.horizontal)

    regions, frames = [], []
    for rect, n in clusters:
        # several boxes side by side (e.g. "A => B => C") form a diagram, not a text box
        diagram = sum(1 for pc in pieces if pc in rect + (-1, -1, 1, 1)) >= 2
        if n <= FRAME_MAX_SEGMENTS and rect.width >= 20 and encloses_text(rect) and not diagram:
            frames.append(rect)  # a box drawn around text, not a figure
        elif n >= min_segments and rect.width >= 20 and rect.height >= 6:
            regions.append(rect)
    # shaded panels behind text are boxes; other shading (e.g. behind a chapter number,
    # or inside a figure, which is rendered with it) is decoration
    for rect, _ in _merge([(b, 1) for b in bands], near):
        if encloses_text(rect) and not any(rect.intersects(f) for f in frames):
            frames.append(rect)
    key = lambda r: (r.y0, r.x0)  # noqa: E731
    return sorted(regions, key=key), sorted(frames, key=key)


def _same_row(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
    """Drawings set side by side (e.g. 'before -> after') share most of their height."""
    overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    gap = max(a.x0, b.x0) - min(a.x1, b.x1)
    return overlap >= 0.5 * min(a.height, b.height) and gap <= ROW_GAP


def _merge(clusters: list[tuple[pymupdf.Rect, int]], close) -> list[tuple[pymupdf.Rect, int]]:
    merged = True
    while merged:  # until no two clusters are close
        merged = False
        out: list[tuple[pymupdf.Rect, int]] = []
        for rect, n in clusters:
            for k, (r2, n2) in enumerate(out):
                if close(rect, r2):
                    out[k] = (r2 | rect, n2 + n)
                    merged = True
                    break
            else:
                out.append((rect, n))
        clusters = out
    return clusters


def is_label(r: Row, region: pymupdf.Rect, body_size: float) -> bool:
    """Short text set inside or right next to the line art (point names, axis labels)."""
    rb = pymupdf.Rect(r.bbox)
    pad = 0.8 * body_size
    if not rb.intersects(region + (-pad, -pad, pad, pad)):
        return False
    if rb in region:
        return True
    return len(r.text.split()) <= 3 and rb.x0 >= region.x0 - pad and rb.x1 <= region.x1 + pad
