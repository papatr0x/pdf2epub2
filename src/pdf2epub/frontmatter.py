"""Front matter: the pages before the body text (title page, copyright, dedication...).

`detect` (run by analyze) gives each such page a role, stored in params["front_matter"]
so it can be corrected by hand. `build_pages` (run by extract) turns the kept pages into
simple line-based layouts that preserve their relative type sizes; glyph logos (e.g. a
publisher's logo set in a symbol font) are captured as images, horizontal rules as <hr>.

Roles: blurb (publisher's description), title, copyright, dedication -> kept as front pages;
       halftitle, blank, contents  -> dropped (the EPUB has its own navigation).
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from pdf2epub.model import copy_runs, plain
from pdf2epub.textline import Row

KEEP = ("blurb", "title", "copyright", "dedication")
CONTENTS = re.compile(r"^(table of )?contents$|^contenidos?$|^índice general$|^inhalt(sverzeichnis)?$", re.I)
COPYRIGHT = re.compile(r"©|\bISBN\b|all rights reserved|todos los derechos", re.I)
BLANK = re.compile(r"^(this page )?(is )?intentionally (left )?blank\.?$", re.I)
FRONT_MAX_ROWS = 60      # a front page is short; a body page has many body-font rows
FRONT_SCAN = 20          # pages searched for the copyright and contents pages
TITLE_MAX_ROWS = 15
DEDICATION_MAX_ROWS = 8


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _body_rows(rows: list[Row], body_size: float, body_font: str) -> int:
    return sum(1 for r in rows if r.horizontal and abs(r.size - body_size) <= 0.6 and r.font == body_font)


def detect(pages: list[tuple[int, list[Row]]], body_size: float, body_font: str,
           heading_min: float, cover: int | None) -> dict[str, str]:
    """Roles for the pages before the first page of running body text."""
    # a copyright or contents page further on means the front matter reaches it, even past
    # a page of running text before it (e.g. the publisher's blurb before the half-title)
    reach = max((pno for pno, rows in pages[:FRONT_SCAN] if _copyright(rows) or _contents_head(rows, heading_min)),
                default=-1)
    front: list[tuple[int, list[Row]]] = []
    roles: dict[int, str] = {}
    for pno, rows in pages:
        if _body_rows(rows, body_size, body_font) >= 15 or len(rows) > FRONT_MAX_ROWS:
            if pno >= reach:
                break
            if not (_copyright(rows) or _contents_head(rows, heading_min)):
                roles[pno] = "blurb"
        if pno != cover:
            front.append((pno, [r for r in rows if r.horizontal]))
    for pno, rows in front:
        text = " ".join(r.text.strip() for r in rows).strip()
        if pno in roles:
            continue
        if not text or BLANK.match(text):
            roles[pno] = "blank"
        elif _copyright(rows):
            roles[pno] = "copyright"
        elif _contents_head(rows, heading_min) or (roles.get(pno - 1) == "contents" and _toc_like(rows)):
            roles[pno] = "contents"
    candidates = [(max(r.size for r in rows), pno) for pno, rows in front
                  if pno not in roles and len(rows) <= TITLE_MAX_ROWS
                  and any(r.size >= heading_min and len(r.text.split()) >= 1 and any(c.isalpha() for c in r.text)
                          for r in rows)]
    title_page = max(candidates)[1] if candidates else None
    if title_page is not None:
        roles[title_page] = "title"
        title_text = _norm(" ".join(r.text for r in dict(front)[title_page]))
        for pno, rows in front:
            if pno not in roles and len(rows) <= 3 and _norm(" ".join(r.text for r in rows)) in title_text:
                roles[pno] = "halftitle"
    for pno, rows in front:
        if pno not in roles and len(rows) <= DEDICATION_MAX_ROWS and all(r.size < heading_min for r in rows):
            roles[pno] = "dedication"
    return {str(p): roles[p] for p in sorted(roles)}


def _copyright(rows: list[Row]) -> bool:
    return bool(COPYRIGHT.search(" ".join(r.text for r in rows)))


def _contents_head(rows: list[Row], heading_min: float) -> bool:
    return any(r.size >= heading_min and CONTENTS.match(r.text.strip()) for r in rows)


def _toc_like(rows: list[Row]) -> bool:
    """Most lines end with a page number: a contents page continued without its heading."""
    text = [r for r in rows if r.horizontal and any(c.isalnum() for c in r.text)]
    return bool(text) and sum(bool(re.search(r"(\d+|\b[ivxlc]+)\s*$", r.text)) for r in text) >= 0.5 * len(text)


def title_from_page(rows: list[Row]) -> tuple[str, str]:
    """(main title, subtitle) from a title page: the two largest text sizes."""
    groups = _groups([r for r in rows if r.horizontal and any(c.isalpha() for c in r.text)], join_lines=True)
    sizes = sorted({g["size"] for g in groups}, reverse=True)
    pick = lambda s: " ".join(plain(g["runs"]).strip() for g in groups if g["size"] == s)  # noqa: E731
    return (pick(sizes[0]) if sizes else ""), (pick(sizes[1]) if len(sizes) > 1 else "")


def refine_title(current: str, rows: list[Row]) -> str:
    """Prefer the title page's capitalisation when it spells the same title."""
    main, sub = title_from_page(rows)
    for cand in (f"{main}: {sub}" if sub else "", main):
        if cand and _norm(cand) == _norm(current):
            return cand
    return current


AUTHOR_JOIN = re.compile(r",?\s+(?:and|&|y|und|et)\s+|,\s+")


def refine_authors(current: str, rows: list[Row]) -> list[str]:
    """The title page's author line when it names the PDF's author among others
    ("Elena Bodrova and Deborah Leong" where the metadata kept only the first)."""
    for r in rows:
        line = " ".join(r.text.split())
        names = [n.strip() for n in AUTHOR_JOIN.split(line) if n.strip()]
        if len(names) > 1 and _norm(current) in map(_norm, names) \
                and all(1 < len(n.split()) <= 4 and n[:1].isupper() for n in names):
            return names
    return [current]


def _groups(rows: list[Row], join_lines: bool) -> list[dict]:
    """Consecutive rows of the same size/font close together form one text group.

    With join_lines off (copyright pages) the lines keep their breaks, and the extra
    space the typesetter put between blocks splits them into groups that record it
    ("space", in ems), so short spacers and paragraph breaks both survive.
    """
    rows = sorted(rows, key=lambda r: (r.y0, r.x0))
    leads = sorted(b.y0 - a.y1 for a, b in zip(rows, rows[1:]) if 0 <= b.y0 - a.y1 < 0.8 * b.size)
    lead = leads[len(leads) // 2] if leads else 0.0
    groups: list[dict] = []
    for r in rows:
        size = round(r.size, 1)
        g = groups[-1] if groups else None
        gap = r.y0 - g["y1"] if g else 0.0
        spaced = not join_lines and gap > lead + 0.25 * size
        if g and g["size"] == size and g["font"] == r.font and gap < 0.8 * size and not spaced:
            if join_lines:
                last = g["runs"][-1]
                if last["t"].rstrip().endswith("\xad"):  # a word split by a soft hyphen
                    last["t"] = last["t"].rstrip()[:-1]
                elif last["t"].rstrip().endswith("-"):  # "cultural-|historical" stays one word
                    last["t"] = last["t"].rstrip()
                else:
                    g["runs"].append({"t": " ", "s": ""})
            else:
                g["runs"].append({"t": "\n", "s": ""})
            g["runs"].extend(copy_runs(r.runs))
            g["y1"], g["x1"] = r.y1, max(g["x1"], r.x1)
        else:
            groups.append({"size": size, "font": r.font, "runs": copy_runs(r.runs),
                           "y0": r.y0, "y1": r.y1, "x0": r.x0, "x1": r.x1,
                           "space": None if join_lines else round(max(gap - lead, 0) / size, 2)})
    return groups


def build_pages(doc: pymupdf.Document, rows_by_page: dict[int, list[Row]], roles: dict[str, str],
                body_size: float, dpi: int, img_dir: Path) -> list[dict]:
    """Layouts of the kept front pages, in page order."""
    out = []
    for key, role in sorted(roles.items(), key=lambda kv: int(kv[0])):
        if role not in KEEP:
            continue
        pno = int(key)
        page = doc[pno]
        rows = [r for r in rows_by_page.get(pno, []) if r.horizontal]
        text_fonts = {r.font for r in rows if any(c.isalpha() for c in r.text)}
        # glyph logos: rows without letters set in a font no text on the page uses
        logos = [r for r in rows if not any(c.isalpha() for c in r.text) and r.font not in text_fonts]
        text_rows = [r for r in rows if r not in logos]
        items: list[tuple[float, dict]] = []
        for g in _groups(text_rows, join_lines=role != "copyright"):
            item = {"t": "text", "runs": g["runs"], "scale": round(min(max(g["size"] / body_size, 0.75), 2.4), 2)}
            if g["space"] is not None:
                item["space"] = g["space"]  # blank space above, as set in the PDF
            items.append((g["y0"], item))
        for k, r in enumerate(logos):
            box = pymupdf.Rect(r.x0, r.y0, r.x1, r.y1) + (-2, -2, 2, 2)
            below = [t.y0 for t in text_rows if t.y0 > r.y0 and t.x0 < r.x1 and t.x1 > r.x0]
            box.y1 = min([box.y1, *(y - 1 for y in below)])  # a glyph's box may reach into the next line
            pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=box)
            path = img_dir / f"front-{pno}-{k}.png"
            pix.save(path)
            items.append((r.y0, {"t": "img", "src": f"images/{path.name}", "w": pix.width, "h": pix.height,
                                 "width_em": round((box.width) / body_size, 1)}))
        for rect in _rules(page):
            items.append((rect.y0, {"t": "hr"}))
        items.sort(key=lambda t: t[0])
        out.append({"role": role, "page": pno, "items": [it for _, it in items]})
    return out


def _rules(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Thin horizontal bars spanning a good part of the text width."""
    width = page.rect.width
    return [d["rect"] for d in page.get_drawings()
            if d["rect"].height <= 4 and d["rect"].width >= 0.4 * width and d["rect"].width < 0.98 * width]
