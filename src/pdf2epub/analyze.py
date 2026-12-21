"""Stage 1: measure the PDF and write ``params.json`` (+ a readable report).

Every threshold used by later stages is derived here, so that a different book
only needs a re-analysis (or a hand/model edit of ``params.json``).
"""

from __future__ import annotations

import hashlib
import re
import statistics
from collections import Counter
from pathlib import Path

import pymupdf

from pdf2epub import frontmatter
from pdf2epub.textline import Row, document_rows, font_aliases
from pdf2epub.vector import figure_regions

CAPTION_WORDS = ["Illustration", "Figure", "Fig.", "Map", "Plate", "Table", "Chart",
                 "Ilustración", "Figura", "Mapa", "Lámina", "Tabla", "Abbildung", "Karte"]
JUNK_TITLE = re.compile(r"\.(pdf|docx?|indd|tex)$|^[\d\s_-]+$|^untitled|^microsoft word", re.I)
VECTOR_MIN_SEGMENTS = 3  # line segments a drawing needs to count as a figure
STOPWORDS = {
    "en": {"the", "and", "of", "to", "in", "was", "that", "with"},
    "es": {"el", "la", "de", "que", "y", "los", "las", "con"},
    "de": {"der", "die", "und", "das", "nicht", "mit", "von", "zu"},
    "fr": {"le", "la", "les", "et", "des", "est", "une", "dans"},
}


# Word endings that, alone after a line-end hyphen, are never a word of their own.
HYPHEN_SUFFIXES = {
    "en": ["ing", "ings", "ed", "ment", "ments", "ness", "ity", "ities", "ism", "isms", "ist", "ists",
           "ance", "ances", "ence", "ences", "ation", "ations", "ion", "ions", "able", "ible", "ly", "ally",
           "ous", "ive", "ives", "ure", "ures", "ship", "ships", "dom", "hood", "less", "ful", "ize", "ized",
           "izing", "ise", "ised", "ish", "ency", "ancy", "ary", "ory", "ial", "ical", "tion", "tions", "sion"],
    "es": ["ción", "ciones", "mente", "miento", "mientos", "idad", "idades", "ando", "endo", "ado", "ada"],
    "de": ["ung", "ungen", "heit", "keit", "lich", "lichen", "isch", "ischen", "schaft"],
    "fr": ["tion", "tions", "ment", "ments", "ique", "iques", "able", "eur", "euse"],
}


class ScannedPdfError(RuntimeError):
    pass


def analyze(pdf_path: Path) -> tuple[dict, str]:
    doc = pymupdf.open(pdf_path)
    pages = list(enumerate(document_rows(pdf_path)))
    _reject_scanned(doc, pages)

    horiz = [(i, r) for i, rows in pages for r in rows if r.horizontal]
    size_chars: Counter = Counter()
    for _, r in horiz:
        size_chars[r.size] += len(r.text)
    body_size = size_chars.most_common(1)[0][0]
    body = [(i, r) for i, r in horiz if abs(r.size - body_size) <= 0.6]
    body_font = Counter(r.font for _, r in body).most_common(1)[0][0]

    boilerplate = _boilerplate_patterns(doc, pages)
    boilerplate_styles = _boilerplate_styles(doc, pages)
    header_ymax = _header_band(pages, body_size)
    section_heads = _section_heads(pages, body_size, header_ymax)
    pitch = _mode([round(b.y0 - a.y0) for (pa, a), (pb, b) in zip(body, body[1:])
                   if pa == pb and 0 < b.y0 - a.y0 < 2 * body_size])
    left = {par: _mode([round(r.x0) for i, r in body if i % 2 == par]) for par in (0, 1)}
    right = {par: _mode([round(r.x1) for i, r in body if i % 2 == par]) for par in (0, 1)}
    indent = _mode([round(r.x0) - left[i % 2] for i, r in body
                    if 0.3 * body_size < round(r.x0) - left[i % 2] < 3 * body_size] or [round(body_size)])
    body_bottom = sorted(r.y1 for _, r in body)[int(len(body) * 0.98)]

    note_size, marker_size = _footnote_sizes(horiz, body_size, body_bottom)
    caption_regex, caption_counts = _caption_regex([(i, r) for i, rows in pages for r in rows])
    vector_pages = [i for (i, rows), p in zip(pages, doc) if figure_regions(p, rows, VECTOR_MIN_SEGMENTS)]
    cover = _cover_page(doc, pages)
    meta = _metadata(doc, pdf_path, body)
    from_file = meta.pop("from_file")
    heading_min = round(body_size * 1.25, 1)
    front = frontmatter.detect(pages, body_size, body_font, heading_min, cover, boilerplate)
    title_page = next((int(p) for p, role in front.items() if role == "title"), None)
    if title_page is not None:
        tp_rows = pages[title_page][1]
        authors = [meta["author"]]
        if from_file:  # the PDF names no title: the file name may, or else the title page
            main, sub = frontmatter.title_from_page(tp_rows)
            title_size = max((r.size for r in tp_rows if main and r.text.strip() and r.text.strip() in main), default=0)
            if main and frontmatter.refine_title(meta["title"], tp_rows) == meta["title"]:
                sub_rows = [r for r in tp_rows if r.text.strip() and r.text.strip() in sub]
                if sub and not any(frontmatter.split_names(r.text) for r in sub_rows):  # not the authors
                    main = f"{main}: {sub}"
                meta["title"] = main
            if meta["author"] == "Unknown":
                authors = frontmatter.authors_from_page(tp_rows, title_size) or authors
        meta["title"] = frontmatter.refine_title(meta["title"], tp_rows)
        if len(authors) == 1 and authors[0] != "Unknown":
            authors = frontmatter.refine_authors(authors[0], tp_rows)
        meta["author"] = authors[0]
        if len(authors) > 1:
            meta["authors"] = authors
            meta["author"] = " and ".join([", ".join(authors[:-1]), authors[-1]])

    params = {
        "source": str(pdf_path),
        "source_sha256": pdf_fingerprint(pdf_path),
        "pages": doc.page_count,
        "metadata": meta,
        "font_aliases": font_aliases(doc),  # one font under several names (see textline)
        "body_size": body_size,
        "body_font": body_font,
        "line_pitch": pitch,
        "para_indent": indent,
        "left_margin": {"even": left[0], "odd": left[1]},
        "right_margin": {"even": right[0], "odd": right[1]},
        "header_ymax": header_ymax,
        "body_bottom": round(body_bottom, 1),
        "boilerplate": boilerplate,
        "boilerplate_styles": boilerplate_styles,
        "note_size": note_size,
        "note_marker_max_size": marker_size,
        "heading_min_size": heading_min,
        "section_heads": section_heads,
        "chapter_number_min_size": round(body_size * 2, 1),
        "caption_regex": caption_regex,
        "cover_page": cover,
        "front_matter": front,
        "vector_figure_pages": vector_pages,
        "vector_min_segments": VECTOR_MIN_SEGMENTS,
        "raster_min_size": 40,
        "image_dpi": 200,
        "hyphen_suffixes": HYPHEN_SUFFIXES.get(meta["language"], []),
        "skip_pages": [],
    }
    report = _report(params, size_chars, caption_counts, len(horiz))
    return params, report


def pdf_fingerprint(pdf_path: Path) -> str:
    return hashlib.sha256(pdf_path.read_bytes()).hexdigest()


def _mode(values: list) -> float:
    return statistics.mode(values) if values else 0


def _reject_scanned(doc: pymupdf.Document, pages: list[tuple[int, list[Row]]]) -> None:
    image_only = 0
    for (i, rows), page in zip(pages, doc):
        chars = sum(len(r.text.strip()) for r in rows)
        area = page.rect.width * page.rect.height
        covered = sum(abs(pymupdf.Rect(info["bbox"])) for info in page.get_image_info())
        if chars < 50 and covered > 0.5 * area:
            image_only += 1
    if image_only > 0.3 * doc.page_count:
        raise ScannedPdfError(
            f"{image_only}/{doc.page_count} pages are images without text: scanned PDFs are not supported (no OCR)."
        )


def _normalize(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()))


def _boilerplate_patterns(doc: pymupdf.Document, pages: list[tuple[int, list[Row]]]) -> list[str]:
    """Text repeated in the top/bottom bands of many pages (publisher footers, running heads)."""
    counts: Counter = Counter()
    stamped: Counter = Counter()  # on pages whose margin carries a copyright line
    for (i, rows), page in zip(pages, doc):
        h = page.mediabox.height  # text coordinates ignore /Rotate
        seen = {_normalize(r.text) for r in rows if r.horizontal and in_band(r, h)}
        counts.update(seen)
        for top in (True, False):  # the copyright line's own margin, top or bottom
            side = {_normalize(r.text) for r in rows if r.horizontal and in_band(r, h) and (r.y1 < 0.12 * h) == top}
            if any(COPYRIGHT_MARK.search(t) for t in side):
                stamped.update(side)
    threshold = max(3, 0.2 * doc.page_count)
    # a chapter's opening page may carry the publisher's footer ("..., DOI ..., © Publisher"):
    # a few pages are enough when the footer names the copyright
    return [
        "^" + re.escape(t).replace("\\#", "#").replace("#", r"\d+") + "$"
        for t, n in counts.most_common()
        if (n >= threshold or stamped[t] >= 3) and re.search(r"[A-Za-z]", t)
    ]


def in_band(row: Row, height: float) -> bool:
    """Row lies in the top or bottom margin band of the page."""
    return row.y0 > 0.85 * height or row.y1 < 0.12 * height


def _boilerplate_styles(doc: pymupdf.Document, pages: list[tuple[int, list[Row]]]) -> list[dict]:
    """Font/size pairs used (almost) only in the top/bottom bands of many pages, e.g. download stamps."""
    pages_with: Counter = Counter()
    band_chars: Counter = Counter()
    total: Counter = Counter()
    for (i, rows), page in zip(pages, doc):
        h = page.mediabox.height
        styles = set()
        for r in rows:
            band = in_band(r, h)
            for c in r.chars:  # count characters: a style shared with body text is never boilerplate
                key = (c.font, round(c.size, 1))
                total[key] += 1
                band_chars[key] += band
            if band:
                styles.add((r.font, r.size))
        pages_with.update(styles)
    threshold = max(3, 0.2 * doc.page_count)
    return [
        {"font": f, "size": s}
        for (f, s), n in pages_with.most_common()
        if n >= threshold and band_chars[(f, s)] >= 0.95 * total[(f, s)]
    ]


def _header_band(pages: list[tuple[int, list[Row]]], body_size: float) -> float:
    """Running heads: a recurrent first row clearly separated from the text below."""
    tops = []
    for _, rows in pages:
        horiz = [r for r in rows if r.horizontal]
        if len(horiz) >= 2 and horiz[1].y0 - horiz[0].y1 > 1.2 * body_size:
            tops.append((round(horiz[0].y1), round(horiz[1].y0)))
    if len(tops) < 0.3 * len(pages):
        return 0.0
    first_bottom = _mode([a for a, _ in tops])
    next_top = _mode([b for a, b in tops if a == first_bottom])
    return round((first_bottom + next_top) / 2, 1)


def _section_heads(pages: list[tuple[int, list[Row]]], body_size: float, header_ymax: float) -> list[dict]:
    """Heading styles used inside chapters, as opposed to chapter titles.

    A chapter title opens a page; a section heading is set in the middle of running text
    (body text above it on the same page). Styles larger than the body text that sit
    mid-page on many pages are section levels: the largest is level 2 (h2), the next
    level 3, and so on.
    """
    seen: dict[tuple[str, float], list[int]] = {}
    for i, rows in pages:
        text = [r for r in rows if r.horizontal and r.y1 > header_ymax and any(c.isalpha() for c in r.text)]
        for r in text:
            if r.size > body_size + 0.6:
                mid = any(abs(q.size - body_size) <= 0.6 and q.y1 < r.y0 for q in text)
                seen.setdefault((r.font, r.size), []).append(i if mid else -1)
    styles = []
    for (font, size), hits in seen.items():
        mid_pages = {i for i in hits if i >= 0}
        if len(mid_pages) >= 3 and len([i for i in hits if i >= 0]) >= 0.5 * len(hits):
            styles.append((size, "Bold" in font, font))
    styles.sort(reverse=True)
    return [{"font": font, "size": size, "level": min(2 + k, 4)} for k, (size, _, font) in enumerate(styles)]


def _footnote_sizes(horiz: list[tuple[int, Row]], body_size: float,
                    body_bottom: float) -> tuple[float | None, float | None]:
    """Footnotes start with a small number followed by smaller-than-body text. Notes whose
    marker is smaller than their text, set in the lower part of the page, are surer than
    rows that only start with a small number (a diagram's "8.1 Context selection")."""
    found: list[tuple[float, float]] = []
    sure: list[tuple[float, float]] = []
    for _, r in horiz:
        first = r.chars[0]
        if not first.c.isdigit() or first.size >= 0.8 * body_size:
            continue
        rest = [c.size for c in r.chars if c.c.isalpha()]
        if len(rest) > 10:
            text = statistics.mode(rest)
            found.append((round(text, 1), round(first.size, 1)))
            if first.size < 0.85 * text and r.y0 > NOTE_ZONE * body_bottom:
                sure.append(found[-1])
    pick = sure if len(sure) >= NOTES_MIN else found
    if not pick:
        return None, None
    return _mode([t for t, _ in pick]), max(m for _, m in pick)


# "Figure 3.", "Table 2.1.", "Figure 15.1<en space>": a number (per chapter or not) closed by
# a point, colon or wide space, not "Table 14.1 compares..." in running text
NOTE_ZONE, NOTES_MIN = 0.6, 5  # sure footnotes: below this share of the text block, how many
COPYRIGHT_MARK = re.compile(r"©|\bDOI\b|\bISBN\b")
CAPTION_NUMBER = r"\s+(?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?(?:\.(?!\d)|:|\u2002|\u2003)"


def _caption_regex(horiz: list[tuple[int, Row]]) -> tuple[str, Counter]:
    counts: Counter = Counter()
    for _, r in horiz:
        for w in CAPTION_WORDS:
            if re.match(re.escape(w) + CAPTION_NUMBER, r.text.strip()):
                counts[w] += 1
    words = [w for w, _ in counts.most_common()] or CAPTION_WORDS
    return r"^(" + "|".join(re.escape(w) for w in words) + r")" + CAPTION_NUMBER, counts


COVER_TEXT = 120  # characters: a title, an author, an edition set over the cover picture


def _cover_page(doc: pymupdf.Document, pages: list[tuple[int, list[Row]]]) -> int | None:
    """The first of the opening pages that is a picture: one image over most of the
    page with next to no text, or images that together cover nearly all of it with a
    short text set over them (book E's cover: 11 pieces, title and author as text)."""
    for i in range(min(3, doc.page_count)):
        page = doc[i]
        rects = [pymupdf.Rect(x["bbox"]) & page.rect for x in page.get_image_info()]
        if not rects:
            continue
        text = sum(len(r.text.strip()) for r in pages[i][1])
        if text < 20 and max(abs(r) for r in rects) > 0.6 * abs(page.rect):
            return i
        if text < COVER_TEXT and _image_cover(page.rect, rects) > 0.85:
            return i
    return None


def _image_cover(area: pymupdf.Rect, rects: list[pymupdf.Rect], n: int = 40) -> float:
    """The share of ``area`` under any of ``rects``, sampled on an n x n grid."""
    hit = 0
    for a in range(n):
        for b in range(n):
            pt = pymupdf.Point(area.x0 + (a + 0.5) * area.width / n, area.y0 + (b + 0.5) * area.height / n)
            hit += any(pt in r for r in rects)
    return hit / (n * n)


def _metadata(doc: pymupdf.Document, pdf_path: Path, body: list[tuple[int, Row]]) -> dict:
    title, author = doc.metadata.get("title") or "", doc.metadata.get("author") or ""
    if JUNK_TITLE.search(title):  # e.g. "0199205612.pdf", "Microsoft Word - draft"
        title = ""
    # "Title -- Author.pdf"; " _ " stands for a ":" that file systems disallow
    parts = [p.strip().replace(" _ ", ": ") for p in pdf_path.stem.split(" -- ")]
    from_file = not title
    title = title or parts[0]
    author = author or (parts[1] if len(parts) > 1 else "Unknown")
    words = Counter(w.lower() for _, r in body[:2000] for w in re.findall(r"[^\W\d_]+", r.text))
    lang = max(STOPWORDS, key=lambda k: sum(words[w] for w in STOPWORDS[k]))
    return {"title": title, "author": author, "language": lang, "from_file": from_file}



def _report(params: dict, sizes: Counter, captions: Counter, n_rows: int) -> str:
    lines = [
        f"# Analysis: {params['metadata']['title']}",
        "",
        f"- Pages: {params['pages']}, text rows: {n_rows}",
        f"- Metadata: {params['metadata']}",
        f"- Body text: {params['body_font']} {params['body_size']}pt, pitch {params['line_pitch']}pt, "
        f"indent {params['para_indent']}pt",
        f"- Margins left {params['left_margin']} right {params['right_margin']}",
        "- Section headings (mid-page styles): "
        + (", ".join(f"h{h['level']} = {h['font']} {h['size']}pt" for h in params["section_heads"]) or "none"),
        f"- Running head band: y < {params['header_ymax']}; body bottom ~{params['body_bottom']}",
        f"- Boilerplate styles: {params['boilerplate_styles']}",
        f"- Footnotes: text {params['note_size']}pt, marker <= {params['note_marker_max_size']}pt",
        f"- Captions: {dict(captions)} -> `{params['caption_regex']}`",
        f"- Cover page: {params['cover_page']}",
        f"- Front matter (page: role): {params['front_matter'] or 'none'}",
        f"- Vector figure pages (rasterized): {params['vector_figure_pages']}",
        "- Boilerplate removed:",
        *[f"  - `{p}`" for p in params["boilerplate"]],
        "- Font sizes (chars): " + ", ".join(f"{s}pt={n}" for s, n in sizes.most_common(8)),
        "",
        "Edit params.json to adjust any value, then re-run `pdf2epub` (it reuses params.json).",
    ]
    return "\n".join(lines) + "\n"
