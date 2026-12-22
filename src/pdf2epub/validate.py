"""Stage 4: check the EPUB (epubcheck + content checks against the document model)."""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

import pymupdf

from pdf2epub import boundaries
from pdf2epub.analyze import in_band
from pdf2epub.epub import epub_text, index_entry_html, index_terms, page_targets
from pdf2epub.model import plain
from pdf2epub.vector import figure_regions, is_label
from pdf2epub.frontmatter import BLANK
from pdf2epub.textline import document_rows

WORD = re.compile(r"[^\W\d_]{3,}|\d+")  # words and numbers (years, page numbers, figures)
MIN_COVERAGE = 99.0  # percent of the PDF's words that must reach the EPUB
SKIPPED = "epubcheck not available"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_epubcheck() -> Path | None:
    jars = sorted((PROJECT_ROOT / "tools").glob("epubcheck*/epubcheck.jar"))
    return jars[-1] if jars else None


def run_epubcheck(epub_path: Path) -> tuple[bool, str]:
    jar = find_epubcheck()
    if jar is None or shutil.which("java") is None:
        return True, f"{SKIPPED} (tools/epubcheck*/epubcheck.jar + java); skipped."
    res = subprocess.run(["java", "-jar", str(jar), "-q", str(epub_path)], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    return res.returncode == 0, out or "epubcheck: no errors or warnings."


def content_checks(doc: dict, epub_path: Path) -> list[str]:
    msgs: list[str] = []
    figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
    by_kind: dict[str, list[int]] = {}
    for f in figs:  # "Map 3", or "Table 2.1" numbered within chapter 2
        m = re.match(r"\s*(\S+)\s+(\d+)(?:\.(\d+))?", plain(f["caption"]))
        if m:
            key = (m.group(1), int(m.group(2)) if m.group(3) else None)
            by_kind.setdefault(key, []).append(int(m.group(3) or m.group(2)))
    text = " ".join(plain(b.get("runs") or b.get("caption") or []) for s in doc["sections"] for b in s["blocks"])
    for (kind, chap), nums in sorted(by_kind.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        gaps = sorted(set(range(1, max(nums) + 1)) - set(nums))
        # a number the book never names is a gap in its own numbering, not a caption we lost
        named = [n for n in gaps if re.search(
            rf"\b{re.escape(kind)}s?\s+{f'{chap}[.]' if chap is not None else ''}{n}\b", text)]
        skipped = [n for n in gaps if n not in named]
        name = f"{kind} {chap}.x" if chap is not None else kind
        msgs.append(f"{name}: {len(set(nums))} numbered (1..{max(nums)})" + (f", MISSING {named}" if named else "")
                    + (f", not in the book {skipped}" if skipped else ""))
    uncaptioned = sum(1 for f in figs if not f["caption"])
    msgs.append(f"Figures: {len(figs)} blocks, {sum(len(f['images']) for f in figs)} images, {uncaptioned} without caption")

    for s in doc["sections"]:
        refs = [r["t"] for b in s["blocks"] for r in b.get("runs", []) if r["s"] == "ref"]
        notes = [n["n"] for n in s["notes"]]
        if refs or notes:
            problems = []
            if set(refs) - set(notes):
                problems.append(f"refs without note {sorted(set(refs) - set(notes), key=int)}")
            if set(notes) - set(refs):
                problems.append(f"notes without ref {sorted(set(notes) - set(refs), key=int)}")
            dup = [n for n, c in Counter(notes).items() if c > 1]
            if dup:
                problems.append(f"duplicate notes {dup}")
            status = "; ".join(problems) or "ok"
            msgs.append(f"Notes in '{s['title'] or s['id']}': {len(notes)} notes, {len(refs)} refs - {status}")

    msgs += layout_checks(doc)
    msgs += reader_checks(epub_path)
    msgs += index_checks(doc)
    text = epub_text(epub_path)
    leftovers = {
        "spacing accents": len(re.findall(r"[¨´ˇˆ˜¸˘˙˚˛˝]", text)),
        "ligatures": len(re.findall(r"[ﬀ-ﬆ]", text)),
        # not a suspended hyphen: "over- and underestimates"
        "line-end hyphen + space": len(re.findall(r"[^\W\d_][-–] (?!(?:and|or|nor|to|und|oder) )[^\W_]", text)),
        "download stamp": len(re.findall(r"Downloaded from", text)),  # a doi in a reference is content
    }
    msgs.append("Leftover artefacts: " + ", ".join(f"{k}={v}" for k, v in leftovers.items()))
    msgs.append(f"Words in EPUB: {len(re.findall(r'[^\W\d_]+', text))}")
    return msgs


FONT_FILE = re.compile(r"\.(ttf|otf|woff2?|eot)$", re.I)
CSS_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
STYLE_ATTR = re.compile(r'<(\w+)\b[^>]*\bstyle="([^"]*)"')
ABSOLUTE_UNIT = re.compile(r"(?<![\w.])\d*\.?\d+(px|pt|pc|cm|mm|in)\b")
EM_SIZE = re.compile(r"^(\d*\.?\d+)(em|rem|%)$")
MIN_FONT_SCALE = 0.7  # smaller than this, running text gets hard to read
SMALL_OK = re.compile(r"\b(sup|sub)\b")  # set small on purpose, inside a line

def reader_checks(epub_path: Path) -> list[str]:
    """Report lines: settings that fight the reader's, and printed line breaks kept
    in the middle of a sentence or between two sentences of a paragraph."""
    problems = reader_overrides(epub_path)
    with zipfile.ZipFile(epub_path) as z:
        pages = [z.read(n).decode() for n in z.namelist() if n.endswith(".xhtml") and not n.endswith("nav.xhtml")]
    inside, between = line_breaks(pages)  # the first fail validation (see sentence_breaks)
    return [f"Reader settings overridden: {len(problems)}" + (f" e.g. {problems[:5]}" if problems else ""),
            f"Line breaks inside a sentence: {len(inside)}" + (f" e.g. {inside[:5]}" if inside else ""),
            f"Line breaks between sentences of a paragraph: {len(between)}"
            + (f" e.g. {between[:5]}" if between else "")]


def reader_overrides(epub_path: Path) -> list[str]:
    """What would fight the reader's own settings: embedded fonts, a font-family,
    absolute sizes (px/pt/cm...; hairline borders aside), absolute positioning,
    backgrounds, running text under MIN_FONT_SCALE."""
    problems: list[str] = []
    with zipfile.ZipFile(epub_path) as z:
        names = z.namelist()
        problems += [f"font file {n}" for n in names if FONT_FILE.search(n)]
        css = [(n, z.read(n).decode()) for n in names if n.endswith(".css")]
        pages = [(n, z.read(n).decode()) for n in names if n.endswith(".xhtml") and not n.endswith("nav.xhtml")]
    decls: list[tuple[str, str]] = []  # (where, "prop: value")
    for n, text in css:
        if "@font-face" in text:
            problems.append(f"@font-face in {n}")
        for sel, body in CSS_RULE.findall(re.sub(r"/\*.*?\*/", "", text, flags=re.S)):
            decls += [(sel.strip(), d) for d in body.split(";")]
    for n, html in pages:
        decls += [(f"<{tag}> in {n.split('/')[-1]}", d) for tag, style in STYLE_ATTR.findall(html)
                  for d in style.split(";")]
    for where, d in decls:
        prop, _, value = (x.strip().lower() for x in d.partition(":"))
        if not prop or not value:
            continue
        if prop == "font-family":
            problems.append(f"font-family ({where})")
        elif prop == "position" and value in ("absolute", "fixed"):
            problems.append(f"position: {value} ({where})")
        elif prop.startswith("background") and value not in ("none", "transparent", "inherit"):
            problems.append(f"{prop}: {value} ({where})")
        elif not prop.startswith("border") and ABSOLUTE_UNIT.search(value):
            problems.append(f"{prop}: {value} ({where})")
        elif prop == "font-size" and not SMALL_OK.search(where):
            m = EM_SIZE.match(value)
            scale = float(m.group(1)) / (100 if m and m.group(2) == "%" else 1) if m else 1
            if scale < MIN_FONT_SCALE:
                problems.append(f"font-size: {value} ({where})")
    return problems


def line_breaks(pages: list[str]) -> tuple[list[str], list[str]]:
    """Each <br/> whose line runs on into the next one: (inside a sentence: the next
    line starts in lowercase, or the line ends in a comma, a hyphen or a little word
    like 'of'), (between sentences: a long line closing a sentence, the next starting
    a new one: a paragraph break that should be its own <p>)."""
    inside, between = [], []
    for html in pages:
        for m in BLOCK_WITH_BR.finditer(html):
            # a drawing on a line of its own (a formula in a table's cell) parts what is around it
            for part in DRAWN_LINE.split(m.group(2)):
                lines = [" ".join(x.split()) for x in re.sub(r"<(?!br/>)[^>]+>", "", part).split("<br/>")]
                if max(map(len, lines)) < SET_LINE or 'set-lines"' in m.group(0)[:80]:
                    continue  # every line short: an address, a signature, a verse
                inside_, between_ = _runs_on(lines)
                inside += inside_
                between += between_
    return inside, between


BLOCK_WITH_BR = re.compile(r"<(p|li|td|th|h\d|figcaption)\b[^>]*>((?:(?!</\1>).)*?<br/>(?:(?!</\1>).)*)</\1>", re.S)
DRAWN_LINE = re.compile(r"<br/>\s*<svg\b(?:(?!</svg>).)*</svg>\s*<br/>", re.S)
SET_LINE = 45  # characters: lines all shorter than this were set one by one


def _runs_on(lines: list[str]) -> tuple[list[str], list[str]]:
    inside, between = [], []
    for prev, nxt in zip(lines, lines[1:]):
        kind = boundaries.line_break(prev, nxt)
        shown = f"'…{prev[-40:]}' / '{nxt[:30]}…'"
        if kind == "sentence":
            inside.append(shown)
        elif kind == "paragraph":
            between.append(shown)
    return inside, between


BULLET = re.compile(r"\s[•◦▪‣]\s")


def index_checks(doc: dict) -> list[str]:
    """Page markers placed, and index page numbers that found no page to link to."""
    pages = page_targets(doc, {sec["id"]: sec["id"] for sec in doc["sections"]})
    msgs = [f"Page markers: {len(pages)}"]
    entries = 0
    missing: list[str] = []   # page numbers with no page marker to point to
    unread: list[str] = []    # page-like numbers left as plain text
    as_term: list[str] = []   # entries whose final number is part of the term, not a page
    for s in doc["sections"]:
        terms = index_terms(s["blocks"])
        for b in s["blocks"]:
            if b["t"] != "ix":
                continue
            entries += 1
            text = " ".join(plain(b["runs"]).split())
            html = index_entry_html(b, s["id"], pages, terms, missing)
            if text in terms:
                if re.search(r"\d$", text):
                    as_term.append(text)
                continue
            plain_part = re.sub(r"<a [^>]*>.*?</a>", "§", html)  # numbers outside the links
            unread += [f"{m.group(0)} ({text[:40]}…)" for m in re.finditer(r"(?<=\s)\d+\b(?=\s*(?:[;,]|$))", plain_part)]
    if entries:
        msgs.append(f"Index: {entries} entries, unlinked page numbers: {len(missing)}"
                    + (f" e.g. {missing[:10]}" if missing else ""))
        msgs.append(f"Index numbers not read as pages: {len(unread)}"
                    + (f" e.g. {unread[:10]}" if unread else ""))
        if as_term:
            msgs.append(f"Index numbers kept as part of the term: {as_term[:10]}")
    return msgs


def layout_checks(doc: dict) -> list[str]:
    """Signs of lost layout: a paragraph broken mid-sentence (no closing punctuation,
    next one starts in lowercase) and list bullets swallowed inside running text."""
    bullets = []
    found = boundaries.cases(doc)
    breaks = [c["key"] for c in found if c["decided"] != "keep"]
    kept = len(found) - len(breaks)
    breaks += boundaries.cut_around_figures(doc)
    for s in doc["sections"]:
        for b in s["blocks"]:
            if boundaries.is_prose(b) and BULLET.search(plain(b["runs"])):
                bullets.append(f"'{plain(b['runs']).strip()[:50]}…'")
    msgs = [f"Suspicious paragraph breaks: {len(breaks)}" + (f" e.g. {breaks[:5]}" if breaks else ""),
            f"Bullets inside paragraphs: {len(bullets)}" + (f" e.g. {bullets[:3]}" if bullets else "")]
    if kept:
        msgs.append(f"Paragraph breaks checked and kept: {kept}")
    return msgs


def figure_boxes(doc: dict) -> dict[int, list[pymupdf.Rect]]:
    """Page -> the regions shown as figure images: their text is in the picture."""
    out: dict[int, list[pymupdf.Rect]] = {}
    for s in doc.get("sections", []):
        for b in s["blocks"]:
            for im in b.get("images", []) if b["t"] == "fig" else []:
                if "box" in im:
                    out.setdefault(im["page"], []).append(pymupdf.Rect(im["box"]))
    return out


def coverage(pdf_path: Path, params: dict, epub_path: Path,
             shown: dict[int, list[pymupdf.Rect]] | None = None,
             math_fonts: list[str] = ()) -> tuple[list[str], float]:
    """Compare PDF words (inner words of each text row) with the EPUB text. Rows inside
    a region ``shown`` as a figure image are left out: the picture holds them; so are
    words with a glyph of ``math_fonts`` or one the PDF gives no character for, which
    the EPUB draws as formula images."""
    shown, math_fonts = shown or {}, set(math_fonts)
    skip = set(params.get("skip_pages", []))
    skip |= {int(p) for p, role in params.get("front_matter", {}).items()
             if role in ("halftitle", "blank", "contents")}  # dropped on purpose
    styles = {(s["font"], s["size"]) for s in params.get("boilerplate_styles", [])}
    boiler = [re.compile(x) for x in params.get("boilerplate", [])]
    src: Counter = Counter()
    doc = pymupdf.open(pdf_path)
    for i, (page, rows) in enumerate(zip(doc, document_rows(pdf_path, params.get("font_aliases")))):
        if i in skip or i == params.get("cover_page"):
            continue
        height = page.mediabox.height
        figures = figure_regions(page, rows, params.get("vector_min_segments", 3)) \
            if i in params["vector_figure_pages"] else []
        boxes = shown.get(i, [])
        for r in rows:
            if any(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2) in b for b in boxes):
                continue  # inside a figure image
            # boilerplate styles only count as boilerplate in the margins, so that a body
            # style wrongly flagged by `analyze` shows up here as missing text
            if any(is_label(r, f, params["body_size"]) for f in figures):
                continue  # rendered as part of a figure image
            if BLANK.match(r.text.strip()):
                continue  # "This page intentionally left blank" is dropped on purpose
            if not r.horizontal or r.y1 <= params["header_ymax"] or (
                    (r.font, r.size) in styles and in_band(r, height)):
                continue
            if in_band(r, height) and any(x.match(" ".join(r.text.split())) for x in boiler):
                continue  # running heads and publisher footers are dropped on purpose
            tokens, cur, drawn = [], "", False  # (word, drawn as a formula image)
            for c in r.chars + [None]:
                if c is None or c.c.isspace():
                    if cur:
                        tokens.append((cur, drawn))
                    cur, drawn = "", False
                else:
                    cur += c.c
                    drawn = drawn or c.c == "\ufffd" or (c.font in math_fonts and (  # as extract's _unmapped
                        bool(re.search(r"SY|EX", c.font, re.I)) or not (c.c.isascii() and c.c.isalnum())))
            tokens = [t for t, d in tokens[1:-1] if not d]  # first/last may be hyphenation fragments
            src.update(w.lower() for t in tokens for w in WORD.findall(t))
    dst = Counter(w.lower() for w in WORD.findall(epub_text(epub_path)))
    missing = src - dst
    total = sum(src.values())
    lost = sum(missing.values())
    percent = 100 * (total - lost) / max(total, 1)
    msgs = [f"Word coverage: {total - lost}/{total} ({percent:.2f}%)"]
    if missing:
        msgs.append("Most missing words: " + ", ".join(f"{w}x{n}" for w, n in missing.most_common(25)))
    return msgs, percent


def validate(doc: dict, epub_path: Path, pdf_path: Path, params: dict) -> tuple[bool, str]:
    ok, check = run_epubcheck(epub_path)
    report = ["# Validation", "", "## epubcheck", "", "```", check, "```", "", "## Content", ""]
    covered, percent = coverage(pdf_path, params, epub_path, figure_boxes(doc), doc.get("math_fonts", []))
    report += [f"- {m}" for m in content_checks(doc, epub_path) + covered]
    if percent < MIN_COVERAGE:
        report += ["", f"FAILED: word coverage {percent:.2f}% is below {MIN_COVERAGE}%."]
    overridden = reader_overrides(epub_path)
    if overridden:
        report += ["", f"FAILED: the EPUB overrides the reader's settings: {overridden[:10]}"]
    inside = sentence_breaks(epub_path)
    if inside:  # a printed line break kept in the middle of a sentence: text no reader can reflow
        report += ["", f"FAILED: line breaks inside a sentence: {inside[:10]}"]
    return ok and percent >= MIN_COVERAGE and not overridden and not inside, "\n".join(report) + "\n"


def sentence_breaks(epub_path: Path) -> list[str]:
    with zipfile.ZipFile(epub_path) as z:
        pages = [z.read(n).decode() for n in z.namelist() if n.endswith(".xhtml") and not n.endswith("nav.xhtml")]
    return line_breaks(pages)[0]
