"""Stage 4: check the EPUB (epubcheck + content checks against the document model)."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pymupdf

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
    for (kind, chap), nums in sorted(by_kind.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        name = f"{kind} {chap}.x" if chap is not None else kind
        msgs.append(f"{name}: {len(set(nums))} numbered (1..{max(nums)})" + (f", MISSING {missing}" if missing else ""))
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
    msgs += index_checks(doc)
    text = epub_text(epub_path)
    leftovers = {
        "spacing accents": len(re.findall(r"[¨´ˇˆ˜¸˘˙˚˛˝]", text)),
        "ligatures": len(re.findall(r"[ﬀ-ﬆ]", text)),
        "line-end hyphen + space": len(re.findall(r"[^\W\d_][-–] [^\W_]", text)),
        "download stamp": len(re.findall(r"Downloaded from", text)),  # a doi in a reference is content
    }
    msgs.append("Leftover artefacts: " + ", ".join(f"{k}={v}" for k, v in leftovers.items()))
    msgs.append(f"Words in EPUB: {len(re.findall(r'[^\W\d_]+', text))}")
    return msgs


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
    breaks, bullets = [], []
    for s in doc["sections"]:
        prose = lambda b: b["t"] == "p" and b.get("cls") not in ("biblio", "small", "eq", "signature")  # noqa: E731
        paras = [b for b in s["blocks"] if prose(b)]
        blocks = [b for b in s["blocks"] if b["t"] != "pb"]  # page markers sit between any blocks
        for a, b in zip(blocks, blocks[1:]):  # only truly adjacent paragraphs
            if not (prose(a) and prose(b)):
                continue
            ta, tb = plain(a["runs"]).strip(), plain(b["runs"]).strip()
            if ta and tb and ta[-1].isalnum() and tb[0].islower():
                breaks.append(f"'…{ta[-30:]}' | '{tb[:30]}…'")
        for b in paras:
            if BULLET.search(plain(b["runs"])):
                bullets.append(f"'{plain(b['runs']).strip()[:50]}…'")
    msgs = [f"Suspicious paragraph breaks: {len(breaks)}" + (f" e.g. {breaks[:5]}" if breaks else ""),
            f"Bullets inside paragraphs: {len(bullets)}" + (f" e.g. {bullets[:3]}" if bullets else "")]
    return msgs


def coverage(pdf_path: Path, params: dict, epub_path: Path) -> tuple[list[str], float]:
    """Compare PDF words (inner words of each text row) with the EPUB text."""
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
        for r in rows:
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
            tokens = r.text.split()[1:-1]  # first/last may be hyphenation fragments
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
    covered, percent = coverage(pdf_path, params, epub_path)
    report += [f"- {m}" for m in content_checks(doc, epub_path) + covered]
    if percent < MIN_COVERAGE:
        report += ["", f"FAILED: word coverage {percent:.2f}% is below {MIN_COVERAGE}%."]
    return ok and percent >= MIN_COVERAGE, "\n".join(report) + "\n"
