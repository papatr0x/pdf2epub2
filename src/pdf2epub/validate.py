"""Stage 4: check the EPUB (epubcheck + content checks against the document model)."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pymupdf

from pdf2epub.analyze import in_band
from pdf2epub.epub import epub_text, link_locators, page_targets, runs_html
from pdf2epub.model import plain
from pdf2epub.vector import figure_regions, is_label
from pdf2epub.frontmatter import BLANK
from pdf2epub.textline import document_rows

WORD = re.compile(r"[^\W\d_]{3,}")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_epubcheck() -> Path | None:
    jars = sorted((PROJECT_ROOT / "tools").glob("epubcheck*/epubcheck.jar"))
    return jars[-1] if jars else None


def run_epubcheck(epub_path: Path) -> tuple[bool, str]:
    jar = find_epubcheck()
    if jar is None or shutil.which("java") is None:
        return True, "epubcheck not available (tools/epubcheck*/epubcheck.jar + java); skipped."
    res = subprocess.run(["java", "-jar", str(jar), "-q", str(epub_path)], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    return res.returncode == 0, out or "epubcheck: no errors or warnings."


def content_checks(doc: dict, epub_path: Path) -> list[str]:
    msgs: list[str] = []
    figs = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig"]
    by_kind: dict[str, list[int]] = {}
    for f in figs:
        m = re.match(r"\s*(\S+)\s+(\d+)", plain(f["caption"]))
        if m:
            by_kind.setdefault(m.group(1), []).append(int(m.group(2)))
    for kind, nums in sorted(by_kind.items()):
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        msgs.append(f"{kind}: {len(set(nums))} numbered (1..{max(nums)})" + (f", MISSING {missing}" if missing else ""))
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
        "line-end hyphen + space": len(re.findall(r"[a-z]- [a-z]", text)),
        "Cambridge/doi footer": len(re.findall(r"Downloaded from|doi\.org", text)),
    }
    msgs.append("Leftover artefacts: " + ", ".join(f"{k}={v}" for k, v in leftovers.items()))
    msgs.append(f"Words in EPUB: {len(re.findall(r'[^\W\d_]+', text))}")
    return msgs


BULLET = re.compile(r"\s[•◦▪‣]\s")


def index_checks(doc: dict) -> list[str]:
    """Page markers placed, and index page numbers that found no page to link to."""
    pages = page_targets(doc, {sec["id"]: sec["id"] for sec in doc["sections"]})
    entries = [b for s in doc["sections"] for b in s["blocks"] if b["t"] == "ix"]
    msgs = [f"Page markers: {len(pages)}"]
    if entries:
        missing: list[str] = []
        for b in entries:
            link_locators(runs_html(b["runs"]), pages, missing)
        msgs.append(f"Index: {len(entries)} entries, unlinked page numbers: {len(missing)}"
                    + (f" e.g. {missing[:10]}" if missing else ""))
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


def coverage(pdf_path: Path, params: dict, epub_path: Path) -> list[str]:
    """Compare PDF words (inner words of each text row) with the EPUB text."""
    skip = set(params.get("skip_pages", []))
    skip |= {int(p) for p, role in params.get("front_matter", {}).items()
             if role in ("halftitle", "blank", "contents")}  # dropped on purpose
    styles = {(s["font"], s["size"]) for s in params.get("boilerplate_styles", [])}
    src: Counter = Counter()
    doc = pymupdf.open(pdf_path)
    for i, (page, rows) in enumerate(zip(doc, document_rows(pdf_path))):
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
            tokens = r.text.split()[1:-1]  # first/last may be hyphenation fragments
            src.update(w.lower() for t in tokens for w in WORD.findall(t))
    dst = Counter(w.lower() for w in WORD.findall(epub_text(epub_path)))
    missing = src - dst
    total = sum(src.values())
    lost = sum(missing.values())
    msgs = [f"Word coverage: {total - lost}/{total} ({100 * (total - lost) / max(total, 1):.2f}%)"]
    if missing:
        msgs.append("Most missing words: " + ", ".join(f"{w}x{n}" for w, n in missing.most_common(25)))
    return msgs


def validate(doc: dict, epub_path: Path, pdf_path: Path, params: dict) -> tuple[bool, str]:
    ok, check = run_epubcheck(epub_path)
    report = ["# Validation", "", "## epubcheck", "", "```", check, "```", "", "## Content", ""]
    report += [f"- {m}" for m in content_checks(doc, epub_path) + coverage(pdf_path, params, epub_path)]
    return ok, "\n".join(report) + "\n"
