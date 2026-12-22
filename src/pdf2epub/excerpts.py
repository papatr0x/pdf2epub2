"""Excerpts: the hard pages of each book, for fast regression checks.

Converting whole books to check a change is slow. ``local/excerpts.json`` (kept out of git) lists, per
book, the pages that exercise a hard or once-broken case. This module copies those
pages, unchanged, from the original PDF into ``excerpts/<book>.pdf`` and converts that
instead.

A page alone does not show everything its book does: the book's vocabulary (for
line-end hyphens), its soft-hyphen habit, its scrambled math fonts, its filler pages,
its page numbers and everything ``analyze`` measured. So the excerpt is converted with
the whole book's ``params.json``, remapped to the excerpt's pages, plus a "book" entry
with the rest. The printed page numbers go into the excerpt as PDF page labels (they
live in the document catalog, not in the pages).

    pdf2epub-excerpts make     # needs out/<book>/params.json (run pdf2epub on the book once)
    pdf2epub-excerpts run      # convert the excerpts, compare with the accepted results
    pdf2epub-excerpts accept   # take the current results as the accepted ones

Everything goes to ``excerpts/`` (book text: kept out of git).
"""

from __future__ import annotations

import argparse
import difflib
import json
import shutil
import sys
from pathlib import Path

import pymupdf

from pdf2epub.model import plain, read_json, slugify, write_json

CASES = Path("local/excerpts.json")  # not in git: it names the books (see tests/excerpts.example.json)
ROOT = Path("excerpts")
ROMAN = set("ivxlc")


def books(cases: Path, only: list[str]) -> list[dict]:
    found = read_json(cases)["books"]
    return [b for b in found if not only or any(o.lower() in b["pdf"].lower() for o in only)]


def _labels(doc: pymupdf.Document, pages: list[int], printed: list[str]) -> list[dict]:
    """One page-label rule per excerpt page, giving it its printed number in the book."""
    rules = []
    for k, pno in enumerate(pages):
        lb = printed[pno]
        if lb.isdigit():
            rules.append({"startpage": k, "prefix": "", "style": "D", "firstpagenum": int(lb)})
        elif lb and set(lb) <= ROMAN:
            rules.append({"startpage": k, "prefix": "", "style": "r", "firstpagenum": _roman(lb)})
        else:
            rules.append({"startpage": k, "prefix": "", "style": "", "firstpagenum": 1})
    return rules


def _roman(s: str) -> int:
    values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        total += -values[a] if b != " " and values[b] > values[a] else values[a]
    return total


def remap(params: dict, pages: list[int], book: dict, excerpt: Path) -> dict:
    """The book's params, with page numbers turned into the excerpt's."""
    from pdf2epub.analyze import pdf_fingerprint

    new = {old: k for k, old in enumerate(pages)}
    out = dict(params)
    out["source"], out["source_sha256"], out["pages"] = str(excerpt), pdf_fingerprint(excerpt), len(pages)
    out["excerpt_of"] = {"source": params["source"], "pages": pages}
    out["cover_page"] = new.get(params.get("cover_page"))
    out["front_matter"] = {str(new[int(p)]): role for p, role in params.get("front_matter", {}).items() if int(p) in new}
    out["vector_figure_pages"] = [new[p] for p in params.get("vector_figure_pages", []) if p in new]
    out["skip_pages"] = [new[p] for p in params.get("skip_pages", []) if p in new]
    out["book"] = {**book, "filler_pages": [new[p] for p in book["filler_pages"] if p in new]}
    return out


def make(entry: dict) -> None:
    from pdf2epub.extract import book_context, page_labels
    from pdf2epub.textline import document_rows

    full = Path(entry["pdf"])
    slug = slugify(full.stem)
    params_path = Path("out") / slug / "params.json"
    if not params_path.exists():
        sys.exit(f"error: {params_path} not found: run `pdf2epub \"{full}\"` once first")
    params = read_json(params_path)
    pages = sorted({c["page"] - 1 for c in entry["cases"]})
    doc = pymupdf.open(full)
    if pages[-1] >= len(doc):
        sys.exit(f"error: {full} has {len(doc)} pages, the cases ask for page {pages[-1] + 1}")
    skip = set(params.get("skip_pages", [])) | {int(p) for p in params.get("front_matter", {})}
    rows = document_rows(full)
    all_rows = {i: r for i, r in enumerate(rows) if i not in skip and i != params.get("cover_page")}
    book = book_context(all_rows, doc)
    printed = page_labels(doc, params)

    excerpt = ROOT / f"{slug}.pdf"
    ROOT.mkdir(exist_ok=True)
    part = pymupdf.open(full)
    part.select(pages)  # the pages themselves are not touched
    part.set_page_labels(_labels(part, pages, printed))
    part.save(excerpt, garbage=3, deflate=True)
    out_dir = ROOT / "out" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "params.json", remap(params, pages, book, excerpt))
    overrides = Path("out") / slug / "overrides.json"
    if overrides.exists():
        shutil.copy(overrides, out_dir / "overrides.json")
    print(f"[make] {excerpt}: {len(pages)} of {len(doc)} pages, {len(entry['cases'])} cases")


def convert(entry: dict) -> Path:
    from pdf2epub.cli import Paths, stage_build, stage_extract, stage_review, stage_validate

    p = Paths(ROOT / f"{slugify(Path(entry['pdf']).stem)}.pdf", ROOT / "out")
    if not p.pdf.exists():
        sys.exit(f"error: {p.pdf} not found: run `pdf2epub-excerpts make` first")
    stage_extract(p, entry.get("drop_filler_pages", True))
    stage_review(p)
    stage_build(p)
    stage_validate(p)
    return p.dir


def _signature(b: dict) -> str:
    """One line that changes whenever the block's kind, form or text does."""
    kind = "/".join(x for x in (b["t"], b.get("cls") or b.get("style") or "",
                                "bullet" if b.get("bullet") else "", "space" if b.get("space") else "") if x)
    if b.get("kicker"):  # the title's label set on a line of its own
        kind += f"/kicker {b['kicker']}"
    if b["t"] == "table":
        text = " / ".join(" | ".join(plain(c) for c in row["cells"]) for row in b["rows"])
        if b.get("caption"):
            text = plain(b["caption"]) + " :: " + text
    elif b["t"] == "fig":
        text = f"[{len(b['images'])} image(s)] " + plain(b.get("caption", []))
        if b.get("lines"):  # a listing written as text
            text += " :: " + " / ".join(f"{line['n']} +{line['indent']} {plain(line['runs'])}" for line in b["lines"])
    else:
        text = plain(b.get("runs", []))
        if b.get("term"):
            text = f"<{plain(b['term'])}> " + text
        maths = sum(r.get("s") == "math" for r in b.get("runs", []))
        if maths:
            text += f" [{maths} math image(s)]"
    return f"{kind}: {' '.join(text.split())}"


def by_page(doc: dict) -> dict[str, list[str]]:
    """Block signatures grouped by the printed page each block starts on."""
    out: dict[str, list[str]] = {}
    if doc.get("cover"):
        c = doc["cover"]
        out["front"] = [f"cover: {c['src']} {c['w']}x{c['h']}"]
    for f in doc.get("front", []):
        for it in f["items"]:
            if it["t"] == "text":
                line = plain(it["runs"]).replace("\n", " / ") + f" [x{it['scale']}, space {it.get('space')}]"
            else:
                line = it.get("src", it["t"])
            out.setdefault("front", []).append(f"front/{f.get('role')}: {line}")
    page = "?"
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            if b["t"] == "pb":
                page = b["n"]
                continue
            out.setdefault(page, []).append(_signature(b))
            inline = [r["n"] for r in b.get("runs", []) if r.get("s") == "pb"]
            if inline:  # the paragraph runs on to the next page: what follows is there
                page = inline[-1]
        for n in sec["notes"]:  # kept apart: they gather at the end of their section
            out.setdefault(f"notes of {sec['title'][:40]}", []).append(f"note {n['n']}: {' '.join(plain(n['runs']).split())}")
    return out


def compare(entry: dict, out_dir: Path) -> int:
    """Print the pages whose blocks changed since `accept`, with the cases they hold."""
    slug = out_dir.name
    ref = ROOT / "ref" / f"{slug}.json"
    if not ref.exists():
        print(f"[compare] {slug}: no accepted result yet (run `pdf2epub-excerpts accept`)")
        return 0
    params = read_json(out_dir / "params.json")
    cases_at: dict[str, list[str]] = {}
    printed = _printed_of(out_dir, params)
    for c in entry["cases"]:
        cases_at.setdefault(printed.get(c["page"] - 1, "?"), []).append(f"p{c['page']}: {c['check']}")
    old, new = by_page(read_json(ref)), by_page(read_json(out_dir / "document.json"))
    changed = 0
    for page in sorted(set(old) | set(new), key=_page_key):
        a, b = old.get(page, []), new.get(page, [])
        if a == b:
            continue
        changed += 1
        print(f"--- page {page}: " + ("; ".join(cases_at.get(page, [])) or "(no case listed)"))
        for line in difflib.unified_diff(a, b, lineterm="", n=0):
            if not line.startswith(("---", "+++", "@@")):
                print("   ", line[:220])
    print(f"[compare] {slug}: {changed} page(s) changed")
    return changed


def _printed_of(out_dir: Path, params: dict) -> dict[int, str]:
    """Original page index -> printed label, as the excerpt carries it."""
    doc = pymupdf.open(params["source"])
    return {old: doc[k].get_label() or "" for k, old in enumerate(params["excerpt_of"]["pages"])}


def _page_key(page: str) -> tuple:
    if page == "front":
        return (0, 0)
    if page.startswith("notes of "):
        return (3, page)
    if page.isdigit():
        return (2, int(page))
    return (1, _roman(page) if page and set(page) <= ROMAN else 0)


def accept(entry: dict) -> None:
    slug = slugify(Path(entry["pdf"]).stem)
    out_dir = ROOT / "out" / slug
    (ROOT / "ref").mkdir(exist_ok=True)
    shutil.copy(out_dir / "document.json", ROOT / "ref" / f"{slug}.json")
    shutil.copy(out_dir / "validation.md", ROOT / "ref" / f"{slug}.validation.md")
    print(f"[accept] {slug}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Regression checks on the hard pages of each book.")
    ap.add_argument("command", choices=["make", "run", "accept"])
    ap.add_argument("books", nargs="*", help="only books whose file name contains one of these")
    ap.add_argument("--cases", type=Path, default=CASES, help=f"case list (default: {CASES})")
    args = ap.parse_args()
    changed = 0
    for entry in books(args.cases, args.books):
        if args.command == "make":
            make(entry)
        elif args.command == "run":
            changed += compare(entry, convert(entry))
        else:
            accept(entry)
    sys.exit(1 if changed else 0)
