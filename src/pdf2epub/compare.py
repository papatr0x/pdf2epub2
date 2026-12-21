"""Whole-book comparison against a baseline, with a short report.

The excerpts check the hard pages fast; this converts every book of
``local/excerpts.json`` whole, with no model, and reports how far the result moved
from a baseline: pages changed per book and the validation figures that changed.
The report is a few lines per book, so reading it costs little; ``show`` prints the
block diff of the pages asked for.

    pdf2epub-compare base            # convert with the current code -> compare/base/ (the baseline)
    pdf2epub-compare run [books]     # convert -> compare/run/, report against compare/base/
    pdf2epub-compare show BOOK PAGE...  # the block diff of those printed pages

Each book takes the decisions saved for it (``overrides.json``) from
``compare/saved/out/<book>/``, else from ``out/<book>/``, so a run asks no model
and two runs of the same code give the same result. Everything goes to
``compare/`` (book text: kept out of git).
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pdf2epub.excerpts import CASES, _page_key, books, by_page
from pdf2epub.model import read_json, slugify

ROOT = Path("compare")
SHOWN_PAGES = 12  # pages named per book in the report
METRIC = re.compile(r"^- ([^:]+): (.*)$")


def convert(pdf: Path, root: Path, drop_filler: bool) -> tuple[str, float, bool]:
    """Every stage on the whole book into ``root``; stage output goes to run.log."""
    from pdf2epub.cli import Paths, stage_analyze, stage_build, stage_extract, stage_review, stage_validate

    p = Paths(pdf, root / "out")
    p.epub = root / "epub" / pdf.with_suffix(".epub").name
    shutil.rmtree(p.dir, ignore_errors=True)  # a run that fails leaves nothing stale to compare
    p.epub.unlink(missing_ok=True)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.epub.parent.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "saved" / "out" / p.slug / "overrides.json", Path("out") / p.slug / "overrides.json"):
        if src.exists():
            shutil.copy(src, p.overrides)
            break
    t = time.time()
    with open(p.dir / "run.log", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        stage_analyze(p)
        stage_extract(p, drop_filler)
        stage_review(p)
        stage_build(p)
        ok = stage_validate(p)
    return p.slug, time.time() - t, ok


def convert_all(entries: list[dict], root: Path) -> None:
    jobs = [(Path(e["pdf"]), root, e.get("drop_filler_pages", True)) for e in entries]
    with ProcessPoolExecutor(max_workers=min(len(jobs), 5)) as pool:
        for slug, secs, ok in pool.map(convert, *zip(*jobs)):
            print(f"[convert] {slug}: {secs:.0f}s{'' if ok else ' VALIDATION ERRORS'}")


def metrics(validation: Path) -> dict[str, str]:
    """The '- key: value' lines of validation.md, examples left out."""
    out = {}
    for line in validation.read_text(encoding="utf-8").splitlines():
        m = METRIC.match(line)
        if m:
            out[m.group(1)] = m.group(2).split(" e.g. ")[0].strip()
    return out


def changed_pages(old: dict[str, list[str]], new: dict[str, list[str]]) -> list[tuple[str, int]]:
    """(page, blocks changed) for each page whose blocks differ."""
    out = []
    for page in sorted(set(old) | set(new), key=_page_key):
        a, b = old.get(page, []), new.get(page, [])
        if a != b:
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            n = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
            out.append((page, n))
    return out


def report(slug: str, base: Path, run: Path) -> int:
    """A few lines for one book; returns the number of pages changed."""
    b, r = base / "out" / slug, run / "out" / slug
    if not (b / "document.json").exists():
        print(f"{slug}: no baseline (run `pdf2epub-compare base`)")
        return 0
    old, new = by_page(read_json(b / "document.json")), by_page(read_json(r / "document.json"))
    pages = changed_pages(old, new)
    blocks = sum(n for _, n in pages)
    print(f"{slug}: {len(pages)} of {len(old)} pages changed, {blocks} block(s)")
    if pages:
        named = ", ".join(f"{p}({n})" for p, n in pages[:SHOWN_PAGES])
        print(f"  pages: {named}{' …' if len(pages) > SHOWN_PAGES else ''}")
    mb, mr = metrics(b / "validation.md"), metrics(r / "validation.md")
    for key in [k for k in mb if mb[k] != mr.get(k)] + [k for k in mr if k not in mb]:
        print(f"  {key}: {mb.get(key, '-')} -> {mr.get(key, '-')}")
    return len(pages)


def show(slug: str, pages: list[str], base: Path, run: Path) -> None:
    old = by_page(read_json(base / "out" / slug / "document.json"))
    new = by_page(read_json(run / "out" / slug / "document.json"))
    for page in pages:
        print(f"--- page {page}")
        for line in difflib.unified_diff(old.get(page, []), new.get(page, []), lineterm="", n=0):
            if not line.startswith(("---", "+++", "@@")):
                print("   ", line[:300])


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert the books whole and compare with a baseline.")
    ap.add_argument("command", choices=["base", "run", "show"])
    ap.add_argument("args", nargs="*", help="run: books (part of the file name); show: BOOK PAGE...")
    ap.add_argument("--cases", type=Path, default=CASES, help=f"book list (default: {CASES})")
    args = ap.parse_args()
    base, run = ROOT / "base", ROOT / "run"
    if args.command == "show":
        if len(args.args) < 2:
            sys.exit("usage: pdf2epub-compare show BOOK PAGE...")
        entry = books(args.cases, args.args[:1])
        if not entry:
            sys.exit(f"error: no book matches {args.args[0]!r}")
        show(slugify(Path(entry[0]["pdf"]).stem), args.args[1:], base, run)
        return
    entries = books(args.cases, args.args)
    convert_all(entries, base if args.command == "base" else run)
    if args.command == "run":
        changed = sum(report(slugify(Path(e["pdf"]).stem), base, run) for e in entries)
        sys.exit(1 if changed else 0)
