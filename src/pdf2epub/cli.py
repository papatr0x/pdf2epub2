"""Command-line entry points.

``pdf2epub input.pdf`` runs every stage in order:

    analyze  -> out/<book>/params.json, analysis.md   (skipped if params.json exists)
    extract  -> out/<book>/document.json, images/, review.json
    review   -> out/<book>/review.md                   (cases for overrides.json)
    build    -> <input>.epub (next to the PDF)
    validate -> out/<book>/validation.md

Each stage is also available on its own: ``pdf2epub-analyze``, ``pdf2epub-extract``,
``pdf2epub-review``, ``pdf2epub-build``, ``pdf2epub-validate``.

By default (``--no-assist`` to skip; ``pdf2epub-assist`` on its own) a local model answers the pending
review cases into overrides.json and checks the cropped figures, widening any it finds
cut (figure_crop in overrides.json) -> out/<book>/assist.md. Without mlx-vlm installed
the run goes on without it, with a note; an explicit ``--assist`` then stops instead.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pdf2epub.model import read_json, slugify, write_json

STAGES = ["analyze", "extract", "review", "build", "validate"]


class Paths:
    def __init__(self, pdf: Path, out_root: Path):
        self.pdf = pdf
        self.slug = slugify(pdf.stem)
        self.dir = out_root / self.slug
        self.params = self.dir / "params.json"
        self.analysis = self.dir / "analysis.md"
        self.document = self.dir / "document.json"
        self.review_json = self.dir / "review.json"
        self.review_md = self.dir / "review.md"
        self.overrides = self.dir / "overrides.json"
        self.epub = pdf.with_suffix(".epub")  # next to the input PDF
        self.validation = self.dir / "validation.md"
        self.assist = self.dir / "assist.md"


def stage_analyze(p: Paths, force: bool = True) -> None:
    from pdf2epub.analyze import analyze, pdf_fingerprint

    if p.params.exists() and not force:
        old = read_json(p.params)
        fingerprint = pdf_fingerprint(p.pdf)
        if old.get("source_sha256") in (None, fingerprint):
            if "source_sha256" not in old:  # params.json from an older version: adopt this PDF
                old["source_sha256"] = fingerprint
                write_json(p.params, old)
            print(f"[analyze] reusing {p.params} (use --reanalyze to recompute)")
            return
        backup = p.params.with_name("params.json.bak")
        p.params.replace(backup)
        print(f"[analyze] the PDF changed since {p.params} was made: recomputing (old file kept as {backup})")
    params, report = analyze(p.pdf)
    p.dir.mkdir(parents=True, exist_ok=True)
    write_json(p.params, params)
    p.analysis.write_text(report, encoding="utf-8")
    print(f"[analyze] {p.params}")


ENGINE = "zones"  # pages are split by the layout model first (zoned.py); "rows": the line-by-line extractor


def stage_extract(p: Paths, drop_filler: bool = True) -> None:
    from pdf2epub.extract import extract
    from pdf2epub.review import load_overrides

    if not p.params.exists():
        sys.exit(f"error: {p.params} not found: run the analyze stage first (pdf2epub without --from)")

    from pdf2epub import layout

    if ENGINE == "zones" and not layout.available():
        print("[layout] mlx-vlm is not installed (`uv sync --extra local`): extracting line by line (--engine rows)")
    if ENGINE == "zones" and layout.available():
        from pdf2epub import zoned

        t0 = time.time()
        zones = layout.detect(p.pdf, p.dir / "layout.json")
        print(f"[layout] {len(zones)} pages in {time.time() - t0:.1f}s")
        doc, review = zoned.extract(p.pdf, read_json(p.params), load_overrides(p.overrides), p.dir, zones, drop_filler)
    else:
        doc, review = extract(p.pdf, read_json(p.params), load_overrides(p.overrides), p.dir, drop_filler)
    write_json(p.document, doc)
    write_json(p.review_json, review)
    n_blocks = sum(len(s["blocks"]) for s in doc["sections"])
    print(f"[extract] {len(doc['sections'])} sections, {n_blocks} blocks, stats {doc['stats']}")


def stage_review(p: Paths) -> int:
    from pdf2epub.review import load_overrides, pending, render

    cases, overrides = read_json(p.review_json), load_overrides(p.overrides)
    p.review_md.write_text(render(cases, overrides), encoding="utf-8")
    todo = len(pending(cases, overrides))
    print(f"[review] {todo} pending case(s) -> {p.review_md}" + (" (defaults applied)" if todo else ""))
    return todo


def stage_decide(p: Paths, model) -> list[dict]:
    """Local model answers the pending review cases into overrides.json."""
    from pdf2epub.assist import decide
    from pdf2epub.review import load_overrides

    overrides = load_overrides(p.overrides)
    title = read_json(p.document)["metadata"].get("title", "")
    asked = decide(read_json(p.review_json), overrides, title, model, p.pdf, p.dir / "assist")
    if asked:
        write_json(p.overrides, overrides)
    print(f"[assist] {sum(a['answer'] is not None for a in asked)} of {len(asked)} case(s) decided -> {p.overrides}")
    return asked


def stage_inspect(p: Paths, model, asked: list[dict], drop_filler: bool = True) -> None:
    """Local model checks each cropped figure; a crop it finds cut is widened and
    checked again (overrides.json, figure_crop). Writes assist.md."""
    from pdf2epub.assist import fix_crops, report
    from pdf2epub.review import load_overrides

    overrides = load_overrides(p.overrides)

    def rebuild() -> None:
        stage_extract(p, drop_filler)
        stage_build(p)

    res = fix_crops(model, lambda: read_json(p.document), rebuild, overrides,
                    lambda: write_json(p.overrides, overrides), p.dir)
    p.assist.write_text(report(asked, res["findings"], res["n"], model.name, res["widened"], res["dismissed"]),
                        encoding="utf-8")
    print(f"[assist] {res['n']} figure image(s): {len(res['widened'])} crop(s) widened, "
          f"{len(res['findings'])} still look cut, {len(res['dismissed'])} false alarm(s) -> {p.assist}")


def _use_model(flag: bool | None, available: bool) -> bool:
    """Whether to load the local model: on unless ``--no-assist``. When it was not asked
    for by name and mlx-vlm is missing, the run goes on without it (with a note)."""
    if flag is None and not available:
        print("note: no local model (mlx-vlm missing: `uv sync --extra local`); review cases use defaults")
        return False
    return flag is not False


def _mlx_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("mlx_vlm") is not None


def _load_model(name: str):
    from pdf2epub.assist import LocalModel

    print(f"[assist] loading {name}")
    return LocalModel(name)


def stage_build(p: Paths) -> None:
    from pdf2epub.epub import build

    build(read_json(p.document), p.dir, p.epub)
    print(f"[build] {p.epub} ({p.epub.stat().st_size / 1e6:.1f} MB)")


def stage_validate(p: Paths) -> bool:
    from pdf2epub.validate import SKIPPED, validate

    ok, report = validate(read_json(p.document), p.epub, p.pdf, read_json(p.params))
    p.validation.write_text(report, encoding="utf-8")
    status = "ERRORS" if not ok else ("OK (epubcheck skipped: not installed)" if SKIPPED in report else "OK")
    print(f"[validate] {status} -> {p.validation}")
    return ok


def _parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("pdf", type=Path, help="input PDF (text-based, not scanned)")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"), help="root for working files (default: out/); the EPUB goes next to the PDF")
    return ap


def _filler_option(ap: argparse.ArgumentParser) -> None:
    # pages with no text and only a picture that recurs on 3+ such pages (a publisher's
    # logo, an ornament) are left out by default; nothing else in the five test books matches
    ap.add_argument("--keep-filler-pages", dest="drop_filler_pages", action="store_false",
                    help="keep pages with no text and only a recurring picture (a publisher's logo)")
    ap.add_argument("--drop-filler-pages", dest="drop_filler_pages", action="store_true",
                    help=argparse.SUPPRESS)  # the default now; accepted for old command lines


def _assist_options(ap: argparse.ArgumentParser, help_text: str | None = None) -> None:
    from pdf2epub.assist import DEFAULT_MODEL

    if help_text:
        ap.add_argument("--assist", action=argparse.BooleanOptionalAction, default=None, help=help_text)
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX model for --assist (default: {DEFAULT_MODEL})")


def _paths(args: argparse.Namespace) -> Paths:
    if not args.pdf.is_file():
        sys.exit(f"error: {args.pdf} not found")
    return Paths(args.pdf, args.out)


def main() -> None:
    ap = _parser("Convert a text-based PDF into a reflowable EPUB 3.")
    ap.add_argument("--reanalyze", action="store_true", help="recompute params.json even if it exists")
    ap.add_argument("--from", dest="start", choices=STAGES, default="analyze", help="start at this stage")
    ap.add_argument("--no-validate", action="store_true", help="skip the validation stage")
    _filler_option(ap)
    ap.add_argument("--engine", choices=["zones", "rows"], default="zones",
                    help="zones (default): split each page with the layout model first (needs mlx-vlm, "
                         "`uv sync --extra local`; without it, rows is used); rows: the line-by-line extractor")
    _assist_options(ap, "let a local model decide the pending review cases and check the figures (default: on when "
                   "mlx-vlm is installed, `uv sync --extra local`)")
    args = ap.parse_args()
    p = _paths(args)
    global ENGINE
    ENGINE = args.engine
    from pdf2epub.analyze import ScannedPdfError

    t0 = time.time()
    stages = STAGES[STAGES.index(args.start):]
    try:
        if "analyze" in stages:
            stage_analyze(p, force=args.reanalyze)
        if "extract" in stages:
            stage_extract(p, args.drop_filler_pages)
        model, asked = (_load_model(args.model), []) if _use_model(args.assist, _mlx_installed()) else (None, [])
        if model and "review" in stages:
            asked = stage_decide(p, model)
            if any(a["answer"] for a in asked):
                stage_extract(p, args.drop_filler_pages)  # apply the new decisions
        todo = stage_review(p) if "review" in stages else 0
        if "build" in stages:
            stage_build(p)
        if model:
            stage_inspect(p, model, asked, args.drop_filler_pages)
        ok = stage_validate(p) if "validate" in stages and not args.no_validate else True
    except ScannedPdfError as e:
        sys.exit(f"error: {e}")
    print(f"done in {time.time() - t0:.1f}s -> {p.epub}")
    if todo:
        print(f"note: {todo} review case(s) used defaults; see {p.review_md}")
    sys.exit(0 if ok else 1)


def _single(stage: str) -> None:
    ap = _parser(f"pdf2epub stage: {stage}")
    if stage == "extract":
        _filler_option(ap)
    args = ap.parse_args()
    p = _paths(args)
    if stage == "analyze":
        stage_analyze(p)
    elif stage == "extract":
        stage_extract(p, args.drop_filler_pages)
    else:
        globals()[f"stage_{stage}"](p)


def assist_main() -> None:
    ap = _parser("Local model: decide the pending review cases and check the figures.")
    _filler_option(ap)
    _assist_options(ap)
    args = ap.parse_args()
    p = _paths(args)
    if not p.review_json.exists():
        sys.exit(f"error: {p.review_json} not found: run pdf2epub first")
    model = _load_model(args.model)
    asked = stage_decide(p, model)
    if any(a["answer"] for a in asked):  # apply the decisions before looking at the figures
        stage_extract(p, args.drop_filler_pages)
        stage_review(p)
        stage_build(p)
    stage_inspect(p, model, asked, args.drop_filler_pages)
    stage_validate(p)


def analyze_main() -> None:
    _single("analyze")


def extract_main() -> None:
    _single("extract")


def review_main() -> None:
    _single("review")


def build_main() -> None:
    _single("build")


def validate_main() -> None:
    _single("validate")
