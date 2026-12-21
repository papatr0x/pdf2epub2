# Code style

## Language and tooling
- Python >= 3.12, managed with `uv` (`uv add`, `uv run`). No global installs.
- Only runtime dependency: `pymupdf`. Everything else from the standard library
  (EPUB is written with `zipfile` + string templates).
- The EPUB never embeds fonts nor names a `font-family`: the reader's font is used.
  Styles are kept through size, weight, slant and small caps only.
- Optional extra `local` (`uv sync --extra local`): `mlx-vlm`, for the local model (on by default; `--no-assist` skips it) on
  Apple Silicon. Import it lazily, only inside `assist.py`; the converter and the
  tests must run without it.
- External validator: `tools/epubcheck-*/epubcheck.jar` (Java), not committed.

## Layout
```
src/pdf2epub/
  cli.py        # orchestrator `pdf2epub` + one entry point per stage
  analyze.py    # stage 1: measure the PDF -> params.json, analysis.md
  textline.py   # char-level row rebuilding (accents, ligatures, spaces)
  extract.py    # stage 2: pages -> document.json, images/, review.json
  layout.py     # the layout model: each page split into zones (text, formula, picture, table...), cached in layout.json
  zoned.py      # stage 2, default engine: each zone written by its kind; --engine rows uses extract.py instead
  frontmatter.py # title/copyright/dedication pages: roles (analyze) and layouts (extract)
  vector.py     # line-art figure regions (clusters of drawings), shared by analyze/extract/validate
  review.py     # stage 3: ambiguous cases -> review.md; reads overrides.json
  boundaries.py # paragraph breaks that read as one sentence: settled by the line's measure
  epub.py       # stage 4: document.json -> EPUB 3 (reflowable)
  validate.py   # stage 5: epubcheck + content checks -> validation.md
  model.py      # run helpers and JSON I/O shared between stages
  assist.py     # local model (--assist): review cases -> overrides.json, figure check -> assist.md
  excerpts.py   # regression checks on the hard pages of each book (local/excerpts.json)
  compare.py    # whole books against a baseline (compare/base/), a short report
out/<book>/     # working files; overrides.json holds model/hand decisions (the EPUB goes next to the PDF)
```

## Conventions
- Code, comments, docs and commits in English.
- Type hints on public functions; `@dataclass` for data passed between stages.
- Module-level functions over classes unless state is needed.
- Names: `snake_case` functions/vars, `PascalCase` classes, `UPPER_CASE` constants.
- Book-dependent thresholds live in `params.json` (produced by `analyze`,
  editable by hand or by the model). Only glyph-level ratios that hold for any
  PDF are constants (e.g. `textline.WORD_GAP`).
- Styles are matched by font name, so a font the PDF names anew per chapter
  (scrambled prefix, same metrics) is merged under one name: `font_aliases` in
  `params.json`, applied by every stage (and by excerpts, so they read as the book).
- Decisions the script cannot take (ambiguous line-end hyphens) go to
  `review.md`; the model/user answers in `overrides.json`. Never hard-code
  book-specific fixes in the code.
- Text rows come from `textline.document_rows()`, computed once per process and
  shared by analyze/extract/validate: treat them as read-only (copy runs with
  `model.copy_runs` before editing).
- Stages communicate through JSON files in `out/<book>/` so each stage can be
  re-run and inspected independently.
- Fail fast with a clear message (e.g. scanned PDFs are rejected).

## Run / test
```
uv run pdf2epub "<file>.pdf"                 # all stages + local model (reuses params.json)
uv run pdf2epub "<file>.pdf" --reanalyze     # recompute params.json
uv run pdf2epub "<file>.pdf" --from extract  # start at a given stage
uv run pdf2epub-analyze|extract|review|build|validate "<file>.pdf"
uv run pdf2epub "<file>.pdf" --no-assist     # without the local model (review cases use defaults)
uv run pdf2epub "<file>.pdf" --engine rows   # the line-by-line extractor (also used when mlx-vlm is missing)
uv run pdf2epub-assist "<file>.pdf"          # the same on an existing out/<book>/
uv run python -m unittest discover tests     # unit tests (standard library only)
```
Validation runs `tools/epubcheck-*/epubcheck.jar` automatically when present, and fails
when less than 99% of the PDF's words and numbers reach the EPUB.

## Local model (`--assist`)
- The model never writes book text nor edits images: it picks between options the
  script built (join/keep, which words are proper nouns) or asks for a figure's crop
  to be widened on the edges it sees cut (`figure_crop`). Its answers go to
  `overrides.json`, so a run is reproducible and hand entries always win.
- A crop edge moves only where the strip gained holds ink, and stops at any text
  outside the figure (body, captions, page furniture): a false alarm changes nothing
  and is dropped from `overrides.json`.
- Prefer leaving a case pending over a wrong answer: a line-end hyphen is decided
  only when two independent questions agree.
- Default model: `mlx-community/gemma-4-e4b-it-4bit` (`--model` to change it).
  When changing a prompt, measure it on decided cases (e.g. book A's
  `overrides.json`) before and after.

## Regression checks
- Check changes against the excerpts, not the whole books: `local/excerpts.json`
  lists the hard pages of each book (`page` as a PDF viewer numbers it), each with
  what it exercises. A page may hold several cases.
- `uv run pdf2epub-excerpts make` copies those pages, unchanged, into
  `excerpts/<book>.pdf`, with the book's params remapped and the book-wide context
  (vocabulary, soft hyphens, math fonts, filler pages, page labels). It needs
  `out/<book>/params.json`: rerun `make` after reanalyzing a book or editing the list.
- `uv run pdf2epub-excerpts run [book]` converts the excerpts (seconds) and prints,
  page by page, what changed since the accepted results, with the cases on that page.
  It exits 1 if anything changed. Review the changes; when they are intended,
  `uv run pdf2epub-excerpts accept [book]`.
- When a new case comes up (a bug fixed, a new kind of page), add its page to
  `local/excerpts.json`, then `make`, `run`, `accept`.
- `excerpts/` holds book pages and text: it stays out of git.
- Before a change lands, `uv run pdf2epub-compare run` converts the five books whole
  (~25 s, no model, decisions from `compare/saved/out/<book>/overrides.json`) and prints
  per book the pages changed against `compare/base/` and the validation figures that
  moved; `pdf2epub-compare show BOOK PAGE...` gives the block diff. `compare/base/` is
  the `v1-baseline` tag's output; `compare/saved/` keeps the EPUBs made before the
  refactor. Rebuild the base with `pdf2epub-compare base` only on purpose.
