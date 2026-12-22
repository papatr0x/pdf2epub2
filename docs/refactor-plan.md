# Refactor: unattended conversion with the local model

> Historical: written for the line-by-line extractor, since removed. Pages are now split
> into zones by a layout model (`layout.py`, `zoned.py`), which the converter needs.

## Goal
One run of `pdf2epub book.pdf` gives a perfect EPUB, or one with minor errors only,
with no review by Claude. The script measures geometry and takes every decision it
can; the local model (`mlx-community/gemma-4-e4b-it-4bit`) answers closed questions
where the script is unsure. The converter still runs without the model (heuristics
only, open questions listed in the report), so the tests run without MLX.

## Requirements
- Keep the PDF's form/layout where possible, adapt it where EPUB cannot show it as
  printed, but readability in a reader always wins: text reflows and follows the
  reader's font and size.
- No embedded fonts, no `font-family`, no fixed widths in px/pt, no absolute
  positioning, no tiny type in running text, no coloured backgrounds.
- Printed line breaks: kept only when the line is a unit of its own (address lines,
  names in a signature, "Chapter 1" over the title, author over work in an
  attribution, one item per line in a cell, verse). A line that fills its block's
  measure was wrapped by the typesetter and is joined to the next. A paragraph break
  is a new `<p>`, never a `<br/>`. Known offenders: book B and book C copyright pages,
  book B's epigraph attribution (a title broken after "des"), one publisher's
  copyright paragraphs joined with `<br/>` (book D, book E), a cell of a
  book C table (two sentences wrapped in one cell) to check.
- Every bug found gets a regression test that fails without the fix.

## Measurements (2026-12-20)
- Full conversion without the model: 14 s for book E (~290 pages). The script is
  cheap; the model is the expensive part, so it is spent only on doubts.
- Model load ~3 s. Page classified at 400 px with a closed prompt: 0.47 s; right on
  page kind for about 30 of 35 labelled pages, but those are kinds the script already
  tells from text (©, ISBN, contents leaders, index entries, heading styles); wrong on
  columns and rotation; invents text when asked to read. A whole-book pass would cost
  ~10x the conversion for little gain, so it is dropped.
- Closed question on a 2x crop ("does the text below the mark continue the
  paragraph?"): ~0.25 s, 5 of 6 right on book E's open paragraph breaks.
  Too few cases to trust: see the evaluation set below.

## Architecture
1. **Provenance, not a new format.** Blocks in `document.json` carry where they came
   from (page, bbox, first/last line) in private `_` fields, as `_page` already does.
   That is all a question needs to crop the page. No `layout.json` and no page cache:
   a 14 s extraction is not worth caching; model answers are.
2. **Questions.** A question is a type (paragraph boundary, line break kept or joined,
   quote or paragraph, run-in item, table or figure, figure crop, line-end hyphen,
   small-caps heading), a crop with the spot marked, and the two options. Its id is
   built from content (type, page, text on both sides), not from block indexes, so an
   answer survives code changes that move blocks around.
3. **Answers** go to `overrides.json` (new sections, e.g. `boundaries`; no rename),
   cached by question id + prompt version + model, so a run is reproducible and a
   rerun asks nothing already answered. Hand entries win. Answers for the excerpts are
   kept with their refs, so `pdf2epub-excerpts run` is deterministic and needs no MLX.
4. **Where questions come from.** First from validation findings that already exist
   (suspicious paragraph breaks, `<br/>` inside a sentence, figure crops, review
   cases), later from heuristics flagging decisions taken near a threshold.
5. **Loop.** extract -> validate -> questions -> answers -> extract again, at most
   3 rounds; a question answered once is not asked again, so it cannot oscillate.
6. **Targeted page pass** (late, low priority). The script flags pages that leave the
   book's profile (no body text, mostly drawings or one picture, odd fonts): 5-20 per
   book. Only those go to the model at 400 px, mainly to drop decorative filler pages
   without `--drop-filler-pages`.
7. **Quality report.** Validation writes major and minor errors and the questions left
   open; the run fails on any major error.

## Model use
- Every question type gets an evaluation set before it is trusted: labelled cases
  taken from bugs already fixed and from the excerpts, both answers represented.
  Measured with `pdf2epub-assist --eval`; a prompt change is kept only if it does not
  lose cases.
- Watch the bias towards one answer: ask each question in both phrasings (or both
  option orders) and accept only when they agree, as the hyphen check does. When they
  disagree the script's default stands and the question is listed as open.
- The model chooses between options the script built; it never writes book text.

## Done means
- Major (must be 0): epubcheck errors; word coverage under 99.5%; a missing chapter,
  table or figure; a cut figure; publisher footer or filler text leaked; a prose
  paragraph break the model confirms is false; a `<br/>` inside a sentence; a
  readability lint failure.
- Minor (listed, tolerated): flattened formulas, an undecided line-end hyphen,
  indentation or spacing nuances, a wide table shown as an image.
- Excerpts pass without accepting changes by hand; no regression against the baseline.

## Phases
Vertical slices: each phase ends with something that runs end to end and is measured.

- **F0 Measure first.** (done 2026-12-20) Tag `main` as `v1-baseline`, work on a branch.
  `pdf2epub-compare`: converts the five books (~1 min, no model) and prints per-page
  counts of changed blocks against the baseline, a short summary that costs few
  tokens to read. Readability lint, `<br/>`-inside-a-sentence check, and a test that
  the EPUB has no font files nor `font-family`, all as validation findings.
- **F1 First question, end to end.** (done 2026-12-20; see Status: geometry, not the model) Provenance on blocks; question/answer framework
  and cache; paragraph boundaries from the suspicious-break finding; `boundaries`
  overrides applied by extract; evaluation set (book E's open breaks are the first
  cases; the unfinished `extract.py` work is reviewed against this approach and kept
  only where a heuristic is clearly right).
- **F2 (done 2026-12-20) Line breaks.** Geometric rule (a line that fills the measure is joined,
  paragraphs become `<p>`), the model asked only where the rule is unsure.
- **F3 (done 2026-12-20) Move the rest in.** Hyphens, headings and figure crops into the framework;
  then quote/paragraph and run-in items.
- **F4 (done 2026-12-20) Targeted page pass** and automatic filler pages: no model pass needed.
- **F5 (done 2026-12-20) Five books against the baseline**, quality report reviewed.

## Status
- F0: `v1-baseline` tag (8f350e8), branch `refactor/unattended`; the unfinished
  paragraph-break work of `extract.py` is in `git stash` ("wip: book E paragraph
  breaks"). `pdf2epub-compare` runs the five books in ~25 s and is deterministic
  (two runs: 0 changes). The EPUBs made before the refactor are kept in
  `compare/saved/`. Validation now fails on reader overrides (none in the five
  books) and reports kept line breaks: inside a sentence book B 7, book C 1; between
  sentences book B 1, book C 4, book E 2, book D 2. They become major errors
  once F2 fixes them.
- F1: paragraph breaks that read as one sentence (no closing mark, then lowercase).
  48 such breaks in the five books: 25 are pieces of formulas (left open), 23 prose,
  labelled by hand from crops (6 join, 17 keep). Gemma, asked in two phrasings,
  agreed with itself on 13 and was right on 5 of those: it reads a template set line
  by line ("Analyze X / for the purpose of Y") as one sentence. The geometry is right
  on all 23: a last line that fills its measure was wrapped by the typesetter (join),
  one set short ends there (keep). So `boundaries.py` decides by the measure, no
  model; `overrides.json` `boundaries` overrides it. Blocks now carry `_first`,
  `_last`, `_lines`, `_right`, `_column` in document.json for this.
  Bugs met on the way, each with a test: run-in terms set in another style with no
  full stop (book E p184); a paragraph after a list item glued to the item
  (book D p210); text running between far pages of an excerpt; a ragged
  template's widest line taken as a set-in passage's measure (book D p105,
  p163, p165; book C p55's chapter list).
  Lesson for the plan: try the geometry before the model, and measure the model on
  labelled cases before trusting it; a question that is ambiguous in words (one
  sentence vs one line) cannot be fixed by prompting.
  Known, not fixed: items of several paragraphs (book C p138, book E p30/39) are
  kept as one paragraph each; the 25 formula pieces stay as split paragraphs.
- F2: printed line breaks. One rule, `boundaries.line_break`, used by extraction and
  validation alike: a break runs on inside a sentence (next line lowercase, or the line
  ends in a comma, hyphen or little word), closes a paragraph (a line of 50+
  characters ends a sentence and the next starts one), or is left as set (an address
  line, a name over a title, a record field). Applied to copyright pages (judged on
  the printed line with its wraps joined), attributions under quotations, and grid
  table cells (where the next word would not have fitted, the line only wrapped:
  book C p202). Baseline: 8 breaks inside sentences, 9 between; now 0 and 0 in all
  five books. A break inside a sentence now fails validation.
- F3: again data and geometry before the model.
  Hyphens: when neither spelling is in the book and a part is a word of its own, the
  hyphen is kept (a kept hyphen reads, a wrong join does not); a hyphen before
  "and"/"or" is suspended ("over- and underestimates"). All 10 open cases in the five
  books now come out right with no question asked ("meta-analysts",
  "state-of-the-art", "cross-referencing").
  Crops: a drawing whose ink runs into an edge of its rendered crop was cut there;
  extract widens that edge (up to 3 x 12 pt), taking in a label the lines run up to.
  Of 105 figures, 3 touch an edge: 2 were cut (book D Fig. 6.1, whose label
  "Experiment objective" had leaked into the text) and are fixed; one only reaches
  it (book B p103 arrowheads). No figure check by the model is needed for these.
  Headings: no open heading-case question in any of the five books; left as is.
  Items of several paragraphs: an item's line set short, then two hanging lines,
  starts another paragraph of the item (`item-more`, a `<p>` inside the `<li>`):
  book C p138-141, p200, p221; book E p30, p39-40, exercises 19 and 26.
  Not done: the stash's small-group size split (no case found that needs it).
- F4: the pages that leave a book's profile (under 80 characters of text, not a
  filler page) were listed in all five books: 27 pages, every one already handled by
  a rule (covers, half titles, "This page intentionally left blank", part title
  pages, a lone bullet). Filler pages (no text, a picture that recurs on 3+ such
  pages) are found exactly (book C 8, the others 0). So the model page pass was
  dropped: it would have nothing to decide. Filler pages are now left out by default;
  `--keep-filler-pages` keeps them (`--drop-filler-pages` is still accepted).
- F5: the five books against `v1-baseline`, with no model and no hand overrides
  beyond those saved before the refactor:

  | | book A | book B | book C | book D | book E |
  |---|---|---|---|---|---|
  | epubcheck errors | 0 | 0 | 0 | 0 | 0 |
  | word coverage | 100% | 100% | 100% | 99.80% | 100% |
  | reader settings overridden | 0 | 0 | 0 | 0 | 0 |
  | line breaks inside / between sentences | 0/0 | 0/0 (was 7/1) | 0/0 (1/4) | 0/0 (0/2) | 0/0 (0/2) |
  | suspicious paragraph breaks | 0 | 4 (9) | 0 (3) | 8 (19) | 15 (17) |
  | broken words (hyphen + space) | 1 (4) | 0 | 1 (11) | 1 (7) | 0 (2) |
  | cut figures (ink on the crop edge, more beyond) | 0 | 0 | 0 | 0 (2) | 0 |

  Every page that changed was read: no regression found. The remaining suspicious
  breaks are pieces of display formulas; the remaining "broken words" are an index
  entry ("self- 88"), a German suspended compound and a formula. Major errors: none.
  Found and fixed in F5: wrapped lines in column-table cells joined with a space and
  no dehyphenation ("ad- ministrative", "individ- ual"); a hyphen is now kept only
  when what follows is a word, the compound goes on, or the book opens other
  compounds with the same head ("meta-analysis" -> "meta-|analysts").
  Minor, open: formulas flattened to text where the PDF has no math fonts (book E
  p135, p273); book D's coverage gap (99.80%, as in the baseline) is column names of data tables and code ("atmdef", "pevent").
- After F5, formulas: text where text can say them, an image where it cannot.
  Display equations inside boxes (book B's Problem and Exercise boxes) went through
  no equation detection and came out flattened ("1 a + 1c = b + 1 1 (12)"); each box
  is now searched with its own margins. A fraction stacked inside a line of text,
  in small type over a short bar, becomes "1/2" on the line, with parentheses
  around a compound part ("(n(n+1)+1)/2"); math the PDF scrambles is left to the
  formula images. An italic parenthesis before an exponent gets the italic
  correction ("(n − 2)²"). book B's suspicious breaks 4 -> 1, book E's 15 -> 11.
  "(square)?)" on book B p34 is the printed book's own typo.
  pdf2epub-compare now clears a book's output before converting it, so a failed
  run cannot leave the previous result to be compared.
- Formulas the PDF breaks apart. Lines set wholly in math type at the paragraph
  indent ("S_d = 27.358", book D) seed a display too, and a display grows
  over math rows with at most one prose word, never over a line of prose. A line of
  math with glyphs the PDF does not decode becomes one inline image with its limits,
  scripts and big delimiters (book E's exercise list "(c) Σ v_j < x ≤ Σ v_j"); the
  item mark and a few leading words stay text. Any other token holding such a glyph
  ("Θ(g(n))") is drawn as a small image: no "�" is left in any book's text. Equation
  crops stop at the line above's descenders and leave out other lines' glyphs.
  Suspicious breaks: book B 0, book D 0, book E 2 (one "bad example"
  paragraph on p135 whose two sums the PDF interleaves across rows).
- Word coverage leaves out text shown inside figure images (their crop is recorded
  with the image) and words drawn as formula images: book D's 109 "missing"
  words were Fig. 13.3's tool output and scrambled math; 1 is left.
- Doubtful hyphens with the page in view: asked again with a picture of the lines
  around the break when the words alone leave the case open. Measured on 32 cases
  it settled none of those (sub-groups, break-down stay "keep") and alone answered
  fewer than the words; it is kept only as that second ask.

