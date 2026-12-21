"""Local model (MLX, Apple Silicon) for the judgement calls the script leaves open.

* ``decide``: answers the pending cases of ``review.json`` (line-end hyphens,
  capitals of small-caps headings) and writes them to ``overrides.json``. Cases
  already decided there are never touched, so hand decisions win.
* ``inspect``: shows the model each figure's image; for one it finds sliced at an
  edge it asks, in ``overrides.json`` (``figure_crop``), for that edge to be moved
  out. ``extract`` widens the crop only where the strip gained holds ink, so a
  false alarm changes nothing. The model looks again after each widening.

The model never writes book text: it picks between options the script built,
and every answer is checked before it is used.

Needs the optional dependency: ``uv sync --extra local``.
"""

from __future__ import annotations

import re
from pathlib import Path

DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
PUNCT = "()[],.;:!?‘’“”\"'"

# A line-end hyphen the book cannot settle. The model picks the usual spelling, asked
# in both orders; a join must also pass the two yes/no questions below, which say
# "yes" to both spellings when both are in use. Tested on 111 decided cases from the
# five books: 88 answered, all right. The pick alone answered 99, 5 of them wrong:
# it joins compounds the book hyphenates ("codename", "countercyclical", "subproblem").
CHOICE_PROMPT = """Which is the usual English spelling: (A) "{a}" or (B) "{b}"? Answer A or B."""

JOINED_PROMPT = """Is "{word}" a normal English word, spelled as one word without a hyphen? \
It may be a name or a foreign word. Answer yes or no."""

HYPHENED_PROMPT = """Is "{word}" a normal English spelling, written with a hyphen? \
Answer yes or no."""

# The same pick, with the lines of the page around the break in view (how the book
# sets the word, its neighbours).
PAGE_CHOICE_PROMPT = """This image shows a few lines of a book page. At the end of one line \
the word "{head}-" is broken with a hyphen and goes on at the start of the next line as \
"{tail}". Is the word meant to be written (A) "{a}" or (B) "{b}"? Answer A or B."""

HEADING_PROMPT = """This heading of the book "{book}" was printed in small capitals, \
so it was extracted all lowercase:

{heading}

Which of its words are proper nouns or adjectives that are always written with a capital \
(names of people, places, peoples, languages, dynasties, institutions, events)? \
Ordinary nouns are not. Answer with those words separated by commas, or "none"."""

# Only the crop: shown with its page as well, the model called every figure cut
# (12 of 12 sound ones). Alone, it flagged 7 of 12 cut ones and none of 12 sound ones.
FIGURE_PROMPT = """This image was cropped from a book page to show one figure. Look only \
at the four edges of the image. Is any text, label, number, arrow or line of the figure \
sliced by an edge (only partly visible), or does the drawing clearly continue past an \
edge? Answer "complete" or "cut: <which edge>"."""


class LocalModel:
    """An MLX vision-language model, loaded once and asked one prompt at a time."""

    def __init__(self, name: str = DEFAULT_MODEL):
        try:
            from mlx_vlm import generate, load
            from mlx_vlm.prompt_utils import apply_chat_template
        except ImportError:
            raise SystemExit("error: the local model needs mlx-vlm: run `uv sync --extra local`") from None
        self._generate, self._template = generate, apply_chat_template
        self.name = name
        self.model, self.processor = load(name)

    def ask(self, prompt: str, images: list[str] | None = None, max_tokens: int = 60) -> str:
        images = images or []
        text = self._template(self.processor, self.model.config, prompt, num_images=len(images))
        out = self._generate(self.model, self.processor, text, image=images or None,
                             max_tokens=max_tokens, temperature=0.0, verbose=False)
        return out.text.strip()


# --- review cases -> overrides.json --------------------------------------------------

def hyphen_answer(model: LocalModel, case: dict, image: str | None = None) -> str | None:
    """'join', 'keep', or None when the model is not sure. Asked on the words alone
    first; only when that is not sure, and there is ``image`` (the lines around the
    break, see ``break_image``), again with the page in view. On 32 cases of the five
    books the picture settled none the words left open, and answered fewer (24 against
    30, none wrong): a line-end hyphen looks the same whether the book means it or not."""
    head, tail = _split_word(case)
    joined, hyphened = head + tail, f"{head}-{tail}"
    first, second = _pick(model, joined, hyphened), _pick(model, hyphened, joined)
    if (first is None or first != second) and image:
        first, second = (_pick(model, joined, hyphened, image, head, tail),
                         _pick(model, hyphened, joined, image, head, tail))
    if first is None or first != second:
        return None
    if first == hyphened:
        return "keep"
    yes_joined = _yes_no(model.ask(JOINED_PROMPT.format(word=joined), max_tokens=3))
    yes_hyphened = _yes_no(model.ask(HYPHENED_PROMPT.format(word=hyphened), max_tokens=3))
    return "join" if yes_joined and yes_hyphened is False else None


def _pick(model: LocalModel, a: str, b: str, image: str | None = None, head: str = "", tail: str = "") -> str | None:
    """The spelling the model picks ("The usual English spelling is **(B)**")."""
    if image:
        reply = model.ask(PAGE_CHOICE_PROMPT.format(a=a, b=b, head=head, tail=tail), [image], max_tokens=12)
    else:
        reply = model.ask(CHOICE_PROMPT.format(a=a, b=b), max_tokens=12)
    letter = re.search(r"(?<![A-Za-z])([AB])(?![A-Za-z])", reply)
    return (a if letter.group(1) == "A" else b) if letter else None


def break_image(pdf: Path, case: dict, path: Path) -> str | None:
    """A picture of the lines around a line-end hyphen: the line that ends with it,
    the one it goes on in, and one more line above and below. None when the break is
    not found on its page."""
    import pymupdf

    head, tail = _split_word(case)
    last = head.split("-")[-1].lower()
    with pymupdf.open(pdf) as doc:
        if not isinstance(case.get("page"), int) or not 0 <= case["page"] < len(doc):
            return None
        page = doc[case["page"]]
        words = page.get_text("words")
        for w in words:
            if not (w[4].endswith(("-", "\xad")) and w[4].rstrip("-\xad").lower().endswith(last)):
                continue
            nxt = [v for v in words if v[1] > w[1] + 0.5 * (w[3] - w[1]) and v[4].lower().startswith(tail.lower())]
            if not nxt:
                continue
            n = min(nxt, key=lambda v: (v[1], v[0]))
            h = w[3] - w[1]
            band = [v for v in words if v[1] > w[1] - 1.6 * h and v[3] < n[3] + 1.6 * h]
            clip = pymupdf.Rect(min(v[0] for v in band), w[1] - 1.5 * h, max(v[2] for v in band), n[3] + 1.5 * h)
            page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), clip=clip & page.rect).save(path)
            return str(path)
    return None


def _split_word(case: dict) -> tuple[str, str]:
    """The two halves as printed (case kept), from the context '…state-of-the-|art…'."""
    before, _, after = case["context"].strip("…").partition("|")
    head = re.search(r"\w+(?:['’]\w+)*(?:-\w+(?:['’]\w+)*)*-$", before)  # "state-of-the-"
    tail = re.match(r"\w+(?:['’]\w+)*", after)  # "prone" of "prone’"
    if head and tail:
        return head.group()[:-1], tail.group()
    a, _, b = case["key"].partition("-")
    return a, b


def _yes_no(reply: str) -> bool | None:
    word = re.match(r"\W*(yes|no)\b", reply.lower())
    return word.group(1) == "yes" if word else None


def heading_answer(model: LocalModel, case: dict, book: str) -> str:
    """Sentence case, plus the capitals of the words the model names as proper nouns.
    The model only names words; the script writes the heading."""
    reply = model.ask(HEADING_PROMPT.format(book=book, heading=case["key"]), max_tokens=40)
    names = {w.strip(" .*\"'`").lower() for w in reply.split(",")} - {"none", ""}
    words = re.split(r"(\s+)", case["key"])
    out = [w[:1].upper() + w[1:] if w.strip(PUNCT).lower() in names else w for w in words]
    text = "".join(out)
    first = next((i for i, ch in enumerate(text) if ch.isalpha()), 0)  # past an opening quote
    return text[:first] + text[first:first + 1].upper() + text[first + 1:]


def decide(cases: list[dict], overrides: dict, book: str, model: LocalModel,
           pdf: Path | None = None, scratch: Path | None = None) -> list[dict]:
    """Add to ``overrides`` (in place) the model's answers to the cases it does not
    settle yet. Returns one record per case asked, with ``answer`` None when the
    model was not sure (the case stays pending). With ``pdf``, a hyphen is asked with
    a picture of its lines on the page (written into ``scratch``)."""
    hyph = overrides.setdefault("hyphenation", {})
    heads = overrides.setdefault("heading_case", {})
    decided = {k.lower() for k in hyph}
    asked = []
    for c in cases:
        if c["type"] == "hyphen" and c["key"] not in decided:
            image = None
            if pdf is not None and scratch is not None:
                scratch.mkdir(parents=True, exist_ok=True)
                image = break_image(pdf, c, scratch / f"hyphen-{len(asked)}.png")
            ans = hyphen_answer(model, c, image)
            if ans:
                hyph[c["key"]] = ans
            asked.append({"type": "hyphen", "key": c["key"], "context": c["context"], "answer": ans})
        elif c["type"] == "heading_case" and c["key"] not in heads:
            heads[c["key"]] = ans = heading_answer(model, c, book)
            asked.append({"type": "heading_case", "key": c["key"], "answer": ans})
    return asked


# --- figures --------------------------------------------------------

def figure_images(doc: dict) -> list[dict]:
    """The figure images the script cropped from a page render (line art, turned
    tables), with their page (0-based, from the file name: ``images/p208-map.png``).
    Embedded pictures are copied whole, so they cannot be cut and are skipped."""
    out = []
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            for img in b.get("images", []) if b.get("t") == "fig" else []:
                m = re.match(r"images/p(\d+)-(?:map|turned)\d*\.png$", img["src"])
                if m:
                    out.append({"pno": int(m.group(1)), "src": img["src"], "caption": _caption_text(b)})
    return out


EDGES = ("top", "bottom", "left", "right")
CROP_STEP = 12.0  # points an edge moves out per request
CROP_ROUNDS = 3  # requests per edge at most


def inspect_figures(doc: dict, out_dir: Path, model: LocalModel,
                    only: set[str] | None = None) -> tuple[list[dict], int]:
    """Ask the model, image by image, whether the crop sliced part of the figure.
    Returns (findings, images checked); each finding names the edges cut."""
    findings, figures = [], [f for f in figure_images(doc) if only is None or f["src"] in only]
    for f in figures:
        reply = model.ask(FIGURE_PROMPT, [str(out_dir / f["src"])], max_tokens=30)
        edges = cut_edges(reply)
        if edges:
            findings.append({**f, "page": f["pno"] + 1, "model": " ".join(reply.split()), "edges": edges})
    return findings, len(figures)


def cut_edges(reply: str) -> list[str]:
    """The edges a 'cut: …' answer names; all four when it names none. [] if complete."""
    text = reply.lower().lstrip(" *\"'")
    if not text.startswith("cut"):
        return []
    named = [e for e in EDGES if re.search(rf"\b{e}\b", text)]
    return named or list(EDGES)


def image_sizes(doc: dict) -> dict[str, tuple[int, int]]:
    return {img["src"]: (img["w"], img["h"]) for sec in doc["sections"] for b in sec["blocks"]
            if b.get("t") == "fig" for img in b.get("images", [])}


def fix_crops(model: LocalModel, load_doc, rebuild, overrides: dict, save, out_dir: Path) -> dict:
    """Check every cropped figure; for each one the model finds cut, ask extract to
    move the cut edges out (``figure_crop`` in overrides.json), rebuild and look again.

    An edge only moves where the strip gained holds ink, so when a request changes
    nothing the model named the wrong edge or none was cut: the next request is for
    all four edges, and if that changes nothing either the alarm is dismissed.
    ``load_doc()`` reads document.json, ``rebuild()`` re-runs extract, ``save()``
    writes overrides.json. Returns the findings sorted for the report."""
    findings, n = inspect_figures(load_doc(), out_dir, model)
    crops = overrides.setdefault("figure_crop", {})
    widened: dict[str, dict] = {}
    dismissed: list[dict] = []
    tried_all: set[str] = set()
    for _ in range(CROP_ROUNDS + 1):
        before_doc = image_sizes(load_doc())
        before = {f["src"]: dict(crops.get(Path(f["src"]).name, {})) for f in findings}
        asks = []
        for f in findings:
            grow = crops.setdefault(Path(f["src"]).name, {})
            edges = [e for e in f["edges"] if grow.get(e, 0) < CROP_STEP * CROP_ROUNDS]
            for e in edges:
                grow[e] = grow.get(e, 0) + CROP_STEP
            if edges:
                asks.append(f)
        if not asks:
            break
        save()
        rebuild()
        after_doc = image_sizes(load_doc())
        again, changed = [], set()
        for f in asks:
            name = Path(f["src"]).name
            if after_doc.get(f["src"]) == before_doc.get(f["src"]):  # nothing gained
                if before[f["src"]]:
                    crops[name] = before[f["src"]]
                else:
                    crops.pop(name, None)
                if f["src"] in widened:
                    pass  # widened already, and nothing more beyond: done
                elif f["src"] in tried_all:
                    dismissed.append(f)
                else:
                    tried_all.add(f["src"])
                    again.append({**f, "edges": list(EDGES)})
            else:
                widened[f["src"]] = f
                changed.add(f["src"])
        recheck, _ = inspect_figures(load_doc(), out_dir, model, only=changed) if changed else ([], 0)
        findings = again + recheck
    for name in [k for k, v in crops.items() if not v]:
        del crops[name]
    if not crops:
        overrides.pop("figure_crop", None)
    save()
    still = {f["src"] for f in findings}
    return {"n": n, "widened": [f for src, f in widened.items() if src not in still],
            "findings": findings, "dismissed": dismissed}


def _caption_text(b: dict) -> str:
    return " ".join("".join(r["t"] for r in b.get("caption") or []).split())[:80]


def report(asked: list[dict], findings: list[dict] | None, n_figures: int, model_name: str,
           widened: list[dict] | None = None, dismissed: list[dict] | None = None) -> str:
    """assist.md: what the model decided (to spot-check) and the figures it flagged."""
    lines = ["# Local model", "", f"Model: `{model_name}`. It can be wrong: spot-check its answers;",
             "correct any of them in `overrides.json` (your entries are never overwritten).", ""]
    hyph = [a for a in asked if a["type"] == "hyphen"]
    if hyph:
        done = [a for a in hyph if a["answer"]]
        lines += [f"## Line-end hyphens: {len(done)} decided, {len(hyph) - len(done)} left pending", "",
                  "| key | answer | context |", "|---|---|---|"]
        lines += [f"| `{a['key']}` | {a['answer'] or 'pending'} | {a['context']} |" for a in hyph]
        lines.append("")
    heads = [a for a in asked if a["type"] == "heading_case"]
    if heads:
        lines += [f"## Small-caps headings: {len(heads)} capitalized", "", "| extracted | written as |", "|---|---|"]
        lines += [f"| {a['key']} | {a['answer']} |" for a in heads]
        lines.append("")
    if findings is not None:
        widened, dismissed = widened or [], dismissed or []
        lines += [f"## Figures: {n_figures} checked, {len(widened)} crop(s) widened, "
                  f"{len(findings)} still look cut", "",
                  "Only sliced edges are caught; a label left wholly outside the crop is not.", ""]
        for title, rows in (("Widened (see `figure_crop` in overrides.json)", widened),
                            ("Still look cut after widening", findings),
                            ("Dismissed: nothing beyond the edge the model named", dismissed)):
            if rows:
                lines += [f"### {title}", "", "| page | image | caption | model |", "|---|---|---|---|"]
                lines += [f"| {f['page']} | `{f['src']}` | {f['caption']} | {f['model'].replace('|', '/')} |"
                          for f in rows]
                lines.append("")
    return "\n".join(lines) + "\n"
