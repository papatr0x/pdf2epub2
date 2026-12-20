"""Local model (MLX, Apple Silicon) for the judgement calls the script leaves open.

* ``decide``: answers the pending cases of ``review.json`` (line-end hyphens,
  capitals of small-caps headings) and writes them to ``overrides.json``. Cases
  already decided there are never touched, so hand decisions win.
* ``inspect``: shows the model each figure's image and lists the ones that look
  sliced at an edge in ``assist.md``. It only flags; it fixes nothing.

The model never writes book text: it picks between options the script built,
and every answer is checked before it is used.

Needs the optional dependency: ``uv sync --extra local``.
"""

from __future__ import annotations

import re
from pathlib import Path

DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
PUNCT = "()[],.;:!?‘’“”\"'"

# Two independent questions; a line-end hyphen is decided only when they agree
# (tested on 76 decided cases: 53 answered, all right; the rest stay for review).
JOINED_PROMPT = """Is "{word}" a normal English word, spelled as one word without a hyphen? \
It may be a name or a foreign word. Answer yes or no."""

HYPHENED_PROMPT = """Is "{word}" a normal English spelling, written with a hyphen? \
Answer yes or no."""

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

def hyphen_answer(model: LocalModel, case: dict) -> str | None:
    """'join', 'keep', or None when the two answers do not agree."""
    head, tail = _split_word(case)
    joined = _yes_no(model.ask(JOINED_PROMPT.format(word=head + tail), max_tokens=3))
    hyphened = _yes_no(model.ask(HYPHENED_PROMPT.format(word=f"{head}-{tail}"), max_tokens=3))
    if joined is not None and hyphened is not None and joined != hyphened:
        return "join" if joined else "keep"
    return None


def _split_word(case: dict) -> tuple[str, str]:
    """The two halves as printed (case kept), from the context '…state-of-the-|art…'."""
    before, _, after = case["context"].strip("…").partition("|")
    head = re.search(r"[\w’']+-$", before)
    tail = re.match(r"[\w’']+", after)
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
    return text[:1].upper() + text[1:]


def decide(cases: list[dict], overrides: dict, book: str, model: LocalModel) -> list[dict]:
    """Add to ``overrides`` (in place) the model's answers to the cases it does not
    settle yet. Returns one record per case asked, with ``answer`` None when the
    model was not sure (the case stays pending)."""
    hyph = overrides.setdefault("hyphenation", {})
    heads = overrides.setdefault("heading_case", {})
    decided = {k.lower() for k in hyph}
    asked = []
    for c in cases:
        if c["type"] == "hyphen" and c["key"] not in decided:
            ans = hyphen_answer(model, c)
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


def inspect_figures(doc: dict, out_dir: Path, model: LocalModel) -> tuple[list[dict], int]:
    """Ask the model, image by image, whether the crop sliced part of the figure.
    Returns (findings, images checked)."""
    findings, figures = [], figure_images(doc)
    for f in figures:
        reply = model.ask(FIGURE_PROMPT, [str(out_dir / f["src"])], max_tokens=30)
        if reply.lower().lstrip(" *\"'").startswith("cut"):
            findings.append({**f, "page": f["pno"] + 1, "model": " ".join(reply.split())})
    return findings, len(figures)


def _caption_text(b: dict) -> str:
    return " ".join("".join(r["t"] for r in b.get("caption") or []).split())[:80]


def report(asked: list[dict], findings: list[dict] | None, n_figures: int, model_name: str) -> str:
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
        lines += [f"## Figures: {n_figures} checked, {len(findings)} may be cut at an edge", "",
                  "Only sliced edges are caught; a label left wholly outside the crop is not.", ""]
        if findings:
            lines += ["| page | image | caption | model |", "|---|---|---|---|"]
            lines += [f"| {f['page']} | `{f['src']}` | {f['caption']} | {f['model'].replace('|', '/')} |"
                      for f in findings]
    return "\n".join(lines) + "\n"
