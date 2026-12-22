"""Paragraph boundaries the script is unsure of, and the decisions taken on them.

A paragraph that ends without closing punctuation, followed by one that starts in
lowercase, may be one paragraph the script split (a quotation running on to the
next page, a line taken for a new item) or two that only look joined (a run-in term
with no full stop, a formula between them). The script cannot tell; a look at the
page can. Each such boundary gets a key built from its text, so a decision outlives
code changes that move blocks around:

    "…to sophistication, robustness | to flexibility, all in the con…"

Most are settled by geometry (``by_measure``): a line that fills its measure was
wrapped by the typesetter, so the text goes on; a line set short ends where the
author ended it (a lead-in before a list, a line of a template, a formula). Measured
on the 23 prose cases of the five books, that is right on all of them, while the
local model, asked in words, agreed with itself on 13 and was right on 5: it reads
"Analyze X / for the purpose of Y" as one sentence, which it is, set line by line.
A boundary in between (line short by one to two line heights) or around math stays
open and is listed by validation. ``overrides.json`` ``boundaries`` ("join" or
"keep") wins over geometry.
"""

from __future__ import annotations

import re

from pdf2epub.model import add_run, plain

KEY_CHARS = 40  # of text on each side of the boundary, in its key
NOT_PROSE = ("biblio", "small", "eq", "signature")


LINE_WORDS = {"a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with", "by", "from", "at",
              "des", "de", "du", "la", "le", "et", "und", "der", "die", "das", "el", "los", "las", "y"}
PARA_LINE = 50  # characters: a line this long closing a sentence ends a paragraph, not a set line


def line_break(prev: str, nxt: str) -> str | None:
    """What a printed line break between two lines of text is: "sentence" when the
    text runs on (the next line starts in lowercase, or this one ends in a comma, a
    hyphen or a little word like "of"), "paragraph" when a long line closes a
    sentence and the next starts another, None when the line may well stand alone
    (an address line, a name, a field of a record)."""
    prev, nxt = " ".join(prev.split()), " ".join(nxt.split())
    if not prev or not nxt:
        return None
    if (nxt[0].islower() and not prev.endswith(":")) or prev[-1] in ",-‐" or prev.split()[-1] in LINE_WORDS:
        return "sentence"
    if len(prev) >= PARA_LINE and prev[-1] in ".!?" and nxt[0].isupper():
        return "paragraph"
    return None


def is_prose(b: dict) -> bool:
    """A paragraph of text: not a heading, an equation, or a line of math with no
    word in it ("(A1 − Ai) · (A1 − Ai) = 2 − 2A1 · Ai", set full width in book B)."""
    return b["t"] == "p" and b.get("cls") not in NOT_PROSE and bool(WORD.search(plain(b["runs"])))


def boundary_key(a: dict, b: dict) -> str:
    ta, tb = " ".join(plain(a["runs"]).split()), " ".join(plain(b["runs"]).split())
    return f"…{ta[-KEY_CHARS:]} | {tb[:KEY_CHARS]}…"


def suspicious(a: dict, b: dict) -> bool:
    """Two adjacent paragraphs that read as one: no closing mark, then lowercase."""
    if not (is_prose(a) and is_prose(b)) or b.get("bullet"):
        return False  # (an item of a bulleted list may well open in lower case: "the kinds are / • small ones")
    ta, tb = plain(a["runs"]).strip(), plain(b["runs"]).strip()
    return bool(ta and tb and ta[-1].isalnum() and tb[0].islower())


WORD = re.compile(r"[^\W\d_]{3,}")
FULL = 1.0  # a line short of its measure by less than this many line heights is full
SHORT = 2.0  # by more than this, it was set short on purpose


def wordy(text: str) -> bool:
    """Prose, not the pieces of a formula the PDF lays out as lines of their own."""
    return len(WORD.findall(text)) >= 3 and "\ufffd" not in text


def by_measure(a: dict, b: dict) -> str | None:
    """"join" when the last line of ``a`` fills its measure, "keep" when it was set
    clearly short, None when the geometry does not say (or is missing). The measure
    is the block's own widest line when it has several (a quotation indented on the
    right), else its column."""
    last = a.get("_last")
    if not last or b.get("bullet") or b.get("cls") == "item":
        return None if not last else "keep"
    _, _, y0, x1, y1 = last
    measure = a["_right"] if a.get("_lines", 1) >= 2 else a.get("_column", a["_right"])
    short = (measure - x1) / max(y1 - y0, 1)
    ta, tb = plain(a["runs"]).strip(), plain(b["runs"]).strip()
    if not (wordy(ta[-KEY_CHARS:]) and wordy(tb[:KEY_CHARS])):
        return None
    if short < FULL:
        return "join"
    if short > SHORT:
        return "keep"
    return None


def pairs(blocks: list[dict]) -> list[tuple[int, int]]:
    """Indexes of adjacent blocks, page markers between them skipped."""
    real = [i for i, b in enumerate(blocks) if b["t"] != "pb"]
    return list(zip(real, real[1:]))


def cases(doc: dict) -> list[dict]:
    """The suspicious boundaries, each with its key and where its two lines are."""
    out = []
    for sec in doc["sections"]:
        blocks = sec["blocks"]
        for i, j in pairs(blocks):
            a, b = blocks[i], blocks[j]
            if suspicious(a, b):
                out.append({"key": boundary_key(a, b), "above": a.get("_last"), "below": b.get("_first"),
                            "decided": b.get("_break")})
    return out


def cut_around_figures(doc: dict) -> list[str]:
    """Sentences cut where nothing joins them any more: a figure, or a line in small
    type (the name of a panel), stands between the halves, or a word is cut at its hyphen."""
    out = []
    for sec in doc["sections"]:
        real = [b for b in sec["blocks"] if b["t"] != "pb"]
        for i, b in enumerate(real):
            j = i - 1
            while j >= 0 and (real[j]["t"] == "fig" or real[j].get("cls") == "small"):
                j -= 1
            if j < 0 or b.get("bullet") or not (is_prose(real[j]) and is_prose(b)):
                continue
            a, nxt = plain(real[j]["runs"]).strip(), plain(b["runs"]).strip()
            hyphen = bool(re.search(r"[^\W\d_][-\u2010\u00ad]$", a))
            if nxt[:1].islower() and (hyphen or (j < i - 1 and (a[-1:].isalnum() or a[-1:] == ","))):
                out.append(boundary_key(real[j], b))
    return out


def apply(doc: dict, decisions: dict[str, str], book_page=None) -> int:
    """Settle each suspicious boundary: the decision in ``decisions`` (by key), else
    the geometry's. "join" makes one paragraph (a page marker between them goes
    inside, as for any paragraph running over a page); "keep" marks the second so
    that validation counts it as checked. Geometry joins only lines on the same or
    the next page of the book: ``book_page(pno)`` gives a page's number in the book
    (an excerpt holds pages far apart). Returns the number joined."""
    book_page = book_page or (lambda pno: pno)
    joined = 0
    for sec in doc["sections"]:
        blocks = sec["blocks"]
        i = 0
        while i < len(blocks):
            nxt = next((j for j in range(i + 1, len(blocks)) if blocks[j]["t"] != "pb"), None)
            a = blocks[i]
            if nxt is None or a["t"] == "pb" or not suspicious(a, blocks[nxt]):
                i += 1
                continue
            b = blocks[nxt]
            decision = decisions.get(boundary_key(a, b))
            if decision is None:
                decision = by_measure(a, b)
                if decision == "join" and not _next_page(a, b, book_page):
                    decision = None
            if decision == "join":
                add_run(a["runs"], " ", "")
                for pb in blocks[i + 1:nxt]:
                    a["runs"].append({"t": "", "s": "pb", "n": pb["n"]})
                a["runs"].extend(b["runs"])
                for k in ("_last", "_column"):
                    if b.get(k):
                        a[k] = b[k]
                a["_lines"] = a.get("_lines", 1) + b.get("_lines", 1)
                a["_right"] = max(a.get("_right", 0), b.get("_right", 0))
                del blocks[i + 1:nxt + 1]
                joined += 1
                continue  # the joined paragraph may run on into the next one
            if decision == "keep":
                b["_break"] = "keep"
            i += 1
    return joined


def _next_page(a: dict, b: dict, book_page) -> bool:
    if not (a.get("_last") and b.get("_first")):
        return False
    return 0 <= book_page(b["_first"][0]) - book_page(a["_last"][0]) <= 1
