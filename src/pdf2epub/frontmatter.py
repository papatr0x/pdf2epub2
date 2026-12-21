"""Front matter: the pages before the body text (title page, copyright, dedication...).

`detect` (run by analyze) gives each such page a role, stored in params["front_matter"]
so it can be corrected by hand. `build_pages` (run by extract) turns the kept pages into
simple line-based layouts that preserve their relative type sizes; glyph logos (e.g. a
publisher's logo set in a symbol font) are captured as images, horizontal rules as <hr>.

Roles: blurb (publisher's description), title, copyright, dedication -> kept as front pages;
       halftitle, blank, contents  -> dropped (the EPUB has its own navigation).
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from pdf2epub import boundaries
from pdf2epub.model import copy_runs, plain
from pdf2epub.textline import Row, build_runs

KEEP = ("blurb", "title", "copyright", "dedication")
# the contents, and its short version some books set before it ("Brief Contents")
CONTENTS = re.compile(r"^((table of |brief |summary of )?contents( in brief| at a glance)?|contenidos?|índice( general)?"
                      r"|inhalt(sverzeichnis)?)$", re.I)
COPYRIGHT = re.compile(r"©|\bISBN\b|all rights reserved|todos los derechos", re.I)
# headings that open the book's own text before its contents page (one publisher puts the
# forewords and the preface first): those pages are extracted as body sections
OWN_TEXT = re.compile(r"^(forewords?|preface|acknowledge?ments?|introduction|prologue|about the authors?"
                      r"|prefacio|pr[óo]logo|agradecimientos|vorwort|einleitung)\b", re.I)
NAME_PARTICLES = {"de", "del", "la", "van", "von", "der", "den", "da", "di", "du", "le", "y", "e"}
BLANK = re.compile(r"^(this page )?(is )?intentionally (left )?blank\.?$", re.I)
FRONT_MAX_ROWS = 60      # a front page is short; a body page has many body-font rows
FRONT_SCAN = 20          # pages searched for the copyright and contents pages
TITLE_MAX_ROWS = 15
DEDICATION_MAX_ROWS = 8
NAME_SEP = " · "         # between the names of an author list
COLUMN_GAP_EM = 1.5      # a wider gap inside a line parts two columns
COLUMN_ROWS = 2          # lines that must part at the same place to make two columns


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _body_rows(rows: list[Row], body_size: float, body_font: str) -> int:
    return sum(1 for r in rows if r.horizontal and abs(r.size - body_size) <= 0.6 and r.font == body_font)


def detect(pages: list[tuple[int, list[Row]]], body_size: float, body_font: str,
           heading_min: float, cover: int | None, boilerplate: list[str] = ()) -> dict[str, str]:
    """Roles for the pages before the first page of running body text.

    ``boilerplate``: patterns of the publisher's repeated lines; a chapter opening
    that carries "© Example-Verlag London 2014" in its footer is no copyright page."""
    boiler = [re.compile(b) for b in boilerplate]
    _copyright = lambda rows: _copyright_page([r for r in rows if not any(b.match(r.text.strip()) for b in boiler)])  # noqa: E731
    # a copyright or contents page further on means the front matter reaches it, even past
    # a page of running text before it (e.g. the publisher's blurb before the half-title)
    reach = max((pno for pno, rows in pages[:FRONT_SCAN] if _copyright(rows) or _contents_head(rows, heading_min)),
                default=-1)
    front: list[tuple[int, list[Row]]] = []
    roles: dict[int, str] = {}
    own = False  # past a "Foreword"/"Preface" page: the book's own text has begun
    in_contents = False
    for pno, rows in pages:
        # a copyright page within the scanned pages, or the contents (and its next pages)
        in_contents = _contents_head(rows, heading_min) or (in_contents and _toc_like(rows))
        listing = in_contents or (pno <= reach and _copyright(rows))
        own = own or (pno < reach and _opens_own_text(rows, heading_min))
        if own and not listing and pno < reach and any(c.isalnum() for r in rows for c in r.text):
            continue  # extracted with the body (its pages carry no front role)
        if (_body_rows(rows, body_size, body_font) >= 15 or len(rows) > FRONT_MAX_ROWS) and not listing:
            if pno >= reach:
                break
            roles[pno] = "blurb"
        if pno != cover:
            front.append((pno, [r for r in rows if r.horizontal]))
    for pno, rows in front:
        text = " ".join(r.text.strip() for r in rows).strip()
        if pno in roles:
            continue
        if not text or BLANK.match(text) or not any(c.isalnum() for c in text):  # "•" alone
            roles[pno] = "blank"
        elif _copyright(rows):
            roles[pno] = "copyright"
        elif _contents_head(rows, heading_min) or (roles.get(pno - 1) == "contents" and _toc_like(rows)):
            roles[pno] = "contents"
    candidates = [(max(r.size for r in rows), pno) for pno, rows in front
                  if pno not in roles and len(rows) <= TITLE_MAX_ROWS
                  and any(r.size >= heading_min and len(r.text.split()) >= 1 and any(c.isalpha() for c in r.text)
                          for r in rows)]
    title_page = max(candidates)[1] if candidates else None
    if title_page is not None:
        roles[title_page] = "title"
        title_text = _norm(" ".join(r.text for r in dict(front)[title_page]))
        for pno, rows in front:
            if pno not in roles and len(rows) <= 3 and _norm(" ".join(r.text for r in rows)) in title_text:
                roles[pno] = "halftitle"
    for pno, rows in front:
        if pno not in roles and len(rows) <= DEDICATION_MAX_ROWS and all(r.size < heading_min for r in rows):
            roles[pno] = "dedication"
    return {str(p): roles[p] for p in sorted(roles)}


def _opens_own_text(rows: list[Row], heading_min: float) -> bool:
    """The page starts with a heading such as "Foreword" or "Preface"."""
    heads = [r for r in rows[:3] if r.size >= heading_min]
    return any(OWN_TEXT.match(r.text.strip()) for r in heads)


def _copyright_page(rows: list[Row]) -> bool:
    return bool(COPYRIGHT.search(" ".join(r.text for r in rows)))


def _contents_head(rows: list[Row], heading_min: float) -> bool:
    return any(r.size >= heading_min and CONTENTS.match(r.text.strip()) for r in rows)


def _toc_like(rows: list[Row]) -> bool:
    """Most lines end with a page number: a contents page continued without its heading."""
    text = [r for r in rows if r.horizontal and any(c.isalnum() for c in r.text)]
    return bool(text) and sum(bool(re.search(r"(\d+|\b[ivxlc]+)\s*$", r.text)) for r in text) >= 0.5 * len(text)


def title_from_page(rows: list[Row]) -> tuple[str, str]:
    """(main title, subtitle) from a title page: the two largest text sizes."""
    groups = _groups([r for r in rows if r.horizontal and any(c.isalpha() for c in r.text)], join_lines=True)
    sizes = sorted({g["size"] for g in groups}, reverse=True)
    pick = lambda s: " ".join(plain(g["runs"]).strip() for g in groups if g["size"] == s)  # noqa: E731
    return (pick(sizes[0]) if sizes else ""), (pick(sizes[1]) if len(sizes) > 1 else "")


def refine_title(current: str, rows: list[Row]) -> str:
    """Prefer the title page's capitalisation when it spells the same title."""
    main, sub = title_from_page(rows)
    for cand in (f"{main}: {sub}" if sub else "", main):
        if cand and _norm(cand) == _norm(current):
            return cand
    return current


# between names: "and", "&", a comma, or a dot/bullet (U+FFFD: a separator glyph the
# PDF's font gives no character for, as in "Carl First \ufffd Per Second")
AUTHOR_JOIN = re.compile(r",?\s+(?:and|&|y|und|et)\s+|,\s+|\s*[\ufffd•·∙]\s*")


NOT_A_NAME = re.compile(r"\b(edition|volume|vol\.|series|press|publishers?)\b", re.I)  # "Third Edition"


def split_names(line: str) -> list[str]:
    """The people a line names, or [] if it does not read as a list of names."""
    names = [n.strip() for n in AUTHOR_JOIN.split(" ".join(line.split())) if n.strip()]
    ok = not NOT_A_NAME.search(line) and all(1 < len(n.split()) <= 4 and not re.search(r"\d", n)
             and all(w[:1].isupper() for w in n.split() if w.lower() not in NAME_PARTICLES) for n in names)
    return names if names and ok else []


def refine_authors(current: str, rows: list[Row]) -> list[str]:
    """The title page's author line when it names the PDF's author among others
    ("Ann Author and Beth Writer" where the metadata kept only the first)."""
    for r in rows:
        names = split_names(r.text)
        if len(names) > 1 and _norm(current) in map(_norm, names):
            return names
    return [current]


def authors_from_page(rows: list[Row], title_size: float) -> list[str]:
    """The names set on a title page, in lines smaller than the title (no metadata to go by)."""
    names: list[str] = []
    for r in rows:
        if r.horizontal and r.size < title_size - 0.5:
            names += split_names(r.text)
    return names


def _wraps(line: Row, nxt: Row, right: float) -> bool:
    """The text only wrapped here: the next line's first word would not fit on this one."""
    word = nxt.text.split()[0] if nxt.text.split() else ""
    per_char = (nxt.x1 - nxt.x0) / max(len(nxt.text), 1)
    return line.x1 + per_char * (len(word) + 1) > right


def _groups(rows: list[Row], join_lines: bool, right: float | None = None) -> list[dict]:
    """Consecutive rows of the same size/font close together form one text group.

    With join_lines off (copyright pages) the lines keep their breaks, except where the
    next line's first word would not have fitted before the text's right edge (`right`)
    or the sentence plainly runs on ("may be reproduced, / stored in..."): there the
    paragraph only wraps. A long line closing a sentence before another starts a new
    group: a paragraph of its own, not a line break. The extra
    space the typesetter put between blocks splits them into groups that record it
    ("space", in ems), so short spacers and paragraph breaks both survive.
    """
    rows = sorted(rows, key=lambda r: (r.y0, r.x0))
    leads = sorted(b.y0 - a.y1 for a, b in zip(rows, rows[1:]) if 0 <= b.y0 - a.y1 < 0.8 * b.size)
    lead = leads[len(leads) // 2] if leads else 0.0
    groups: list[dict] = []
    for r in rows:
        size = round(r.size, 1)
        g = groups[-1] if groups else None
        gap = r.y0 - g["y1"] if g else 0.0
        spaced = not join_lines and gap > lead + 0.25 * size
        # judged on the whole printed line so far, wraps joined ("Title: ... / Ann Author & Beth Writer.")
        kind = boundaries.line_break(g["line"], r.text) if g and not join_lines else None
        if g and g["size"] == size and g["font"] == r.font and gap < 0.8 * size and not spaced \
                and kind != "paragraph":  # "...reserved by the Publisher. / The use of ...": a <p> each
            if join_lines or kind == "sentence" or (right is not None and _wraps(g["last"], r, right)):
                last = g["runs"][-1]
                last["t"] = last["t"].rstrip(" ") if last["t"].strip() else last["t"]
                if split_names(g["last"].text) and split_names(r.text):
                    g["runs"].append({"t": NAME_SEP, "s": ""})  # "... Per Second / Max C. Third ..."
                elif last["t"].rstrip().endswith("\xad"):  # a word split by a soft hyphen
                    last["t"] = last["t"].rstrip()[:-1]
                elif last["t"].rstrip().endswith("-"):  # "cultural-|historical" stays one word
                    last["t"] = last["t"].rstrip()
                else:
                    g["runs"].append({"t": " ", "s": ""})
                g["line"] += " " + r.text
            else:
                g["runs"].append({"t": "\n", "s": ""})
                g["line"] = r.text
            g["runs"].extend(copy_runs(r.runs))
            g["y1"], g["x1"], g["last"] = r.y1, max(g["x1"], r.x1), r
        else:
            groups.append({"size": size, "font": r.font, "runs": copy_runs(r.runs),
                           "y0": r.y0, "y1": r.y1, "x0": r.x0, "x1": r.x1, "last": r, "line": r.text,
                           "space": None if join_lines else round(max(gap - lead, 0) / size, 2)})
    return groups


def _symbols(runs: list[dict]) -> None:
    """Glyphs of a symbol font that carry no text (U+FFFD): one between two words (a name
    separator) becomes a middle dot, a "c" with a circle set over it is the copyright
    sign, any other goes."""
    text = "".join(r["t"] for r in runs)
    pos = 0
    for run in runs:
        out = []
        for k, ch in enumerate(run["t"]):
            at = pos + k
            if ch != "\ufffd":
                out.append(ch)
                continue
            before, after = text[:at].rstrip(), text[at + 1:].lstrip()
            if before.endswith("c") and not before[-2:-1].isalpha():
                out[-1:] = ["©"] if out else []  # the "c" may sit in the run before
                if not out:
                    _drop_last_c(runs, run)
                    out.append("©")
            elif before[-1:].isalnum() and after[:1].isalnum():
                out.append(NAME_SEP.strip())
                if run["t"].strip() == ch:
                    run["s"] = ""  # set as a raised glyph: the dot needs no style
        pos += len(run["t"])
        run["t"] = "".join(out)


def _drop_last_c(runs: list[dict], upto: dict) -> None:
    for run in reversed(runs[:runs.index(upto)]):
        if run["t"].rstrip():
            stripped = run["t"].rstrip()
            run["t"] = stripped[:-1] + run["t"][len(stripped):]
            return


def _split(r: Row, x: float) -> list[Row]:
    """The row's pieces left and right of x."""
    out = []
    for part in ([c for c in r.chars if (c.x0 + c.x1) / 2 < x], [c for c in r.chars if (c.x0 + c.x1) / 2 >= x]):
        while part and part[0].c.isspace():
            part.pop(0)
        while part and part[-1].c.isspace():
            part.pop()
        if part:
            piece = Row(part, r.dir)
            piece.runs = build_runs(part)
            out.append(piece)
    return out


def _parts_at(r: Row, x: float) -> bool:
    """The line has a column gap that ends at x."""
    chars = [c for c in r.chars if not c.c.isspace()]
    return any(b.x0 - a.x1 > COLUMN_GAP_EM * r.size and abs(b.x0 - x) <= 2 for a, b in zip(chars, chars[1:]))


def column_start(rows: list[Row]) -> float | None:
    """Where a second column starts, if several lines part at the same place (address
    blocks set side by side: "Carl First      Max C. Third")."""
    starts: dict[int, int] = {}
    for r in rows:
        chars = [c for c in r.chars if not c.c.isspace()]
        for a, b in zip(chars, chars[1:]):
            if b.x0 - a.x1 > COLUMN_GAP_EM * r.size:
                starts[round(b.x0)] = starts.get(round(b.x0), 0) + 1
    found = [x for x, n in starts.items() if n >= COLUMN_ROWS]
    return float(min(found)) if found else None


def _column_groups(rows: list[Row], join_lines: bool) -> list[tuple[float, dict]]:
    """Text groups with their sort keys. Where the page sets two columns, the left one
    is read before the right one, each in its own groups."""
    edge = max((r.x1 for r in rows), default=None)  # the text's right edge
    x = column_start(rows)
    if x is None:
        return [(g["y0"], g) for g in _groups(rows, join_lines, edge)]
    rows = sorted(rows, key=lambda r: r.y0)
    beside = [k for k, r in enumerate(rows) if _parts_at(r, x) or r.x0 >= x - 2]
    first = last = beside[0]
    for k in range(first + 1, len(rows)):  # the columns end where a line runs across them
        r = rows[k]
        if (r.x0 < x - 2 < r.x1 and not _parts_at(r, x)) or r.y0 - rows[k - 1].y1 > 2 * r.size:
            break
        last = k  # parted, or wholly in one column
    left, right = [], []
    for r in rows[first:last + 1]:
        for piece in _split(r, x - 2):
            (right if piece.x0 >= x - 2 else left).append(piece)
    out = [(g["y0"], g) for g in _groups(rows[:first], join_lines, edge)]
    top = rows[first].y0
    cols = [_groups(left, join_lines), _groups(right, join_lines)]
    if len(cols[0]) > 1 and cols[1] and cols[1][0]["space"] is not None:
        cols[1][0]["space"] = cols[0][1]["space"]  # the right column starts a block of its own
    k = 0
    for col in cols:
        for g in col:
            out.append((top + k * 1e-3, g))  # in reading order, where the columns stand
            k += 1
    after = _groups(rows[last + 1:], join_lines, edge)
    if after and after[0]["space"] is not None:  # the space below the columns, as set
        leads = sorted(b.y0 - a.y1 for a, b in zip(rows, rows[1:]) if 0 <= b.y0 - a.y1 < 0.8 * b.size)
        lead = leads[len(leads) // 2] if leads else 0.0
        bottom = max(r.y1 for r in rows[first:last + 1])
        after[0]["space"] = round(max(after[0]["y0"] - bottom - lead, 0) / after[0]["size"], 2)
    return out + [(g["y0"], g) for g in after]


def build_pages(doc: pymupdf.Document, rows_by_page: dict[int, list[Row]], roles: dict[str, str],
                body_size: float, dpi: int, img_dir: Path) -> list[dict]:
    """Layouts of the kept front pages, in page order."""
    out = []
    for key, role in sorted(roles.items(), key=lambda kv: int(kv[0])):
        if role not in KEEP:
            continue
        pno = int(key)
        page = doc[pno]
        rows = [r for r in rows_by_page.get(pno, []) if r.horizontal]
        text_fonts = {r.font for r in rows if any(c.isalpha() for c in r.text)}
        # glyph logos: rows without letters set in a font no text on the page uses
        logos = [r for r in rows if not any(c.isalpha() for c in r.text) and r.font not in text_fonts]
        text_rows = [r for r in rows if r not in logos]
        items: list[tuple[float, dict]] = []
        for key, g in _column_groups(text_rows, join_lines=role != "copyright"):
            _symbols(g["runs"])
            item = {"t": "text", "runs": g["runs"], "scale": round(min(max(g["size"] / body_size, 0.75), 2.4), 2)}
            if g["space"] is not None:
                item["space"] = g["space"]  # blank space above, as set in the PDF
            items.append((key, item))
        for k, r in enumerate(logos):
            box = pymupdf.Rect(r.x0, r.y0, r.x1, r.y1) + (-2, -2, 2, 2)
            below = [t.y0 for t in text_rows if t.y0 > r.y0 and t.x0 < r.x1 and t.x1 > r.x0]
            box.y1 = min([box.y1, *(y - 1 for y in below)])  # a glyph's box may reach into the next line
            pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=box)
            path = img_dir / f"front-{pno}-{k}.png"
            pix.save(path)
            items.append((r.y0, {"t": "img", "src": f"images/{path.name}", "w": pix.width, "h": pix.height,
                                 "width_em": round((box.width) / body_size, 1)}))
        for rect in _rules(page):
            items.append((rect.y0, {"t": "hr"}))
        items.sort(key=lambda t: t[0])
        out.append({"role": role, "page": pno, "items": [it for _, it in items]})
    return out


def _rules(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Thin horizontal bars spanning a good part of the text width."""
    width = page.rect.width
    return [d["rect"] for d in page.get_drawings()
            if d["rect"].height <= 4 and d["rect"].width >= 0.4 * width and d["rect"].width < 0.98 * width]
