"""Stage 3: write a reflowable EPUB 3 from ``document.json``.

Uses only the standard library (zipfile + templates). Includes nav.xhtml and a
toc.ncx for older readers; footnotes use ``epub:type="noteref"/"footnote"`` so
readers that support it show them as pop-ups.
"""

from __future__ import annotations

import re
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from pdf2epub.model import Run, plain

SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}

CSS = """\
@namespace epub "http://www.idpf.org/2007/ops";
body { margin: 0 4%; line-height: 1.45; }
h1 { text-align: center; font-weight: normal; margin: 2.5em 0 1.5em; font-size: 1.6em; line-height: 1.2; }
h1 .chapnum { font-size: inherit; }
h2 { text-align: center; font-weight: normal; font-size: 1em; margin: 1.8em 0 0.8em; }
p { margin: 0; text-indent: 1.2em; text-align: justify; }
h1 + p, h2 + p, p.noindent, figure + p { text-indent: 0; }
.sc { font-variant: small-caps; }
h2 .sc, h2 { font-variant: small-caps; letter-spacing: 0.04em; }
h2.sized, h3, h4 { font-variant: normal; letter-spacing: 0; text-align: left; font-weight: bold; }
h2.sized { font-size: 1.25em; margin: 1.6em 0 0.6em; }
h3 { font-size: 1.1em; margin: 1.3em 0 0.5em; }
h4 { font-size: 1em; font-weight: normal; font-style: italic; margin: 1em 0 0.4em; }
h3 + p, h4 + p { text-indent: 0; }
blockquote { margin: 0.8em 2em; font-size: 0.92em; }
blockquote p { text-indent: 0; text-align: left; }
p.spaced { margin-top: 1em; }
p.hang { text-indent: -4em; margin-left: 4em; margin-top: 0.3em; }
span.term { margin-right: 0.4em; }
p.small { font-size: 0.92em; text-indent: 0; text-align: left; margin-top: 0.3em; }
ul { margin: 0.4em 0; padding-left: 1.5em; list-style-type: disc; }
ul li { margin: 0.3em 0; text-align: left; }
p.runin { text-indent: -1.2em; padding-left: 1.2em; margin-top: 0.4em; }
p.item { text-indent: -1.1em; padding-left: 1.1em; text-align: left; margin: 0.3em 0; }
p.item.sub { margin-left: 1.6em; }
p.item-more { text-indent: 0; padding-left: 1.1em; text-align: left; margin: 0.3em 0; }
li p.item-more { padding-left: 0; margin: 0.3em 0 0; }
p.attrib { text-indent: 0; text-align: right; }
p.signature { text-indent: 0; text-align: right; margin: 1.2em 0; }
table.data { border-collapse: collapse; margin: 1em auto; border-top: 1px solid; border-bottom: 1px solid; }
table.data th { font-weight: normal; }
table.data td, table.data th { padding: 0.1em 0.6em; text-align: left; vertical-align: baseline; }
table.data .r { text-align: right; }
table.data tr.headend th { border-bottom: 1px solid; }
table.data tr.rule td { border-top: 1px solid; }
table.grid { width: 100%; table-layout: fixed; }
table.grid td, table.grid th { border: 1px solid; vertical-align: top; }
p.tcap { page-break-after: avoid; break-after: avoid; }
p.eq { text-indent: 0; text-align: center; margin: 0.8em 0; }
div.index p { text-indent: -1.5em; padding-left: 1.5em; margin: 0; text-align: left; font-size: 0.9em; }
div.index p.ix1 { padding-left: 2.5em; }
div.index p.ix2 { padding-left: 3.5em; }
div.index p.gap { margin-top: 0.9em; }
p.eq .eqno { float: right; margin-left: 1em; }
/* a numbered equation: the equation centred, its number at the right edge and level with
   the equation's middle (readers without flex keep the float above) */
p.eq.numbered { display: flex; align-items: center; }
p.eq.numbered::before { content: ""; flex: 1 1 0; }
p.eq.numbered > .eqbody, p.eq.numbered > img, p.eq.numbered > svg { order: 1; flex: 0 1 auto; min-width: 0; }
p.eq.numbered > .eqno { order: 2; flex: 1 1 0; float: none; text-align: right; margin-left: 0.5em; }
p.eq img { max-width: 100%; height: auto; vertical-align: middle; }
svg.eq { max-width: 100%; vertical-align: middle; }
div.box { border: 1px solid; padding: 0.4em 0.7em; margin: 1em 0; }
div.box p:first-child { text-indent: 0; }
p.biblio { font-size: 0.92em; text-indent: -1.5em; padding-left: 1.5em; text-align: left; margin-top: 0.25em; }
p.biblio.sub { text-indent: -0.75em; }
figure { margin: 1.2em 0; text-align: center; page-break-inside: avoid; break-inside: avoid; }
figure img { max-width: 100%; max-height: 90vh; height: auto; }
figcaption { font-size: 0.85em; margin-top: 0.4em; text-align: left; }
figure.listing { page-break-inside: auto; break-inside: auto; }
div.listing { border: 1px solid; padding: 0.4em 0.6em; text-align: left; font-size: 0.92em; }
div.listing p { margin: 0.15em 0; text-align: left; }
span.lno { display: inline-block; text-indent: 0; }
a.noteref { text-decoration: none; }
sup, sub { font-size: 0.7em; line-height: 0; }
em.ic { padding-right: 0.1em; }
section.footnotes { margin-top: 2em; font-size: 0.85em; }
aside.footnote p { text-indent: 0; margin: 0.4em 0; text-align: left; }
.titlepage { text-align: center; margin-top: 25%; }
.titlepage h1 { margin-bottom: 0.5em; }
.titlepage .author { font-size: 1.2em; }
body.cover { margin: 0; padding: 0; height: 100%; }
div.cover { margin: 0; padding: 0; height: 100%; text-align: center; }
div.cover svg { display: block; width: 100%; height: 100%; max-height: 75vh; }
nav#toc h1 { margin-top: 1.5em; }
nav#toc ol { list-style: none; padding-left: 0; margin: 0; }
nav#toc > ol > li { margin: 0.6em 0; }
nav#toc ol ol { padding-left: 1.5em; font-size: 0.9em; }
nav#toc ol ol li { margin: 0.2em 0; }
nav#toc a { text-decoration: none; }
nav#toc > ol > li.gap { margin-top: 1.4em; }
nav[epub|type~="landmarks"] { display: none; }
section.front { margin-top: 15%; }
section.front .fm { text-indent: 0; text-align: left; margin: 0 0 0.6em; line-height: 1.25; }
section.front h1.fm { margin: 0 0 0.4em; font-weight: inherit; }
section.front .fm.c { text-align: center; }
section.front hr { border: 0; border-top: 0.25em solid; margin: 1.2em 0 1.6em; }
section.front img { max-width: 100%; height: auto; }
"""

XHTML = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{lang}" lang="{lang}">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<link rel="stylesheet" type="text/css" href="../css/style.css"/>
</head>
<body{body_attr}>
{body}
</body>
</html>
"""


def toc_title(text: str) -> str:
    """'GUIDE TO FURTHER READING' -> 'Guide to Further Reading' (only for all-caps titles)."""
    if not text.isupper():
        return text
    words = text.lower().split()
    return " ".join(w if (k and w in SMALL_WORDS) else w[:1].upper() + w[1:] for k, w in enumerate(words))


MATH_VAR_END = re.compile(r"(?<![A-Za-z])[A-Za-z]$")  # a run ending in a one-letter variable
FN_SPACE = re.compile(r"(?<![A-Za-z])([A-Za-z]) \(")  # "f (x)": the gap TeX leaves before an argument


def page_id(label: str) -> str:
    return f"page-{label}"


def pagebreak_html(label: str) -> str:
    """Where printed page `label` starts (EPUB page navigation)."""
    n = escape(label)
    return f'<span epub:type="pagebreak" role="doc-pagebreak" id="{page_id(label)}" aria-label="{n}"></span>'


# page numbers in an index entry: "14–18", "9, 11–13", "ix", "188 – 189" (thin spaces
# around the dash); a list of them ends the entry or one of its run-in sub-entries
# ("characteristics of 25–27; concept of 24–27")
_PAGE = r"(?:\d+|[ivx]+)(?:[\u2009\u200a ]?[–-][\u2009\u200a ]?\d+)?"
# a list ends the entry, or a sub-entry: before ";" or before ", <words>" ("in learning
# activity 241, ways to promote 247")
LOCATORS = re.compile(rf"(?<=\s)({_PAGE}(?:,\s?{_PAGE})*)(?=\s*(?:;|$|,\s*(?![\divx])))")
LOCATORS_END = re.compile(rf"(?<=\s)({_PAGE}(?:,\s?{_PAGE})*)\s*$")
LOCATOR = re.compile(r"(\d+|[ivx]+)([\u2009\u200a ]?[–-][\u2009\u200a ]?\d+)?")


def link_locators(html: str, pages: dict[str, str], missing: list[str] | None = None) -> str:
    """Turn the page numbers of an index entry into links (a range links to its start)."""

    def link(t: re.Match) -> str:
        href = pages.get(t.group(1))
        if href is None:
            if missing is not None:
                missing.append(t.group(0))
            return t.group(0)
        return f'<a href="{href}">{t.group(0)}</a>'

    out, at = [], 0
    for m in LOCATORS.finditer(html):
        out.append(html[at:m.start(1)])
        out.append(LOCATOR.sub(link, m.group(1)))
        at = m.end(1)
    return "".join(out) + html[at:]


def index_terms(blocks: list[dict]) -> set[str]:
    """What each index entry names, without its page numbers ("powers of 2" for
    "powers of 2 16–18")."""
    terms = set()
    for b in blocks:
        if b["t"] == "ix":
            text = " ".join(plain(b["runs"]).split())
            m = LOCATORS_END.search(text)
            if m and text[:m.start(1)].strip():
                terms.add(text[:m.start(1)].strip())
    return terms


def index_entry_html(b: dict, sid: str, pages: dict[str, str], terms: set[str],
                     missing: list[str] | None = None) -> str:
    """An index entry with its page numbers linked. A heading such as "powers of 2" ends
    in a number that is not a page: it is known because other entries name the same
    term in full and then give their pages ("powers of 2 16–18")."""
    html = runs_html(b["runs"], sid)
    if " ".join(plain(b["runs"]).split()) in terms:
        return html
    return link_locators(html, pages, missing)


def page_targets(doc: dict, hrefs: dict[str, str]) -> dict[str, str]:
    """label -> "text/sNN.xhtml#page-label" for every page marker in reading order."""
    out: dict[str, str] = {}
    for sec in doc["sections"]:
        href = hrefs[sec["id"]]
        for b in sec["blocks"]:
            labels = [b["n"]] if b["t"] == "pb" else [r["n"] for r in b.get("runs", []) if r["s"] == "pb"]
            for lb in labels:
                out.setdefault(lb, f"{href}#{page_id(lb)}")
    return out


SVG_ROOT: list[Path] = []  # where build() reads formula SVGs from


def _dark(colour: str) -> bool:
    c = colour.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = (int(c[k:k + 2], 16) for k in (0, 2, 4))
    return max(r, g, b) - min(r, g, b) < 40 and max(r, g, b) < 110  # black or dark grey, not a colour


def inline_svg(src: str, alt: str, style: str, cls: str) -> str:
    """A formula's SVG set into the text: dark ink takes the text's colour, so it reads
    on light and dark backgrounds alike; ids are made unique to the formula."""
    svg = (SVG_ROOT[0] / src).read_text()
    svg = re.sub(r"\s*\n\s*", " ", svg[svg.index("<svg"):]).replace("> <", "><")  # no line breaks: text turns them into <br/>
    pre = re.sub(r"\W", "-", Path(src).stem)
    svg = re.sub(r'\s+xmlns:inkscape="[^"]*"|\s+inkscape:\w+="[^"]*"', "", svg)
    svg = re.sub(r'\bid="([^"]+)"', rf'id="{pre}-\1"', svg)
    svg = re.sub(r'(url\(#|href="#)([^)"]+)', rf"\g<1>{pre}-\2", svg)
    svg = re.sub(r'\b(fill|stroke)="(#[0-9a-fA-F]{3,6})"',
                 lambda m: f'{m.group(1)}="currentColor"' if _dark(m.group(2)) else m.group(0), svg)
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg, count=2)
    # ink with no colour of its own is drawn black by default: give it the text's colour too
    head = f'<svg class="{cls}" role="img" aria-label="{escape(alt)}" style="{style}" fill="currentColor"'
    svg = head + svg[len("<svg"):]
    return svg.replace(">", f"><title>{escape(alt)}</title>", 1).strip()


def _aspect(src: str) -> float:
    m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', (SVG_ROOT[0] / src).read_text()[:600])
    return float(m.group(1)) / float(m.group(2)) if m and float(m.group(2)) else 1.0


def runs_html(runs: list[Run], sec_id: str = "") -> str:
    out = []
    for k, r in enumerate(runs):
        t = r["t"]
        prev_t = runs[k - 1]["t"] if k else ""
        # math variables are short italic runs ("f", "f (m"), unlike italic titles or phrases
        if MATH_VAR_END.search(prev_t) and runs[k - 1]["s"] == "i" and len(prev_t.strip()) <= 3 \
                and t.startswith(" ("):
            t = "\u202f" + t[1:]  # keep "f (x)" on one line, with a narrow gap
        if r["s"] == "i" and len(t.strip()) <= 8:
            t = FN_SPACE.sub("\\1\u202f(", t)
        t = escape(t, quote=False)
        s = r["s"]
        nxt = runs[k + 1] if k + 1 < len(runs) else None
        if s == "i" and nxt is not None and ((nxt["s"] != "i" and MATH_VAR_END.search(r["t"])
                                              and len(r["t"].strip()) <= 3)
                                             or (nxt["s"][:3] in ("sup", "sub") and r["t"][-1:] in ")]}")):
            # an italic parenthesis leans into the exponent after it: "(n − 2)²"
            out.append(f'<em class="ic">{t}</em>')  # italic correction before upright text
            continue
        if s == "pb":
            out.append(pagebreak_html(r["n"]))
            continue
        if s == "math" and r["src"].endswith(".svg") and SVG_ROOT:
            w = round(r["h"] * _aspect(r["src"]), 2)
            out.append(inline_svg(r["src"], r["t"], f'height: {r["h"]}em; width: {w}em; vertical-align: {r["va"]}em', "math"))
            continue
        if s == "math":  # a formula the PDF's text scrambles, shown as set
            out.append(f'<img class="math" src="../{escape(r["src"])}" alt="{escape(r["t"])}" '
                       f'style="height: {r["h"]}em; vertical-align: {r["va"]}em"/>')
            continue
        if s == "ref":
            nid = escape(r.get("id", r["t"]))
            out.append(f'<sup><a class="noteref" epub:type="noteref" role="doc-noteref" '
                       f'id="ref-{sec_id}-{nid}" href="#note-{sec_id}-{nid}">{t}</a></sup>')
        elif s == "i":
            out.append(f"<em>{t}</em>")
        elif s == "b":
            out.append(f"<strong>{t}</strong>")
        elif s == "sc":
            out.append(f'<span class="sc">{t}</span>')
        elif s[:3] in ("sup", "sub"):  # "sub>sub": a script of a script
            tags = s.split(">")
            out.append("".join(f"<{x}>" for x in tags) + t + "".join(f"</{x}>" for x in reversed(tags)))
        else:
            out.append(t)
    return "".join(out)


FRONT_TYPES = {"blurb": "preamble", "title": "titlepage", "copyright": "copyright-page", "dedication": "dedication"}


def front_html(fp: dict) -> str:
    """A front page (title, copyright, dedication) keeping its relative type sizes."""
    parts: list[str] = []
    texts = [it for it in fp["items"] if it["t"] == "text"]
    top = max((it["scale"] for it in texts), default=0)
    for it in fp["items"]:
        if it["t"] == "hr":
            parts.append("<hr/>")
        elif it["t"] == "img":
            parts.append(f'<p class="fm"><img src="../{escape(it["src"])}" alt="" '
                         f'style="width: {it["width_em"]}em"/></p>')
        else:
            html = runs_html(it["runs"]).replace("\n", "<br/>")
            tag = "h1" if fp["role"] == "title" and it["scale"] == top else "p"
            style = f'font-size: {it["scale"]}em'
            if "space" in it:  # copyright blocks: keep the PDF's spacing between them
                style += f'; margin: {it["space"]}em 0 0'
            parts.append(f'<{tag} class="fm" style="{style}">{html}</{tag}>')
            if tag == "h1":
                top = -1  # only the first group of the largest size
    kind = FRONT_TYPES[fp["role"]]
    return f'<section class="front" epub:type="{kind}">\n' + "\n".join(parts) + "\n</section>"


def section_html(sec: dict, pages: dict[str, str] | None = None) -> str:
    sid = sec["id"]
    parts: list[str] = []
    in_quote = False
    fig_ids: set[str] = set()
    box = None
    in_index = False
    terms = index_terms(sec["blocks"])
    in_list = False
    for b in sec["blocks"]:
        if b["t"] == "pb":  # a page starts here: mark it inside whatever is open
            if in_list:  # inside the last list item: a list holds only items
                parts[-1] = parts[-1][:-len("</li>")] + pagebreak_html(b["n"]) + "</li>"
            else:
                parts.append(pagebreak_html(b["n"]))
            continue
        is_bullet = b["t"] == "p" and bool(b.get("bullet"))
        if in_list and (not is_bullet or b.get("box") != box):
            parts.append("</ul>")
            in_list = False
        if in_index != (b["t"] == "ix"):  # index entries, one column: paginated readers balance CSS columns over the whole index, not per page
            parts.append('<div class="index">' if not in_index else "</div>")
            in_index = not in_index
        is_quote = b["t"] == "p" and b.get("cls") in ("quote", "attrib")
        if in_quote and (not is_quote or b.get("box") != box):
            parts.append("</blockquote>")
            in_quote = False
        if b.get("box") != box:
            if box:
                parts.append("</div>")
            box = b.get("box")
            if box:
                parts.append('<div class="box">')
        if is_quote and not in_quote:
            parts.append("<blockquote>")
        in_quote = is_quote
        if b["t"] == "h1":
            label = f'<span class="chapnum">{escape(b["label"])}.</span> ' if b.get("label") else ""
            runs = b["runs"]
            cut = next((k for k, r in enumerate(runs) if r["t"] == "\n"), None) if b.get("kicker") else None
            if cut is not None:  # the label line above the title, smaller, as set
                title = (f'<span class="kicker" style="font-size: {b["kicker"]}em">{runs_html(runs[:cut], sid)}</span>'
                         f'<br/>{runs_html(runs[cut + 1:], sid)}')
            else:
                title = runs_html(runs, sid)
            parts.append(f'<h1 id="{sid}">{label}{title}</h1>')
        elif b["t"] in ("h2", "h3", "h4"):
            hid = f' id="{b["id"]}"' if b.get("id") else ""
            cls = ' class="sized"' if b.get("style") == "sized" else ""
            parts.append(f'<{b["t"]}{hid}{cls}>{runs_html(b["runs"], sid)}</{b["t"]}>')
        elif is_bullet:
            if not in_list:
                parts.append("<ul>")
                in_list = True
            body = runs_html(b["runs"], sid).replace("\n", "<br/>")
            if b.get("cls") == "item-more" and parts[-1].endswith("</li>"):  # another paragraph of the item
                parts[-1] = parts[-1][:-len("</li>")] + f'<p class="item-more">{body}</p></li>'
            else:
                parts.append(f"<li>{body}</li>")
        elif b["t"] == "p":
            classes = [c for c in (b.get("cls"), "sub" if b.get("sub") else "", "spaced" if b.get("space") is True else "") if c and c != "quote"]
            if b.get("set_lines"):  # lines that end where the book ends them
                classes.append("set-lines")
            attr = f' class="{" ".join(classes)}"' if classes else ""
            tag = f'<span class="eqno">{escape(b["tag"])}</span>' if b.get("tag") else ""
            term = f'<span class="term">{runs_html(b["term"], sid)}</span> ' if b.get("term") else ""
            inner = f"{term}{runs_html(b['runs'], sid)}"
            if tag and b.get("cls") == "eq":
                attr = attr.replace('class="eq', 'class="eq numbered')
                inner = f'<span class="eqbody">{inner}</span>'
            parts.append(f"<p{attr}>{tag}{inner}</p>".replace("\n", "<br/>"))
        elif b["t"] == "table":
            if b.get("caption"):  # a side caption, set before the table as captions above it are
                parts.append(f'<p class="small tcap">{runs_html(b["caption"], sid)}</p>')
            parts.append(table_html(b, sid))
        elif b["t"] == "ix":
            cls = f'ix{b["level"]}' + (" gap" if b.get("gap") else "")
            # links go from the text file to the page's own file
            html = index_entry_html(b, sid, {k: "../" + v for k, v in (pages or {}).items()}, terms)
            parts.append(f'<p class="{cls}">{html}</p>')
        elif b["t"] == "eq":
            im = b["img"]
            tag = f'<span class="eqno">{escape(b["tag"])}</span>' if b.get("tag") else ""
            if im["src"].endswith(".svg") and SVG_ROOT:
                h = round(im["width_em"] / _aspect(im["src"]), 2)
                style = f'width: {im["width_em"]}em; height: {h}em'
                parts.append(f'<p class="eq{" numbered" if tag else ""}">{tag}'
                             f'{inline_svg(im["src"], b["alt"], style, "eq")}</p>')
                continue
            parts.append(f'<p class="eq{" numbered" if tag else ""}">{tag}<img src="../{escape(im["src"])}" alt="{escape(b["alt"])}" '
                         f'style="width: {im["width_em"]}em"/></p>')
        elif b["t"] == "fig":
            alt = escape(plain(b["caption"]) or "Figure")
            imgs = "".join(
                # text kept as a drawing of itself: set in the page like a formula, in the text's colour
                inline_svg(im["src"], plain(b["caption"]) or "Figure",
                           f'width: {im["width_em"]}em; height: {round(im["width_em"] / _aspect(im["src"]), 2)}em', "eq")
                if im["src"].endswith(".svg") and SVG_ROOT and im.get("width_em")
                else f'<img src="../{escape(im["src"])}" alt="{alt}"/>' for im in b["images"])
            cls = ""
            if b.get("lines"):  # an algorithm's numbered lines: each hangs under its own start
                room = max(len(line["n"]) for line in b["lines"]) * 0.55 + 0.6
                imgs = '<div class="listing">' + "".join(
                    f'<p style="padding-left: {round(room + line["indent"] + 1, 2)}em; '
                    f'text-indent: -{round(room + line["indent"] + 1, 2)}em">'
                    f'<span class="lno" style="width: {round(room + line["indent"], 2)}em">{escape(line["n"])}</span>'
                    f'{runs_html(line["runs"], sid)}</p>' for line in b["lines"]) + "</div>"
                cls = ' class="listing"'
            cap = f"<figcaption>{runs_html(b['caption'], sid)}</figcaption>" if b["caption"] else ""
            fid = ""
            if b.get("number"):
                fid = f"fig-{sid}-{b['number']}"
                while fid in fig_ids:  # continued figures ("(cont.)") share a number
                    fid += "-cont"
                fig_ids.add(fid)
                fid = f' id="{fid}"'
            parts.append(f"<figure{fid}{cls}>{imgs}{cap}</figure>")
    if in_list:
        parts.append("</ul>")
    if in_quote:
        parts.append("</blockquote>")
    if box:
        parts.append("</div>")
    if in_index:
        parts.append("</div>")
    if sec["notes"]:
        parts.append('<section class="footnotes" epub:type="footnotes" role="doc-endnotes">')
        for n in sec["notes"]:
            nid = f"{sid}-{escape(n.get('id', n['n']))}"
            back = escape(n["n"]) if n.get("orphan") else f'<a href="#ref-{nid}">{escape(n["n"])}</a>'
            parts.append(
                f'<aside class="footnote" epub:type="footnote" role="doc-footnote" id="note-{nid}">'
                f'<p>{back} {runs_html(n["runs"], sid)}</p></aside>'
            )
        parts.append("</section>")
    return '<section epub:type="chapter" role="doc-chapter">\n' + "\n".join(parts) + "\n</section>"


def _assign_ids(doc: dict) -> None:
    """Give h2 and notes unique ids; pair the k-th ref numbered n with the k-th note
    numbered n (numbers can repeat), and unlink refs without a note."""
    for sec in doc["sections"]:
        free: dict[str, list[dict]] = {}
        used: Counter = Counter()
        for note in sec["notes"]:
            used[note["n"]] += 1
            note["id"] = note["n"] if used[note["n"]] == 1 else f"{note['n']}-{used[note['n']]}"
            note["orphan"] = True
            free.setdefault(note["n"], []).append(note)
        h2 = 0
        for b in sec["blocks"]:
            if b["t"] == "h2":
                h2 += 1
                b["id"] = f"{sec['id']}-h{h2}"
            for r in b.get("runs", []) + b.get("caption", []):
                if r["s"] != "ref":
                    continue
                if free.get(r["t"]):
                    note = free[r["t"]].pop(0)
                    note["orphan"] = False
                    r["id"] = note["id"]
                else:
                    r["s"] = "sup"  # no note to point to


def build(doc: dict, out_dir: Path, epub_path: Path) -> Path:
    _assign_ids(doc)
    SVG_ROOT[:] = [out_dir]
    meta = doc["metadata"]
    lang = meta.get("language", "en")
    title = meta["title"]
    book_id = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, title + '|' + meta.get('author', ''))}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    files: dict[str, str | bytes] = {"OEBPS/css/style.css": CSS}
    spine: list[tuple[str, str]] = []  # (id, href)
    toc: list[tuple[str, str, list[tuple[str, str]]]] = []

    cover = doc.get("cover")
    if cover:
        files["OEBPS/text/cover.xhtml"] = _cover_page(cover, lang, title)
        spine.append(("cover", "text/cover.xhtml"))
    front = doc.get("front", [])
    title_fp = next((fp for fp in front if fp["role"] == "title"), None)
    if title_fp:
        title_body = front_html(title_fp)
    else:
        title_body = (f'<div class="titlepage"><h1>{escape(title)}</h1>'
                      f'<p class="author">{escape(meta.get("author", ""))}</p></div>')
    sections = doc["sections"]
    hrefs = {sec["id"]: f"text/{sec['id']}.xhtml" for sec in sections}
    if sections and not any(b["t"] == "h1" for b in sections[0]["blocks"]):
        hrefs[sections[0]["id"]] = "text/title.xhtml"
    pages = page_targets(doc, hrefs)
    if sections and not any(b["t"] == "h1" for b in sections[0]["blocks"]):
        title_body += "\n" + section_html(sections[0], pages)  # front matter (e.g. a map) goes after the title
        sections = sections[1:]
    files["OEBPS/text/title.xhtml"] = XHTML.format(lang=lang, title=escape(title), body_attr="", body=title_body)
    spine.append(("title", "text/title.xhtml"))
    for k, fp in enumerate(fp for fp in front if fp is not title_fp):
        href = f"text/front{k + 1}.xhtml"
        files[f"OEBPS/{href}"] = XHTML.format(lang=lang, title=escape(title), body_attr=' epub:type="frontmatter"',
                                              body=front_html(fp))
        spine.append((f"fm{k + 1}", href))

    for sec in sections:
        href = f"text/{sec['id']}.xhtml"
        name = (sec["title"] if sec.get("label") else toc_title(sec["title"])) or "Untitled"
        label = f"{sec['label']}. {name}" if sec.get("label") else name
        files[f"OEBPS/{href}"] = XHTML.format(lang=lang, title=escape(label), body_attr=' epub:type="bodymatter"',
                                              body=section_html(sec, pages))
        spine.append((sec["id"], href))
        subs = [(f"{href}#{b['id']}", plain(b["runs"]).strip()) for b in sec["blocks"] if b["t"] == "h2"]
        toc.append((f"{href}#{sec['id']}", label, subs))

    images = sorted({im["src"] for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig" for im in b["images"]}
                    | {b["img"]["src"] for s in doc["sections"] for b in s["blocks"] if b["t"] == "eq"}
                    | set(_math_srcs(doc["sections"])))
    images = [src for src in images if not src.endswith(".svg")]  # formulas are set into the text
    cover_src = cover["src"] if cover else None
    if cover_src:
        images.append(cover_src)
    images += [it["src"] for fp in front for it in fp["items"] if it["t"] == "img"]

    files["OEBPS/nav.xhtml"] = _nav(toc, lang, title, has_cover=bool(cover), pages=pages)
    files["OEBPS/toc.ncx"] = _ncx(toc, book_id, title)
    with_svg = {href for _, href in spine if "<svg" in str(files.get(f"OEBPS/{href}", ""))}
    files["OEBPS/content.opf"] = _opf(meta, book_id, modified, spine, images, cover_src, with_svg)
    files["META-INF/container.xml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>\n"
    )

    epub_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(epub_path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
        for src in images:
            z.write(out_dir / src, f"OEBPS/{src}", compress_type=zipfile.ZIP_STORED)
    return epub_path


def _cover_page(cover: dict, lang: str, title: str) -> str:
    """Full-page cover; the SVG wrapper keeps the aspect ratio on every screen size. Its height is
    that of the page, not of the window: a reader's margins make the page shorter, and what stuck
    out below was cut (book F: the authors' names)."""
    w, h = cover["w"], cover["h"]
    body = (
        '<div class="cover">'
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
        f'width="100%" height="100%" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet">'
        f'<title>{escape(title)}</title>'
        f'<image width="{w}" height="{h}" xlink:href="../{escape(cover["src"])}"/></svg></div>'
    )
    return XHTML.format(lang=lang, title=escape(title), body_attr=' class="cover" epub:type="cover"', body=body)


def _media_type(path: str) -> str:
    return "image/jpeg" if path.endswith((".jpg", ".jpeg")) else "image/png"


def _opf(meta: dict, book_id: str, modified: str, spine: list[tuple[str, str]],
         images: list[str], cover: str | None, with_svg: set[str] = frozenset()) -> str:
    items = ['<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
             '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
             '<item id="css" href="css/style.css" media-type="text/css"/>']
    items += [f'<item id="x-{sid}" href="{href}" media-type="application/xhtml+xml"'
              f'{" properties=\"svg\"" if sid == "cover" or href in with_svg else ""}/>' for sid, href in spine]
    for k, src in enumerate(images):
        props = ' properties="cover-image"' if src == cover else ""
        iid = "cover-img" if src == cover else f"img{k:03d}"
        items.append(f'<item id="{iid}" href="{escape(src)}" media-type="{_media_type(src)}"{props}/>')
    refs = []
    last_front = max(k for k, (sid, _) in enumerate(spine) if sid == "title" or sid.startswith("fm"))
    for k, (sid, _) in enumerate(spine):
        refs.append(f'<itemref idref="x-{sid}"/>')
        if k == last_front:
            refs.append('<itemref idref="nav"/>')  # visible table of contents after the front matter
    itemrefs = "\n".join(refs)
    cover_meta = '<meta name="cover" content="cover-img"/>' if cover else ""
    first_text = next((href for sid, href in spine if sid not in ("cover", "title") and not sid.startswith("fm")),
                      "nav.xhtml")
    guide = ['<reference type="toc" title="Contents" href="nav.xhtml"/>',
             f'<reference type="text" title="Start" href="{first_text}"/>']
    if cover:
        guide.insert(0, '<reference type="cover" title="Cover" href="text/cover.xhtml"/>')
    creators = "\n".join(f"<dc:creator>{escape(a)}</dc:creator>"
                         for a in meta.get("authors") or [meta.get("author", "")])  # one per person
    return f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="{meta.get('language', 'en')}">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="bookid">{book_id}</dc:identifier>
<dc:title>{escape(meta['title'])}</dc:title>
{creators}
<dc:language>{meta.get('language', 'en')}</dc:language>
<meta property="dcterms:modified">{modified}</meta>
{cover_meta}
</metadata>
<manifest>
{chr(10).join(items)}
</manifest>
<spine toc="ncx">
{itemrefs}
</spine>
<guide>
{chr(10).join(guide)}
</guide>
</package>
"""


def _nav(toc: list, lang: str, title: str, has_cover: bool, pages: dict[str, str] | None = None) -> str:
    lis = []
    prev_numbered = None
    for href, label, subs in toc:
        sub = ""
        if subs:
            sub = "<ol>" + "".join(f'<li><a href="{h}">{escape(t)}</a></li>' for h, t in subs) + "</ol>"
        numbered = bool(re.match(r"\d+\. ", label))
        gap = ' class="gap"' if prev_numbered is not None and numbered != prev_numbered else ""
        prev_numbered = numbered
        lis.append(f'<li{gap}><a href="{href}">{escape(label)}</a>{sub}</li>')
    body = (f'<nav epub:type="toc" role="doc-toc" id="toc"><h1>Contents</h1><ol>{"".join(lis)}</ol></nav>\n'
            f'<nav epub:type="landmarks" hidden=""><h2>Landmarks</h2><ol>'
            + ('<li><a epub:type="cover" href="text/cover.xhtml">Cover</a></li>' if has_cover else "")
            + '<li><a epub:type="titlepage" href="text/title.xhtml">Title Page</a></li>'
            '<li><a epub:type="toc" href="nav.xhtml#toc">Contents</a></li>'
            f'<li><a epub:type="bodymatter" href="{toc[0][0] if toc else "text/title.xhtml"}">Start</a></li>'
            "</ol></nav>")
    if pages:  # printed page numbers, for "go to page" and citations
        body += ('\n<nav epub:type="page-list" role="doc-pagelist" hidden=""><h2>Pages</h2><ol>'
                 + "".join(f'<li><a href="{escape(h)}">{escape(lb)}</a></li>' for lb, h in pages.items())
                 + "</ol></nav>")
    return XHTML.format(lang=lang, title=escape(title), body_attr="", body=body).replace("../css/", "css/")


def _ncx(toc: list, book_id: str, title: str) -> str:
    points, order = [], 0
    for href, label, subs in toc:
        order += 1
        inner = []
        for h, t in subs:
            order += 1
            inner.append(f'<navPoint id="np{order}" playOrder="{order}"><navLabel><text>{escape(t)}</text>'
                         f'</navLabel><content src="{h}"/></navPoint>')
        points.append(f'<navPoint id="np{order - len(subs)}" playOrder="{order - len(subs)}"><navLabel><text>'
                      f'{escape(label)}</text></navLabel><content src="{href}"/>{"".join(inner)}</navPoint>')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
<head><meta name="dtb:uid" content="{book_id}"/></head>
<docTitle><text>{escape(title)}</text></docTitle>
<navMap>{"".join(points)}</navMap>
</ncx>
"""


def table_html(b: dict, sid: str) -> str:
    rows = b["rows"]
    last_head = max((k for k, r in enumerate(rows) if r.get("head")), default=-1)
    out = ['<table class="data grid">' if b.get("grid") else '<table class="data">']
    if b.get("widths"):  # as printed: left to itself a reader may squeeze one column
        out.append("<colgroup>" + "".join(f'<col style="width: {w}%"/>' for w in b["widths"]) + "</colgroup>")
    for k, r in enumerate(rows):
        tag = "th" if r.get("head") else "td"
        cls = "headend" if k == last_head else ("rule" if r.get("rule") else "")
        span = r.get("span") or [1] * len(r["cells"])
        cells = "\n".join(f'<{tag}{f" colspan=\"{n}\"" if n > 1 else ""}{" class=\"r\"" if a == "r" and n == 1 else ""}>'
                           f'{runs_html(c, sid).replace(chr(10), "<br/>")}</{tag}>'
                           for c, a, n in zip(r["cells"], b["align"], span) if n)  # 0: under a cell spanning it
        out.append(f'<tr{f" class=\"{cls}\"" if cls else ""}>\n{cells}\n</tr>')
    out.append("</table>")
    return "\n".join(out)


def _math_srcs(node: object):
    """Images of inline formulas, wherever their runs sit (paragraphs, tables, notes)."""
    if isinstance(node, dict):
        if node.get("s") == "math":
            yield node["src"]
        for v in node.values():
            yield from _math_srcs(v)
    elif isinstance(node, list):
        for v in node:
            yield from _math_srcs(v)


def epub_text(epub_path: Path) -> str:
    """Plain text of all XHTML documents (used by validation)."""
    with zipfile.ZipFile(epub_path) as z:
        html = " ".join(z.read(n).decode() for n in z.namelist() if n.startswith("OEBPS/text/"))
    # equation images carry their text; a figure's alt only repeats its caption
    html = re.sub(r'<p class="eq"><img [^>]*alt="([^"]*)"[^>]*>', r" \1 ", html)
    html = re.sub(r'<img class="math" [^>]*alt="([^"]*)"[^>]*>', r" \1 ", html)
    html = re.sub(r'<svg class="(?:math|eq)"[^>]*aria-label="([^"]*)".*?</svg>', r" \1 ", html, flags=re.S)
    html = re.sub(r"</?(em|strong|span|sup|sub|a)\b[^>]*>", "", html)  # inline tags never split words
    return re.sub(r"<[^>]+>", " ", html)
