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
h1 .chapnum { display: block; font-size: 1.8em; margin-bottom: 0.3em; }
h2 { text-align: center; font-weight: normal; font-size: 1em; margin: 1.8em 0 0.8em; }
p { margin: 0; text-indent: 1.2em; text-align: justify; }
h1 + p, h2 + p, p.noindent, figure + p { text-indent: 0; }
.sc { font-variant: small-caps; }
h2 .sc, h2 { font-variant: small-caps; letter-spacing: 0.04em; }
blockquote { margin: 0.8em 2em; font-size: 0.92em; }
blockquote p { text-indent: 0; text-align: left; }
p.small { font-size: 0.92em; text-indent: 0; text-align: left; margin-top: 0.3em; }
p.biblio { font-size: 0.92em; text-indent: -1.5em; padding-left: 1.5em; text-align: left; margin-top: 0.25em; }
figure { margin: 1.2em 0; text-align: center; page-break-inside: avoid; break-inside: avoid; }
figure img { max-width: 100%; max-height: 90vh; height: auto; }
figcaption { font-size: 0.85em; margin-top: 0.4em; text-align: left; }
a.noteref { text-decoration: none; }
sup { font-size: 0.7em; line-height: 0; }
section.footnotes { margin-top: 2em; border-top: 1px solid #888; padding-top: 0.5em; font-size: 0.85em; }
aside.footnote p { text-indent: 0; margin: 0.4em 0; text-align: left; }
.titlepage { text-align: center; margin-top: 25%; }
.titlepage h1 { margin-bottom: 0.5em; }
.titlepage .author { font-size: 1.2em; }
body.cover { margin: 0; padding: 0; }
div.cover { margin: 0; padding: 0; height: 100vh; text-align: center; }
div.cover svg { width: 100%; height: 100%; }
nav#toc h1 { margin-top: 1.5em; }
nav#toc ol { list-style: none; padding-left: 0; margin: 0; }
nav#toc > ol > li { margin: 0.6em 0; }
nav#toc ol ol { padding-left: 1.5em; font-size: 0.9em; }
nav#toc ol ol li { margin: 0.2em 0; }
nav#toc a { text-decoration: none; }
nav[epub|type~="landmarks"] { display: none; }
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


def runs_html(runs: list[Run], sec_id: str = "") -> str:
    out = []
    for r in runs:
        t = escape(r["t"], quote=False)
        s = r["s"]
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
        elif s == "sup":
            out.append(f"<sup>{t}</sup>")
        else:
            out.append(t)
    return "".join(out)


def section_html(sec: dict) -> str:
    sid = sec["id"]
    parts: list[str] = []
    in_quote = False
    fig_ids: set[str] = set()
    for b in sec["blocks"]:
        is_quote = b["t"] == "p" and b.get("cls") == "quote"
        if in_quote and not is_quote:
            parts.append("</blockquote>")
        if is_quote and not in_quote:
            parts.append("<blockquote>")
        in_quote = is_quote
        if b["t"] == "h1":
            label = f'<span class="chapnum">{escape(b["label"])}</span> ' if b.get("label") else ""
            parts.append(f'<h1 id="{sid}">{label}{runs_html(b["runs"], sid)}</h1>')
        elif b["t"] == "h2":
            parts.append(f'<h2 id="{b["id"]}">{runs_html(b["runs"], sid)}</h2>')
        elif b["t"] == "p":
            cls = b.get("cls")
            attr = f' class="{cls}"' if cls and cls != "quote" else ""
            parts.append(f"<p{attr}>{runs_html(b['runs'], sid)}</p>")
        elif b["t"] == "fig":
            alt = escape(plain(b["caption"]) or "Figure")
            imgs = "".join(f'<img src="../{escape(im["src"])}" alt="{alt}"/>' for im in b["images"])
            cap = f"<figcaption>{runs_html(b['caption'], sid)}</figcaption>" if b["caption"] else ""
            fid = ""
            if b.get("number"):
                fid = f"fig-{sid}-{b['number']}"
                while fid in fig_ids:  # continued figures ("(cont.)") share a number
                    fid += "-cont"
                fig_ids.add(fid)
                fid = f' id="{fid}"'
            parts.append(f"<figure{fid}>{imgs}{cap}</figure>")
    if in_quote:
        parts.append("</blockquote>")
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
    title_body = (f'<div class="titlepage"><h1>{escape(title)}</h1>'
                  f'<p class="author">{escape(meta.get("author", ""))}</p></div>')
    sections = doc["sections"]
    if sections and not any(b["t"] == "h1" for b in sections[0]["blocks"]):
        title_body += "\n" + section_html(sections[0])  # front matter (e.g. a map) goes after the title
        sections = sections[1:]
    files["OEBPS/text/title.xhtml"] = XHTML.format(lang=lang, title=escape(title), body_attr="", body=title_body)
    spine.append(("title", "text/title.xhtml"))

    for sec in sections:
        href = f"text/{sec['id']}.xhtml"
        name = (sec["title"] if sec.get("label") else toc_title(sec["title"])) or "Untitled"
        label = f"{sec['label']}. {name}" if sec.get("label") else name
        files[f"OEBPS/{href}"] = XHTML.format(lang=lang, title=escape(label), body_attr=' epub:type="bodymatter"',
                                              body=section_html(sec))
        spine.append((sec["id"], href))
        subs = [(f"{href}#{b['id']}", plain(b["runs"]).strip()) for b in sec["blocks"] if b["t"] == "h2"]
        toc.append((f"{href}#{sec['id']}", label, subs))

    images = sorted({im["src"] for s in doc["sections"] for b in s["blocks"] if b["t"] == "fig" for im in b["images"]})
    cover_src = cover["src"] if cover else None
    if cover_src:
        images.append(cover_src)

    files["OEBPS/nav.xhtml"] = _nav(toc, lang, title, has_cover=bool(cover))
    files["OEBPS/toc.ncx"] = _ncx(toc, book_id, title)
    files["OEBPS/content.opf"] = _opf(meta, book_id, modified, spine, images, cover_src)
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
    """Full-page cover; the SVG wrapper keeps the aspect ratio on every screen size."""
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
         images: list[str], cover: str | None) -> str:
    items = ['<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
             '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
             '<item id="css" href="css/style.css" media-type="text/css"/>']
    items += [f'<item id="x-{sid}" href="{href}" media-type="application/xhtml+xml"'
              f'{" properties=\"svg\"" if sid == "cover" else ""}/>' for sid, href in spine]
    for k, src in enumerate(images):
        props = ' properties="cover-image"' if src == cover else ""
        iid = "cover-img" if src == cover else f"img{k:03d}"
        items.append(f'<item id="{iid}" href="{escape(src)}" media-type="{_media_type(src)}"{props}/>')
    refs = []
    for sid, _ in spine:
        refs.append(f'<itemref idref="x-{sid}"/>')
        if sid == "title":
            refs.append('<itemref idref="nav"/>')  # visible table of contents after the title page
    itemrefs = "\n".join(refs)
    cover_meta = '<meta name="cover" content="cover-img"/>' if cover else ""
    first_text = next((href for sid, href in spine if sid not in ("cover", "title")), "nav.xhtml")
    guide = [f'<reference type="toc" title="Contents" href="nav.xhtml"/>',
             f'<reference type="text" title="Start" href="{first_text}"/>']
    if cover:
        guide.insert(0, '<reference type="cover" title="Cover" href="text/cover.xhtml"/>')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="{meta.get('language', 'en')}">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="bookid">{book_id}</dc:identifier>
<dc:title>{escape(meta['title'])}</dc:title>
<dc:creator>{escape(meta.get('author', ''))}</dc:creator>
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


def _nav(toc: list, lang: str, title: str, has_cover: bool) -> str:
    lis = []
    for href, label, subs in toc:
        sub = ""
        if subs:
            sub = "<ol>" + "".join(f'<li><a href="{h}">{escape(t)}</a></li>' for h, t in subs) + "</ol>"
        lis.append(f'<li><a href="{href}">{escape(label)}</a>{sub}</li>')
    body = (f'<nav epub:type="toc" role="doc-toc" id="toc"><h1>Contents</h1><ol>{"".join(lis)}</ol></nav>\n'
            f'<nav epub:type="landmarks" hidden=""><h2>Landmarks</h2><ol>'
            + ('<li><a epub:type="cover" href="text/cover.xhtml">Cover</a></li>' if has_cover else "")
            + '<li><a epub:type="titlepage" href="text/title.xhtml">Title Page</a></li>'
            '<li><a epub:type="toc" href="nav.xhtml#toc">Contents</a></li>'
            f'<li><a epub:type="bodymatter" href="{toc[0][0] if toc else "text/title.xhtml"}">Start</a></li>'
            "</ol></nav>")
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


def epub_text(epub_path: Path) -> str:
    """Plain text of all XHTML documents (used by validation)."""
    with zipfile.ZipFile(epub_path) as z:
        html = " ".join(z.read(n).decode() for n in z.namelist() if n.startswith("OEBPS/text/"))
    html = re.sub(r"</?(em|strong|span|sup|a)\b[^>]*>", "", html)  # inline tags never split words
    return re.sub(r"<[^>]+>", " ", html)
