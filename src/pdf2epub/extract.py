"""Stage 2: turn PDF pages into a reflowable document model (``document.json``).

Output structure::

    {"metadata": {...}, "cover": {"src": "images/cover.jpg", "w": 1086, "h": 1700},
     "sections": [{"id", "title", "label", "blocks": [...], "notes": [...]}]}

Block types: ``h1`` / ``h2`` (runs), ``p`` (runs, cls), ``fig`` (images, caption).
Ambiguous decisions (line-end hyphens not resolvable from the book's own
vocabulary, letter-spaced rows...) are collected in ``review.json``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from pdf2epub.model import Run, add_run, copy_runs, plain
from pdf2epub.textline import Row, document_rows

WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")


@dataclass
class Figure:
    y: float
    images: list[dict]
    caption: list[Run]
    number: str = ""


@dataclass
class Section:
    id: str
    title: str = ""
    label: str = ""
    blocks: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)


def unrotated_rect(page: pymupdf.Page) -> pymupdf.Rect:
    """Page area in the unrotated coordinates used by text and image extraction."""
    return pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)


def render_unrotated(page: pymupdf.Page, clip: pymupdf.Rect, zoom: float, rotate: int) -> pymupdf.Pixmap:
    """Render a region given in unrotated coordinates, ignoring the page's /Rotate,
    then turn it by `rotate` degrees (taken from the caption's reading direction)."""
    original = page.rotation
    page.set_rotation(0)
    try:
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom).prerotate(rotate), clip=clip)
    finally:
        page.set_rotation(original)


class Extractor:
    def __init__(self, pdf_path: Path, params: dict, overrides: dict, out_dir: Path):
        self.doc = pymupdf.open(pdf_path)
        self.pdf_path = pdf_path
        self.p = params
        self.overrides = overrides
        self.out_dir = out_dir
        self.img_dir = out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        for old in self.img_dir.glob("*.*"):  # images are regenerated on every run
            old.unlink()
        self.caption_re = re.compile(params["caption_regex"])
        self.boiler_re = [re.compile(x) for x in params["boilerplate"]]
        self.boiler_styles = {(s["font"], s["size"]) for s in params.get("boilerplate_styles", [])}
        self.hyphen_overrides = {k.lower(): v for k, v in overrides.get("hyphenation", {}).items()}
        self.suffixes = set(params.get("hyphen_suffixes", []))
        self.review: dict[str, dict] = {}
        self.stats: Counter = Counter()
        # flow state
        self.sections = [Section("s00")]
        self.cur: dict | None = None  # open paragraph block
        self.cur_meta: dict = {}
        self.pending_figs: list[dict] = []
        self.pending_label = ""
        self.last_note: dict | None = None
        self.after_break = False  # next body paragraph follows a quote/figure

    # ------------------------------------------------------------------ driver
    def run(self) -> tuple[dict, list[dict]]:
        skip = set(self.p.get("skip_pages", []))
        cover = self.p.get("cover_page")
        all_rows = {i: rows for i, rows in enumerate(document_rows(self.pdf_path)) if i not in skip and i != cover}
        self.vocab = self._vocabulary(all_rows)
        self.compound_parts = Counter(part for w, n in self.vocab.items() if "-" in w for part in w.split("-"))
        cover_src = self._save_cover(cover) if cover is not None else None
        for i, rows in all_rows.items():
            self._page(i, rows)
        self._close_para()
        self._flush_figs()
        sections = [s for s in self.sections if s.blocks or s.notes]
        doc = {
            "metadata": self.p["metadata"],
            "cover": cover_src,
            "sections": [s.__dict__ for s in sections],
            "stats": dict(self.stats),
        }
        return doc, list(self.review.values())

    def _vocabulary(self, all_rows: dict[int, list[Row]]) -> Counter:
        """Word counts from the book itself, without line-end hyphenation fragments."""
        vocab: Counter = Counter()
        for rows in all_rows.values():
            continued = False
            for r in rows:
                text = r.text.strip()
                if continued:  # first token is the tail of a hyphenated word
                    text = text.split(" ", 1)[1] if " " in text else ""
                continued = text.endswith("-")
                if continued:
                    text = text[: text.rfind(" ") + 1] if " " in text else ""
                vocab.update(w.lower() for w in WORD.findall(text))
        return vocab

    # ------------------------------------------------------------------ pages
    def _page(self, pno: int, rows: list[Row]) -> None:
        page = self.doc[pno]
        rows = [r for r in rows if not self._is_boilerplate(r)]
        figures, consumed = self._figures(pno, page, rows)
        rows = [r for k, r in enumerate(rows) if k not in consumed]
        dropped = [r for r in rows if not r.horizontal]
        if dropped:
            self.stats["dropped_vertical_rows"] += len(dropped)
        rows = [r for r in rows if r.horizontal]

        left = self._margin(pno, rows, "left")
        right = self._margin(pno, rows, "right")
        body_rows = [r for r in rows if self._kind_size(r) == "body"]
        last_body_y = max((r.y1 for r in body_rows), default=0)

        items: list[tuple[float, str, object]] = [(f.y, "fig", f) for f in figures]
        for r in rows:
            items.append((r.y0, self._classify(r, left, right, last_body_y), r))
        items.sort(key=lambda t: (t[0], t[2].x0 if isinstance(t[2], Row) else 0))

        k = 0
        while k < len(items):
            _, kind, obj = items[k]
            if kind == "small":  # consecutive small rows are laid out as a group
                group = [obj]
                while k + 1 < len(items) and items[k + 1][1] == "small":
                    k += 1
                    group.append(items[k][2])
                self._small_group(group, left, right, pno)
            else:
                getattr(self, f"_on_{kind}")(obj, left, right, pno)
            k += 1

    def _is_boilerplate(self, r: Row) -> bool:
        if (r.font, r.size) in self.boiler_styles:
            return True
        text = r.text.strip()
        if any(rx.match(text) for rx in self.boiler_re):
            return True
        if r.horizontal and r.y1 <= self.p["header_ymax"]:
            return True  # running head + page number
        if re.fullmatch(r"\d+|[ivxlc]+", text) and r.y0 > self.p["body_bottom"] + 0.5 * self.p["line_pitch"]:
            return True  # page number at the foot of chapter openings
        return False

    def _margin(self, pno: int, rows: list[Row], side: str) -> float:
        body = [r for r in rows if self._kind_size(r) == "body"]
        key = "even" if pno % 2 == 0 else "odd"
        default = self.p[f"{side}_margin"][key]
        if len(body) < 5:
            return default
        values = [round(r.x0) if side == "left" else round(r.x1) for r in body]
        best = Counter(values).most_common(1)[0][0]
        return best if abs(best - default) < 3 * self.p["para_indent"] else default

    def _kind_size(self, r: Row) -> str:
        if abs(r.size - self.p["body_size"]) <= 0.6:
            return "body"
        return "other"

    def _classify(self, r: Row, left: float, right: float, last_body_y: float) -> str:
        p = self.p
        text = r.text.strip()
        note_size = p.get("note_size")
        if note_size and abs(r.size - note_size) <= 0.4 and r.y0 >= last_body_y - 1:
            return "note"
        if re.fullmatch(r"\d+", text) and r.size >= p["chapter_number_min_size"]:
            return "chapnum"
        if r.size >= p["heading_min_size"]:
            return "h1"
        center_off = abs((r.x0 + r.x1) / 2 - (left + right) / 2)
        if (
            center_off < 0.05 * (right - left)
            and r.x0 > left + 2 * p["para_indent"]
            and r.size >= 0.85 * p["body_size"]
            and (r.style_share("sc") > 0.7 or r.style_share("b") > 0.7)
        ):
            return "h2"
        if self._kind_size(r) == "body":
            return "body"
        return "small"

    # ------------------------------------------------------------------ flow
    def _section(self) -> Section:
        return self.sections[-1]

    def _emit(self, block: dict) -> None:
        self._section().blocks.append(block)

    def _close_para(self) -> None:
        if self.cur is not None:
            self._strip_runs(self.cur["runs"])
            self._emit(self.cur)
            self.cur = None
            self._flush_figs()

    def _flush_figs(self) -> None:
        for f in self.pending_figs:
            self._emit(f)
            self.after_break = True
        self.pending_figs = []

    def _on_fig(self, f: Figure, *_: object) -> None:
        block = {"t": "fig", "images": f.images, "caption": f.caption, "number": f.number}
        self.stats["figures"] += 1
        if self.cur is not None:
            self.pending_figs.append(block)  # keep the paragraph whole; place figure after it
        else:
            self._emit(block)
            self.after_break = True

    def _on_chapnum(self, r: Row, *_: object) -> None:
        self._close_para()
        self.pending_label = r.text.strip()

    def _on_h1(self, r: Row, left: float, right: float, pno: int) -> None:
        self._close_para()
        sec = self._section()
        last = sec.blocks[-1] if sec.blocks else None
        if last and last["t"] == "h1" and last.get("_page") == pno and len(sec.blocks) == 1:
            self._append_line(last["runs"], r.runs)  # multi-line title
            sec.title = plain(last["runs"]).strip()
            return
        sec = Section(f"s{len(self.sections):02d}", title=r.text.strip(), label=self.pending_label)
        self.sections.append(sec)
        self.pending_label = ""
        self.last_note = None
        self._emit({"t": "h1", "runs": copy_runs(r.runs), "label": sec.label, "_page": pno})
        self.after_break = False

    def _on_h2(self, r: Row, left: float, right: float, pno: int) -> None:
        self._close_para()
        self._flush_figs()
        blocks = self._section().blocks
        last = blocks[-1] if blocks else None
        if (last and last["t"] == "h2" and last.get("_page") == pno
                and r.y0 - last["_y1"] < 0.8 * self.p["line_pitch"]):
            self._append_line(last["runs"], r.runs)  # heading wrapped over two lines
            last["_y1"] = r.y1
            return
        self._emit({"t": "h2", "runs": copy_runs(r.runs), "_page": pno, "_y1": r.y1})
        self.after_break = False

    def _on_body(self, r: Row, left: float, right: float, pno: int) -> None:
        offset = r.x0 - left
        indented = 0.5 * self.p["para_indent"] <= offset <= 3 * self.p["para_indent"]
        if self.cur is not None and self.cur["cls"] in ("", "noindent") and not indented:
            self._append_line(self.cur["runs"], r.runs, pno)
            return
        self._close_para()
        prev = self._section().blocks[-1]["t"] if self._section().blocks else "h1"
        cls = "" if indented or prev in ("h1", "h2") else ("noindent" if self.after_break else "")
        self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
        self.after_break = False

    def _small_group(self, rows: list[Row], left: float, right: float, pno: int) -> None:
        """Quotes, verse, bibliographies, lists: smaller type, item breaks from geometry."""
        min_x = min(r.x0 for r in rows)
        after_full = [r.x0 - min_x for prev, r in zip(rows, rows[1:]) if not self._short(prev, right)]
        hanging = bool(after_full) and sorted(after_full)[len(after_full) // 2] > 0.3 * self.p["para_indent"]
        cont_x = min_x + (sorted(after_full)[len(after_full) // 2] if hanging else 0)
        cls = "biblio" if hanging else ("quote" if min_x > left + 0.5 * self.p["para_indent"] else "small")
        prev: Row | None = None
        for r in rows:
            if hanging:
                new = r.x0 < cont_x - 3
            else:
                new = r.x0 > min_x + 0.5 * self.p["para_indent"]
            if prev is not None and self._short(prev, right):
                new = True
            if prev is None and not (self.cur is not None and self.cur["cls"] == cls and not new):
                new = True
            if new:
                self._close_para()
                self.cur = {"t": "p", "cls": cls, "runs": self._refs(copy_runs(r.runs))}
            else:
                self._append_line(self.cur["runs"], r.runs, pno)
            prev = r
        self.after_break = cls == "quote"

    def _short(self, r: Row, right: float) -> bool:
        return r.x1 < right - 2 * r.size

    def _on_note(self, r: Row, left: float, right: float, pno: int) -> None:
        first = r.chars[0]
        marker_max = self.p.get("note_marker_max_size") or 0
        m = re.match(r"\s*(\d+)\s*", r.text)
        if m and first.c.isdigit() and first.size <= marker_max + 0.2:
            runs = list(r.runs)
            cut = m.end()
            out: list[Run] = []
            pos = 0
            for run in runs:
                t = run["t"]
                if pos + len(t) <= cut:
                    pos += len(t)
                    continue
                add_run(out, t[max(0, cut - pos):], run["s"])
                pos += len(t)
            self.last_note = {"n": m.group(1), "runs": out}
            self._section().notes.append(self.last_note)
            self.stats["notes"] += 1
        elif self.last_note is not None:
            self._append_line(self.last_note["runs"], r.runs, pno)
        else:
            self._small_group([r], left, right, pno)

    def _refs(self, runs: list[Run]) -> list[Run]:
        for run in runs:
            if run["s"] == "sup" and run["t"].strip().isdigit():
                run["s"], run["t"] = "ref", run["t"].strip()
                self.stats["note_refs"] += 1
        return runs

    # ------------------------------------------------------------------ text joining
    def _append_line(self, runs: list[Run], new: list[Run], pno: int | None = None) -> None:
        new = self._refs([dict(r) for r in new])
        if not runs:
            runs.extend(new)
            return
        prev = runs[-1]["t"]
        head = new[0]["t"].lstrip()
        m = re.search(r"([^\W\d_]+(?:-[^\W\d_]+)*)-$", prev)
        n = re.match(r"([^\W\d_]+)", head)
        if m and n and head[:1].islower():
            joined = self._dehyphenate(m.group(1), n.group(1), prev, head, pno)
            if joined:
                runs[-1]["t"] = prev[:-1]
            new[0]["t"] = head
        elif not prev.endswith((" ", " ")) and not head.startswith(" "):
            add_run(runs, " ", runs[-1]["s"] if runs[-1]["s"] != "ref" else "")
        for r in new:
            if r["s"] == "ref":
                runs.append(r)
            else:
                add_run(runs, r["t"], r["s"])

    def _dehyphenate(self, a: str, b: str, prev: str, head: str, pno: int | None) -> bool:
        """True = join without hyphen; False = keep the hyphen (real compound)."""
        last_a = a.split("-")[-1]
        key = f"{last_a}-{b}".lower()
        if key in self.hyphen_overrides:
            return self.hyphen_overrides[key] == "join"
        joined, hyph = self.vocab[(last_a + b).lower()], self.vocab[key]
        if joined != hyph:
            self.stats["hyphen_auto"] += 1
            return joined > hyph
        if b.lower() in self.suffixes or not (self._known(last_a) or self._known(b)):
            self.stats["hyphen_auto"] += 1  # 'agree-|ments', 'adu-|lation': soft hyphen
            self.review.setdefault(key, {  # informational: joined word not attested in the book
                "type": "hyphen_info", "key": key, "joined": last_a + b, "page": pno,
                "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
            })["count"] += 1
            return True
        self.stats["hyphen_review"] += 1
        case = self.review.setdefault(key, {
            "type": "hyphen", "key": key, "default": "join", "page": pno,
            "context": f"…{prev[-40:]}|{head[:40]}…", "count": 0,
        })
        case["count"] += 1
        return True

    def _known(self, word: str) -> bool:
        """A word of the book, alone or as part of a hyphenated compound (quasi-, co-, non-)."""
        return bool(self.vocab[word.lower()] or self.compound_parts[word.lower()])

    @staticmethod
    def _strip_runs(runs: list[Run]) -> None:
        if runs and runs[0]["s"] != "ref":
            runs[0]["t"] = runs[0]["t"].lstrip()
        if runs and runs[-1]["s"] != "ref":
            runs[-1]["t"] = runs[-1]["t"].rstrip()

    # ------------------------------------------------------------------ figures
    def _figures(self, pno: int, page: pymupdf.Page, rows: list[Row]) -> tuple[list[Figure], set[int]]:
        consumed: set[int] = set()
        captions = [k for k, r in enumerate(rows) if self.caption_re.match(r.text.strip())]
        figures: list[Figure] = []
        if pno in self.p["vector_figure_pages"]:
            fig = self._vector_figure(pno, page, rows, captions, consumed)
            if fig:
                figures.append(fig)
        infos = self._raster_infos(page)
        used: set[int] = set()
        for cap_k in captions:
            if cap_k in consumed:
                continue
            cap = rows[cap_k]
            above = [k for k, info in enumerate(infos) if k not in used and self._above(info["box"], cap)]
            if not above:
                continue
            used.update(above)
            rotate = self._rotation(cap)
            files = [self._save_image(page, infos[k], infos[k]["box"], f"p{pno:03d}-{k}", rotate) for k in above]
            figures.append(Figure(min(infos[k]["box"].y0 for k in above), files, self._caption(rows, cap_k, consumed)))
        for k, info in enumerate(infos):  # images without caption
            if k not in used:
                figures.append(Figure(info["box"].y0, [self._save_image(page, info, info["box"], f"p{pno:03d}-{k}")], []))
        for f in figures:
            num = re.match(r"\s*\S+\s+(\d+[a-z]?)", plain(f.caption))
            f.number = num.group(1) if num else ""
        return figures, consumed

    def _caption(self, rows: list[Row], k: int, consumed: set[int]) -> list[Run]:
        cap = rows[k]
        runs = [dict(r) for r in cap.runs]
        consumed.add(k)
        last = cap
        for j in range(k + 1, len(rows)):
            r = rows[j]
            if (j in consumed or r.dir != cap.dir or abs(r.size - cap.size) > 0.3
                    or self.caption_re.match(r.text.strip())):
                break
            gap = (r.y0 - last.y1) if cap.horizontal else abs(r.x0 - last.x1)
            if gap > 0.8 * cap.size:
                break
            self._append_line(runs, r.runs)
            consumed.add(j)
            last = r
        self._strip_runs(runs)
        return runs

    def _raster_infos(self, page: pymupdf.Page) -> list[dict]:
        min_side = self.p["raster_min_size"]
        infos = []
        for info in page.get_image_info(xrefs=True):
            box = pymupdf.Rect(info["bbox"]) & unrotated_rect(page)
            if box.width >= min_side and box.height >= min_side:
                infos.append({**info, "box": box})
        return infos

    @staticmethod
    def _rotation(cap: Row) -> int:
        """Degrees to rotate a figure so that its caption reads left-to-right."""
        if cap.horizontal:
            return 0
        return 90 if cap.dir[1] < 0 else -90

    @staticmethod
    def _above(box: pymupdf.Rect, cap: Row) -> bool:
        """Is the image on the caption's 'upper' side (in the caption's own orientation)?"""
        if cap.horizontal:
            return box.y1 <= cap.y0 + 2
        if cap.dir[1] < 0:  # text reads bottom-to-top: its top points left
            return box.x1 <= cap.x0 + 2
        return box.x0 >= cap.x1 - 2

    def _save_image(self, page: pymupdf.Page, info: dict, box: pymupdf.Rect, name: str, rotate: int = 0) -> dict:
        xref = info.get("xref", 0)
        a, b, c, d, _, _ = info["transform"]
        if xref and not rotate and b == 0 and c == 0 and a > 0 and d > 0:
            img = self.doc.extract_image(xref)
            if img and img["ext"] in ("jpeg", "jpg", "png") and not img.get("smask"):
                ext = "jpg" if img["ext"] in ("jpeg", "jpg") else "png"
                path = self.img_dir / f"{name}.{ext}"
                path.write_bytes(img["image"])
                return {"src": f"images/{path.name}", "w": img["width"], "h": img["height"]}
        zoom = self.p["image_dpi"] / 72
        pix = render_unrotated(page, box, zoom, rotate)
        path = self.img_dir / f"{name}.jpg"
        path.write_bytes(pix.tobytes("jpeg", jpg_quality=90))
        return {"src": f"images/{path.name}", "w": pix.width, "h": pix.height}

    def _vector_figure(self, pno: int, page: pymupdf.Page, rows: list[Row],
                       captions: list[int], consumed: set[int]) -> Figure | None:
        area = abs(unrotated_rect(page))
        drawings = [d["rect"] for d in page.get_drawings() if abs(d["rect"]) < 0.9 * area]
        if len(drawings) < self.p["vector_min_drawings"]:
            return None
        region = pymupdf.Rect(drawings[0])
        for rect in drawings[1:]:
            region |= rect
        caption: list[Run] = []
        cap_row = rows[captions[0]] if captions else None
        if cap_row is not None:
            caption = self._caption(rows, captions[0], consumed)
        for _ in range(2):  # labels inside/around the drawing belong to the figure
            for k, r in enumerate(rows):
                if k in consumed:
                    continue
                rb = pymupdf.Rect(r.bbox)
                if rb.intersects(region + (-6, -6, 6, 6)) and not self._is_body_text(r, region):
                    region |= rb
                    consumed.add(k)
        region = (region + (-4, -4, 4, 4)) & unrotated_rect(page)
        rotate = self._rotation(cap_row) if cap_row is not None else 0
        zoom = self.p["image_dpi"] / 72
        pix = render_unrotated(page, region, zoom, rotate)
        path = self.img_dir / f"p{pno:03d}-map.png"
        pix.save(path)
        y = region.y0
        return Figure(y, [{"src": f"images/{path.name}", "w": pix.width, "h": pix.height}], caption)

    def _is_body_text(self, r: Row, region: pymupdf.Rect) -> bool:
        return r.horizontal and self._kind_size(r) == "body" and not pymupdf.Rect(r.bbox) in region

    def _save_cover(self, pno: int) -> dict | None:
        page = self.doc[pno]
        infos = sorted(page.get_image_info(xrefs=True), key=lambda x: -abs(pymupdf.Rect(x["bbox"])))
        if not infos:
            return None
        return self._save_image(page, infos[0], pymupdf.Rect(infos[0]["bbox"]) & unrotated_rect(page), "cover")


def extract(pdf_path: Path, params: dict, overrides: dict, out_dir: Path) -> tuple[dict, list[dict]]:
    doc, review = Extractor(pdf_path, params, overrides, out_dir).run()
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            b.pop("_page", None)
            b.pop("_y1", None)
    _apply_replacements(doc, overrides.get("text_replace", []))
    review += _heading_case(doc, overrides.get("heading_case", {}))
    return doc, review


def _heading_case(doc: dict, cases: dict[str, str]) -> list[dict]:
    """Small-caps headings come out lowercase ('the hitler time'); restoring the
    capitals of proper nouns needs judgement, so it goes to review/overrides."""
    review = []
    for sec in doc["sections"]:
        for b in sec["blocks"]:
            if b["t"] != "h2":
                continue
            text = " ".join(plain(b["runs"]).split())
            if not any(ch.isalpha() for ch in text) or any(ch.isupper() for ch in text):
                continue
            fixed = cases.get(text)
            if fixed is None:
                fixed = text[:1].upper() + text[1:]
                review.append({"type": "heading_case", "key": text, "default": fixed, "section": sec["title"]})
            b["runs"] = [{"t": fixed, "s": "sc"}]
    return review


def _apply_replacements(doc: dict, rules: list[dict]) -> None:
    """Model/hand fixes: [{"find": "...", "replace": "..."}] applied inside runs."""
    if not rules:
        return
    for sec in doc["sections"]:
        all_runs = [b.get("runs") or b.get("caption") or [] for b in sec["blocks"]]
        all_runs += [n["runs"] for n in sec["notes"]]
        for runs in all_runs:
            for run in runs:
                for rule in rules:
                    run["t"] = run["t"].replace(rule["find"], rule["replace"])
