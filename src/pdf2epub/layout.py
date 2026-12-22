"""Page layout from a small detection model: where the paragraphs, headings, formulas,
pictures, tables and captions of each page are.

The model (RT-DETRv2, the "heron" layout model published by the Docling project, in its
MLX conversion) looks at a picture of the page and returns boxes with a kind and a score.
It writes no text: every letter of the book still comes from the PDF. Results are kept in
``layout.json`` beside the other stage files, so a page is looked at once.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pymupdf

MODEL = "mlx-community/docling-layout-heron-mlx-bf16"
SCALE = 2.0  # page picture: 144 dpi
MIN_SCORE = 0.5
# a box of one of these kinds holds whatever lies inside it (the lines of a listing, a
# picture's labels): boxes found inside it are parts of it, not blocks of their own
CONTAINERS = ("picture", "table", "code", "form")
FURNITURE = ("page_header", "page_footer")


@dataclass
class Zone:
    kind: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def rect(self) -> pymupdf.Rect:
        return pymupdf.Rect(self.x0, self.y0, self.x1, self.y1)

    @property
    def area(self) -> float:
        return max(self.x1 - self.x0, 0) * max(self.y1 - self.y0, 0)


def _overlap(a: Zone, b: Zone) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def tidy(raw: list[Zone], min_score: float = MIN_SCORE) -> list[Zone]:
    """The model's boxes, cleaned: weak ones dropped; a container keeps what it holds;
    of two boxes over the same place the surer one stays."""
    boxes = sorted((z for z in raw if z.score >= min_score and z.area > 0), key=lambda z: -z.score)
    holders = [z for z in boxes if z.kind in CONTAINERS]

    def union(h: Zone) -> bool:
        """A box drawn round a caption and the figure or table it names, when each has a
        box of its own beside the other: it holds nothing the two do not."""
        inside = [z for z in boxes if z is not h and z.area < h.area and _overlap(z, h) > 0.8 * z.area]
        caps = [z for z in inside if z.kind == "caption" and z.score > h.score]
        parts = [z for z in inside if z.kind == h.kind]
        beside = [c for c in boxes if c.kind == "caption" and c.x1 <= h.x0 + 2]  # one in the margin by each part's top
        named = {id(c) for c in beside for p in parts if abs(c.y0 - p.y0) < 12}
        return len(named) > 1 or any(_overlap(c, p) == 0 for c in caps for p in parts)

    drop = {id(h) for h in holders if union(h)}
    holders = [h for h in holders if id(h) not in drop]
    boxes = [z for z in boxes if id(z) not in drop]
    kept: list[Zone] = []
    for z in boxes:
        if any(h is not z and h.area > z.area and _overlap(z, h) > 0.8 * z.area for h in holders):
            continue  # a part of a larger picture, table or listing
        if any(_overlap(z, k) > 0.5 * min(z.area, k.area) for k in kept):
            continue
        kept.append(z)
    return sorted(kept, key=lambda z: (z.y0, z.x0))


class Detector:
    def __init__(self, name: str = MODEL):
        try:
            import mlx_vlm.models.rt_detr_v2  # noqa: F401  (registers the image processor)
        except ImportError:
            raise SystemExit("error: the layout model needs mlx-vlm: run `uv sync` (Apple Silicon only)") from None
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor
        from mlx_vlm.models.rt_detr_v2 import rt_detr_v2
        from mlx_vlm.models.rt_detr_v2.generate import RTDetrV2Predictor
        from mlx_vlm.utils import load_model

        path = Path(snapshot_download(name))
        # the published weights are already in MLX layout; the loader would turn them again
        model_cls = next(v for v in vars(rt_detr_v2).values() if isinstance(v, type) and "sanitize" in vars(v))
        model_cls.sanitize = staticmethod(lambda weights: weights)
        self.predictor = RTDetrV2Predictor(load_model(path), AutoProcessor.from_pretrained(path), threshold=0.3)

    def page(self, page: pymupdf.Page) -> list[Zone]:
        from PIL import Image

        pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False)
        res = self.predictor.predict(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        return [Zone(name.lower().replace("-", "_"), round(float(score), 3), *(round(float(v) / SCALE, 1) for v in box))
                for name, score, box in zip(res.class_names, res.scores.tolist(), res.boxes.tolist())]


def detect(pdf_path: Path, cache: Path | None = None) -> dict[int, list[Zone]]:
    """Raw boxes of every page (see ``tidy``), read from `cache` when it was made from this file."""
    stamp = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if cache is not None and cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("source_sha256") == stamp and saved.get("model") == MODEL:
            return {int(k): [Zone(*z) for z in v] for k, v in saved["pages"].items()}
    detector = Detector()
    doc = pymupdf.open(pdf_path)
    pages = {i: detector.page(page) for i, page in enumerate(doc)}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"source_sha256": stamp, "model": MODEL, "pages": {
            str(i): [[z.kind, z.score, z.x0, z.y0, z.x1, z.y1] for z in zs] for i, zs in pages.items()}}),
            encoding="utf-8")
    return pages
