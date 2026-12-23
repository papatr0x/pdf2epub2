"""The cover's proportion: one nearly square is made as tall as a book's."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

BOOK_RATIO = 0.7  # width / height of a book's cover
TOO_WIDE = 0.8  # a cover wider than this looks wrong beside others in a library
BLURS = [(0, 3), (6, 8), (16, 16), (32, 30), (60, 45)]  # (distance from the cover, blur radius), pixels of an 800 px cover


def fit_cover(path: Path, width: int, height: int) -> tuple[int, int]:
    """Make a cover that is too wide as tall as a book's, in place; returns its size. Nothing
    is stretched or cut: its background goes on above and below, mirrored at the edge and
    blurred more the further out, so that no mirrored letter can be read."""
    if width / height <= TOO_WIDE:
        return width, height
    with Image.open(path) as im:
        art = im.convert("RGB")
    tall = round(width / BOOK_RATIO)
    top = (tall - height) // 2
    end = top + height
    base = Image.new("RGB", (width, tall))
    base.paste(art, (0, top))
    mirrored = ImageOps.flip(art)
    base.paste(mirrored.crop((0, height - top, width, height)), (0, 0))
    base.paste(mirrored.crop((0, 0, width, tall - end)), (0, end))
    out, scale = base.copy(), width / 800
    for start, radius in BLURS:
        mask = Image.new("L", (1, tall), 0)
        for y in [*range(top), *range(end, tall)]:
            away = top - y if y < top else y - end + 1
            mask.putpixel((0, y), max(0, min(255, round(255 * (away / scale - start) / 12))))
        out.paste(base.filter(ImageFilter.GaussianBlur(radius * scale)), (0, 0), mask.resize((width, tall)))
    out.save(path, "JPEG", quality=90)
    return width, tall
