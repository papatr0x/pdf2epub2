"""The cover: found on the opening pages, however the PDF builds it. Synthetic pages only."""

import unittest

import pymupdf

from pdf2epub.analyze import _cover_page
from pdf2epub.textline import page_rows


def picture(w: int, h: int) -> pymupdf.Pixmap:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
    pix.set_rect(pix.irect, (30, 60, 90))
    return pix


def pages_of(doc: pymupdf.Document) -> list:
    return [(i, page_rows(p)) for i, p in enumerate(doc)]


class Cover(unittest.TestCase):
    def test_cover_in_pieces_with_its_title_as_text(self):
        # book E: 11 image pieces, title and author set over them
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        for k in range(4):  # four bands, none more than a quarter of the page
            page.insert_image(pymupdf.Rect(0, 150 * k, 400, 150 * (k + 1)), pixmap=picture(40, 15))
        page.insert_text((40, 200), "Jane Example", fontsize=14)
        page.insert_text((40, 260), "A Book About Writing", fontsize=28)
        page.insert_text((40, 300), "Third Edition", fontsize=14)
        doc.new_page(width=400, height=600).insert_text((50, 80), "A Book About Writing")
        self.assertEqual(_cover_page(doc, pages_of(doc)), 0)

    def test_title_page_with_a_small_logo_is_no_cover(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        page.insert_image(pymupdf.Rect(170, 520, 230, 560), pixmap=picture(20, 10))
        page.insert_text((40, 200), "Jane Example", fontsize=14)
        page.insert_text((40, 260), "A Book About Writing", fontsize=28)
        self.assertIsNone(_cover_page(doc, pages_of(doc)))


if __name__ == "__main__":
    unittest.main()
