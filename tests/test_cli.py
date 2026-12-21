"""The converter's options: the local model is on unless told otherwise."""

import contextlib
import io
import unittest

from pdf2epub.cli import _use_model


class AssistDefault(unittest.TestCase):
    def quiet(self, flag, available):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            return _use_model(flag, available), out.getvalue()

    def test_model_is_on_by_default(self):
        self.assertEqual(self.quiet(None, True), (True, ""))

    def test_no_assist_turns_it_off(self):
        self.assertFalse(self.quiet(False, True)[0])

    def test_missing_mlx_goes_on_without_it_with_a_note(self):
        use, note = self.quiet(None, False)
        self.assertFalse(use)
        self.assertIn("uv sync --extra local", note)

    def test_asked_for_by_name_it_is_loaded_even_if_missing(self):
        # LocalModel then stops with the install hint
        self.assertTrue(self.quiet(True, False)[0])
