"""The converter's options and what it says when the models cannot run."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pdf2epub import assist, cli, layout


class Models(unittest.TestCase):
    def test_missing_library_stops_with_what_to_do(self):
        with mock.patch.dict(sys.modules, {"mlx_vlm": None, "mlx_vlm.models.rt_detr_v2": None}):
            for load in (layout.Detector, assist.LocalModel):
                with self.assertRaisesRegex(SystemExit, "uv sync"):
                    load()

    def run_main(self, *options: str, pending: int) -> int:
        """How many times a run loads the model that decides."""
        pdf = Path(tempfile.mkdtemp()) / "a.pdf"
        pdf.touch()
        stages = {f"stage_{s}": mock.DEFAULT for s in ("analyze", "extract", "review", "build", "validate", "decide")}
        with mock.patch.multiple(cli, _load_model=mock.DEFAULT, **stages) as m, \
                mock.patch.object(sys, "argv", ["pdf2epub", str(pdf), *options]), mock.patch("builtins.print"):
            m["stage_review"].return_value, m["stage_decide"].return_value = pending, []
            with self.assertRaises(SystemExit):
                cli.main()
            return m["_load_model"].call_count

    def test_model_is_loaded_only_when_a_case_is_open(self):
        self.assertEqual(self.run_main(pending=3), 1)
        self.assertEqual(self.run_main(pending=0), 0)

    def test_no_assist_turns_it_off(self):
        self.assertEqual(self.run_main("--no-assist", pending=3), 0)


if __name__ == "__main__":
    unittest.main()
