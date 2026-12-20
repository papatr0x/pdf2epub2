"""Shared helpers for the document model exchanged between stages (as JSON).

A *run* is a dict ``{"t": text, "s": style}`` where style is one of:
``""`` (plain), ``"i"`` (italic), ``"b"`` (bold), ``"sc"`` (small caps),
``"sup"`` (superscript) or ``"ref"`` (footnote reference, ``t`` = number).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

Run = dict[str, str]


def add_run(runs: list[Run], text: str, style: str = "") -> None:
    """Append text to runs, merging with the previous run when styles match."""
    if not text:
        return
    if runs and runs[-1]["s"] == style and style not in ("ref", "math"):  # each its own
        runs[-1]["t"] += text
    else:
        runs.append({"t": text, "s": style})


def copy_runs(runs: list[Run]) -> list[Run]:
    """Independent copy, so that editing a block never alters the source rows."""
    return [dict(r) for r in runs]


def plain(runs: list[Run]) -> str:
    return "".join(r["t"] for r in runs)


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "book"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
