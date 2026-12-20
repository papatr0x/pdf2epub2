"""Human/model review of the cases the script could not decide on its own.

``extract`` writes ``review.json``; this stage renders ``review.md`` listing the
cases that are not yet settled in ``overrides.json``. Decisions are written to
``overrides.json`` (by hand or by the model) and applied on the next run:

    {"hyphenation": {"power-brokers": "keep", "ter-ritories": "join"},
     "heading_case": {"the hitler time": "The Hitler time"},
     "text_replace": [{"find": "wrong", "replace": "right"}],
     "boundaries": {"…sophistication, robustness | to flexibility, all in…": "join"}}

``boundaries`` overrides the geometry's call on a paragraph break that reads as one
sentence (see ``boundaries.py``); its keys are listed by validation.
"""

from __future__ import annotations

from pathlib import Path

from pdf2epub.model import read_json


def load_overrides(path: Path) -> dict:
    return read_json(path) if path.exists() else {}


def pending(cases: list[dict], overrides: dict) -> list[dict]:
    decided = {k.lower() for k in overrides.get("hyphenation", {})}
    return [c for c in cases if (c["type"] == "hyphen" and c["key"] not in decided) or c["type"] == "heading_case"]


def render(cases: list[dict], overrides: dict) -> str:
    todo = pending(cases, overrides)
    lines = [
        "# Review",
        "",
        f"{len(todo)} pending case(s). Decide them in `overrides.json` and re-run `pdf2epub`.",
        "",
    ]
    hyphens = sorted((c for c in todo if c["type"] == "hyphen"), key=lambda c: c["key"])
    if hyphens:
        lines += [
            "## Line-end hyphens not found in the book's vocabulary",
            "",
            "Default: `keep` (a compound). Use `join` where the typesetter split one word (e.g. `ter-ritories`).",
            "",
            "| key | page | context | default |",
            "|---|---|---|---|",
        ]
        lines += [f"| `{c['key']}` | {c['page']} | {c['context']} | {c['default']} |" for c in hyphens]
    headings = [c for c in todo if c["type"] == "heading_case"]
    if headings:
        lines += [
            "",
            "## Small-caps headings extracted in lowercase",
            "",
            "Add the correct capitalization to `overrides.json` under `heading_case`",
            "(`{\"the hitler time\": \"The Hitler time\"}`). Default: first letter uppercase.",
            "",
            "| heading | section | default |",
            "|---|---|---|",
        ]
        lines += [f"| `{c['key']}` | {c['section']} | {c['default']} |" for c in headings]
    decided = {k.lower() for k in overrides.get("hyphenation", {})}
    info = sorted((c for c in cases if c["type"] == "hyphen_info" and c["key"] not in decided), key=lambda c: c["key"])
    if info:
        lines += [
            "",
            "## Spot check: auto-joined words not attested elsewhere in the book (not pending)",
            "",
            "Joined because the second part is a suffix or neither part is a word of the book.",
            "Add `\"key\": \"keep\"` to `overrides.json` for real compounds.",
            "",
            ", ".join(f"`{c['key']}`→{c['joined']}" for c in info),
        ]
    return "\n".join(lines) + "\n"
