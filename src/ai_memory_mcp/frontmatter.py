from __future__ import annotations

import re

LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
OPENING_FENCE = "---"
CLOSING_FENCES = frozenset({"---", "..."})


def split_lines(text: str) -> list[str]:
    """Split at LF, CRLF, and CR only. Each line keeps its line ending.

    `str.splitlines()` also splits at a form feed, U+0085, and U+2028. Every
    line number of a note comes from this function, so all callers agree.
    """
    return LINE_RE.findall(text)


def plain_lines(text: str) -> list[str]:
    """Return `split_lines()` without the line endings."""
    return [line.rstrip("\r\n") for line in split_lines(text)]


def split_frontmatter(raw: str) -> tuple[str | None, str]:
    """Split a note into its YAML frontmatter text and its body.

    Return `(None, raw)` when the note has no complete frontmatter block. The
    fences must be whole lines. A `---` inside a YAML value or a longer `----`
    rule is content, not a fence. The body keeps the old contract: leading
    whitespace after the closing fence is removed.
    """
    lines = split_lines(raw)
    if not lines or lines[0].rstrip() != OPENING_FENCE:
        return None, raw
    for index in range(1, len(lines)):
        if lines[index].rstrip() in CLOSING_FENCES:
            return "".join(lines[1:index]), "".join(lines[index + 1 :]).lstrip()
    return None, raw
