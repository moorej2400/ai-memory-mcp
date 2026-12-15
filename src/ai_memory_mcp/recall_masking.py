"""Removal of secret values from a complete recall response.

Masking removes a secret value from the text where the value follows its key.
The same value can also be in metadata that comes from that text: a slice ID
from a heading, a file name from a title, or a diagnostic. This module first
collects the values that masking removes and then removes every form of them
from all strings of the response.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from pydantic import BaseModel

from . import masking
from .masking import SECRET_KEY_TERMS, SecretSpan, is_plain_value
from .models import RecallResponse

# Evidence and citation fields with a fixed vocabulary, a digest, or a source
# name. They never come from note text.
_FIXED_FIELDS = frozenset(
    {"evidence_class", "slice_kind", "slice_status", "slice_sha256", "occurred_at",
     "source_id"}
)
_SLICE_COMMENT_LINE_RE = re.compile(r"(?m)^[ \t]*%%[ \t]*slice:.*$")
# The title, the path, and the complete text of each note or artifact.
Sources = dict[str, tuple[str, str, str]]
_LABEL = r"\[REDACTED_[A-Z_]+\]"
# The path, the slug, and the title form of a value differ in the characters
# between its letters and digits. A slug keeps only ASCII letters and digits.
_ASCII_RUN_RE = re.compile(_LABEL + r"|[A-Za-z0-9]+")
_WORD_RUN_RE = re.compile(_LABEL + r"|[^\W_]+")
_KEY_WORDS_RE = re.compile(
    r"(?i)[\W_]*(?:(?:" + "|".join(sorted({w for words in SECRET_KEY_TERMS for w in words}))
    + r")(?:[\W_]+|$))+"
)
_REFERENCE_FIELDS = frozenset({"path", "memory_id", "slice_id", "target_id", "superseded_by"})


def _is_usual(value: str) -> bool:
    """Return True for a value of plain words, numbers, or secret key words.

    Other notes also contain such words, so only the fields of the same note
    lose them.
    """
    return is_plain_value(value) or bool(_KEY_WORDS_RE.fullmatch(value))


def _folded(text: str, run_re: re.Pattern[str]) -> tuple[str, list[int], set[int], set[int]]:
    """Return the letters and digits, their positions, and the limits of each run."""
    folded: list[str] = []
    positions: list[int] = []
    starts: set[int] = set()
    ends: set[int] = set()
    for run in run_re.finditer(text):
        if run.group().startswith("["):
            continue
        starts.add(len(folded))
        for index in range(run.start(), run.end()):
            for char in text[index].casefold():
                folded.append(char)
                positions.append(index)
        ends.add(len(folded))
    return "".join(folded), positions, starts, ends


@functools.lru_cache(maxsize=256)
def _keys(
    values: frozenset[str], run_re: re.Pattern[str]
) -> tuple[dict[str, bool], dict[str, set[int]]]:
    """Return the folded values, and their lengths for each four first characters.

    The flag of a value tells that it matches only complete words.
    """
    keys = {_folded(value, run_re)[0]: _is_usual(value) for value in values}
    sizes: dict[str, set[int]] = {}
    for key in keys:
        if len(key) >= 4:
            sizes.setdefault(key[:4], set()).add(len(key))
    return keys, sizes


def _value_spans(text: str, values: frozenset[str]) -> list[SecretSpan]:
    spans: list[SecretSpan] = []
    for run_re in (_ASCII_RUN_RE, _WORD_RUN_RE) if values else ():
        keys, sizes = _keys(values, run_re)
        folded, positions, starts, ends = _folded(text, run_re)
        for start in range(len(folded) - 3):
            for size in sizes.get(folded[start : start + 4], ()):
                part = folded[start : start + size]
                end = start + len(part)
                if part in keys and (
                    (start in starts and end in ends) or (len(part) >= 8 and not keys[part])
                ):
                    spans.append(SecretSpan(positions[start], positions[end - 1] + 1))
    return spans


def mask_text(text: str, values: Iterable[str] = ()) -> str:
    """Mask ``text`` and remove every spelling of ``values`` from it."""
    spans = [*masking.secret_spans(text), *_value_spans(text, frozenset(values))]
    return masking.render(text, masking.merge_spans(spans))[0]


def removed_values(text: str) -> set[str]:
    """Return the values that masking removes from ``text``, one for each line."""
    return {
        line.strip()
        for span in masking.secret_spans(text)
        for line in text[span.start : span.end].splitlines()
        # The base rules can redact a key, as in "secret:\n password: value".
        if not (_KEY_WORDS_RE.fullmatch(line) and line.rstrip().endswith((":", "=")))
    }


def note_masker(*sources: str) -> Callable[..., Any]:
    """Return a function that masks all strings of a value from complete notes.

    ``sources`` are the complete texts of the notes. The fields of a tool
    result can repeat a part of them. Usual words are removed only from an
    ID or a path, which the caller marks with ``reference``.
    """
    excerpts = [masking.excerpt_masker(source) for source in sources]
    values = set().union(*map(removed_values, sources))
    shared = {value for value in values if not _is_usual(value)}

    def mask(value: Any, reference: bool = False) -> Any:
        if isinstance(value, str):
            for excerpt in excerpts:
                value = excerpt(value)
            return mask_text(value, values if reference else shared)
        if isinstance(value, dict):
            return {key: mask(part, key in _REFERENCE_FIELDS) for key, part in value.items()}
        return [mask(part) for part in value] if isinstance(value, (list, tuple)) else value

    return mask


class RecallMasker:
    """Mask one recall response and its diagnostics in place.

    A secret-like value is removed from the complete response. A plain word
    or a number, as in "password: winter", is removed only from the metadata
    of its own note, because the same word is usual in other notes.
    """

    def __init__(
        self,
        response: RecallResponse,
        diagnostics: dict[str, Any],
        *,
        sources: Callable[[list[str]], Sources] = lambda _: {},
    ) -> None:
        self.response = response
        self.diagnostics = diagnostics
        self._sources = sources
        self._shared: set[str] = set()
        self._by_note: dict[str, set[str]] = {}
        # One flag for each evidence item: masking changed its content.
        self.redacted: list[bool] = []

    def _learn(self, note: str, *texts: str) -> None:
        values = self._by_note.setdefault(note, set())
        for text in texts:
            for value in removed_values(text):
                values.add(value)
                if not _is_usual(value):
                    self._shared.add(value)

    def _values(self, note: str | None) -> set[str]:
        return self._shared | self._by_note.get(note or "", set())

    def _parts(self) -> Iterator[tuple[BaseModel, set[str], str]]:
        """Yield each item, the fields that can hold note text, and the note."""
        for item in (*self.response.evidence, *self.response.citations):
            yield item, set(type(item).model_fields) - _FIXED_FIELDS, item.memory_id
        for item in self.response.relationships:
            for side in ("source", "target"):
                names = [f"{side}_memory_id", f"{side}_path", f"{side}_label"]
                yield item, set(names), next(filter(None, map(vars(item).get, names)), "")

    def apply(self) -> bool:
        """Mask everything and return True when masking changed the response."""
        response = self.response
        before = response.model_dump_json(exclude={"query"})
        contents = [(item.text, item.heading) for item in response.evidence]
        sources = self._sources(sorted({item.memory_id for item in response.evidence}))
        for note, texts in sources.items():
            self._learn(note, *texts)
        parts = list(self._parts())
        for item, names, note in parts:
            self._learn(note, *(text for name in names if isinstance(text := getattr(item, name), str)))
        self._mask_diagnostics()
        for item, names, note in parts:
            values = self._values(note)
            for name in names:
                value = getattr(item, name)
                if name == "text":
                    value = masking.excerpt_masker(sources.get(note, ("",))[-1])(value)
                    # A slice comment repeats the slug of its heading.
                    value = _SLICE_COMMENT_LINE_RE.sub(
                        lambda match: mask_text(match.group(), values), value
                    )
                    value = mask_text(value, self._shared)
                elif isinstance(value, str):
                    value = mask_text(value, values)
                elif isinstance(value, list):
                    value = [mask_text(str(part), values) for part in value]
                setattr(item, name, value)
        self.redacted = [
            content != (item.text, item.heading)
            for content, item in zip(contents, response.evidence)
        ]
        response.warnings = [mask_text(warning, self._shared) for warning in response.warnings]
        return response.model_dump_json(exclude={"query"}) != before

    def _mask_diagnostics(self) -> None:
        """Mask the strings of the diagnostics, with the titles of other notes."""
        listed = re.findall(
            r'"memory_id": "([^"\\]+)"', json.dumps(self.diagnostics, default=str, ensure_ascii=False)
        )
        unknown = sorted(set(listed) - set(self._by_note))
        for note, (title, path, _) in self._sources(unknown).items():
            self._learn(note, title, path)

        def clean(value: Any, values: set[str]) -> Any:
            if isinstance(value, str):
                return mask_text(value, values)
            if isinstance(value, dict):
                note = value.get("memory_id")
                return {
                    key: clean(part, self._values(note) if key == "memory_id" else self._shared)
                    for key, part in value.items()
                }
            if isinstance(value, (list, tuple)):
                return [clean(part, values) for part in value]
            return value

        cleaned = clean(self.diagnostics, self._shared)
        self.diagnostics.clear()
        self.diagnostics.update(cleaned)


def reject_masked_references(*references: str | None) -> None:
    """Raise ValueError for a masked ID or path, which cannot select one item."""
    if any("[REDACTED_" in (reference or "") for reference in references):
        raise ValueError(
            "The ID contains a masked value, so it cannot select a memory. "
            "Recall again with include_secrets=True to get the full ID."
        )
