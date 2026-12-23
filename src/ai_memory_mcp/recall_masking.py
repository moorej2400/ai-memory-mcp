"""Removal of secret values from a complete recall response.

Masking removes a secret value from the text where the value follows its key.
The same value can also be in metadata that comes from that text: a slice ID
from a heading, or a file name from a title. This module first
collects the values that masking removes and then removes every form of them
from all strings of the response.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from pydantic import BaseModel

from . import masking
from .masking import SECRET_KEY_TERMS, SecretSpan, is_plain_value
from .models import RecallResponse

# Evidence and citation fields with a fixed vocabulary, a digest, or a source
# name. They never come from note text.
_FIXED_FIELDS = frozenset(
    {"evidence_class", "slice_kind", "slice_status", "slice_sha256", "occurred_at",
     "source_id", "updated", "date_scope"}
)
_SLICE_COMMENT_LINE_RE = re.compile(r"(?m)^[ \t]*%%[ \t]*slice:.*$")
# The title, the path, and the complete text of each note or artifact.
Sources = Mapping[str, tuple[str, ...]]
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


def mask_text(
    text: str,
    values: Iterable[str] = (),
    *,
    base_spans: list[SecretSpan] | None = None,
) -> str:
    """Mask ``text`` and remove every spelling of ``values`` from it."""
    found = masking.secret_spans(text) if base_spans is None else base_spans
    spans = [*found, *_value_spans(text, frozenset(values))]
    return masking.render(text, masking.merge_spans(spans))[0]


def removed_values(text: str, *, spans: list[SecretSpan] | None = None) -> set[str]:
    """Return the values that masking removes from ``text``, one for each line."""
    found = masking.secret_spans(text) if spans is None else spans
    return {
        line.strip()
        for span in found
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


def payload_sources(payload: Any) -> list[str]:
    """Return unescaped text sources from ``payload`` for ``note_masker``."""
    if payload is None:
        return []
    sources: list[str] = [json.dumps(payload, ensure_ascii=False)]

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str):
                    sources.append(f"{key}: {value}")
                    if '"' in value or "\\" in value:
                        sources.append(f"{key}={value}")
                    sources.append(value)
                else:
                    _walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            sources.append(node)

    _walk(payload)
    return sources


class RecallMasker:
    """Mask one recall response in place.

    A secret-like value is removed from the complete response. A plain word
    or a number, as in "password: winter", is removed only from the metadata
    of its own note, because the same word is usual in other notes.
    """

    def __init__(
        self,
        response: RecallResponse,
        *,
        sources: Callable[[list[str]], Sources] = lambda _: {},
    ) -> None:
        self.response = response
        self._sources = sources
        self._shared: set[str] = set()
        self._by_note: dict[str, set[str]] = {}
        self._span_cache: dict[str, list[SecretSpan]] = {}

    def _spans(self, text: str) -> list[SecretSpan]:
        spans = self._span_cache.get(text)
        if spans is None:
            spans = masking.secret_spans(text)
            self._span_cache[text] = spans
        return spans

    def _learn(self, note: str, *texts: str) -> None:
        values = self._by_note.setdefault(note, set())
        for text in texts:
            for value in removed_values(text, spans=self._spans(text)):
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
        self._span_cache.clear()
        sources = self._sources(sorted({item.memory_id for item in response.evidence}))
        for note, texts in sources.items():
            self._learn(note, *texts)
        parts = list(self._parts())
        for item, names, note in parts:
            self._learn(note, *(text for name in names if isinstance(text := getattr(item, name), str)))
        excerpt_maskers: dict[str, list[Callable[[str], str]]] = {}
        for note, texts in sources.items():
            maskers = [
                masking.excerpt_masker(body, spans=spans)
                for body in texts[2:]
                if body and (spans := self._spans(body))
            ]
            if maskers:
                excerpt_maskers[note] = maskers
        changed = False
        has_redaction = False

        def _record(original_value: Any, masked_value: str) -> str:
            nonlocal changed, has_redaction
            if masked_value != original_value:
                changed = True
            if "[REDACTED_" in masked_value:
                has_redaction = True
            return masked_value

        for item, names, note in parts:
            values = self._values(note)
            for name in names:
                original = getattr(item, name)
                value = original
                if name == "text":
                    for mask_excerpt in excerpt_maskers.get(note, ()):
                        value = mask_excerpt(value)
                    # A slice comment repeats the slug of its heading.
                    value = _SLICE_COMMENT_LINE_RE.sub(
                        lambda match: mask_text(match.group(), values), value
                    )
                    value = _record(
                        original,
                        mask_text(value, self._shared, base_spans=self._spans(value)),
                    )
                elif isinstance(value, str):
                    value = _record(
                        original,
                        mask_text(value, values, base_spans=self._spans(value)),
                    )
                elif isinstance(value, list):
                    value = [
                        _record(
                            part,
                            mask_text(str(part), values, base_spans=self._spans(str(part))),
                        )
                        for part in value
                    ]
                setattr(item, name, value)
        response.warnings = [
            _record(
                warning,
                mask_text(warning, self._shared, base_spans=self._spans(warning)),
            )
            for warning in response.warnings
        ]
        return changed or has_redaction

def reject_masked_references(*references: str | None) -> None:
    """Raise ValueError for a masked ID or path, which cannot select one item."""
    if any("[REDACTED_" in (reference or "") for reference in references):
        raise ValueError(
            "The ID contains a masked value, so it cannot select a memory. "
            "Recall again with include_secrets=True to get the full ID."
        )
