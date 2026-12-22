"""Secret masking for recall output.

Two passes find the spans of secret values in the original text, and the
output redacts the union of the spans:

1. The base rules. They are a fixed contract: a value that they redact always
   stays redacted. Do not change them to fix a missing key form.
2. The extended rules. They can only add spans, so a change here can never
   show a value that the base rules hide.

Each rule runs in linear time on long input.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass

SECRET_LABEL = "[REDACTED_SECRET]"


@dataclass(frozen=True, slots=True)
class SecretSpan:
    """A redacted part of a text."""

    start: int
    end: int
    label: str = SECRET_LABEL


# ---------------------------------------------------------------------------
# Base rules

_BASE_TOKEN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\b(?:gh[opusr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:"
            r"sk_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|AIza[0-9A-Za-z\-_]{35}"
            r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
            r")(?![A-Za-z0-9_-])"
        ),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(r"(?i)\b(?:Bearer\s+)(?P<value>[A-Za-z0-9._~+/=-]{16,})"),
        "[REDACTED_SECRET]",
    ),
)

_BASE_KEYS = (
    r"\b(?P<key>password|passwd|pwd|client[_-]?secret|api[_-]?key|access[_-]?token"
    r"|refresh[_-]?token|actorToken|secret[_-]?key|auth[_-]?token|secret|token)\b"
)
_BASE_KEY_RE = re.compile(r"(?i)" + _BASE_KEYS + r"['\"`]?\s*[:=](?![*_])")
_BASE_KEY_VALUE_RE = re.compile(
    rf"""(?ix)
    (?P<prefix>
        (?P<key_quote>['"`]?)
        {_BASE_KEYS}
        (?P=key_quote)
        \s*[:=]\s*
    )
    (?:
        "(?P<dval>(?:[^"\\\r\n]|\\.){{6,}})"
        | '(?P<sval>(?:[^'\\\r\n]|\\.){{6,}})'
        | `(?P<bval>[^`\r\n]{{6,}})`
        | (?P<uval>[^\s'"`,;}}{{]{{6,}})
    )
    """
)

_URL_PASSWORD_RE = re.compile(r"(?i)(?<=[a-z0-9+.-])://[^/\s:@]+:(?P<value>[^/\s@]+)@")
_URL_SCHEME_CHARACTER_RE = re.compile(r"(?i)[a-z0-9+.-]")
_URL_SCHEME_START_RE = re.compile(r"(?i)[a-z]")


def _url_password_spans(text: str) -> Iterator[SecretSpan]:
    """Yield the password of each URL such as ``scheme://user:password@host``.

    The matches are those of ``[a-z][a-z0-9+.-]*://[^/\\s:@]+:([^/\\s@]+)@``.
    That expression is quadratic on a long word, because each letter can
    start a scheme. This scan starts at "://" and then reads the scheme
    backward.
    """
    position = 0
    scheme_floor = 0
    while (match := _URL_PASSWORD_RE.search(text, position)) is not None:
        index = match.start() - 1
        while index >= scheme_floor and _URL_SCHEME_CHARACTER_RE.match(text, index):
            if _URL_SCHEME_START_RE.match(text, index):
                break
            index -= 1
        else:
            # No scheme letter: the next "://" can still start a URL.
            position = match.start() + 1
            continue
        yield SecretSpan(match.start("value"), match.end("value"))
        position = scheme_floor = match.end()


def _base_key_value_spans(text: str) -> Iterator[SecretSpan]:
    for match in _BASE_KEY_VALUE_RE.finditer(text):
        name = next(
            name for name in ("dval", "sval", "bval", "uval") if match.group(name) is not None
        )
        value = match.group(name)
        if value.startswith("[REDACTED_") and value.endswith("]"):
            continue
        if match.group("key").casefold() == "pwd" and value.startswith(("/", "./", "~/")):
            continue
        yield SecretSpan(match.start(name), match.end(name))


def _base_rule_spans(text: str) -> Iterator[list[SecretSpan]]:
    """Yield the spans of each base rule. The caller sends the next text."""
    for pattern, label in _BASE_TOKEN_RULES:
        group = "value" if "value" in pattern.groupindex else 0
        text = yield [
            SecretSpan(match.start(group), match.end(group), label)
            for match in pattern.finditer(text)
        ]
    text = yield list(_url_password_spans(text))
    yield list(_base_key_value_spans(text))


def _base_spans(original: str) -> list[SecretSpan]:
    """Return the spans that the base rules redact, as offsets of ``original``.

    Each rule reads the output of the rule before it, so a later rule can
    redact a value that holds an earlier label. ``edits`` maps the offsets of
    the current text to the offsets of the original text.
    """
    current = original
    # (current start, current end, original start, original end) of each label.
    edits: list[tuple[int, int, int, int]] = []
    spans: list[SecretSpan] = []

    def original_start(position: int) -> int:
        index = bisect_right(edits, position, key=lambda edit: edit[0]) - 1
        if index < 0:
            return position
        _, end, source_start, source_end = edits[index]
        return source_start if position < end else source_end + position - end

    def original_end(position: int) -> int:
        index = bisect_left(edits, position, key=lambda edit: edit[0]) - 1
        if index < 0:
            return position
        _, end, _, source_end = edits[index]
        return source_end if position <= end else source_end + position - end

    rules = _base_rule_spans(current)
    found = next(rules)
    while True:
        if found:
            mapped = [
                SecretSpan(original_start(span.start), original_end(span.end), span.label)
                for span in found
            ]
            spans = merge_spans([*spans, *mapped])
            current, edits = render(original, spans)
        try:
            found = rules.send(current)
        except StopIteration:
            return spans


def merge_spans(spans: list[SecretSpan]) -> list[SecretSpan]:
    """Return the union of the spans in order. Overlapping spans become one.

    The label of a union is the label of its longest span. For equal lengths,
    the later span of the input gives the label.
    """
    merged: list[tuple[SecretSpan, int]] = []
    for span in sorted(spans, key=lambda item: (item.start, -item.end)):
        if span.end <= span.start:
            continue
        length = span.end - span.start
        if merged and span.start < merged[-1][0].end:
            last, longest = merged[-1]
            merged[-1] = (
                SecretSpan(
                    last.start,
                    max(last.end, span.end),
                    span.label if length >= longest else last.label,
                ),
                max(length, longest),
            )
        else:
            merged.append((span, length))
    return [span for span, _ in merged]


def render(
    text: str, spans: list[SecretSpan]
) -> tuple[str, list[tuple[int, int, int, int]]]:
    parts: list[str] = []
    edits: list[tuple[int, int, int, int]] = []
    position = length = 0
    for span in spans:
        parts.extend((text[position : span.start], span.label))
        length += span.start - position
        edits.append((length, length + len(span.label), span.start, span.end))
        length += len(span.label)
        position = span.end
    parts.append(text[position:])
    return "".join(parts), edits


# ---------------------------------------------------------------------------
# Extended rules

# The key words of a secret value. Each item is a sequence of words. In
# text, the words of one key join with a space, "_", "-", or nothing, as in
# API key, api_key, api-key, apiKey, or APIKEY.
SECRET_KEY_TERMS: tuple[tuple[str, ...], ...] = (
    ("password",),
    ("passwd",),
    ("pwd",),
    ("passphrase",),
    ("client", "secret"),
    ("api", "key"),
    ("access", "token"),
    ("refresh", "token"),
    ("actor", "token"),
    ("secret", "key"),
    ("auth", "token"),
    ("private", "key"),
    ("shared", "access", "signature"),
    ("temporary", "download", "url"),
    ("x", "amz", "security", "token"),
    ("x", "amz", "credential"),
    ("x", "amz", "signature"),
    ("x", "goog", "credential"),
    ("x", "goog", "signature"),
    ("credential",),
    ("credentials",),
    ("signature",),
    ("tempauth",),
    ("cookies",),
    ("cookie",),
    ("skoid",),
    ("secret",),
    ("token",),
    ("sig",),
    ("jwt",),
)
# A key word starts at the start of a word, after "_", or at a camelCase
# step, as in DEPLOY_TOKEN and sampleApiKey. Markdown emphasis can surround the
# key or the key and its separator, as in **Password**: and **Password:**.
_STRICT_VALUE_KEYS = frozenset(
    {"signature", "sig", "cookie", "cookies", "jwt", "skoid", "tempauth"}
)
_SECRET_KEY_PATTERN = "|".join(
    r"[ \t_-]{0,2}".join(words)
    for words in sorted(SECRET_KEY_TERMS, key=lambda words: -len("".join(words)))
)
_KEY = (
    r"(?:(?<![A-Za-z0-9])|(?-i:(?<=[a-z0-9])(?=[A-Z])))(?P<key>"
    + _SECRET_KEY_PATTERN
    + r")(?!_{0,3}[A-Za-z0-9])['\"`*_]{0,4}\s*[:=](?:[*_]{1,3}(?=\s))?"
)
_KEY_RE = re.compile(r"(?i)" + _KEY)
# Percent-encoded query or fragment parameters inside nested URLs, such as
# ``?next=https%3A%2F%2Fhost%2Fpath%3Fsig%3D<value>``.
_URL_ENCODED_PARAM_RE = re.compile(
    r"(?i)(?:%3F|%26|%23)(?P<key>"
    + _SECRET_KEY_PATTERN
    + r")%3D(?P<value>(?:[^\s'\"`,;}{&%#]|%(?!26|23)[0-9A-Fa-f]{2}){6,})"
)
# A YAML block scalar: the value is in the deeper lines below the key.
_BLOCK_RE = re.compile(
    r"(?im)^(?P<indent>[ \t]*)(?![ \t])[^\r\n]*?" + _KEY
    + r"[ \t]*[|>][-+0-9]{0,2}[ \t]*(?:#[^\r\n]{0,200})?"
    r"(?:\r?\n[ \t]*(?=\r?\n))*\r?\n(?P=indent)[ \t]+"
    r"(?P<value>\S[^\r\n]*(?:(?:\r?\n[ \t]*(?=\r?\n))*\r?\n(?P=indent)[ \t]+\S[^\r\n]*)*)"
)
_WHITESPACE_RE = re.compile(r"\s*")
_QUOTED_VALUE_RE = re.compile(
    r"""\"(?P<d>(?:[^"\\\r\n]|\\.){6,})\"|'(?P<s>(?:[^'\\\r\n]|\\.){6,})'|`(?P<b>[^`\r\n]{6,})`"""
)
_VALUE_RE = re.compile(r"[^\s'\"`,;}{]{6,}")
# A password can have any character and any word, so "=" gives it the complete
# line. After ":", which is also usual in prose, it is one word.
_PASSWORD_KEY_RE = re.compile(r"pass(?:word|wd|phrase)|pwd")
_PASSWORD_LINE_RE = re.compile(r"[^\r\n]{6,}")
_PASSWORD_WORD_RE = re.compile(
    r"[^\s'\"`](?:[^\s'\"`]|[\"'](?=[^\s'\"`,;}{\]])){5,}"
)
# The base rules have the Bearer form of this header.
_BASIC_RE = re.compile(
    r"(?i)\bAuthorization['\"]?\s*[:=]\s*['\"]?(?:Basic|Negotiate|Token)\s+(?P<value>[A-Za-z0-9+/=_-]{6,})"
)
# Digest and Cookie header values span multiple parameters to the end of the line
# (or the closing quote when the header itself is quoted).
_DIGEST_HEADER_RE = re.compile(
    r"(?i)(?:"
    r"\bAuthorization['\"]?\s*[:=]\s*\"Digest[ \t]+(?P<dval>(?:[^\"\\\r\n]|\\.){6,})"
    r"|\bAuthorization['\"]?\s*[:=]\s*'Digest[ \t]+(?P<sval>[^'\r\n]{6,})"
    r"|'[A-Za-z-]{0,32}Authorization[ \t]*:[ \t]*Digest[ \t]+(?P<hsval>[^'\r\n]{6,})"
    r'|"[A-Za-z-]{0,32}Authorization[ \t]*:[ \t]*Digest[ \t]+(?P<hdval>(?:[^"\\\r\n]|\\.){6,})'
    r"|\bAuthorization['\"]?\s*[:=]\s*Digest[ \t]+(?P<uval>[^\r\n]{6,})"
    r")"
)
_COOKIE_HEADER_RE = re.compile(
    r"(?im)(?:"
    r"'(?:Set-)?Cookie:[ \t]+(?P<sval>[^'\r\n]{6,})"
    r'|"(?:Set-)?Cookie:[ \t]+(?P<dval>(?:[^"\\\r\n]|\\.){6,})'
    r"|(?:^|(?<=[\s(\[{]))(?:Set-)?Cookie:[ \t]+(?P<uval>[^\r\n]{6,})"
    r")"
)
# Extended URL credential forms: ``scheme://user@host`` (no password part) and
# protocol-relative ``//user:password@host``.
_URL_USER_ONLY_RE = re.compile(r"(?i)(?<=[a-z0-9+.-])://(?P<value>[^/\s:@?#]{6,})@")
_PROTOCOL_RELATIVE_PASSWORD_RE = re.compile(
    r"(?:^|(?<=[\s'\"(\[{]))//[^/\s:@]+:(?P<value>[^/\s@]{6,})@"
)
# A value position that holds the next key instead of a value. The rules find
# the value of that key on their own, so its name stays readable. A name with
# a digit can be a secret value, so it does not count as a name.
_NESTED_SECRET_KEY_RE = re.compile(r"(?i)[a-z_.-]{0,80}?" + _KEY)
_NESTED_QUOTED_KEY_RE = re.compile(r"(['\"`])[\w .-]{1,80}\1\s{0,8}[:=]")
_NESTED_LINE_KEY_RE = re.compile(
    r"[A-Za-z_.-]{1,80}(?:[ \t]{0,8}:(?:[ \t]+\S|[ \t]*[\r\n])|[ \t]{1,8}=[ \t]+\S)"
)
# A number of eight or more digits is not a usual limit, so it can be a secret.
_NUMBER_RE = re.compile(r"[+-]?(?:\d[.,_]*){1,7}%?")


def is_plain_value(value: str) -> bool:
    """Return True for a short number or plain words, which are not secret-like.

    A plain word has only letters, in lower case, in upper case, or with one
    capital at the start, such as "missing" or "Required".
    """
    words = value.strip().rstrip(".:!?)").split()
    return all(
        _NUMBER_RE.fullmatch(word)
        or (word.isalpha() and (word.islower() or word.isupper() or word.istitle()))
        for word in words
    )


def _is_token_like(value: str) -> bool:
    """Return True when ``value`` has a letter, a digit, and no '('."""
    return (
        any(ch.isalpha() for ch in value)
        and any(ch.isdigit() for ch in value)
        and "(" not in value
    )


def _extended_spans(text: str) -> Iterator[SecretSpan]:
    """Yield the values of spaced, prefixed, and compound secret keys.

    The scan finds each key first and then reads its value, so one value
    never hides the next key. Plain words and numbers are not values here,
    because such keys are also usual in messages and limits, as in
    "API key: missing" and MAX_TOKEN=100000. After a key of the base rules
    they are values. The base rules miss such a value when an outer key takes
    the inner key as its value, as in "secret:\\n  password: winter".
    """
    for match in _BASIC_RE.finditer(text):
        if not is_plain_value(match.group("value")):
            yield SecretSpan(*match.span("value"))
    for match in _DIGEST_HEADER_RE.finditer(text):
        group = str(match.lastgroup)
        value = match.group(group)
        if value.startswith("[REDACTED_") and value.endswith("]"):
            continue
        if not is_plain_value(value):
            yield SecretSpan(*match.span(group))
    for match in _COOKIE_HEADER_RE.finditer(text):
        group = str(match.lastgroup)
        value = match.group(group)
        if value.startswith("[REDACTED_") and value.endswith("]"):
            continue
        if _is_token_like(value) and not is_plain_value(value):
            yield SecretSpan(*match.span(group))
    for match in _URL_ENCODED_PARAM_RE.finditer(text):
        value = match.group("value")
        if is_plain_value(value):
            continue
        if match.group("key").casefold() in _STRICT_VALUE_KEYS and not _is_token_like(value):
            continue
        yield SecretSpan(*match.span("value"))
    position = 0
    scheme_floor = 0
    while (match := _URL_USER_ONLY_RE.search(text, position)) is not None:
        index = match.start() - 1
        while index >= scheme_floor and _URL_SCHEME_CHARACTER_RE.match(text, index):
            if _URL_SCHEME_START_RE.match(text, index):
                break
            index -= 1
        else:
            position = match.start() + 1
            continue
        value = match.group("value")
        if _is_token_like(value) and not is_plain_value(value):
            yield SecretSpan(*match.span("value"))
        position = scheme_floor = match.end()
    for match in _PROTOCOL_RELATIVE_PASSWORD_RE.finditer(text):
        if not is_plain_value(match.group("value")):
            yield SecretSpan(*match.span("value"))
    for match in _BLOCK_RE.finditer(text):
        value = match.group("value")
        if match.group("key").casefold() in _STRICT_VALUE_KEYS and not _is_token_like(value):
            continue
        yield SecretSpan(*match.span("value"))
    scanned = 0
    for match in _KEY_RE.finditer(text):
        gap = _WHITESPACE_RE.match(text, match.end())
        start = gap.end()
        if start >= len(text):
            return
        key = match.group().casefold()
        bare_key = match.group("key").casefold()
        if "pwd" in key and text.startswith(("/", "./", "~/"), start):
            continue
        later_line = "\n" in gap.group() or "\r" in gap.group()
        password = _PASSWORD_KEY_RE.search(key) is not None
        assigned = key.rstrip("*_").endswith("=") and text[start] != "="
        if text[start] in "'\"`":
            if _NESTED_QUOTED_KEY_RE.match(text, start):
                continue
            quoted = _QUOTED_VALUE_RE.match(text, start)
            if quoted is None:
                continue
            group = str(quoted.lastgroup)
            start, end = quoted.span(group)
            assigned = True
        else:
            # A key inside the last value has the same end, so a second scan
            # adds nothing.
            if start < scanned:
                continue
            if _NESTED_SECRET_KEY_RE.match(text, start) or (
                later_line and _NESTED_LINE_KEY_RE.match(text, start)
            ):
                continue
            value_re = _PASSWORD_LINE_RE if assigned else _PASSWORD_WORD_RE
            plain = (value_re if password else _VALUE_RE).match(text, start)
            if plain is None:
                continue
            end = scanned = plain.end()
        value = text[start:end]
        if value.startswith("[REDACTED_") and value.endswith("]"):
            continue
        if "pwd" in key and value.startswith(("/", "./", "~/")):
            continue
        if bare_key in _STRICT_VALUE_KEYS and not _is_token_like(value):
            continue
        if (
            is_plain_value(value.rstrip(",;"))
            and not (password and assigned)
            and not _BASE_KEY_RE.match(text, match.start())
        ):
            continue
        yield SecretSpan(start, end)


# ---------------------------------------------------------------------------


def secret_spans(text: str) -> list[SecretSpan]:
    """Return the spans of ``text`` that masking redacts, in order."""
    if not text:
        return []
    return merge_spans([*_extended_spans(text), *_base_spans(text)])


def mask_secrets_in_text(text: str) -> tuple[str, bool]:
    """Mask secret-like values in recall snippets while leaving stored data unchanged."""
    spans = secret_spans(text)
    return (render(text, spans)[0], True) if spans else (text, False)


# One noncharacter for each label. It marks a redacted character, so that the
# masked text has the same length and the same lines as the original text.
_BLANKS = {
    label: chr(0xFDD0 + index)
    for index, label in enumerate((SECRET_LABEL, "[REDACTED_TOKEN]", "[REDACTED_PRIVATE_KEY]"))
}


def excerpt_masker(
    source: str, *, spans: list[SecretSpan] | None = None
) -> Callable[[str], str]:
    """Return a function that masks an excerpt as ``source`` is masked.

    A cut can remove the key, the closing quote, or the header that shows a
    secret value. Thus the rules read the complete source, and each line of
    an excerpt takes the result. A line that is not in the source stays
    unchanged.
    """
    spans = secret_spans(source) if spans is None else spans
    if not spans:
        return lambda excerpt: excerpt
    parts: list[str] = []
    position = 0
    for span in spans:
        parts.append(source[position : span.start])
        parts.append(re.sub(r"\S", _BLANKS[span.label], source[span.start : span.end]))
        position = span.end
    masked = "".join((*parts, source[position:]))
    lines: dict[str, str] = {}
    for line, result in zip(source.splitlines(), masked.splitlines()):
        # Of equal lines, the redacted one counts.
        if lines.get(line, line) == line:
            lines[line] = result
        stripped = line.rstrip()
        if stripped != line and lines.get(stripped, stripped) == stripped:
            lines[stripped] = result.rstrip()

    def masked_line(line: str) -> str:
        if line in lines:
            return lines[line]
        # The excerpt can start or end inside a line.
        start = source.find(line)
        return masked[start : start + len(line)] if start >= 0 else line

    def mask(excerpt: str) -> str:
        text = "\n".join(map(masked_line, excerpt.split("\n")))
        for label, blank in _BLANKS.items():
            text = re.sub(rf"{blank}(?:\s*{blank})*", label, text)
        return text

    return mask
