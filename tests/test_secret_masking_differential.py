"""Masking hides every part of a text that the earlier masker hid, and more.

``_earlier_mask`` is a frozen copy of the complete earlier masker. The tests
compare the hidden characters of the original text, not the output text. All
values are synthetic.
"""

from __future__ import annotations

import itertools
import random
import re
import time

import pytest

from ai_memory_mcp.masking import _base_spans, render, secret_spans
from ai_memory_mcp.text import mask_secrets_in_text

VALUE = "SampleValue9876"

_EARLIER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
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
        re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
        r"\1[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)"),
        r"\1[REDACTED_SECRET]\3",
    ),
)

_EARLIER_KV_RE = re.compile(
    r"""(?ix)
    (?P<prefix>
        (?P<key_quote>['"`]?)
        \b(?P<key>
            password|passwd|pwd|client[_-]?secret|api[_-]?key|
            access[_-]?token|refresh[_-]?token|actorToken|
            secret[_-]?key|auth[_-]?token|secret|token
        )\b
        (?P=key_quote)
        \s*[:=]\s*
    )
    (?:
        "(?P<dval>(?:[^"\\\r\n]|\\.){6,})"
        | '(?P<sval>(?:[^'\\\r\n]|\\.){6,})'
        | `(?P<bval>[^`\r\n]{6,})`
        | (?P<uval>[^\s'"`,;}{]{6,})
    )
    """
)


def _earlier_mask(text: str) -> tuple[str, set[int]]:
    """Return the earlier output and the offsets of ``text`` that it hides.

    ``origins`` holds the original offset of each character of the current
    text, or -1 for a character of a label.
    """
    length = len(text)
    origins = list(range(length))

    def substitute(pattern: re.Pattern[str], replace) -> None:
        nonlocal text, origins
        parts: list[str] = []
        kept: list[int] = []
        position = 0
        for match in pattern.finditer(text):
            parts.append(text[position : match.start()])
            kept.extend(origins[position : match.start()])
            for piece, start in replace(match):
                parts.append(piece)
                kept.extend(
                    [-1] * len(piece) if start < 0 else origins[start : start + len(piece)]
                )
            position = match.end()
        parts.append(text[position:])
        kept.extend(origins[position:])
        text, origins = "".join(parts), kept

    def from_template(template: str):
        def replace(match: re.Match[str]):
            for piece in re.split(r"(\\\d)", template):
                if piece.startswith("\\"):
                    group = int(piece[1:])
                    yield match.group(group), match.start(group)
                elif piece:
                    yield piece, -1
        return replace

    def replace_value(match: re.Match[str]):
        for name in ("dval", "sval", "bval", "uval"):
            value = match.group(name)
            if value is None:
                continue
            if (value.startswith("[REDACTED_") and value.endswith("]")) or (
                match.group("key").casefold() == "pwd"
                and value.startswith(("/", "./", "~/"))
            ):
                yield match.group(0), match.start()
                return
            start, end = match.span(name)
            yield match.string[match.start() : start], match.start()
            yield "[REDACTED_SECRET]", -1
            yield match.string[end : match.end()], end
            return

    for pattern, template in _EARLIER_PATTERNS:
        substitute(pattern, from_template(template))
    substitute(_EARLIER_KV_RE, replace_value)
    return text, set(range(length)) - set(origins)


def _hidden(text: str) -> set[int]:
    return {
        offset for span in secret_spans(text) for offset in range(span.start, span.end)
    }


_KEYS = (
    "password", "PASSWORD", "passwd", "pwd", "client_secret", "client-secret",
    "clientSecret", "api_key", "api-key", "apiKey", "APIKEY", "access_token",
    "refresh-token", "actorToken", "secret_key", "auth_token", "secret", "token",
    "credential", "credentials", "private_key", "passphrase", "API key",
    "DEPLOY_TOKEN", "db.password", "x-api-key",
)
_KEY_QUOTES = ("", '"', "'", "`")
_SEPARATORS = (":", ": ", "=", " = ", " : ", ":\n  ", " =\n", "\n: ", ":\n\n  ", ":\r\n\t", ":\u00a0")
_VALUES = (
    VALUE, f'"{VALUE}"', f"'{VALUE}'", f"`{VALUE}`", f'"{VALUE} with words"',
    f"{VALUE}:", f"{VALUE}=tail", f"user:{VALUE}", f"name={VALUE}",
    f"a/b/{VALUE}", f"token={VALUE}", f"{VALUE}, next", f"{VALUE}; next",
    f"{VALUE}}}", f'"say \\"{VALUE}\\""', f"https://host.test/{VALUE}",
    f"https://user:{VALUE}@host.test/path",
)
_FRAMES = (
    "{}", "before {} after", "- {}\n- other: item", "{{{}}}", "export {}\nexport NAME=ok",
    "```\n{}\n```", "| {} |", "outer:\n  {}\n  other: plain",
    "token:\n  {}", "credentials:\n  {}", "credentials:\n  user: admin\n  {}", "password: {}",
)


def _corpus() -> list[str]:
    texts = [
        frame.format(f"{quote}{key}{quote}{separator}{value}")
        for frame, quote, key, separator, value in itertools.product(
            _FRAMES, _KEY_QUOTES, _KEYS, _SEPARATORS, _VALUES
        )
    ]
    texts.extend(
        (
            f"Authorization: Bearer {VALUE}{VALUE}",
            f"-----BEGIN {'PRIVATE'} KEY-----\n{VALUE}\n-----END PRIVATE KEY-----",
            f"-----BEGIN RSA {'PRIVATE'} KEY-----\n{VALUE}",
        )
    )
    return texts


def _assert_covers(text: str) -> bool:
    earlier, hidden = _earlier_mask(text)
    missing = hidden - _hidden(text)
    assert not missing, (text, earlier, mask_secrets_in_text(text)[0])
    return bool(hidden)


def test_every_character_that_the_earlier_masker_hid_stays_hidden() -> None:
    hidden = sum(_assert_covers(text) for text in _corpus())
    # The corpus must exercise the earlier masker, not skip it.
    assert hidden > 50_000


@pytest.mark.parametrize(
    "text",
    (
        'password: "secret: my long phrase"',
        "password:\n  QUJDREVGSEk= # comment",
        f"credentials:\n  db2.password: {VALUE}",
        f"credentials:\n  x2-api-key: {VALUE}",
        f'password: "secret: {VALUE} pass phrase"',
        f"api_key = {{private_key=Other1234refresh-token: actorToken{VALUE}",
        f"secret:\n  password: {VALUE}",
        f"token: 'password: {VALUE} and \\' more'",
        "token: missing",
        "Token: 100000",
        f"1://a:b://c:{VALUE}@host x://u:{VALUE}@b://v:{VALUE}@h",
    ),
)
def test_reported_forms_stay_hidden(text: str) -> None:
    assert _assert_covers(text)
    masked = mask_secrets_in_text(text)[0]
    assert VALUE not in masked
    assert "phrase" not in masked


_PIECES = (
    *("password", "token", "api_key", "API key", "private key", "DEPLOY_TOKEN", "secret",
      "credentials", "refresh-token", "actorToken", "pwd", "db2.", "x2-", "sampleApiKey"),
    *(":", "=", ": ", " = ", ":\n  ", "\n", "\r\n", " ", "\t", "\u00a0"),
    *('"', "'", "`", "\\", "{", "}", ",", ";", "#", "@", "://", "/", "-", "_", "."),
    *(VALUE, "Other1234", "missing", "100000", "my long phrase", "QUJDREVGSEk=", "[REDACTED_SECRET]"),
    *("Bearer ", "Bearer abcdefghij0123456789", "https://user:", "1://", "ghp_" + "a1" * 12,
      "sk-" + "b2" * 12, "-----BEGIN " + "PRIVATE KEY-----", "-----END " + "PRIVATE KEY-----"),
)


def test_random_texts_stay_hidden() -> None:
    generator = random.Random(20261215)
    hidden = 0
    for _ in range(40_000):
        text = "".join(generator.choices(_PIECES, k=generator.randint(2, 14)))
        hidden += _assert_covers(text)
        # The base pass alone gives the earlier output exactly.
        assert render(text, _base_spans(text))[0] == _earlier_mask(text)[0]
    assert hidden > 10_000


@pytest.mark.quiet
@pytest.mark.parametrize(
    "unit",
    (
        "a", "password:\n", "\n", "A_TOKEN=", 'A_TOKEN="', "A_TOKEN='x ", "API key: ",
        "A_PWD=/", "x://", "x://u:", "1://a:", "a.", "token", "api ", "Bearer ", "-", "_",
        "password: \"a\\", "A_PASSWORD=x ", "**token**", "token: |\n", "token: |\n  a\n", " \n", "\t", "token: | #",
        "token_", "A_PASSWORD: x;", "credentials:\n a", "eyJabcdefghij.",
        "//u:", "https://a", "%3Fsig%3D",
    ),
)
def test_masking_time_is_linear(unit: str) -> None:
    def seconds(size: int) -> float:
        text = "password:" + unit * (size // len(unit))
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            mask_secrets_in_text(text)
            best = min(best, time.perf_counter() - started)
        return best

    small, large = seconds(20_000), seconds(160_000)
    # Eight times the input. A quadratic rule needs 64 times the time.
    assert large < max(0.02, 24 * small)


@pytest.mark.parametrize(
    "text",
    (
        f"credentials:\n  password: {VALUE}",
        f"credentials:\n  password = {VALUE}",
        f"credentials:\n  'password': '{VALUE}'",
        f'credentials:\n  "password": "{VALUE}"',
        f"credentials:\n  username: admin-user\n  password: {VALUE}",
        f"secret:\n  password: {VALUE}",
        f"credentials:\n\n  private key: {VALUE}",
        f"credentials: password: {VALUE}",
        f"API key:\n  access token: {VALUE}",
        f"API key: {VALUE}",
        f"api  key: {VALUE}",
        f"private key: {VALUE}",
        f"client secret = {VALUE}",
        f"DEPLOY_TOKEN={VALUE}",
        f"Authorization: Basic {VALUE}=",
        f"curl -H 'Proxy-Authorization: basic {VALUE}' host",
        f'{{"Authorization": "Basic {VALUE}"}}',
        f'"DEPLOY_TOKEN": "{VALUE}"',
        f"sampleApiKey={VALUE}",
        f"STAGING_DB_PASSWORD={VALUE}",
        f"passphrase: {VALUE}",
        f'secret:\n  password: "{VALUE} spare"',
        *(f"{mark}{text} {VALUE}" for mark in ("**", "__", "*", "_", "***")
          for text in (f"Password:{mark}", f"API key{mark}:", f"DEPLOY_TOKEN:{mark}")),
    ),
)
def test_nested_and_compound_keys_hide_the_value(text: str) -> None:
    masked, changed = mask_secrets_in_text(text)
    assert changed
    assert VALUE not in masked


@pytest.mark.parametrize(
    "text",
    (
        "expectedToken=semicolon",
        "first_token=identifier",
        "MAX_TOKEN=100000",
        "MAX_TOKEN = 100_000",
        "API key: missing",
        "API key: Required for access",
        "Credentials: required for access",
        'first_token="end of input"',
        "private key: none.",
        "Authorization: Basic authentication is off.",
        "**Password:** required for access",
        "**Password**: required for access",
        "__API key:__ missing",
        "DB_PASSWORD: required, see the runbook",
        "if password == given:",
    ),
)
def test_a_plain_value_of_a_new_key_form_stays_readable(text: str) -> None:
    assert mask_secrets_in_text(text) == (text, False)


@pytest.mark.parametrize(
    "text",
    (
        f"https://files.example.invalid/item?sig={VALUE}",
        f"https://files.example.invalid/item?signature={VALUE}",
        f"https://files.example.invalid/item?X-Amz-Signature={VALUE}",
        f"https://files.example.invalid/item?X-Amz-Credential={VALUE}",
        f"https://files.example.invalid/item?X-Amz-Security-Token={VALUE}",
        f"https://files.example.invalid/item?X-Goog-Signature={VALUE}",
        f"https://files.example.invalid/item?X-Goog-Credential={VALUE}",
        f"https://files.example.invalid/item?tempauth={VALUE}",
        f"https://files.example.invalid/item?skoid={VALUE}",
        f"https://files.example.invalid/item?jwt={VALUE}",
        f"https://files.example.invalid/item?cookie={VALUE}",
        f"https://r.example.invalid/?next=https%3A%2F%2Ff.example.invalid%2Fi%3Fsig%3D{VALUE}",
        f"https://r.example.invalid/?next=https%3A%2F%2Ff.example.invalid%2Fi%3Ftoken%3D{VALUE}",
        f"https://r.example.invalid/?next=https%3A%2F%2Ff.example.invalid%2Fi%3Fsig%3D{VALUE}%26foo%3Dbar",
        "https://" + VALUE + "@" + "host.test/",
        "//user:" + VALUE + "@" + "host.test/",
        f"Cookie: {VALUE}",
        f"Cookie: session={VALUE}",
        f'{{"cookie": "{VALUE}"}}',
        f"cookies: {VALUE}",
        f"jwt: {VALUE}",
        f"shared_access_signature={VALUE}",
        f"SharedAccessSignature={VALUE}",
        f"tempauth: {VALUE}",
        f"temporaryDownloadUrl=https://f.example.invalid/{VALUE}",
        f"Authorization: Digest {VALUE}",
        f"Authorization: Negotiate {VALUE}",
        f"Authorization: Token {VALUE}",
        f"Cookie: theme=dark; session={VALUE}",
        f"Set-Cookie: theme=dark; Path=/; sid={VALUE}",
        f"Cookie: a=1; session={VALUE}",
        f"curl -H 'Cookie: lang=en; sid={VALUE}'",
        f'Authorization: Digest username="nora", nonce="{VALUE}", response="{VALUE}"',
        f'password: Wal"rus7{VALUE}',
        f"password: Wal\\rus7{VALUE}",
        f"password: Schl\u00fcssel7{VALUE}",
    ),
)
def test_extended_signed_url_cookie_auth_and_url_user_rules_hide_value(text: str) -> None:
    masked, changed = mask_secrets_in_text(text)
    assert changed
    assert VALUE not in masked


@pytest.mark.parametrize(
    "text",
    (
        "sig=normal",
        "signature: plain",
        "https://alice" + "@" + "host.test/",
        "Cookie: plain",
        "Authorization: Token expired",
        "Authorization: Digest plain",
        "Authorization: Negotiate required",
        "https://r.example.invalid/?next=https%3A%2F%2Ff.example.invalid%2Fi%3Fsig%3Dnormal",
        f"code={VALUE}",
        f"key={VALUE}",
        f"auth={VALUE}",
        f"state={VALUE}",
        "password: " + "Zq7L" + "!",
        "Authorization: Bearer " + "Zq7L" + "m2Xv",
        "https://host.example?email=nora" + "@" + "example.com",
        "https://host.example.com#nora" + "@" + "example.com",
        "https://nora.nair" + "@" + "bitbucket.example/team/repo.git",
        "ssh://deploy-bot" + "@" + "github.example/x",
        "sip://nora.nair" + "@" + "example.com",
        "cookie: chocolate-chip and oat",
        "cookies: third-party",
        "The cookie: SameSite=Lax is the default",
        "Signature: parse_args(argv, strict)",
        "signature = inspect.signature(handler)",
        "Signature: /s/Nora",
        "signature: 2026-12-01",
        "jwt: python-jose",
        "cookies = request.cookies.get(name)",
    ),
)
def test_extended_rules_keep_plain_values_ambiguous_keys_and_short_values_readable(
    text: str,
) -> None:
    assert mask_secrets_in_text(text) == (text, False)


def test_cookie_and_digest_headers_mask_full_header_value_without_breaking_quotes() -> None:
    masked_cookie, changed = mask_secrets_in_text(f"curl -H 'Cookie: lang=en; sid={VALUE}'")
    assert changed
    assert masked_cookie == "curl -H 'Cookie: [REDACTED_SECRET]'"

    masked_digest, changed = mask_secrets_in_text(
        f'{{"Authorization": "Digest username=\\"nora\\", nonce=\\"{VALUE}\\""}}'
    )
    assert changed
    assert VALUE not in masked_digest
    assert masked_digest.endswith('"}')


@pytest.mark.parametrize(
    ("text", "value"),
    (
        ("secret:\n  password: 93620188", "93620188"),
        ('secret:\n  password: "correct horse battery staple"', "horse"),
        ("DEPLOY_TOKEN=123456789123456789", "123456789"),
        # The value of a password key has no plain-word or separator exception.
        ('DB_PASSWORD="lunar river garden cedar"', "lunar"),
        ("DB_PASSWORD=lunar river, garden; cedar", "cedar"),
        ("user_passwd = 'lunar river'", "river"),
        ("password: S8!q;zK63!rp", "zK63"),
        ("DB_PASSWORD: S8!q,zK63!rp", "S8!q"),
    ),
)
def test_a_plain_value_of_a_base_key_or_a_long_number_is_hidden(text: str, value: str) -> None:
    masked, changed = mask_secrets_in_text(text)
    assert changed and value not in masked


@pytest.mark.parametrize("marker", ("|", "|-", ">+", ">2  # folded"))
@pytest.mark.parametrize("newline", ("\n", "\r\n"))
def test_a_yaml_block_below_a_secret_key_is_hidden(marker: str, newline: str) -> None:
    lines = ("db:", f"  password: {marker}", "    lunar river!", "", "    gate", "  user: sample")
    masked, _ = mask_secrets_in_text(newline.join(lines))
    assert masked == newline.join((*lines[:2], "    [REDACTED_SECRET]", lines[-1]))
    plain = "steps: |\n  Open the password page.\n"
    assert mask_secrets_in_text(plain) == (plain, False)


def test_a_passphrase_of_plain_words_is_hidden() -> None:
    assert mask_secrets_in_text('passphrase: "my long phrase"') == (
        'passphrase: "[REDACTED_SECRET]"', True
    )


def test_a_nested_key_stays_readable() -> None:
    masked, _ = mask_secrets_in_text(
        f"credentials:\n  username: admin-user\n  password: {VALUE}\n"
    )
    assert masked == (
        "credentials:\n  username: admin-user\n  password: [REDACTED_SECRET]\n"
    )


@pytest.mark.parametrize(
    "text",
    (
        "The token bucket holds 4000 entries.",
        "tokenizer: wordpiece",
        "keyboard: qwertyuiop",
        "Rotate the API key every ninety days.",
        "pwd=/srv/app/current",
    ),
)
def test_plain_text_stays(text: str) -> None:
    assert mask_secrets_in_text(text) == (text, False)
