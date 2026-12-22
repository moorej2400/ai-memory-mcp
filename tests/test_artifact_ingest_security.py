from __future__ import annotations

import json
import sqlite3
from io import BytesIO
from urllib.parse import quote

import pytest

from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService


def _batch_with_source_payload(source_payload: dict[str, object]) -> BytesIO:
    manifest = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "security-batch-1",
        "source": "chat-source",
        "source_instance": "workspace",
        "observed_at": "2026-01-02T12:00:00Z",
        "event_count": 1,
    }
    event = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": "message",
        "operation": "upsert",
        "external_id": "message-1",
        "payload": {
            "text": "Neutral message text.",
            "content_format": "plain",
            "source_payload": source_payload,
        },
    }
    raw = "\n".join(json.dumps(value) for value in (manifest, event)) + "\n"
    return BytesIO(raw.encode())


def _batch_with_events(
    batch_id: str,
    events: list[dict[str, object]],
) -> BytesIO:
    manifest = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": batch_id,
        "source": "chat-source",
        "source_instance": "workspace",
        "observed_at": "2026-01-02T12:00:00Z",
        "event_count": len(events),
    }
    lines = [json.dumps(manifest)]
    for event in events:
        lines.append(
            json.dumps(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    **event,
                }
            )
        )
    return BytesIO(("\n".join(lines) + "\n").encode("utf-8"))


@pytest.mark.parametrize(
    "source_payload",
    [
        {"accessToken": "secret-value"},
        {"apiKey": "secret-value"},
        {"token": "secret-value"},
        {"x-amz-signature": "secret-value"},
        {"encryptedToken": "secret-value"},
        {"temporaryDownloadUrl": "https://files.example.invalid/item"},
        {"url": "https://user:secret-value@127.0.0.1/item"},
        {
            "text": (
                "Download https://files.example.invalid/item?"
                "X-Amz-Signature=secret-value now."
            )
        },
        {
            "text": (
                "[open](//files.example.invalid/item?tempauth=secret-value)"
            )
        },
        {
            "text": (
                "[open](//files.example.invalid/item?view=1"
                "&amp;refresh_token=secret-value)"
            )
        },
        {
            "text": (
                "//redirect.example.invalid/open?next="
                "%2F%2Ffiles.example.invalid%2Fitem%3Fsig%3Dsecret-value"
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?next="
                "https%3A%2F%2Ffiles.example.invalid%2Fitem%3Fsig%3Dsecret-value"
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?next="
                "%2Fitem%3Fsig%3Dsecret-value"
            )
        },
        {"url": ("https://meet.example.invalid/#/recap?tempauth=secret-value")},
        {"url": "https://files.example.invalid/item?refresh_token=secret-value"},
        {"url": "https://files.example.invalid/item?cookie=secret-value"},
        {"url": "https://files.example.invalid/item#cookies=secret-value"},
        {
            "url": (
                "https://files.example.invalid/item?view=1"
                "&amp;credentials=secret-value"
            )
        },
        {"url": "https://files.example.invalid/item?jwt=secret-value"},
        {"url": "https://files.example.invalid/item#api_key=secret-value"},
        {
            "url": (
                "https://redirect.example.invalid/open?next="
                "https%3A%2F%2Ffiles.example.invalid%2Fitem%3Fid_token%3Dsecret-value"
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?next="
                "https%3A%2F%2Ffiles.example.invalid%2Fitem%3Fsecret%3Dsecret-value"
            )
        },
        {
            "url": (
                "https://meet.example.invalid/callback#"
                "access_token=secret-value&state=stable"
            )
        },
        {
            "url": (
                "https://files.example.invalid/item?view=1"
                "&amp;sig=secret-value"
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?next="
                "https%3A%2F%2Ffiles.example.invalid%2Fitem%3Fview%3D1"
                "%26amp%3Brefresh_token%3Dsecret-value"
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?state="
                + quote(json.dumps({"refresh_token": "secret-value"}), safe="")
            )
        },
        {
            "url": (
                "https://files.example.invalid/#"
                + quote(json.dumps({"refresh_token": "secret-value"}), safe="")
            )
        },
        {
            "url": (
                "https://files.example.invalid/#"
                + quote(
                    quote('{"refresh_token":"secret-value"}', safe=""),
                    safe="",
                )
            )
        },
        {
            "url": (
                "https://files.example.invalid/#state:"
                + quote('{"api_key":"secret-value"}', safe="")
            )
        },
        {
            "url": (
                "https://redirect.example.invalid/open?state="
                + quote(
                    quote('{"api-key":"secret-value"}', safe=""),
                    safe="",
                )
            )
        },
        {
            "url": "https://redirect.example.invalid/open?next="
            + quote(
                quote(
                    quote(
                        quote(
                            "https://files.example.invalid/item?"
                            "tempauth=secret-value"
                        ),
                        safe="",
                    ),
                    safe="",
                ),
                safe="",
            )
        },
        {"text": "/download?token=secret-value"},
        {"text": "[open](/download?cookie=secret-value)"},
        {"text": '<a href="/download?credentials=secret-value">open</a>'},
        {"text": "files.example.invalid/download?jwt=secret-value"},
        {"url": r"https:\\files.example.invalid\item?token=secret-value"},
        {"url": r"https:/\files.example.invalid\item?cookie=secret-value"},
        {
            "url": quote(
                r"https:\files.example.invalid\item?jwt=secret-value",
                safe="",
            )
        },
        {
            "url": "https://redirect.example.invalid/open?next="
            + quote(
                r"https:\files.example.invalid\item?secret=secret-value",
                safe="",
            )
        },
        {"text": "Authorization: Bearer private-token-marker"},
        {"text": "Authorization: Digest private-digest-marker"},
        {"text": "Authorization&#58; Bearer private-html-auth-marker"},
        {"text": "Cookie: sessionid=private-cookie-marker"},
        {"text": "Cookie&#58; sessionid=private-html-cookie-marker"},
        {"text": "refresh_token: private-refresh-marker"},
        {"text": "refresh_token&#61;private-html-refresh-marker"},
        {"text": '{"refresh_token":"private-json-marker"}'},
        {"text": 'state: {"refresh_token":"private-state-marker"}'},
        {
            "text": quote(
                '{"refresh_token":"private-encoded-json-marker"}',
                safe="",
            )
        },
    ],
)
def test_jsonl_parser_accepts_nested_capability_material(
    source_payload: dict[str, object],
) -> None:
    parsed = read_artifact_batch(_batch_with_source_payload(source_payload))
    assert parsed.manifest.batch_id == "security-batch-1"
    assert parsed.events[0].payload.source_payload == source_payload


def test_jsonl_parser_accepts_benign_embedded_urls() -> None:
    backslash_url = r"https:\docs.example.invalid\guide?section=intake"
    parsed = read_artifact_batch(
        _batch_with_source_payload(
            {
                "text": "Read https://docs.example.invalid/guide?section=intake.",
                "backslash_url": backslash_url,
                "redirect": (
                    "https://redirect.example.invalid/open?next="
                    "https%3A%2F%2Fdocs.example.invalid%2Fguide%3Fsection%3Dintake"
                ),
            }
        )
    )

    assert parsed.manifest.batch_id == "security-batch-1"
    assert parsed.events[0].payload.source_payload["backslash_url"] == backslash_url


def _synth_password() -> str:
    return "trident" + "Pass9988!x"


def _synth_api_key() -> str:
    return "sk-" + "proj-" + "9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d"


def _synth_jwt() -> str:
    return (
        "eyJ"
        + "hbGciOiJSUzI1NiJ9."
        + "Q7x9LmN2pK4vR8tY6wZ1bC3dF5gH0jM."
        + "sig9876543210abcdef"
    )


def _synth_conn_password() -> str:
    return "pgVault" + "7744!z"


def _synth_url_password() -> str:
    return "webVault" + "5533!q"


def _synth_sig() -> str:
    return "AbCdEfGhIjKlMnOpQrStUvWxYz" + "0123456789"


def _synth_pem_body() -> str:
    return "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC"


def _synth_private_key() -> str:
    return (
        "-----BEGIN "
        + "PRIVATE KEY-----\n"
        + _synth_pem_body()
        + "\n-----END "
        + "PRIVATE KEY-----"
    )


@pytest.mark.parametrize(
    "case_id,query,text,source_payload,raw_needle",
    [
        (
            "password-eq",
            "Kestrel staging password",
            f"Kestrel staging password={_synth_password()}",
            {},
            _synth_password(),
        ),
        (
            "password-colon",
            "Kestrel ops password",
            f"Kestrel ops password: {_synth_password()} for deploy",
            {},
            _synth_password(),
        ),
        (
            "api-key",
            "Falcon billing api key",
            f"Falcon billing api_key={_synth_api_key()}",
            {"api_key": _synth_api_key()},
            _synth_api_key(),
        ),
        (
            "bearer-header",
            "Osprey gateway bearer",
            f"Osprey gateway Authorization: Bearer {_synth_jwt()}",
            {},
            _synth_jwt(),
        ),
        (
            "json-password",
            "Harrier config password",
            f'Harrier config {{"service":"billing","password":"{_synth_password()}"}}',
            {"nested": {"password": _synth_password()}},
            _synth_password(),
        ),
        (
            "connection-string",
            "Merlin postgres database",
            f"Merlin postgres postgresql://svc_user:{_synth_conn_password()}@db.example.invalid:5432/app",
            {},
            _synth_conn_password(),
        ),
        (
            "url-user-password",
            "Peregrine archive download",
            f"Peregrine archive https://ops_user:{_synth_url_password()}@files.example.invalid/report.pdf",
            {},
            _synth_url_password(),
        ),
        (
            "signed-url-sig",
            "Condor signed blob",
            f"Condor signed blob https://storage.example.invalid/blob?sv=2024&sig={_synth_sig()}",
            {"url": f"https://storage.example.invalid/blob?X-Amz-Signature={_synth_sig()}"},
            _synth_sig(),
        ),
        (
            "signed-url-token",
            "Albatross signed blob",
            f"Albatross signed blob https://storage.example.invalid/blob?token={_synth_sig()}",
            {},
            _synth_sig(),
        ),
        (
            "private-key",
            "Goshawk deploy key",
            f"Goshawk deploy key:\n{_synth_private_key()}",
            {},
            _synth_pem_body(),
        ),
        (
            "cookie-header",
            "Plover session cookie",
            f"Plover session header Cookie: session={_synth_sig()}",
            {"cookie": _synth_sig()},
            _synth_sig(),
        ),
        (
            "token-expired-prose",
            "Sparrow session status",
            "Sparrow session status\ntoken: expired",
            {},
            "expired",
        ),
    ],
)
def test_secret_artifacts_store_raw_and_recall_masks_by_default(
    artifact_settings: Settings,
    case_id: str,
    query: str,
    text: str,
    source_payload: dict[str, object],
    raw_needle: str,
) -> None:
    batch = read_artifact_batch(
        _batch_with_events(
            f"batch-{case_id}",
            [
                {
                    "entity": "conversation",
                    "external_id": f"conv-{case_id}",
                    "operation": "upsert",
                    "source_updated_at": "2026-01-02T10:00:00Z",
                    "payload": {"title": f"Room {case_id}"},
                },
                {
                    "entity": "message",
                    "external_id": f"msg-{case_id}",
                    "operation": "upsert",
                    "parent": {"entity": "conversation", "external_id": f"conv-{case_id}"},
                    "source_updated_at": "2026-01-02T10:01:00Z",
                    "payload": {
                        "text": text,
                        "content_format": "plain",
                        "occurred_at": "2026-01-02T10:01:00Z",
                        "source_payload": source_payload,
                    },
                },
            ],
        )
    )
    receipt = ingest_artifact_batch(artifact_settings, batch)
    assert receipt.accepted == 2

    with sqlite3.connect(artifact_settings.artifact_db) as conn:
        row = conn.execute(
            "SELECT text_content, payload_json FROM artifacts WHERE external_id = ?",
            (f"msg-{case_id}",),
        ).fetchone()
    assert row is not None
    assert row[0] == text
    assert raw_needle in row[0]
    if source_payload:
        assert json.loads(row[1])["source_payload"] == source_payload

    service = MemoryService(artifact_settings)
    assert service.sync().ok

    default_res = service.recall(query, limit=5)
    assert default_res.evidence
    assert raw_needle not in default_res.model_dump_json()
    assert "[REDACTED_" in default_res.model_dump_json()
    assert any("include_secrets" in warning for warning in default_res.warnings)

    unmasked_res = service.recall(query, limit=5, include_secrets=True)
    assert raw_needle in "\n".join(item.text for item in unmasked_res.evidence)


def test_explicit_redact_and_delete_events_still_remove_stored_secrets(
    artifact_settings: Settings,
) -> None:
    secret_a = "redact" + "Secret1122!"
    secret_b = "delete" + "Secret3344!"
    initial = read_artifact_batch(
        _batch_with_events(
            "batch-lifecycle-initial",
            [
                {
                    "entity": "conversation",
                    "external_id": "conv-lifecycle",
                    "operation": "upsert",
                    "source_updated_at": "2026-01-02T10:00:00Z",
                    "payload": {"title": "Lifecycle Room"},
                },
                {
                    "entity": "message",
                    "external_id": "msg-to-redact",
                    "operation": "upsert",
                    "parent": {"entity": "conversation", "external_id": "conv-lifecycle"},
                    "source_updated_at": "2026-01-02T10:01:00Z",
                    "payload": {"text": f"Raven redact password={secret_a}"},
                },
                {
                    "entity": "message",
                    "external_id": "msg-to-delete",
                    "operation": "upsert",
                    "parent": {"entity": "conversation", "external_id": "conv-lifecycle"},
                    "source_updated_at": "2026-01-02T10:02:00Z",
                    "payload": {"text": f"Crow delete password={secret_b}"},
                },
            ],
        )
    )
    assert ingest_artifact_batch(artifact_settings, initial).accepted == 3

    followup = read_artifact_batch(
        _batch_with_events(
            "batch-lifecycle-remove",
            [
                {
                    "entity": "message",
                    "external_id": "msg-to-redact",
                    "operation": "redact",
                    "source_updated_at": "2026-01-02T11:00:00Z",
                    "payload": {"reason": "Source privacy request"},
                },
                {
                    "entity": "message",
                    "external_id": "msg-to-delete",
                    "operation": "delete",
                    "source_updated_at": "2026-01-02T11:01:00Z",
                },
            ],
        )
    )
    receipt = ingest_artifact_batch(artifact_settings, followup)
    assert receipt.redactions == 1
    assert receipt.tombstones == 1

    service = MemoryService(artifact_settings)
    assert service.sync().ok
    assert secret_a not in service.recall("Raven redact", include_secrets=True).model_dump_json()
    assert secret_b not in service.recall("Crow delete", include_secrets=True).model_dump_json()


def test_jsonl_parser_accepts_plain_discussion_of_security_fields() -> None:
    parsed = read_artifact_batch(
        _batch_with_source_payload(
            {
                "text": (
                    "The refresh_token field is not stored. "
                    "The Authorization header is required.\n"
                    "Auth: review completed.\n"
                    "Rotate the token: use the security page.\n"
                    "Use key: value in this example."
                )
            }
        )
    )

    assert parsed.manifest.batch_id == "security-batch-1"
