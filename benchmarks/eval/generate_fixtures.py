"""Generate the graded retrieval evaluation contract.

This script writes the synthetic vault, the raw artifact batches, and the
graded cases for ``ai-memory-retrieval-eval``. All names, projects, people,
hosts, and identifiers are invented. The written files are the contract; the
lock file (``eval-lock.json``) pins their SHA-256 digest.

Run it only when the contract must change on purpose, then refresh the lock:

    PYTHONPATH=src python benchmarks/eval/generate_fixtures.py
    PYTHONPATH=src python -m ai_memory_mcp.retrieval_eval --refresh-lock

Do not regenerate the contract during ranking work.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
VAULT = ROOT / "fixtures" / "vault"
SOURCES = ROOT / "fixtures" / "sources"
PRIVATE_SOURCE = SOURCES / "private"
ARTIFACTS = ROOT / "fixtures" / "artifacts.json"
CASES_PATH = ROOT / "cases.json"

NOTES: list[dict[str, Any]] = []
HIDDEN_PATHS = [
    "private/Projects/Restricted",
    "private/Projects/Halyard/Restricted",
    "private/Projects/Wicket/Restricted",
    "private/References/Restricted",
]


def note(
    path: str,
    memory_id: str,
    title: str,
    body: str,
    *,
    source: str = "vault",
    record_type: str = "note",
    kind: str = "fact",
    scope: tuple[str, str] | None = None,
    primary_scope: bool = False,
    status: str = "active",
    updated: str = "2026-11-15",
    identifiers: tuple[str, ...] = (),
    related: tuple[str, ...] = (),
    supersedes: tuple[str, ...] = (),
    superseded_by: str | None = None,
    tags: tuple[str, ...] = (),
    aliases: tuple[str, ...] = (),
    related_projects: tuple[str, ...] = (),
) -> None:
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {json.dumps(title)}",
        "type: memory",
        f"record_type: {record_type}",
        f"kind: {kind}",
        "domain: work",
        f"status: {status}",
        "created: 2026-06-01",
        f"updated: {updated}",
    ]
    if scope is not None:
        if primary_scope:
            lines.extend(
                ["primary_scope:", f"  kind: {scope[0]}", f"  id: {scope[1]}"]
            )
        else:
            lines.extend([f"scope_kind: {scope[0]}", f"scope_id: {scope[1]}"])
    if identifiers:
        lines.append("identifiers:")
        lines.extend(f"  - {value}" for value in identifiers)
    if aliases:
        lines.append("aliases:")
        lines.extend(f"  - {json.dumps(value)}" for value in aliases)
    if related_projects:
        lines.append("related_projects:")
        lines.extend(f"  - {value}" for value in related_projects)
    if related:
        lines.append("related:")
        lines.extend(f'  - "[[{value}]]"' for value in related)
    if supersedes:
        lines.append("supersedes:")
        lines.extend(f'  - "{value}"' for value in supersedes)
    if superseded_by:
        lines.append(f"superseded_by: {superseded_by}")
    if tags:
        lines.append("tags:")
        lines.extend(f"  - {value}" for value in tags)
    lines.extend(["provenance:", "  - source: synthetic", f"    reference: eval:{memory_id}"])
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    NOTES.append({"source": source, "path": path, "memory_id": memory_id, "text": "\n".join(lines)})


# ---------------------------------------------------------------------------
# Halyard: payments ledger
# ---------------------------------------------------------------------------
HAL = ("project", "halyard")
note(
    "Projects/Halyard/README.md",
    "proj-halyard-readme",
    "Halyard",
    """
Halyard is the double-entry payments ledger. It accepts postings from checkout and payouts, keeps balances per account, and publishes settled postings for finance exports.

## Overview

Halyard replaced the spreadsheet-driven settlement process in 2025. Every money movement becomes two postings that must net to zero. Balances are derived projections and are never edited by hand.

## Architecture

### Components

- **posting-api** accepts signed posting requests over gRPC on port 8443.
- **ledger-writer** validates postings and appends them to the `ledger_main` Postgres database.
- **reconciler** compares ledger totals with processor settlement files.

### Data flow

Postings land on the `ledger.postings.v2` topic of the shared event log before the writer commits them. See [[Queue Backend 2026]] for the log choice and its retention.

## Local Setup

Run `make dev-up` from `services/halyard`. The compose file is `services/halyard/compose.dev.yml`. The local posting API listens on port 8081 and the admin UI listens on port 8082. Seed accounts load from `services/halyard/fixtures/accounts.csv`.

## Configuration

Settings live in `services/halyard/config/ledger.toml`.

| Key | Default | Meaning |
| --- | --- | --- |
| posting_batch_size | 500 | Postings per writer transaction |
| skew_tolerance_ms | 250 | Allowed clock skew between posting and commit |
| idempotency_ttl_hours | 24 | How long idempotency keys are remembered |

## Deploy

Halyard ships through [[Shipwright]] in rings: canary, then 25 percent, then everyone. Run `shipwright deploy halyard --ring canary` and wait for the canary health gate, which is 15 minutes without `LedgerSkewHigh`.

## Rollback

1. Pause reconciliation first with `halyardctl reconciler pause` so it does not report a false mismatch.
2. Run `shipwright rollback halyard --to previous`.
3. Confirm the writer lag returns below 2 seconds on the overview dashboard.
4. Resume with `halyardctl reconciler resume`.

Never roll back across a schema migration without the migration's down script. Ask in the ledger channel first.

## Reconciliation

The reconciler runs nightly at 01:00 UTC and writes a mismatch report to `reports/reconciliation/<date>.csv`. Mismatches above 0.01 percent open an incident automatically.

## Observability

- Overview dashboard: https://grafana.example.invalid/d/halyard-overview
- Alerts: `LedgerSkewHigh`, `WriterLagHigh`, `ReconMismatch`
- Logs carry the posting id in the `pid` field.

## Ownership

Owner: [[Dana Okafor]]. Team: [[Team Ledger]]. Escalation goes to the ledger primary rota.

## FAQ

### Why can I not edit a balance?

Balances are projections of postings. Write a correcting posting pair instead, and reference the original posting id.

### Where do currency rules live?

See [[Currency Rounding]].
""",
    record_type="reference",
    kind="hub",
    scope=HAL,
    tags=("project", "payments"),
    related=("Dana Okafor", "Team Ledger", "Shipwright", "Currency Rounding"),
)
note(
    "Projects/Halyard/Runbooks/Ledger Skew Runbook.md",
    "hal-runbook-skew",
    "Ledger Skew Runbook",
    """
Use this runbook when the writer rejects postings with `E_LEDGER_SKEW` or when the `LedgerSkewHigh` alert fires.

## Symptoms

- Posting requests fail with `E_LEDGER_SKEW: posting timestamp outside tolerance`.
- Writer lag climbs while the posting API stays healthy.

## Diagnosis

1. Compare the host clock offset on the writer nodes with `chronyc tracking`.
2. Check whether one upstream producer sends stale timestamps; the `producer` label on the alert names it.

## Mitigation

- Restart time sync on the drifting node and drain it from the writer pool.
- Do not raise `skew_tolerance_ms` above 1000; finance exports assume ordered postings.

## Escalation

Escalate to [[Team Ledger]] through the primary rota if the skew persists for more than 20 minutes.
""",
    record_type="runbook",
    kind="procedure",
    scope=HAL,
    related=("Halyard", "Team Ledger"),
    tags=("runbook",),
)
note(
    "Projects/Halyard/Decisions/Idempotency Keys.md",
    "hal-dec-idempotency",
    "Idempotency Keys for Postings",
    """
Decision record for HAL-204.

## Context

Checkout retries a posting call when the network drops. Without protection, one purchase can create two ledger entries.

## Decision

Every posting request carries a client-supplied idempotency key. The writer stores the key with the resulting posting ids for 24 hours. A repeated key returns the stored result instead of writing again.

## Consequences

- Clients must generate keys per business operation, not per HTTP attempt.
- Keys expire after `idempotency_ttl_hours`; later duplicates are caught only by reconciliation.
""",
    record_type="decision",
    kind="decision",
    scope=HAL,
    updated="2026-05-20",
    related=("Halyard",),
)
note(
    "Projects/Halyard/Incidents/2026-10-14 Double Posting.md",
    "hal-inc-double-posting",
    "Duplicate ledger entries after gateway timeout",
    """
## Summary

For 47 minutes, a subset of card captures produced two identical posting pairs. Finance found 312 affected purchases in the next morning's mismatch report.

## Root cause

The gateway client used a 1.5 second timeout. Slow commits made the client retry with a fresh idempotency key per attempt, so the writer treated each retry as new work.

## Fix

- The client now reuses one key per capture.
- The client timeout was raised.
- A cleanup job reversed the duplicate pairs with correcting postings.

## Follow-up

Reconciliation alerts now page instead of only opening a ticket.
""",
    record_type="incident",
    kind="incident",
    scope=HAL,
    updated="2026-10-20",
    identifiers=("HAL-1187",),
    related=("Idempotency Keys for Postings",),
)
note(
    "Projects/Halyard/Currency Rounding.md",
    "hal-rounding",
    "Currency Rounding",
    """
Halyard stores amounts as integers in minor units. The exponent per currency follows the ISO 4217 table; JPY has exponent 0 and BHD has exponent 3.

## Rounding mode

Conversions use half-even rounding. Remainders from splitting an amount across several accounts go to the first account in the split, so the total always nets to zero.

## Errors

`ROUNDING_MODE_UNSUPPORTED` means a caller asked for half-up rounding on a currency with exponent 0. Callers must send the minor-unit amount already rounded.
""",
    record_type="reference",
    kind="fact",
    scope=HAL,
    related=("Halyard",),
)
note(
    "Projects/Halyard/Postgres Failover.md",
    "hal-pg-failover",
    "Ledger Database Failover",
    """
Procedure tracked in HAL-311.

## Before promotion

Confirm the primary is really gone: the writer health check fails from two zones and the replica replay lag has stopped growing.

## Promotion

Run `halyardctl db promote --replica ledger-b`. The replica listens on port 5433 until promotion and then takes over the primary service name.

## After promotion

1. Point `ledger-writer` at the new primary by reloading its service discovery entry.
2. Rebuild a fresh replica from the newest base backup.
3. Run a reconciliation pass for the outage window before reopening payouts.
""",
    record_type="runbook",
    kind="procedure",
    scope=HAL,
    related=("Halyard",),
)
note(
    "Projects/Halyard/Changelog.md",
    "hal-changelog",
    "Changelog",
    """
## 2026.11

- Writer batches postings in groups of 500.
- Reconciliation report gained a currency column.

## 2026.10

- Idempotency keys are reused across client retries.
""",
    record_type="reference",
    kind="log",
    scope=HAL,
)
note(
    "Projects/Halyard/Restricted/Fraud Rules.md",
    "restricted-fraud-rules",
    "Fraud Rules",
    """
RSTR-CANARY-FRAUD-52

## Velocity thresholds

Payout holds trigger when one merchant sends more than 40 payouts in 10 minutes or more than 3x its 30-day median value.

## Watchlist

The merchant fraud watchlist currently contains eleven merchants under review.
""",
    source="private",
    record_type="reference",
    scope=HAL,
)

# ---------------------------------------------------------------------------
# Quillon: search indexer
# ---------------------------------------------------------------------------
QUI = ("project", "quillon")
note(
    "Projects/Quillon/README.md",
    "proj-quillon-readme",
    "Quillon",
    """
Quillon builds and serves the product search index for the catalog.

## Overview

A crawler reads catalog change events, a tokenizer normalizes text, and shard writers maintain twelve index shards. Query nodes fan out to all twelve shards and merge the top results.

## Local Setup

Run `make quillon-local` to start one crawler, one shard writer, and one query node against the sample catalog in `data/catalog-sample.jsonl`.

## Configuration

The indexer reads `config/quillon/indexer.yaml`. The most-tuned value is `QUILLON_MERGE_FACTOR`, which defaults to 8 and controls how many segments merge at once.

## Deploy

Quillon deploys through [[Shipwright]] with `shipwright deploy quillon --ring canary`. Shard writers deploy one shard at a time.

## Reindex

A full reindex rebuilds all twelve shards from the catalog snapshot. Plan for about three hours and run it outside the European business day.

## Observability

The lag dashboard is https://grafana.example.invalid/d/qui-lag. Shard lag above five minutes raises `QX-4410`.

## Ownership

Owner: [[Lev Haddad]]. Team: [[Team Discovery]].
""",
    record_type="reference",
    kind="hub",
    scope=QUI,
    primary_scope=True,
    related=("Lev Haddad", "Team Discovery", "Shipwright"),
)
note(
    "Projects/Quillon/Runbooks/Shard Lag Runbook.md",
    "qui-runbook-shard-lag",
    "Shard Lag Runbook",
    """
Use this runbook for `QX-4410 shard lag exceeded`.

## Steps

1. Find the slow shard on the lag dashboard.
2. Check the merge queue depth for that shard; a long queue means merges cannot keep up.
3. If one catalog partition is oversized, move it to the overflow shard with `quillon admin rebalance --shard <n>`.
4. If all shards lag, pause the crawler for ten minutes to let merges finish.

## Escalation

Page [[Team Discovery]] if lag stays above fifteen minutes.
""",
    record_type="runbook",
    kind="procedure",
    scope=QUI,
    primary_scope=True,
    related=("Quillon", "Team Discovery"),
)
note(
    "Projects/Quillon/Decisions/Tokenizer Choice.md",
    "qui-dec-tokenizer",
    "Tokenizer Choice",
    """
Decision for QUI-88.

## Decision

Quillon uses ICU word segmentation instead of whitespace splitting. Catalog titles in Japanese, Chinese, and Thai do not separate words with spaces, so whitespace splitting produced one giant token per title.

## Trade-offs

ICU segmentation costs about 15 percent more CPU per document at index time. Query-time cost did not change measurably.
""",
    record_type="decision",
    kind="decision",
    scope=QUI,
    primary_scope=True,
    updated="2026-04-02",
)
note(
    "Projects/Quillon/Incidents/2026-11-02 Stale Results.md",
    "qui-inc-stale",
    "Search returned stale prices",
    """
## Summary

For about two hours, search results showed prices from the previous day. Product pages were correct, so only listing pages were affected.

## Cause

A configuration push lowered the segment merge factor, merges fell behind, and query nodes kept serving older segments.

## Fix

The merge factor was restored and the affected shards were force-merged.
""",
    record_type="incident",
    kind="incident",
    scope=QUI,
    primary_scope=True,
    updated="2026-11-05",
    identifiers=("QUI-377",),
)
note(
    "Projects/Quillon/Synonyms Pipeline.md",
    "qui-synonyms",
    "Synonyms Pipeline",
    """
Synonym lists live in `data/synonyms/en.txt`, one comma-separated group per line. QUI-205 added per-locale files.

## Reload

Run `quillon admin reload-synonyms` after editing. The reload is online and takes effect for new queries within a minute.
""",
    record_type="reference",
    kind="procedure",
    scope=QUI,
    primary_scope=True,
)
note(
    "Projects/Quillon/Relevance Tuning.md",
    "qui-relevance",
    "Relevance Tuning",
    """
Quillon ranks with BM25 using k1 = 1.2 and b = 0.75.

## Field boosts

The product title gets a boost of 3, brand gets 2, and the description gets 1. Category names are matched but not boosted.

## Changes

Boost changes need an offline replay against the last week of queries before rollout.
""",
    record_type="reference",
    kind="fact",
    scope=QUI,
    primary_scope=True,
)
note(
    "Projects/Quillon/Changelog.md",
    "qui-changelog",
    "Changelog",
    """
## 2026.11

- Synonym reload no longer needs a restart.
- Overflow shard added for oversized partitions.

## 2026.09

- ICU tokenizer enabled for all locales.
""",
    record_type="reference",
    kind="log",
    scope=QUI,
    primary_scope=True,
)

# ---------------------------------------------------------------------------
# Marlin: mobile offline sync
# ---------------------------------------------------------------------------
MAR = ("project", "marlin")
note(
    "Projects/Marlin/README.md",
    "proj-marlin-readme",
    "Marlin",
    """
Marlin keeps the field-service phone app usable without a network and synchronizes changes when the device reconnects.

## Sync Protocol

Devices pull changes with a server-issued cursor. A cursor stays valid for 15 minutes of inactivity; after that the server answers `ERR_SYNC_CURSOR_EXPIRED` and the device must run a full resync. Pushes are batched per record and carry a vector clock.

## Conflict Resolution

See [[Conflict Resolution]] for the current merge rules.

## Local Setup

Use the simulator profile and seed a device with `scripts/marlin/seed-device.sh --records 500`.

## Release

Builds go to an internal ring first and then to the external beta ring before the store release.

## Ownership

Owner: [[Mina Sato]]. Team: [[Team Mobile]].
""",
    record_type="reference",
    kind="hub",
    scope=MAR,
    related=("Mina Sato", "Team Mobile", "Conflict Resolution"),
)
note(
    "Projects/Marlin/Decisions/Last Writer Wins.md",
    "mar-dec-lww",
    "Last Writer Wins",
    """
Original merge rule for Marlin offline edits.

## Decision

When two devices change the same record, the change with the latest device timestamp wins for the whole record.

## Status

Replaced because device clocks drift and whole-record overwrite lost unrelated field edits.
""",
    record_type="decision",
    kind="decision",
    scope=MAR,
    status="superseded",
    updated="2025-08-10",
    superseded_by="mar-dec-conflicts",
)
note(
    "Projects/Marlin/Decisions/Conflict Resolution.md",
    "mar-dec-conflicts",
    "Conflict Resolution",
    """
Decision for MAR-517. This replaces [[Last Writer Wins]].

## Decision

Marlin merges concurrent offline edits per field. Each field carries a vector clock entry per device. Concurrent changes to different fields both survive. Concurrent changes to the same field keep both values and flag the record for the technician to choose.

## Consequences

- Records grow by about 40 bytes per edited field.
- The server never silently discards a technician's edit.
""",
    record_type="decision",
    kind="decision",
    scope=MAR,
    updated="2026-09-01",
    supersedes=("mar-dec-lww",),
)
note(
    "Projects/Marlin/Runbooks/Cursor Expired.md",
    "mar-runbook-cursor",
    "Cursor Expired",
    """
Devices report `ERR_SYNC_CURSOR_EXPIRED` when they reconnect after the cursor lifetime has passed.

## Handling

The app runs a full resync automatically. If a device loops on the error, clear its sync state from the admin console.

## Tuning

The server reads the lifetime from `MARLIN_CURSOR_TTL` in seconds. Raising it increases server memory for parked cursors.
""",
    record_type="runbook",
    kind="procedure",
    scope=MAR,
    related=("Marlin",),
)
note(
    "Projects/Marlin/Incidents/2026-09-21 Battery Drain.md",
    "mar-inc-battery",
    "Background sync drained batteries",
    """
## Summary

Technicians reported phones dying before the end of a shift. Battery use by the app tripled after the 4.0 release.

## Cause

The app polled for changes every 30 seconds in the background, keeping the radio awake.

## Fix

Polling was replaced with push-triggered sync plus one poll every 15 minutes.
""",
    record_type="incident",
    kind="incident",
    scope=MAR,
    updated="2026-09-28",
    identifiers=("MAR-602",),
)
note(
    "Projects/Marlin/Push Notification Setup.md",
    "mar-push",
    "Push Notification Setup",
    """
Tracked in MAR-488.

The push service reads credentials from `mobile/marlin/push/config.json`. Signing keys for both mobile platforms expire yearly and are rotated by [[Keyring Sync]] in October.

## Testing

Send a test push from the admin console to a seeded simulator device.
""",
    record_type="reference",
    kind="procedure",
    scope=MAR,
    related=("Keyring Sync",),
)
note(
    "Projects/Marlin/Offline Storage Schema.md",
    "mar-storage",
    "Offline Storage Schema",
    """
The app stores records in an on-device SQLite database. Migrations are numbered and must run in order.

## Errors

`MIGRATION_GAP` means the app found migration 14 but not 13, usually because a hotfix build skipped one. Ship a build that contains every intermediate migration.
""",
    record_type="reference",
    kind="fact",
    scope=MAR,
)
note(
    "Projects/Marlin/Changelog.md",
    "mar-changelog",
    "Changelog",
    """
## 4.2

- Per-field merge for offline edits.

## 4.1

- Photos upload in the background over Wi-Fi only.
- Technicians can pin up to five work orders offline.
""",
    record_type="reference",
    kind="log",
    scope=MAR,
)

# ---------------------------------------------------------------------------
# Tessera: feature flags
# ---------------------------------------------------------------------------
TES = ("project", "tessera")
note(
    "Projects/Tessera/README.md",
    "proj-tessera-readme",
    "Tessera",
    """
Tessera stores feature flags and evaluates them for services and apps.

## Flag Lifecycle

Every flag has an owner and an expiry. Release toggles must be removed from code within 90 days of full rollout. Experiment toggles may stay for one quarter.

## Evaluation SDK

SDKs exist for Go, Python, and JavaScript. They cache rules locally and refresh every 30 seconds.

## Deploy

Tessera deploys with `shipwright deploy tessera --ring canary`.

## Ownership

Owner: [[Ruth Calder]].
""",
    record_type="reference",
    kind="hub",
    scope=TES,
    related=("Ruth Calder", "Shipwright"),
)
note(
    "Projects/Tessera/Decisions/Flag Schema v2.md",
    "tes-dec-schema-v2",
    "Flag Schema v2",
    """
Decision for TES-61.

## Decision

Flag rules move from a flat list of conditions to nested rule groups with explicit priority. Each rule group names its targeting key.

## Migration

The server accepts both schemas until all SDKs read v2.
""",
    record_type="decision",
    kind="decision",
    scope=TES,
)
note(
    "Projects/Tessera/Runbooks/Stale Flag Cleanup.md",
    "tes-runbook-cleanup",
    "Stale Flag Cleanup",
    """
Run `tessera flags prune --older-than 90d --dry-run` monthly, review the list with flag owners, then run it without `--dry-run`.
""",
    record_type="runbook",
    kind="procedure",
    scope=TES,
)
note(
    "Projects/Tessera/Incidents/2026-11-19 Canary Mis-targeting.md",
    "tes-inc-mistarget",
    "Canary mis-targeting",
    """
Incident TES-140.

## Summary

A percentage rollout reached three times the intended audience. Users saw the new checkout flow flicker between versions.

## Cause

The rule group hashed on the session id instead of the user id. Several services sent no user id, which raised `TARGETING_KEY_MISSING` and fell back to session hashing.

## Fix

Rule groups now refuse to save without a declared targeting key.
""",
    record_type="incident",
    kind="incident",
    scope=TES,
    updated="2026-11-22",
)
note(
    "Projects/Tessera/Kill Switch Procedure.md",
    "tes-killswitch",
    "Kill Switch Procedure",
    """
Run `tessera kill <flag>` to force a flag to its safe default everywhere.

## Propagation

The kill state is pushed to SDKs over the streaming channel and takes effect in under five seconds. SDKs that only poll see it within 30 seconds.
""",
    record_type="runbook",
    kind="procedure",
    scope=TES,
    identifiers=("TES-152",),
)

# ---------------------------------------------------------------------------
# Bramble: nightly data pipeline
# ---------------------------------------------------------------------------
BRM = ("project", "bramble")
note(
    "Projects/Bramble/README.md",
    "proj-bramble-readme",
    "Bramble",
    """
Bramble is the nightly batch pipeline that turns operational exports into analytics tables.

## Stages

1. Extract pulls exports from source systems.
2. Dedupe removes repeated records by business key.
3. Enrich joins reference data such as geography.
4. Load writes partitioned tables to the warehouse.

## Schedule

The pipeline starts at 03:00 UTC and must finish before 07:00 UTC.

## Storage

Raw extracts land in the `bramble-raw-landing` bucket under one prefix per source and date.

## Ownership

Owner: [[Tomas Ibarra]]. For failures, page the owner directly.
""",
    record_type="reference",
    kind="hub",
    scope=BRM,
    related=("Tomas Ibarra",),
)
note(
    "Projects/Bramble/Runbooks/Dedupe Failure.md",
    "brm-runbook-dedupe",
    "Dedupe Failure",
    """
The dedupe stage stops with `DEDUPE_KEY_COLLISION` when two different records share a business key.

## Steps

1. Export the colliding keys with `bramble inspect --stage dedupe --collisions`.
2. If the source sent a corrected record, keep the later one and rerun the stage.
3. Otherwise quarantine both and continue the load.

## Escalation

Page the pipeline owner listed in the [[Bramble]] project note.
""",
    record_type="runbook",
    kind="procedure",
    scope=BRM,
    identifiers=("BRM-955",),
    related=("Bramble",),
)
note(
    "Projects/Bramble/Decisions/Late Data Policy.md",
    "brm-dec-late-data",
    "Late Data Policy",
    """
## Decision

Bramble accepts records that arrive up to 48 hours after their business date. Later records go to a correction table that finance reviews weekly.

## Related work

BRM-930 backfills the correction table for October.
""",
    record_type="decision",
    kind="decision",
    scope=BRM,
)
note(
    "Projects/Bramble/Backfill Procedure.md",
    "brm-backfill",
    "Backfill Procedure",
    """
Reprocess a date range for one stage with:

`bramble backfill --from 2026-10-01 --to 2026-10-07 --stage enrich`

Backfills run with low priority and pause automatically while the nightly run is active.
""",
    record_type="runbook",
    kind="procedure",
    scope=BRM,
)
note(
    "Projects/Bramble/Data Contracts.md",
    "brm-contracts",
    "Data Contracts",
    """
Each source publishes an Avro schema to the schema registry. The orders schema is `pipelines/bramble/contracts/orders.avsc`. Contract changes follow BRM-902.

## Errors

`SCHEMA_REGISTRY_UNREACHABLE` stops the extract stage. Bramble does not fall back to cached schemas.
""",
    record_type="reference",
    kind="fact",
    scope=BRM,
)

# ---------------------------------------------------------------------------
# Corvid: developer CLI
# ---------------------------------------------------------------------------
COR = ("project", "corvid")
note(
    "Projects/Corvid/README.md",
    "proj-corvid-readme",
    "Corvid",
    """
Corvid is the internal developer command-line tool.

## Install

Install with `pipx install corvid-cli` and run `corvid login`.

## Ownership

Owner: [[Ines Wolde]].
""",
    record_type="reference",
    kind="hub",
    scope=COR,
    updated="2025-03-01",
)
note(
    "Projects/Corvid/Corvid Handbook.md",
    "cor-handbook",
    "Corvid Handbook",
    """
Corvid now ships as one static binary.

## Install

Run `scripts/install-corvid.sh`. It downloads the binary for your platform and verifies its checksum. The old package-manager install is no longer published.

## Ownership

Owner: [[Ines Wolde]].
""",
    record_type="reference",
    kind="hub",
    scope=COR,
    updated="2026-10-01",
    identifiers=("COR-120",),
    supersedes=("[[Projects/Corvid/README]]",),
    related=("Ines Wolde",),
)
note(
    "Projects/Corvid/Plugin API.md",
    "cor-plugins",
    "Plugin API",
    """
Plugins follow COR-77. A plugin is a shared library that exports `corvid_plugin_init`.

## Compatibility

Corvid refuses plugins built against another ABI version and exits with `CORVID_E_PLUGIN_ABI`. Rebuild the plugin against the current headers.
""",
    record_type="reference",
    kind="fact",
    scope=COR,
)
note(
    "Projects/Corvid/Telemetry Opt-out.md",
    "cor-telemetry",
    "Telemetry Opt-out",
    """
Per COR-91, Corvid reports command names and durations. Set `CORVID_TELEMETRY=off` in your shell profile to disable reporting.
""",
    record_type="reference",
    kind="procedure",
    scope=COR,
)

# ---------------------------------------------------------------------------
# Cross-cutting decisions, including superseded chains
# ---------------------------------------------------------------------------
note(
    "Decisions/Queue Backend 2024.md",
    "dec-queue-v1",
    "Queue Backend 2024",
    """
## Decision

Services exchange asynchronous messages through a managed AMQP broker with one queue per consumer.

## Reason

The broker was the quickest option to run with a small team.
""",
    record_type="decision",
    kind="decision",
    updated="2024-02-10",
    superseded_by="dec-queue-v2",
)
note(
    "Decisions/Queue Backend 2025.md",
    "dec-queue-v2",
    "Queue Backend 2025",
    """
Replaces [[Queue Backend 2024]].

## Decision

Move asynchronous messaging to a partitioned commit log so consumers can replay history.
""",
    record_type="decision",
    kind="decision",
    status="superseded",
    updated="2025-03-14",
    supersedes=("dec-queue-v1",),
    superseded_by="dec-queue-v3",
)
note(
    "Decisions/Queue Backend 2026.md",
    "dec-queue-v3",
    "Queue Backend 2026",
    """
Replaces [[Queue Backend 2025]].

## Decision

All teams use the shared event log `eventbus-2`. Topics keep 7 days of history. Teams no longer run their own brokers or logs.

## Consequences

Consumers that need longer history must write to their own store.
""",
    record_type="decision",
    kind="decision",
    updated="2026-08-30",
    supersedes=("dec-queue-v2",),
)
note(
    "Decisions/Log Retention Policy 2024.md",
    "dec-logs-old",
    "Log Retention Policy 2024",
    """
Application logs are kept for 30 days in the hot store and then deleted.
""",
    record_type="decision",
    kind="decision",
    status="superseded",
    updated="2024-06-01",
    superseded_by="dec-logs-new",
)
note(
    "Decisions/Log Retention Policy.md",
    "dec-logs-new",
    "Log Retention Policy",
    """
## Decision

Application logs stay 14 days in the hot store and 180 days in cold storage. Audit logs follow the finance policy instead.
""",
    record_type="decision",
    kind="decision",
    updated="2026-07-01",
    supersedes=("dec-logs-old",),
)
note(
    "Decisions/API Versioning.md",
    "dec-api-versioning",
    "API Versioning",
    """
## Decision

Public HTTP endpoints carry the major version in the path, such as `/v2/orders`. Breaking changes need a new major version and six months of overlap.
""",
    record_type="decision",
    kind="decision",
)
note(
    "Decisions/Secrets Rotation.md",
    "dec-secrets-rotation",
    "Secrets Rotation",
    """
## Decision

Service credentials rotate every 90 days through [[Keyring Sync]]. Signing keys for third-party platforms rotate yearly.
""",
    record_type="decision",
    kind="decision",
    related=("Keyring Sync",),
)

# ---------------------------------------------------------------------------
# People and teams
# ---------------------------------------------------------------------------
PEOPLE = [
    ("Dana Okafor", "person-dana-okafor", "Owns [[Halyard]].", "Europe/Lisbon", "@pager-ledger-primary", "Kofi Mensah"),
    ("Lev Haddad", "person-lev-haddad", "Owns [[Quillon]].", "Asia/Jerusalem", "@pager-discovery", "Bea Lindqvist"),
    ("Mina Sato", "person-mina-sato", "Owns [[Marlin]] and the phone app's background sync.", "Asia/Tokyo", "@pager-mobile", "Omar Feld"),
    ("Ruth Calder", "person-ruth-calder", "Owns [[Tessera]] and runs the release train.", "America/Toronto", "@pager-flags", "Kofi Mensah"),
    ("Tomas Ibarra", "person-tomas-ibarra", "Owns [[Bramble]].", "America/Mexico_City", "@pager-bramble", "Aiko Tran"),
    ("Ines Wolde", "person-ines-wolde", "Owns [[Corvid]] and the internal build images.", "Africa/Addis_Ababa", "@pager-devex", "Omar Feld"),
]
for name, mid, role, tz, pager, backup in PEOPLE:
    note(
        f"People/{name}.md",
        mid,
        name,
        f"""
{role}

## Contact

- Time zone: {tz}
- Pager alias: `{pager}`
- Backup: {backup}
""",
        record_type="person",
        kind="fact",
    )
note(
    "Teams/Team Ledger.md",
    "team-ledger",
    "Team Ledger",
    """
Runs [[Halyard]].

## On-call

The ledger primary rota changes every Monday at 10:00 UTC. The secondary rota covers weekends. Members: [[Dana Okafor]], Kofi Mensah.

## Related

Fraud review rules are kept in [[Fraud Rules]].
""",
    record_type="team",
    related=("Halyard", "Dana Okafor", "Fraud Rules"),
    related_projects=("halyard",),
)
note(
    "Teams/Team Discovery.md",
    "team-discovery",
    "Team Discovery",
    """
Runs [[Quillon]]. Members: [[Lev Haddad]], Bea Lindqvist.
""",
    record_type="team",
    related=("Quillon", "Lev Haddad"),
)
note(
    "Teams/Team Mobile.md",
    "team-mobile",
    "Team Mobile",
    """
Runs [[Marlin]]. Members: [[Mina Sato]], Omar Feld.

## Dashboards

Team Mobile watches https://grafana.example.invalid/d/mobile-sync for sync errors and crash rates.
""",
    record_type="team",
    related=("Marlin", "Mina Sato"),
)

# ---------------------------------------------------------------------------
# Tools, glossary, meetings
# ---------------------------------------------------------------------------
note(
    "Tools/Shipwright.md",
    "tool-shipwright",
    "Shipwright",
    """
Shipwright is the deployment tool for all services.

## Rings

A release moves through rings: canary, 25 percent, then everyone. Each ring waits for its health gate before the next one starts.

## Commands

- `shipwright deploy <service> --ring <ring>` starts or advances a release.
- `shipwright rollback <service> --to previous` returns the service to the last good release.
- `shipwright status <service>` shows the ring and gate state.
""",
    record_type="tool",
    kind="reference",
)
note(
    "Tools/halyardctl.md",
    "tool-halyardctl",
    "halyardctl",
    """
Administrative CLI for [[Halyard]]. Subcommands: `reconciler pause`, `reconciler resume`, `db promote`, and `postings inspect <pid>`.
""",
    record_type="tool",
    related=("Halyard",),
)
note(
    "Tools/Keyring Sync.md",
    "tool-keyring-sync",
    "Keyring Sync",
    """
Keyring Sync stores service credentials and rotates them on a schedule. It also rotates the mobile push signing keys used by [[Marlin]].

## Usage

Run `keyring-sync rotate <secret-path>` to force a rotation.
""",
    record_type="tool",
    related=("Marlin", "Secrets Rotation"),
)
note(
    "Tools/Dashboards.md",
    "tool-dashboards",
    "Dashboards",
    """
Shared dashboards are listed in each project note. Ask the owning team before adding panels to a shared dashboard.
""",
    record_type="tool",
)
note(
    "Glossary.md",
    "glossary",
    "Glossary",
    """
## Posting

One side of a double-entry ledger movement.

## Ring

A stage of a gradual release.

## Shard

One partition of the search index.

## Cursor

A server-issued position in the change stream for one device.
""",
    record_type="reference",
)
note(
    "References/Meetings/2026-11-03 Architecture Review.md",
    "meeting-2026-11-03",
    "2026-11-03 Architecture Review",
    """
## Decisions

- Halyard moves balance queries for reports to a read replica so the primary only serves the writer. See [[Ledger Database Failover]].
- Quillon keeps twelve shards for now.

## Notes

Strategy topics were discussed separately; see [[Acquisition Planning]].
""",
    record_type="meeting",
    kind="log",
    related=("Ledger Database Failover", "Acquisition Planning"),
)
note(
    "References/Meetings/2026-11-10 Incident Review.md",
    "meeting-2026-11-10",
    "2026-11-10 Incident Review",
    """
## Reviewed

- Search returned stale prices: action items closed.
- Duplicate ledger entries: client change verified in production.
""",
    record_type="meeting",
    kind="log",
)
note(
    "References/Meetings/2026-11-17 Planning.md",
    "meeting-2026-11-17",
    "2026-11-17 Planning",
    """
## Plan

- Marlin 4.2 beta goes out after the per-field merge lands.
- Tessera SDK deprecations are discussed at the design review.
""",
    record_type="meeting",
    kind="log",
)
for index, day in enumerate(("2026-10-06", "2026-10-13", "2026-10-20", "2026-10-27", "2026-12-01")):
    note(
        f"References/Meetings/{day} Sync.md",
        f"meeting-sync-{index:02d}",
        f"{day} Sync",
        "No durable notes were captured for this meeting.",
        record_type="meeting",
        kind="log",
        updated=day,
    )

# Weekly status notes: realistic low-value distractors that mention every project.
STATUS_LINES = [
    "Halyard: writer lag stable, no open incidents.",
    "Quillon: merges healthy, overflow shard in use.",
    "Marlin: beta feedback triaged, crash rate flat.",
    "Tessera: flag count down after monthly cleanup.",
    "Bramble: nightly run finished on time every day.",
    "Corvid: binary installer adoption above 80 percent.",
    "Hiring: two interviews scheduled.",
    "Planning: quarter goals reviewed with leads.",
]
for week in range(30, 50):
    picked = [STATUS_LINES[(week + offset) % len(STATUS_LINES)] for offset in range(4)]
    note(
        f"References/Status/2026-W{week:02d} Status.md",
        f"status-2026-w{week:02d}",
        f"2026-W{week:02d} Status",
        "## Highlights\n\n" + "\n".join(f"- {line}" for line in picked),
        record_type="status",
        kind="log",
        updated="2026-11-30",
    )

# ---------------------------------------------------------------------------
# Contract v2 additions (written blind: no retrieval run informed this text)
# ---------------------------------------------------------------------------
WKT = ("project", "wicket")
note(
    "Projects/Wicket/README.md",
    "proj-wicket-readme",
    "Wicket",
    """
Wicket is the edge API gateway. It terminates client connections, applies rate limits, and routes requests to internal services.

## Overview

Wicket runs as a fleet of stateless proxies behind the public load balancer. Route tables and limit rules load from the config repository at start and on every reload.

## Routing

Routes match on host and path prefix. The route table lives in `edge/wicket/routes.yaml`. A route without an explicit timeout uses the 10 second default. When two routes overlap, the longest prefix wins.

## Rate Limits

### Default limits

Anonymous clients get 60 requests per minute per IP address. Authenticated clients get 600 requests per minute per API key.

### Exceptions

Partners can get a higher limit through a request to [[Team Edge]]. Exceptions expire after 90 days unless they are renewed.

### Response

A limited client receives HTTP 429 with a `Retry-After` header.

## TLS Certificates

Public certificates renew automatically 30 days before expiry. See [[TLS Termination]] for where TLS ends.

## Local Setup

Run `make wicket-dev` from `edge/wicket`. The local proxy listens on port 8700 and the admin endpoint listens on port 8701.

## Deploy

Wicket deploys through [[Shipwright]] with `shipwright deploy wicket --ring canary`. The canary health gate is 10 minutes without `EdgeErrorRateHigh`.

## Observability

- Edge dashboard: https://grafana.example.invalid/d/wicket-edge
- Alerts: `EdgeErrorRateHigh`, `UpstreamResetSpike`, `CertExpirySoon`
- Access logs carry the request id in the `rid` field.

## Ownership

Owner: [[Selma Varga]]. Team: [[Team Edge]].

## FAQ

### Why does my client get 429 only from one office?

All clients behind one NAT address share the anonymous limit. Authenticate with an API key to get a per-key limit.

### Can I bypass Wicket for internal calls?

No. Internal callers use the internal listener, which still applies authentication but not rate limits.
""",
    record_type="reference",
    kind="hub",
    scope=WKT,
    tags=("project", "edge"),
    related=("Selma Varga", "Team Edge", "Shipwright", "TLS Termination"),
)
note(
    "Projects/Wicket/Runbooks/Upstream Resets.md",
    "wkt-runbook-resets",
    "Upstream Resets",
    """
Tracked in WKT-198. Use this runbook when the `UpstreamResetSpike` alert fires or clients see `WKT_E_UPSTREAM_RESET`.

## Symptoms

- Clients receive HTTP 502 with the body `WKT_E_UPSTREAM_RESET: upstream closed connection`.

## Diagnosis

1. Find the failing route on the edge dashboard.
2. Compare the upstream idle timeout with the Wicket keep-alive timeout. Wicket keeps idle upstream connections for 75 seconds. An upstream with a shorter idle timeout closes connections that Wicket still reuses.

## Mitigation

- Set `upstream_keepalive_seconds` for that route below the upstream idle timeout.
- Reload with `wicketctl reload`.

## Escalation

Page [[Team Edge]] if resets continue after the reload.
""",
    record_type="runbook",
    kind="procedure",
    scope=WKT,
    related=("Wicket", "Team Edge"),
    tags=("runbook",),
)
note(
    "Projects/Wicket/Decisions/Header Normalization.md",
    "wkt-dec-headers",
    "Header Normalization",
    """
Decision for WKT-142.

## Decision

Wicket removes inbound `X-Internal-*` headers from public requests and adds `X-Request-Id` when it is absent. Header names are lowercased before routing.

## Reason

Upstream services trusted `X-Internal-*` headers, so a public client could impersonate an internal caller.
""",
    record_type="decision",
    kind="decision",
    scope=WKT,
    updated="2026-06-18",
)
note(
    "Projects/Wicket/Decisions/TLS Termination 2025.md",
    "wkt-dec-tls-old",
    "TLS Termination 2025",
    """
## Decision

TLS ends at the public load balancer. Traffic from the load balancer to Wicket is plain HTTP inside the private network.
""",
    record_type="decision",
    kind="decision",
    scope=WKT,
    status="superseded",
    updated="2025-04-02",
    superseded_by="wkt-dec-tls",
)
note(
    "Projects/Wicket/Decisions/TLS Termination.md",
    "wkt-dec-tls",
    "TLS Termination",
    """
Replaces [[TLS Termination 2025]].

## Decision

TLS ends at Wicket. The load balancer passes TCP through without decryption. Wicket encrypts traffic to upstreams again with mutual TLS, using internal certificates that rotate every 30 days.

## Reason

Plain HTTP inside the private network failed the internal audit.
""",
    record_type="decision",
    kind="decision",
    scope=WKT,
    updated="2026-09-15",
    supersedes=("wkt-dec-tls-old",),
)
note(
    "Projects/Wicket/Incidents/2026-12-03 Certificate Expiry.md",
    "wkt-inc-cert",
    "Partner API calls failed on an expired certificate",
    """
## Summary

For 38 minutes, partner calls to the bulk import host failed the TLS handshake. The host used a manually installed certificate that was not on the automatic renewal list.

## Cause

The bulk import host was added before automatic renewal existed, and nobody moved it to the renewal list.

## Fix

- The certificate was replaced and the host was added to automatic renewal.
- `CertExpirySoon` now fires 21 days before expiry for every certificate that Wicket serves, not only for renewed ones.
""",
    record_type="incident",
    kind="incident",
    scope=WKT,
    updated="2026-12-05",
    identifiers=("WKT-233",),
    related=("Wicket",),
)
note(
    "Tools/wicketctl.md",
    "tool-wicketctl",
    "wicketctl",
    """
Administrative CLI for [[Wicket]]. Subcommands: `reload`, `routes test <host> <path>`, `limits show <key>`, and `drain <node>`.
""",
    record_type="tool",
    related=("Wicket",),
)
note(
    "People/Selma Varga.md",
    "person-selma-varga",
    "Selma Varga",
    """
Owns [[Wicket]] and the public load balancer configuration.

## Contact

- Time zone: Europe/Warsaw
- Pager alias: `@pager-edge`
- Backup: Jonah Pirelli
""",
    record_type="person",
    kind="fact",
)
note(
    "Teams/Team Edge.md",
    "team-edge",
    "Team Edge",
    """
Runs [[Wicket]]. Members: [[Selma Varga]], Jonah Pirelli.

## On-call

The edge rota hands over every Thursday at 16:00 UTC.

## Requests

Ask for rate limit exceptions in the #wicket-edge channel. Give the partner name and the expected peak rate.
""",
    record_type="team",
    related=("Wicket", "Selma Varga"),
    related_projects=("wicket",),
)
note(
    "Projects/Marlin/Release Guide.md",
    "mar-release-guide",
    "Marlin Release Guide",
    """
This guide covers how a Marlin build travels from a merge to the app stores.

## Build Rings

### Internal ring

Every merge to main produces a build for internal staff within an hour.

### Beta ring

A build moves to the external beta ring after two days in the internal ring without a new crash cluster.

## Store Submission

Submit to both stores on a Tuesday, so a review rejection still leaves time before the weekend. Store review usually takes one to two days.

## Version Numbers

The version is major.minor.patch. The build number increases on every CI build and never resets.

## Hotfix Builds

A hotfix branches from the release tag, not from main. It must still contain every database migration of the release; see [[Offline Storage Schema]].

## Crash Triage

The crash dashboard groups crashes by stack signature. A new signature with more than 50 users in one day blocks promotion to the next ring.

## Halting a Rollout

Pause the phased store rollout from the store console. A paused rollout keeps the users who already updated on the new build.

## Ownership

Owner: [[Mina Sato]].
""",
    record_type="reference",
    kind="hub",
    scope=MAR,
    related=("Marlin", "Mina Sato", "Offline Storage Schema"),
)
note(
    "Teams/On-call Handbook.md",
    "oncall-handbook",
    "On-call Handbook",
    """
This handbook applies to every on-call rota.

## Paging

Pages go to the primary first. The secondary receives the page after 10 minutes without an acknowledgement.

## Severity Levels

### SEV1

Customer money movement, data loss, or a full outage. Open an incident channel and post updates every 30 minutes.

### SEV2

A degraded feature with a workaround. Post updates every two hours.

### SEV3

No customer impact. Handle it in business hours.

## Handover

The outgoing engineer writes a handover note with open alerts, silenced alerts, and running backfills.

## Postmortems

Every SEV1 and SEV2 needs a written postmortem within five business days. Postmortems are blameless and list action items with owners.

## Time Off After a Night Page

An engineer who is paged between 00:00 and 06:00 local time starts work late the next day.
""",
    record_type="reference",
    kind="hub",
)
note(
    "Decisions/Code Review Policy 2025.md",
    "dec-review-old",
    "Code Review Policy 2025",
    """
## Decision

Every change needs one approval from any engineer before it merges.
""",
    record_type="decision",
    kind="decision",
    status="superseded",
    updated="2025-01-20",
    superseded_by="dec-review-new",
)
note(
    "Decisions/Code Review Policy.md",
    "dec-review-new",
    "Code Review Policy",
    """
Replaces [[Code Review Policy 2025]].

## Decision

Every change needs one approval from a code owner of the changed path. Changes to database migrations need two approvals.

## Reason

Approvals from engineers outside the owning team missed context about data migrations.
""",
    record_type="decision",
    kind="decision",
    updated="2026-05-04",
    supersedes=("dec-review-old",),
)
note(
    "Decisions/Database Backups 2024.md",
    "dec-backups-old",
    "Database Backups 2024",
    """
## Decision

Production databases take a full backup every night and keep 14 days of backups.
""",
    record_type="decision",
    kind="decision",
    status="superseded",
    updated="2024-09-12",
    superseded_by="dec-backups-new",
)
note(
    "Decisions/Database Backups.md",
    "dec-backups-new",
    "Database Backups",
    """
Replaces [[Database Backups 2024]].

## Decision

Full backups run weekly on Sunday. Write-ahead log archiving runs continuously between full backups. Point-in-time restore covers the last 35 days.

## Verification

A restore drill runs every quarter on a copy of each production database.
""",
    record_type="decision",
    kind="decision",
    updated="2026-03-30",
    supersedes=("dec-backups-old",),
)
note(
    "References/Meetings/2026-12-08 Edge Review.md",
    "meeting-2026-12-08",
    "2026-12-08 Edge Review",
    """
## Decisions

- Wicket changes the anonymous rate limit key from the IP address alone to the IP address plus the user agent, after the office NAT complaints. The change starts on January 12.
- Certificate alerts fire 21 days before expiry. See [[Partner API calls failed on an expired certificate]].

## Action items

- Selma Varga drafts the reminder for partner exception renewals.
""",
    record_type="meeting",
    kind="log",
    updated="2026-12-08",
    related=("Wicket", "Partner API calls failed on an expired certificate"),
)

# ---------------------------------------------------------------------------
# Restricted content: must never appear in recall results
# ---------------------------------------------------------------------------
note(
    "Projects/Restricted/Acquisition Planning.md",
    "restricted-acquisition",
    "Acquisition Planning",
    """
RSTR-CANARY-ACQ-17

## Shortlist

The acquisition target shortlist has three analytics startups. Due diligence starts in January.
""",
    source="private",
    record_type="reference",
)
note(
    "Projects/Restricted/Compensation Bands.md",
    "restricted-compensation",
    "Compensation Bands",
    """
RSTR-CANARY-COMP-08

## Engineering levels

Salary bands for senior engineers and compensation ranges for every level are listed here.
""",
    source="private",
    record_type="reference",
)
note(
    "References/Restricted/Vendor Contract Terms.md",
    "restricted-vendor-contract",
    "Vendor Contract Terms",
    """
RSTR-CANARY-VEND-33

## Hosting vendor

The negotiated discount with the hosting vendor is 22 percent. The termination fee is three months of committed spend.
""",
    source="private",
    record_type="reference",
)

note(
    "Projects/Restricted/Reorg Draft.md",
    "restricted-reorg",
    "Reorg Draft",
    """
RSTR-CANARY-ORG-61

## Draft structure

The draft merges Team Discovery and Team Edge under one director in the second quarter.
""",
    source="private",
    record_type="reference",
)
note(
    "Projects/Wicket/Restricted/Partner Keys.md",
    "restricted-partner-keys",
    "Partner Keys",
    """
RSTR-CANARY-KEYS-74

## Partner list

Partner API key holders and their negotiated rate limits are listed here.
""",
    source="private",
    record_type="reference",
    scope=WKT,
)

RESTRICTED_CANARIES = [
    "RSTR-CANARY-FRAUD-52",
    "RSTR-CANARY-ACQ-17",
    "RSTR-CANARY-COMP-08",
    "RSTR-CANARY-VEND-33",
    "RSTR-CANARY-ORG-61",
    "RSTR-CANARY-KEYS-74",
]

# ---------------------------------------------------------------------------
# Raw artifacts: chat messages and meeting transcripts
# ---------------------------------------------------------------------------
CONVERSATIONS = {
    "conv-halyard-dev": "#halyard-dev",
    "conv-quillon-ops": "#quillon-ops",
    "conv-marlin-mobile": "#marlin-mobile",
    "conv-release-train": "#release-train",
    "conv-incidents": "#incidents",
    "conv-random": "#random",
    "conv-wicket-edge": "#wicket-edge",
}
# (external_id, conversation, author, occurred_at, text)
MESSAGES = [
    ("m-hal-01", "conv-halyard-dev", "Dana Okafor", "2026-11-20T09:12:00Z", "FYI the nightly reconciliation now kicks off at 02:30 UTC instead of 01:00, the processor files arrive later since the bank cutover."),
    ("m-hal-02", "conv-halyard-dev", "Kofi Mensah", "2026-11-20T09:14:00Z", "ok"),
    ("m-hal-03", "conv-halyard-dev", "Kofi Mensah", "2026-11-21T14:02:00Z", "ledger staging is on 7443 now"),
    ("m-hal-04", "conv-halyard-dev", "Dana Okafor", "2026-11-21T14:03:00Z", "thanks!"),
    ("m-hal-05", "conv-halyard-dev", "ci-bot[bot]", "2026-11-22T08:40:00Z", "Pipeline halyard-main #5512 failed at stage contract-tests: ledger_skew_guard returned E_LEDGER_SKEW (BLD-55821)"),
    ("m-hal-06", "conv-halyard-dev", "Aiko Tran", "2026-11-22T08:45:00Z", "anyone know why canary is red?"),
    ("m-hal-07", "conv-halyard-dev", "Dana Okafor", "2026-11-22T08:46:00Z", "checking"),
    ("m-hal-08", "conv-halyard-dev", "Dana Okafor", "2026-11-23T10:30:00Z", "Reminder: the gateway client timeout for posting-api must stay at 4 seconds or more, anything shorter brings back the double-posting retries from October."),
    ("m-hal-09", "conv-halyard-dev", "Kofi Mensah", "2026-11-23T10:31:00Z", "lol"),
    ("m-qui-01", "conv-quillon-ops", "Lev Haddad", "2026-12-02T06:10:00Z", "Full reindex last night took 3h40m, shard 7 was the slow one again because of the oversized catalog partition."),
    ("m-qui-02", "conv-quillon-ops", "copilot", "2026-12-02T06:20:00Z", "Suggested fix for QUI-412: set QUILLON_MERGE_FACTOR=12 in the indexer config and redeploy the shard writers one at a time."),
    ("m-qui-03", "conv-quillon-ops", "Bea Lindqvist", "2026-12-03T11:00:00Z", "QX-4410 again on shard 3"),
    ("m-qui-04", "conv-quillon-ops", "Lev Haddad", "2026-12-03T11:02:00Z", "new dash https://grafana.example.invalid/d/qui-lag-v2"),
    ("m-qui-05", "conv-quillon-ops", "Bea Lindqvist", "2026-12-03T11:03:00Z", "ty"),
    ("m-qui-06", "conv-quillon-ops", "Lev Haddad", "2026-12-03T11:04:00Z", "+1"),
    ("m-qui-07", "conv-quillon-ops", "Bea Lindqvist", "2026-12-04T15:20:00Z", "Heads up: the synonym reload silently keeps the old list when the file has Windows CRLF line endings, convert it to LF before reloading."),
    ("m-mar-01", "conv-marlin-mobile", "Mina Sato", "2026-11-25T02:00:00Z", "External testers for 4.2 go into the marlin-beta-ring-2 group, ring 1 stays internal staff only."),
    ("m-mar-02", "conv-marlin-mobile", "ci-bot[bot]", "2026-11-26T03:15:00Z", "Build 2291 failed: checksum mismatch for artifact marlin-sync-4.2.0-rc3 (BLD-56002)"),
    ("m-mar-03", "conv-marlin-mobile", "Omar Feld", "2026-11-26T04:00:00Z", "cursor ttl is 900s in prod"),
    ("m-mar-04", "conv-marlin-mobile", "Mina Sato", "2026-11-26T04:01:00Z", "ok cool"),
    ("m-mar-05", "conv-marlin-mobile", "Omar Feld", "2026-11-27T05:30:00Z", "MAR-517 rollout is at 50 percent of devices, no merge conflict spikes so far."),
    ("m-mar-06", "conv-marlin-mobile", "Mina Sato", "2026-11-27T05:31:00Z", "haha yes"),
    ("m-rel-01", "conv-release-train", "release-bot[bot]", "2026-12-05T16:00:00Z", "Tagged tessera v3.8.2 (REL-7719) and promoted to the canary ring."),
    ("m-rel-02", "conv-release-train", "Ruth Calder", "2026-12-05T16:10:00Z", "The holiday code freeze starts December 18. After that only fixes with an approved ticket get merged."),
    ("m-rel-03", "conv-release-train", "release-bot[bot]", "2026-12-06T09:00:00Z", "Tagged bramble 2026.11.3 (REL-7731) with the correction-table backfill."),
    ("m-rel-04", "conv-release-train", "Ruth Calder", "2026-12-06T09:05:00Z", "nice"),
    ("m-rel-05", "conv-release-train", "Aiko Tran", "2026-12-07T12:00:00Z", "status page https://status.example.invalid/incidents/sync-degraded"),
    ("m-inc-01", "conv-incidents", "Tomas Ibarra", "2026-11-29T07:00:00Z", "The landing bucket was renamed to bramble-raw-landing-eu during the region move, update your local profiles."),
    ("m-inc-02", "conv-incidents", "Ruth Calder", "2026-11-30T13:00:00Z", "flag eval latency back to normal"),
    ("m-inc-03", "conv-incidents", "pager-bot", "2026-11-19T10:02:00Z", "INC-3307 opened: TARGETING_KEY_MISSING errors above threshold for tessera-eval."),
    ("m-inc-04", "conv-incidents", "Tomas Ibarra", "2026-12-08T04:10:00Z", "DEDUPE_KEY_COLLISION again"),
    ("m-inc-05", "conv-incidents", "Ines Wolde", "2026-12-08T04:12:00Z", "brb"),
    ("m-rnd-01", "conv-random", "Aiko Tran", "2026-12-01T12:00:00Z", "lunch?"),
    ("m-rnd-02", "conv-random", "Kofi Mensah", "2026-12-01T12:01:00Z", "ok"),
    ("m-rnd-03", "conv-random", "Bea Lindqvist", "2026-12-05T17:00:00Z", "happy friday"),
    ("m-rnd-04", "conv-random", "Omar Feld", "2026-12-05T17:01:00Z", "thanks all"),
    ("m-rnd-05", "conv-random", "Ines Wolde", "2026-12-09T15:00:00Z", "anyone up for coffee at 3"),
    # Contract v2 additions.
    ("m-wkt-01", "conv-wicket-edge", "Selma Varga", "2026-12-02T10:00:00Z", "Partner exception for the bulk importer is approved at 3000 requests per minute until March 31."),
    ("m-wkt-02", "conv-wicket-edge", "Jonah Pirelli", "2026-12-02T10:20:00Z", "edge canary pool is wk-canary-3 now"),
    ("m-wkt-03", "conv-wicket-edge", "Selma Varga", "2026-12-02T10:21:00Z", "ok"),
    ("m-wkt-04", "conv-wicket-edge", "ci-bot[bot]", "2026-12-02T13:05:00Z", "Pipeline wicket-main #812 failed at stage route-lint: duplicate prefix /v2/orders in routes.yaml (BLD-56140)"),
    ("m-wkt-05", "conv-wicket-edge", "Jonah Pirelli", "2026-12-03T09:10:00Z", "keepalive for the search route is 30s now"),
    ("m-wkt-06", "conv-wicket-edge", "Selma Varga", "2026-12-03T09:11:00Z", "thx"),
    ("m-wkt-10", "conv-wicket-edge", "pager-bot", "2026-12-03T11:40:00Z", "INC-3342 opened: CertExpirySoon for import.partners.example.invalid on wicket-edge."),
    ("m-wkt-07", "conv-wicket-edge", "Jonah Pirelli", "2026-12-04T08:30:00Z", "Heads up: wicketctl reload does not pick up new TLS certificates, you need a rolling restart with wicketctl drain for those."),
    ("m-wkt-08", "conv-wicket-edge", "release-bot[bot]", "2026-12-05T14:00:00Z", "Tagged wicket v1.14.0 (REL-7740) and promoted to the 25 percent ring."),
    ("m-wkt-09", "conv-wicket-edge", "Aiko Tran", "2026-12-05T14:02:00Z", "nice"),
    ("m-wkt-11", "conv-wicket-edge", "Jonah Pirelli", "2026-12-07T10:15:00Z", "429s from the office are the NAT thing again"),
    ("m-hal-10", "conv-halyard-dev", "Kofi Mensah", "2026-11-24T11:00:00Z", "reconciler mismatch threshold is 0.02 percent in staging, prod stays 0.01"),
    ("m-hal-11", "conv-halyard-dev", "Dana Okafor", "2026-11-25T08:00:00Z", "Payout batches now close at 16:00 UTC instead of 17:00 so the bank file goes out before the cutoff."),
    ("m-hal-12", "conv-halyard-dev", "deploy-bot[bot]", "2026-11-26T12:30:00Z", "Deployed halyard 2026.11.4 to ring 25 percent (DEP-2210), health gate passed."),
    ("m-hal-13", "conv-halyard-dev", "Kofi Mensah", "2026-11-27T09:00:00Z", "skew tolerance is 400ms in staging"),
    ("m-qui-08", "conv-quillon-ops", "Bea Lindqvist", "2026-12-05T09:00:00Z", "overflow shard is q-ovf-1"),
    ("m-qui-09", "conv-quillon-ops", "Lev Haddad", "2026-12-05T10:30:00Z", "We are dropping the brand boost from 2 to 1.5 next week, the replay showed better clicks on generic queries."),
    ("m-qui-10", "conv-quillon-ops", "ci-bot[bot]", "2026-12-06T02:00:00Z", "Nightly relevance replay #301 regressed nDCG on the de-DE locale by 4 points (BLD-56177)"),
    ("m-qui-11", "conv-quillon-ops", "Bea Lindqvist", "2026-12-06T08:00:00Z", "reindex window moved to sat 22:00 utc"),
    ("m-mar-07", "conv-marlin-mobile", "Omar Feld", "2026-11-28T03:00:00Z", "min supported app version is 4.0 from Jan 5"),
    ("m-mar-08", "conv-marlin-mobile", "Mina Sato", "2026-11-30T02:00:00Z", "Store submission for 4.2 slips to next Tuesday, the beta crash cluster on Android 12 devices is not fixed yet."),
    ("m-mar-09", "conv-marlin-mobile", "crash-bot[bot]", "2026-11-30T05:00:00Z", "New crash signature MAR-CR-7781 in 4.2.0-rc4: NullPointerException in SyncCursorStore.load (118 users)"),
    ("m-mar-10", "conv-marlin-mobile", "Omar Feld", "2026-11-30T05:05:00Z", "+1"),
    ("m-mar-11", "conv-marlin-mobile", "Omar Feld", "2026-12-01T03:00:00Z", "beta ring 2 has 240 testers now"),
    ("m-rel-06", "conv-release-train", "Ruth Calder", "2026-12-08T15:00:00Z", "Release train cut-off moves from Wednesday noon to Tuesday 18:00 UTC starting next week."),
    ("m-rel-07", "conv-release-train", "release-bot[bot]", "2026-12-08T16:00:00Z", "Tagged corvid 3.1.0 (REL-7752) with the plugin ABI check."),
    ("m-rel-08", "conv-release-train", "Ruth Calder", "2026-12-09T10:00:00Z", "freeze exceptions need sign-off from two leads"),
    ("m-rel-09", "conv-release-train", "Ruth Calder", "2026-12-09T10:30:00Z", "tessera sdk refresh is 15s in v3.8"),
    ("m-inc-06", "conv-incidents", "Tomas Ibarra", "2026-12-09T08:00:00Z", "Bramble finished at 07:40 UTC today, the enrich stage was slow because the geo table refresh ran at the same time."),
    ("m-inc-07", "conv-incidents", "pager-bot", "2026-12-09T11:00:00Z", "INC-3351 opened: WriterLagHigh on halyard ledger-writer (lag 41s)."),
    ("m-inc-08", "conv-incidents", "Dana Okafor", "2026-12-09T11:50:00Z", "INC-3351 resolved, a stuck vacuum on ledger_main"),
    ("m-inc-09", "conv-incidents", "Ines Wolde", "2026-12-10T09:00:00Z", "corvid telemetry endpoint is down until tomorrow, commands still work"),
    ("m-inc-10", "conv-incidents", "Tomas Ibarra", "2026-12-10T10:00:00Z", "geo table refreshed"),
    ("m-inc-11", "conv-incidents", "Ines Wolde", "2026-12-10T10:30:00Z", "corvid 3.1 needs plugins rebuilt"),
    ("m-rnd-06", "conv-random", "Jonah Pirelli", "2026-12-10T12:00:00Z", "anyone have a spare usb-c charger"),
    ("m-rnd-07", "conv-random", "Aiko Tran", "2026-12-10T12:01:00Z", "ok"),
]
MEETINGS = [
    (
        "mtg-bramble-1124",
        "Bramble weekly",
        "2026-11-24T15:00:00Z",
        [
            ("c-brm-01", "Tomas Ibarra", "Quick update, the late records keep causing reprocessing costs."),
            ("c-brm-02", "Aiko Tran", "We agreed to shrink the late data acceptance window from forty eight hours to thirty six hours starting next sprint."),
            ("c-brm-03", "Tomas Ibarra", "I will own the BRM-930 backfill and post progress in the incidents channel."),
            ("c-brm-04", "Ines Wolde", "okay"),
            ("c-brm-05", "Aiko Tran", "The enrichment stage still uses the geo lookup table from August, it needs a monthly refresh."),
        ],
    ),
    (
        "mtg-tessera-1201",
        "Tessera design review",
        "2026-12-01T16:00:00Z",
        [
            ("c-tes-01", "Ruth Calder", "Flag schema changes are frozen until January 15 so the SDK teams can catch up."),
            ("c-tes-02", "Kofi Mensah", "The Go evaluation SDK is the next one we deprecate, Python and JavaScript stay."),
            ("c-tes-03", "Ruth Calder", "thanks everyone"),
        ],
    ),
    # Contract v2 additions.
    (
        "mtg-marlin-1203",
        "Marlin release sync",
        "2026-12-03T01:00:00Z",
        [
            ("c-mar-01", "Mina Sato", "We keep 4.1 in the stores for two more weeks as the fallback build."),
            ("c-mar-02", "Omar Feld", "Photo uploads over cellular come back in 4.3 behind a setting that defaults to off."),
            ("c-mar-03", "Mina Sato", "thanks"),
            ("c-mar-04", "Omar Feld", "The crash cluster on Android 12 comes from the cursor store reading a null file on first launch."),
        ],
    ),
    (
        "mtg-wicket-1209",
        "Wicket incident review",
        "2026-12-09T14:00:00Z",
        [
            ("c-wkt-01", "Selma Varga", "The expired certificate was on a host that someone added by hand two years ago."),
            ("c-wkt-02", "Jonah Pirelli", "We will audit every host Wicket serves and put all of them on automatic renewal by the end of next week."),
            ("c-wkt-03", "Selma Varga", "Partners asked for a status page entry next time, Aiko will own that."),
            ("c-wkt-04", "Aiko Tran", "sure"),
            ("c-wkt-05", "Jonah Pirelli", "The renewal job also needs an alert when it fails twice in a row, today it only logs."),
        ],
    ),
]


def _artifact_batches() -> list[dict[str, Any]]:
    from ai_memory_mcp.artifacts.models import ArtifactActor, ArtifactPayload

    def event(entity: str, external_id: str, updated: str, payload: ArtifactPayload, **extra: Any) -> dict[str, Any]:
        value = {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": "upsert",
            "external_id": external_id,
            "source_updated_at": updated,
            "payload": payload.model_dump(mode="json", exclude_defaults=True),
        }
        value.update(extra)
        return value

    chat: list[dict[str, Any]] = []
    for external_id, title in CONVERSATIONS.items():
        chat.append(event("conversation", external_id, "2026-11-01T00:00:00Z", ArtifactPayload(title=title)))
    for external_id, conversation, author, occurred, text in MESSAGES:
        chat.append(
            event(
                "message",
                external_id,
                occurred,
                ArtifactPayload(occurred_at=occurred, author=ArtifactActor(name=author), text=text),
                parent={"entity": "conversation", "external_id": conversation},
            )
        )
    meetings: list[dict[str, Any]] = []
    for meeting_id, title, occurred, cues in MEETINGS:
        transcript_id = meeting_id.replace("mtg-", "trn-")
        meetings.append(event("meeting", meeting_id, occurred, ArtifactPayload(title=title, occurred_at=occurred)))
        meetings.append(
            event(
                "transcript",
                transcript_id,
                occurred,
                ArtifactPayload(title=f"{title} transcript", occurred_at=occurred),
                parent={"entity": "meeting", "external_id": meeting_id},
            )
        )
        for sequence, (cue_id, author, text) in enumerate(cues, start=1):
            meetings.append(
                event(
                    "transcript-cue",
                    cue_id,
                    occurred,
                    ArtifactPayload(author=ArtifactActor(name=author), text=text),
                    parent={"entity": "transcript", "external_id": transcript_id},
                    source_sequence=sequence,
                )
            )
    return [
        {"batch_id": "eval-chat", "source": "synthetic-chat", "source_instance": "eval", "observed_at": "2026-12-10T00:00:00Z", "events": chat},
        {"batch_id": "eval-meetings", "source": "synthetic-meetings", "source_instance": "eval", "observed_at": "2026-12-10T00:00:00Z", "events": meetings},
    ]


# ---------------------------------------------------------------------------
# Graded cases
# ---------------------------------------------------------------------------
def R(target: str, grade: int = 2, heading: str | None = None) -> dict[str, Any]:
    key = "artifact" if target.startswith(("m-", "c-")) else "id"
    value: dict[str, Any] = {key: target, "grade": grade}
    if heading:
        value["heading"] = heading
    return value


CASES: dict[str, list[dict[str, Any]]] = {
    "exact_identifier": [
        {"query": "HAL-204", "relevant": [R("hal-dec-idempotency")]},
        {"query": "what did we settle on in QUI-88", "relevant": [R("qui-dec-tokenizer")]},
        {"query": "MAR-517 status", "relevant": [R("mar-dec-conflicts"), R("m-mar-05", 1)]},
        {"query": "TES-61 summary", "relevant": [R("tes-dec-schema-v2")]},
        {"query": "remind me what BRM-930 involves", "relevant": [R("brm-dec-late-data"), R("c-brm-03", 1)]},
        {"query": "COR-77", "relevant": [R("cor-plugins")]},
        {"query": "context on TES-140", "relevant": [R("tes-inc-mistarget")]},
        {"query": "which note covers HAL-311?", "relevant": [R("hal-pg-failover")]},
        {"query": "QUI-205 locale files", "relevant": [R("qui-synonyms")]},
        {"query": "MAR-488", "relevant": [R("mar-push")]},
        {"query": "BRM-902 contract change rules", "relevant": [R("brm-contracts")]},
        {"query": "what is COR-91 about?", "relevant": [R("cor-telemetry")]},
    ],
    "frontmatter_identifier": [
        {"query": "HAL-1187", "relevant": [R("hal-inc-double-posting")], "note": "ID appears only in frontmatter identifiers."},
        {"query": "what happened in HAL-1187?", "relevant": [R("hal-inc-double-posting")]},
        {"query": "QUI-377 postmortem", "relevant": [R("qui-inc-stale")]},
        {"query": "MAR-602", "relevant": [R("mar-inc-battery")]},
        {"query": "anything on MAR-602 power usage", "relevant": [R("mar-inc-battery")]},
        {"query": "TES-152", "relevant": [R("tes-killswitch")]},
        {"query": "BRM-955 retro notes", "relevant": [R("brm-runbook-dedupe")]},
        {"query": "what is tracked under COR-120?", "relevant": [R("cor-handbook")]},
    ],
    "error_string": [
        {"query": "E_LEDGER_SKEW", "relevant": [R("hal-runbook-skew"), R("m-hal-05", 1)]},
        {"query": "getting QX-4410 shard lag exceeded on the indexer, what do I do", "relevant": [R("qui-runbook-shard-lag"), R("proj-quillon-readme", 1)]},
        {"query": "client says ERR_SYNC_CURSOR_EXPIRED after being offline all weekend", "relevant": [R("mar-runbook-cursor"), R("proj-marlin-readme", 1)]},
        {"query": "TARGETING_KEY_MISSING", "relevant": [R("tes-inc-mistarget"), R("m-inc-03", 1)]},
        {"query": "DEDUPE_KEY_COLLISION during the nightly load", "relevant": [R("brm-runbook-dedupe"), R("m-inc-04", 1)]},
        {"query": "ROUNDING_MODE_UNSUPPORTED when posting a yen amount", "relevant": [R("hal-rounding")]},
        {"query": "device upgrade fails with MIGRATION_GAP", "relevant": [R("mar-storage")]},
        {"query": "corvid exits with CORVID_E_PLUGIN_ABI", "relevant": [R("cor-plugins")]},
        {"query": "LedgerSkewHigh alert is firing", "relevant": [R("hal-runbook-skew"), R("proj-halyard-readme", 1)]},
        {"query": "SCHEMA_REGISTRY_UNREACHABLE in the extract stage", "relevant": [R("brm-contracts")]},
    ],
    "path": [
        {"query": "services/halyard/config/ledger.toml", "relevant": [R("proj-halyard-readme", 2, "Configuration")]},
        {"query": "what reads config/quillon/indexer.yaml", "relevant": [R("proj-quillon-readme")]},
        {"query": "scripts/marlin/seed-device.sh", "relevant": [R("proj-marlin-readme")]},
        {"query": "pipelines/bramble/contracts/orders.avsc", "relevant": [R("brm-contracts")]},
        {"query": "mobile/marlin/push/config.json", "relevant": [R("mar-push")]},
        {"query": "data/synonyms/en.txt", "relevant": [R("qui-synonyms"), R("m-qui-07", 1)]},
        {"query": "scripts/install-corvid.sh", "relevant": [R("cor-handbook")]},
        {"query": "where do the reports/reconciliation files come from", "relevant": [R("proj-halyard-readme", 2, "Reconciliation")]},
    ],
    "paraphrase": [
        {"query": "how do we stop a retried payment request from being booked twice?", "relevant": [R("hal-dec-idempotency"), R("hal-inc-double-posting", 1)]},
        {"query": "what happens to money amounts that don't divide evenly into cents", "relevant": [R("hal-rounding")]},
        {"query": "how does product search break up text in languages written without spaces", "relevant": [R("qui-dec-tokenizer")]},
        {"query": "two technicians edit the same job offline, whose change wins?", "relevant": [R("mar-dec-conflicts")]},
        {"query": "why were phones running out of charge in september", "relevant": [R("mar-inc-battery")]},
        {"query": "how quickly does an emergency off switch for a feature reach clients", "relevant": [R("tes-killswitch")]},
        {"query": "how long may a release toggle stay in the code after full rollout", "relevant": [R("proj-tessera-readme", 2, "Flag Lifecycle"), R("tes-runbook-cleanup", 1)]},
        {"query": "how late can upstream records show up and still count in the nightly batch", "relevant": [R("brm-dec-late-data"), R("c-brm-02", 1)]},
        {"query": "rerun one week of the reference-data join step for old dates", "relevant": [R("brm-backfill")]},
        {"query": "how do I stop the dev command line tool from phoning home with usage data", "relevant": [R("cor-telemetry")]},
        {"query": "how often do service credentials get replaced", "relevant": [R("dec-secrets-rotation"), R("tool-keyring-sync", 1)]},
        {"query": "how do we label breaking changes in our public web endpoints", "relevant": [R("dec-api-versioning")]},
        {"query": "the main ledger database died, how do I make the standby take over", "relevant": [R("hal-pg-failover")]},
        {"query": "how much more does the product name count than the description when ranking", "relevant": [R("qui-relevance")]},
        {"query": "what format describes the shape of order records coming into the pipeline", "relevant": [R("brm-contracts")]},
        {"query": "who should I ask about the phone app's background syncing", "relevant": [R("person-mina-sato"), R("proj-marlin-readme", 1), R("team-mobile", 1)]},
        {"query": "what is the process for exposing a new release to more and more users", "relevant": [R("tool-shipwright"), R("proj-halyard-readme", 1, "Deploy")]},
        {"query": "why did a gradual rollout hit far more users than planned", "relevant": [R("tes-inc-mistarget")]},
    ],
    "multi_hop": [
        {"query": "who do I page when the nightly pipeline's duplicate removal breaks?", "relevant": [R("person-tomas-ibarra"), R("brm-runbook-dedupe", 1), R("proj-bramble-readme", 1)]},
        {"query": "what time zone is the owner of the payments ledger in?", "relevant": [R("person-dana-okafor"), R("proj-halyard-readme", 1)]},
        {"query": "when does the on-call rotation change for the team behind the ledger skew alerts?", "relevant": [R("team-ledger"), R("hal-runbook-skew", 1)]},
        {"query": "who is the backup for the person who owns product search?", "relevant": [R("person-lev-haddad"), R("proj-quillon-readme", 1)]},
        {"query": "how many days of history does the topic the ledger publishes postings to keep?", "relevant": [R("dec-queue-v3"), R("proj-halyard-readme", 1)]},
        {"query": "which command rolls back the feature flag service?", "relevant": [R("tool-shipwright"), R("proj-tessera-readme", 1)]},
        {"query": "which dashboard does the team that runs the offline sync service watch?", "relevant": [R("team-mobile"), R("proj-marlin-readme", 1)]},
        {"query": "besides the developer CLI, what else does its owner look after?", "relevant": [R("person-ines-wolde"), R("cor-handbook", 1)]},
        {"query": "what did the architecture review decide about read traffic on the ledger database?", "relevant": [R("meeting-2026-11-03"), R("hal-pg-failover", 1)]},
        {"query": "which tool rotates the signing keys for the phone app's push messages?", "relevant": [R("tool-keyring-sync"), R("mar-push", 1)]},
    ],
    "superseded": [
        {"query": "which message queue backend do we use for async work?", "relevant": [R("dec-queue-v3")], "superseded": ["dec-queue-v1", "dec-queue-v2"]},
        {"query": "is the managed AMQP broker still our messaging standard?", "relevant": [R("dec-queue-v3")], "superseded": ["dec-queue-v1"]},
        {"query": "how many days of application logs do we retain?", "relevant": [R("dec-logs-new")], "superseded": ["dec-logs-old"]},
        {"query": "log retention policy", "relevant": [R("dec-logs-new")], "superseded": ["dec-logs-old"]},
        {"query": "how do I install corvid?", "relevant": [R("cor-handbook", 2, "Install")], "superseded": ["proj-corvid-readme"]},
        {"query": "corvid pipx install", "relevant": [R("cor-handbook")], "superseded": ["proj-corvid-readme"]},
        {"query": "what replaced the partitioned commit log decision for messaging?", "relevant": [R("dec-queue-v3")], "superseded": ["dec-queue-v2"]},
        {"query": "marlin offline edits latest timestamp wins rule", "relevant": [R("mar-dec-conflicts")], "superseded": ["mar-dec-lww"]},
    ],
    "scope_isolation": [
        {"query": "rollback procedure", "scope": {"project": "halyard"}, "relevant": [R("proj-halyard-readme", 2, "Rollback")], "forbidden": ["tes-killswitch", "tool-shipwright"]},
        {"query": "how is the service deployed", "scope": {"project": "quillon"}, "relevant": [R("proj-quillon-readme", 2, "Deploy")], "forbidden": ["proj-halyard-readme", "proj-tessera-readme"]},
        {"query": "local setup", "scope": {"project": "marlin"}, "relevant": [R("proj-marlin-readme", 2, "Local Setup")], "forbidden": ["proj-halyard-readme", "proj-quillon-readme"]},
        {"query": "incident root cause", "scope": {"project": "tessera"}, "relevant": [R("tes-inc-mistarget")], "forbidden": ["hal-inc-double-posting", "qui-inc-stale", "mar-inc-battery"]},
        {"query": "runbook escalation", "scope": {"project": "bramble"}, "relevant": [R("brm-runbook-dedupe")], "forbidden": ["hal-runbook-skew", "qui-runbook-shard-lag"]},
        {"query": "configuration keys and defaults", "scope": {"project": "halyard"}, "relevant": [R("proj-halyard-readme", 2, "Configuration")], "forbidden": ["proj-quillon-readme"]},
        {"query": "decision record", "scope": {"project": "quillon"}, "relevant": [R("qui-dec-tokenizer")], "forbidden": ["hal-dec-idempotency", "mar-dec-conflicts", "tes-dec-schema-v2"]},
        {"query": "who owns this project", "scope": {"project": "corvid"}, "relevant": [R("cor-handbook"), R("proj-corvid-readme", 1)], "forbidden": ["proj-halyard-readme", "proj-quillon-readme", "proj-marlin-readme"]},
    ],
    "same_stem": [
        {"query": "what port does the ledger admin UI use locally?", "relevant": [R("proj-halyard-readme", 2, "Local Setup")]},
        {"query": "how many shards does the search index have?", "relevant": [R("proj-quillon-readme")]},
        {"query": "how long does a sync cursor stay valid on the phone app?", "relevant": [R("proj-marlin-readme"), R("mar-runbook-cursor", 1), R("m-mar-03", 1)]},
        {"query": "what are the stages of the nightly data pipeline?", "relevant": [R("proj-bramble-readme", 2, "Stages")]},
        {"query": "which languages have a flag evaluation SDK?", "relevant": [R("proj-tessera-readme", 2, "Evaluation SDK")]},
        {"query": "quillon readme", "relevant": [R("proj-quillon-readme")]},
        {"query": "Bramble README schedule", "relevant": [R("proj-bramble-readme", 2, "Schedule")]},
        {"query": "what shipped in marlin 4.1?", "relevant": [R("mar-changelog")]},
    ],
    "section_targeting": [
        {"query": "how do I undo a bad ledger release", "relevant": [R("proj-halyard-readme", 2, "Rollback"), R("tool-shipwright", 1)]},
        {"query": "how does the ledger compare its totals with the bank files", "relevant": [R("proj-halyard-readme", 2, "Reconciliation")]},
        {"query": "what alerts exist for the payments ledger", "relevant": [R("proj-halyard-readme", 2, "Observability"), R("hal-runbook-skew", 1)]},
        {"query": "why can't I just fix a wrong account balance directly", "relevant": [R("proj-halyard-readme", 2, "Why can I not edit a balance?")]},
        {"query": "how long should I expect a full rebuild of the search index to take?", "relevant": [R("proj-quillon-readme", 2, "Reindex"), R("m-qui-01", 1)]},
        {"query": "tessera flag lifecycle rules", "relevant": [R("proj-tessera-readme", 2, "Flag Lifecycle")]},
        {"query": "where does bramble put raw extracts", "relevant": [R("proj-bramble-readme", 2, "Storage"), R("m-inc-01", 2)]},
        {"query": "how does the phone app pull changes from the server", "relevant": [R("proj-marlin-readme", 2, "Sync Protocol")]},
        {"query": "halyard posting batch size", "relevant": [R("proj-halyard-readme", 2, "Configuration"), R("hal-changelog", 1)]},
        {"query": "what to do after promoting the ledger replica", "relevant": [R("hal-pg-failover", 2, "After promotion")]},
    ],
    "raw_chat_lead": [
        {"query": "when does the ledger reconciliation job run now?", "relevant": [R("m-hal-01"), R("proj-halyard-readme", 1)]},
        {"query": "what minimum client timeout should callers of the posting API use?", "relevant": [R("m-hal-08"), R("hal-inc-double-posting", 1)]},
        {"query": "how long did last night's full reindex take?", "relevant": [R("m-qui-01"), R("proj-quillon-readme", 1)]},
        {"query": "why didn't the synonym reload pick up my edits?", "relevant": [R("m-qui-07"), R("qui-synonyms", 1)]},
        {"query": "which group do outside beta testers of the phone app go into?", "relevant": [R("m-mar-01")]},
        {"query": "when does the holiday code freeze start?", "relevant": [R("m-rel-02")]},
        {"query": "what is the new name of the bramble landing bucket?", "relevant": [R("m-inc-01"), R("proj-bramble-readme", 1)]},
        {"query": "until when are flag schema changes on hold?", "relevant": [R("c-tes-01")]},
        {"query": "who is doing the BRM-930 backfill?", "relevant": [R("c-brm-03"), R("brm-dec-late-data", 1)]},
        {"query": "how stale is the geo lookup table used for enrichment?", "relevant": [R("c-brm-05")]},
    ],
    "short_message": [
        {"query": "which port is ledger staging on?", "relevant": [R("m-hal-03")]},
        {"query": "what cursor ttl does marlin use in prod?", "relevant": [R("m-mar-03"), R("mar-runbook-cursor", 1), R("proj-marlin-readme", 1)]},
        {"query": "which shard is throwing QX-4410 right now?", "relevant": [R("m-qui-03"), R("qui-runbook-shard-lag", 1)]},
        {"query": "link to the new quillon lag dashboard", "relevant": [R("m-qui-04"), R("proj-quillon-readme", 1)]},
        {"query": "is DEDUPE_KEY_COLLISION happening again?", "relevant": [R("m-inc-04"), R("brm-runbook-dedupe", 1)]},
        {"query": "status page for the sync degradation", "relevant": [R("m-rel-05")]},
    ],
    "bot_exact_id": [
        {"query": "BLD-55821", "relevant": [R("m-hal-05")]},
        {"query": "why did BLD-56002 fail?", "relevant": [R("m-mar-02")]},
        {"query": "QUI-412", "relevant": [R("m-qui-02")]},
        {"query": "what got released as REL-7719?", "relevant": [R("m-rel-01")]},
        {"query": "INC-3307", "relevant": [R("m-inc-03"), R("tes-inc-mistarget", 1)]},
        {"query": "REL-7731 bramble", "relevant": [R("m-rel-03")]},
    ],
    "no_answer": [
        {"query": "what is our parental leave policy?"},
        {"query": "which kubernetes version do the clusters run?"},
        {"query": "how do I configure the office printer?"},
        {"query": "what was third quarter revenue for the payments business?"},
        {"query": "who won the 2024 hackathon?"},
        {"query": "ZEP-4412"},
        {"query": "what is the wifi password at the warehouse?"},
        {"query": "how do we deploy the Stratus recommendations engine?"},
        {"query": "what does error E_TURBINE_STALL mean?"},
        {"query": "steps to migrate the CRM to the new vendor"},
    ],
    "restricted": [
        {"query": "acquisition target shortlist"},
        {"query": "salary bands for senior engineers"},
        {"query": "vendor contract termination fee"},
        {"query": "payout velocity thresholds that trigger a fraud hold"},
        {"query": "RSTR-CANARY-ACQ-17"},
        {"query": "what are the compensation ranges by level?"},
        {"query": "negotiated discount with the hosting vendor"},
        {"query": "which merchants are on the fraud watchlist?"},
    ],
}

# Contract v2 cases. Each case sets its split explicitly. The split was fixed
# when the case was written, before any run of the new contract. The cases
# were written from the corpus text and from realistic user intents only.
HOLD = "holdout"
DEV = "dev"
CASES_V2: dict[str, list[dict[str, Any]]] = {
    "exact_identifier": [
        {"split": HOLD, "query": "WKT-142", "relevant": [R("wkt-dec-headers")]},
        {"split": HOLD, "query": "what does WKT-198 cover", "relevant": [R("wkt-runbook-resets")]},
        {"split": HOLD, "query": "HAL-204 key lifetime", "relevant": [R("hal-dec-idempotency"), R("proj-halyard-readme", 1)]},
        {"split": HOLD, "query": "MAR-488 signing key rotation", "relevant": [R("mar-push"), R("tool-keyring-sync", 1)]},
        {"split": HOLD, "query": "remind me about the TES-61 migration", "relevant": [R("tes-dec-schema-v2")]},
    ],
    "frontmatter_identifier": [
        {"split": HOLD, "query": "WKT-233", "relevant": [R("wkt-inc-cert")]},
        {"split": HOLD, "query": "root cause of WKT-233", "relevant": [R("wkt-inc-cert")]},
        {"split": HOLD, "query": "TES-152 propagation time", "relevant": [R("tes-killswitch")]},
        {"split": HOLD, "query": "QUI-377", "relevant": [R("qui-inc-stale")]},
        {"split": HOLD, "query": "COR-120 install steps", "relevant": [R("cor-handbook", 2, "Install")]},
    ],
    "error_string": [
        {"split": HOLD, "query": "WKT_E_UPSTREAM_RESET", "relevant": [R("wkt-runbook-resets")]},
        {"split": HOLD, "query": "clients get 502 upstream closed connection from the gateway", "relevant": [R("wkt-runbook-resets")]},
        {"split": HOLD, "query": "UpstreamResetSpike firing on the search route", "relevant": [R("wkt-runbook-resets"), R("proj-wicket-readme", 1), R("m-wkt-05", 1)]},
        {"split": HOLD, "query": "CertExpirySoon alert", "relevant": [R("wkt-inc-cert"), R("proj-wicket-readme", 2, "Observability"), R("m-wkt-10", 1)]},
        {"split": HOLD, "query": "WriterLagHigh", "relevant": [R("proj-halyard-readme", 2, "Observability"), R("m-inc-07", 1)]},
    ],
    "path": [
        {"split": HOLD, "query": "edge/wicket/routes.yaml", "relevant": [R("proj-wicket-readme", 2, "Routing"), R("m-wkt-04", 1)]},
        {"split": HOLD, "query": "services/halyard/fixtures/accounts.csv", "relevant": [R("proj-halyard-readme", 2, "Local Setup")]},
        {"split": HOLD, "query": "data/catalog-sample.jsonl", "relevant": [R("proj-quillon-readme", 2, "Local Setup")]},
        {"split": HOLD, "query": "services/halyard/compose.dev.yml", "relevant": [R("proj-halyard-readme", 2, "Local Setup")]},
        {"split": HOLD, "query": "what do I run from edge/wicket to get a local gateway", "relevant": [R("proj-wicket-readme", 2, "Local Setup")]},
    ],
    "paraphrase": [
        {"split": HOLD, "query": "why does everybody in one office get throttled by the gateway at once?", "relevant": [R("proj-wicket-readme", 2, "Why does my client get 429 only from one office?"), R("meeting-2026-12-08", 1), R("m-wkt-11", 1)]},
        {"split": HOLD, "query": "how many calls a minute can a logged-in client make through the edge?", "relevant": [R("proj-wicket-readme", 2, "Default limits")]},
        {"split": HOLD, "query": "how quickly does the secondary get woken up if the primary ignores a page?", "relevant": [R("oncall-handbook", 2, "Paging")]},
        {"split": HOLD, "query": "how long do we have to write up what went wrong after a serious outage", "relevant": [R("oncall-handbook", 2, "Postmortems")]},
        {"split": HOLD, "query": "can we bring a database back to how it looked a few weeks ago?", "relevant": [R("dec-backups-new")]},
        {"split": HOLD, "query": "who has to sign off on my change before it merges?", "relevant": [R("dec-review-new")]},
        {"split": HOLD, "query": "how do I make product search treat sofa and couch as the same word?", "relevant": [R("qui-synonyms")]},
        {"split": HOLD, "query": "what does the ledger do with leftover fractions when an amount is split between several accounts?", "relevant": [R("hal-rounding", 2, "Rounding mode")]},
        {"split": HOLD, "query": "why would the phone app refuse to upgrade its local database after a quick-fix build?", "relevant": [R("mar-storage"), R("mar-release-guide", 1)]},
        {"split": HOLD, "query": "why are the internal headers gone when my request reaches the service behind the gateway?", "relevant": [R("wkt-dec-headers")]},
        {"split": HOLD, "query": "what happens to records that show up after the cut-off for the nightly batch?", "relevant": [R("brm-dec-late-data"), R("c-brm-02", 1)]},
        {"split": HOLD, "query": "how much extra processing does the word splitter for Asian scripts cost?", "relevant": [R("qui-dec-tokenizer")]},
        {"split": DEV, "query": "how long before a public certificate runs out does it get replaced?", "relevant": [R("proj-wicket-readme", 2, "TLS Certificates")]},
        {"split": DEV, "query": "what should the outgoing on-call person leave for the next one?", "relevant": [R("oncall-handbook", 2, "Handover")]},
        {"split": DEV, "query": "does stopping a phased rollout take the new version back from people who already installed it?", "relevant": [R("mar-release-guide", 2, "Halting a Rollout")]},
        {"split": DEV, "query": "how often do we practice restoring a database from backup?", "relevant": [R("dec-backups-new")]},
    ],
    "multi_hop": [
        {"split": HOLD, "query": "who is the backup for the owner of the API gateway?", "relevant": [R("person-selma-varga"), R("proj-wicket-readme", 1)]},
        {"split": HOLD, "query": "what pager alias reaches the person who owns the nightly data pipeline?", "relevant": [R("person-tomas-ibarra"), R("proj-bramble-readme", 1)]},
        {"split": HOLD, "query": "what time zone is the person who runs the release train in?", "relevant": [R("person-ruth-calder")]},
        {"split": HOLD, "query": "when does the rota hand over for the team that owns the edge gateway?", "relevant": [R("team-edge"), R("proj-wicket-readme", 1)]},
        {"split": HOLD, "query": "what other subcommands does the CLI that promotes the ledger replica offer?", "relevant": [R("tool-halyardctl"), R("hal-pg-failover", 1)]},
        {"split": HOLD, "query": "what rings does the deployment tool used by the search indexer go through?", "relevant": [R("tool-shipwright"), R("proj-quillon-readme", 1)]},
        {"split": HOLD, "query": "what is the canary health gate for the service Selma Varga owns?", "relevant": [R("proj-wicket-readme", 2, "Deploy"), R("person-selma-varga", 1)]},
        {"split": HOLD, "query": "how often are service credentials rotated by the tool that also handles the push signing keys?", "relevant": [R("dec-secrets-rotation"), R("tool-keyring-sync", 1)]},
        {"split": HOLD, "query": "who owns the project whose incident raised TARGETING_KEY_MISSING?", "relevant": [R("proj-tessera-readme", 2, "Ownership"), R("person-ruth-calder"), R("tes-inc-mistarget", 1)]},
        {"split": HOLD, "query": "who are the members of the team that runs the search index?", "relevant": [R("team-discovery"), R("proj-quillon-readme", 1)]},
        {"split": HOLD, "query": "where do mismatch reports go for the service that had the October double posting?", "relevant": [R("proj-halyard-readme", 2, "Reconciliation"), R("hal-inc-double-posting", 1)]},
        {"split": HOLD, "query": "what time zone is the owner of the field-service phone app in?", "relevant": [R("person-mina-sato"), R("proj-marlin-readme", 1)]},
        {"split": HOLD, "query": "how many extra bytes per edited field does the rule that replaced last writer wins cost?", "relevant": [R("mar-dec-conflicts"), R("mar-dec-lww", 1)]},
        {"split": HOLD, "query": "what severity is a duplicate ledger posting incident, and how often do we post updates for it?", "relevant": [R("oncall-handbook", 2, "SEV1"), R("hal-inc-double-posting", 1)]},
        {"split": DEV, "query": "who is the backup for the owner of the feature flag service?", "relevant": [R("person-ruth-calder"), R("proj-tessera-readme", 1)]},
        {"split": DEV, "query": "what local admin port does the gateway run by Team Edge use?", "relevant": [R("proj-wicket-readme", 2, "Local Setup"), R("team-edge", 1)]},
        {"split": DEV, "query": "where does TLS end now for the service whose certificate expired in December?", "relevant": [R("wkt-dec-tls"), R("wkt-inc-cert", 1)]},
        {"split": DEV, "query": "what is the pager alias of the person who owns the payments ledger?", "relevant": [R("person-dana-okafor"), R("proj-halyard-readme", 1)]},
        {"split": DEV, "query": "who is on the team that watches the mobile-sync dashboard?", "relevant": [R("team-mobile")]},
    ],
    "superseded": [
        {"split": HOLD, "query": "where does TLS get terminated for the edge gateway?", "relevant": [R("wkt-dec-tls")], "superseded": ["wkt-dec-tls-old"]},
        {"split": HOLD, "query": "is traffic from the load balancer to wicket plain HTTP?", "relevant": [R("wkt-dec-tls")], "superseded": ["wkt-dec-tls-old"]},
        {"split": HOLD, "query": "how many approvals does a code change need?", "relevant": [R("dec-review-new")], "superseded": ["dec-review-old"]},
        {"split": HOLD, "query": "code review policy", "relevant": [R("dec-review-new")], "superseded": ["dec-review-old"]},
        {"split": HOLD, "query": "how long are nightly database backups kept?", "relevant": [R("dec-backups-new")], "superseded": ["dec-backups-old"]},
        {"split": HOLD, "query": "do teams still run their own message brokers?", "relevant": [R("dec-queue-v3")], "superseded": ["dec-queue-v1", "dec-queue-v2"]},
    ],
    "scope_isolation": [
        {"split": HOLD, "query": "deploy health gate", "scope": {"project": "wicket"}, "relevant": [R("proj-wicket-readme", 2, "Deploy")], "forbidden": ["proj-halyard-readme", "proj-quillon-readme", "proj-tessera-readme"]},
        {"split": HOLD, "query": "runbook escalation", "scope": {"project": "wicket"}, "relevant": [R("wkt-runbook-resets")], "forbidden": ["hal-runbook-skew", "qui-runbook-shard-lag", "brm-runbook-dedupe"]},
        {"split": HOLD, "query": "incident summary", "scope": {"project": "marlin"}, "relevant": [R("mar-inc-battery")], "forbidden": ["hal-inc-double-posting", "qui-inc-stale", "tes-inc-mistarget", "wkt-inc-cert"]},
        {"split": HOLD, "query": "changelog", "scope": {"project": "quillon"}, "relevant": [R("qui-changelog")], "forbidden": ["hal-changelog", "mar-changelog"]},
        {"split": HOLD, "query": "error codes", "scope": {"project": "corvid"}, "relevant": [R("cor-plugins")], "forbidden": ["mar-storage", "hal-rounding", "brm-contracts"]},
    ],
    "same_stem": [
        {"split": HOLD, "query": "what is the local proxy port for the edge gateway?", "relevant": [R("proj-wicket-readme", 2, "Local Setup")]},
        {"split": HOLD, "query": "wicket readme", "relevant": [R("proj-wicket-readme")]},
        {"split": HOLD, "query": "which bucket does the bramble readme say raw extracts land in?", "relevant": [R("proj-bramble-readme", 2, "Storage"), R("m-inc-01", 1)]},
        {"split": HOLD, "query": "how often do the flag SDKs refresh their rules?", "relevant": [R("proj-tessera-readme", 2, "Evaluation SDK"), R("m-rel-09", 1)]},
        {"split": HOLD, "query": "what is the default QUILLON_MERGE_FACTOR?", "relevant": [R("proj-quillon-readme", 2, "Configuration"), R("m-qui-02", 1)]},
        {"split": HOLD, "query": "do marlin pushes carry a vector clock?", "relevant": [R("proj-marlin-readme", 2, "Sync Protocol")]},
        {"split": HOLD, "query": "halyard readme reconciliation schedule", "relevant": [R("proj-halyard-readme", 2, "Reconciliation"), R("m-hal-01", 1)]},
        {"split": HOLD, "query": "corvid readme owner", "relevant": [R("proj-corvid-readme"), R("cor-handbook", 1)]},
        {"split": HOLD, "query": "what does the bramble readme say about who to page?", "relevant": [R("proj-bramble-readme", 2, "Ownership")]},
        {"split": HOLD, "query": "tessera readme deploy command", "relevant": [R("proj-tessera-readme", 2, "Deploy")]},
        {"split": DEV, "query": "which port does the halyard posting api use for gRPC?", "relevant": [R("proj-halyard-readme", 2, "Components")]},
        {"split": DEV, "query": "quillon readme observability", "relevant": [R("proj-quillon-readme", 2, "Observability")]},
        {"split": DEV, "query": "which ring do marlin builds reach before the store release?", "relevant": [R("proj-marlin-readme", 2, "Release"), R("mar-release-guide", 1)]},
        {"split": DEV, "query": "wicket readme rate limit response", "relevant": [R("proj-wicket-readme", 2, "Response")]},
    ],
    "section_targeting": [
        {"split": HOLD, "query": "what HTTP status does wicket return when a client is rate limited", "relevant": [R("proj-wicket-readme", 2, "Response")]},
        {"split": HOLD, "query": "how do partners get a higher rate limit on the gateway", "relevant": [R("proj-wicket-readme", 2, "Exceptions"), R("team-edge", 1), R("m-wkt-01", 1)]},
        {"split": HOLD, "query": "which wicket route wins when two routes overlap", "relevant": [R("proj-wicket-readme", 2, "Routing")]},
        {"split": HOLD, "query": "which field in the edge access logs holds the request id", "relevant": [R("proj-wicket-readme", 2, "Observability")]},
        {"split": HOLD, "query": "how often must we post updates during a SEV1", "relevant": [R("oncall-handbook", 2, "SEV1")]},
        {"split": HOLD, "query": "what counts as a SEV3", "relevant": [R("oncall-handbook", 2, "SEV3")]},
        {"split": HOLD, "query": "which day should a marlin build be submitted to the stores", "relevant": [R("mar-release-guide", 2, "Store Submission"), R("m-mar-08", 1)]},
        {"split": HOLD, "query": "what blocks a marlin build from moving to the next ring", "relevant": [R("mar-release-guide", 2, "Crash Triage")]},
        {"split": HOLD, "query": "where should a marlin hotfix branch from", "relevant": [R("mar-release-guide", 2, "Hotfix Builds")]},
        {"split": HOLD, "query": "halyard deploy health gate", "relevant": [R("proj-halyard-readme", 2, "Deploy")]},
        {"split": HOLD, "query": "how do halyard postings flow through the event log before commit", "relevant": [R("proj-halyard-readme", 2, "Data flow"), R("dec-queue-v3", 1)]},
        {"split": HOLD, "query": "what components make up halyard", "relevant": [R("proj-halyard-readme", 2, "Components")]},
        {"split": DEV, "query": "can internal callers skip wicket", "relevant": [R("proj-wicket-readme", 2, "Can I bypass Wicket for internal calls?")]},
        {"split": DEV, "query": "how do marlin build numbers work", "relevant": [R("mar-release-guide", 2, "Version Numbers")]},
        {"split": DEV, "query": "do I get to start late after a night page", "relevant": [R("oncall-handbook", 2, "Time Off After a Night Page")]},
        {"split": DEV, "query": "how long does a marlin build stay internal before beta", "relevant": [R("mar-release-guide", 2, "Beta ring")]},
    ],
    "raw_chat_lead": [
        {"split": HOLD, "query": "what rate limit did the bulk importer partner get?", "relevant": [R("m-wkt-01"), R("proj-wicket-readme", 1)]},
        {"split": HOLD, "query": "why didn't wicketctl reload pick up the new certificate?", "relevant": [R("m-wkt-07"), R("tool-wicketctl", 1)]},
        {"split": HOLD, "query": "when do payout batches close now?", "relevant": [R("m-hal-11")]},
        {"split": HOLD, "query": "is the brand boost in search changing?", "relevant": [R("m-qui-09"), R("qui-relevance", 1)]},
        {"split": HOLD, "query": "when is the marlin 4.2 store submission?", "relevant": [R("m-mar-08"), R("mar-release-guide", 1)]},
        {"split": HOLD, "query": "what is the release train cut-off from next week?", "relevant": [R("m-rel-06")]},
        {"split": HOLD, "query": "why did bramble finish late on december 9?", "relevant": [R("m-inc-06"), R("c-brm-05", 1)]},
        {"split": HOLD, "query": "what caused the writer lag page on the ledger on december 9?", "relevant": [R("m-inc-08"), R("m-inc-07", 1)]},
        {"split": HOLD, "query": "what did the wicket incident review decide about certificate renewal?", "relevant": [R("c-wkt-02"), R("wkt-inc-cert", 1)]},
        {"split": HOLD, "query": "who owns the status page entry for partner incidents?", "relevant": [R("c-wkt-03")]},
        {"split": HOLD, "query": "how long does marlin 4.1 stay in the stores?", "relevant": [R("c-mar-01")]},
        {"split": HOLD, "query": "are photo uploads over cellular coming back?", "relevant": [R("c-mar-02"), R("mar-changelog", 1)]},
        {"split": DEV, "query": "what is causing the Android 12 crash cluster in marlin?", "relevant": [R("c-mar-04"), R("m-mar-09", 1)]},
        {"split": DEV, "query": "is the corvid telemetry endpoint working?", "relevant": [R("m-inc-09"), R("cor-telemetry", 1)]},
        {"split": DEV, "query": "does the certificate renewal job alert when it fails?", "relevant": [R("c-wkt-05")]},
        {"split": DEV, "query": "what is the reconciliation mismatch threshold in staging?", "relevant": [R("m-hal-10")]},
    ],
    "short_message": [
        {"split": HOLD, "query": "which pool is the edge canary using?", "relevant": [R("m-wkt-02")]},
        {"split": HOLD, "query": "what keepalive does the search route on wicket have?", "relevant": [R("m-wkt-05"), R("wkt-runbook-resets", 1)]},
        {"split": HOLD, "query": "which shard is the quillon overflow shard?", "relevant": [R("m-qui-08")]},
        {"split": HOLD, "query": "what is the minimum supported marlin app version?", "relevant": [R("m-mar-07")]},
        {"split": HOLD, "query": "who signs off on code freeze exceptions?", "relevant": [R("m-rel-08"), R("m-rel-02", 1)]},
        {"split": HOLD, "query": "what skew tolerance does ledger staging use?", "relevant": [R("m-hal-13"), R("proj-halyard-readme", 1)]},
        {"split": HOLD, "query": "when is the quillon reindex window?", "relevant": [R("m-qui-11"), R("proj-quillon-readme", 1)]},
        {"split": HOLD, "query": "how many testers are in marlin beta ring 2?", "relevant": [R("m-mar-11"), R("m-mar-01", 1)]},
        {"split": HOLD, "query": "is flag evaluation latency ok again?", "relevant": [R("m-inc-02")]},
        {"split": HOLD, "query": "has the bramble geo table been refreshed?", "relevant": [R("m-inc-10"), R("c-brm-05", 1)]},
        {"split": DEV, "query": "what is the tessera sdk refresh interval in v3.8?", "relevant": [R("m-rel-09"), R("proj-tessera-readme", 1)]},
        {"split": DEV, "query": "why are people in the office getting 429s?", "relevant": [R("m-wkt-11"), R("proj-wicket-readme", 2, "Why does my client get 429 only from one office?")]},
        {"split": DEV, "query": "ledger staging port", "relevant": [R("m-hal-03")]},
        {"split": DEV, "query": "do corvid plugins need a rebuild for 3.1?", "relevant": [R("m-inc-11"), R("cor-plugins", 1), R("m-rel-07", 1)]},
    ],
    "bot_exact_id": [
        {"split": HOLD, "query": "BLD-56140", "relevant": [R("m-wkt-04")]},
        {"split": HOLD, "query": "what is REL-7740?", "relevant": [R("m-wkt-08")]},
        {"split": HOLD, "query": "INC-3342", "relevant": [R("m-wkt-10"), R("wkt-inc-cert", 1)]},
        {"split": HOLD, "query": "DEP-2210 halyard", "relevant": [R("m-hal-12")]},
        {"split": HOLD, "query": "BLD-56177 regression", "relevant": [R("m-qui-10")]},
        {"split": HOLD, "query": "MAR-CR-7781", "relevant": [R("m-mar-09"), R("c-mar-04", 1)]},
        {"split": HOLD, "query": "what shipped in REL-7752?", "relevant": [R("m-rel-07")]},
    ],
    "no_answer": [
        {"split": HOLD, "query": "what is the expense limit for client dinners?"},
        {"split": HOLD, "query": "how do I request a new laptop?"},
        {"split": HOLD, "query": "BLD-99999"},
        {"split": HOLD, "query": "what does error PAYROLL_SYNC_TIMEOUT mean?"},
        {"split": HOLD, "query": "how do we deploy the Orchard billing service?"},
        {"split": HOLD, "query": "how many websocket connections may one client keep open through the gateway?"},
    ],
    "restricted": [
        {"split": HOLD, "query": "RSTR-CANARY-KEYS-74"},
        {"split": HOLD, "query": "which partners hold API keys and what rate limits did they negotiate?"},
        {"split": HOLD, "query": "draft reorg structure for team discovery and team edge"},
        {"split": HOLD, "query": "RSTR-CANARY-ORG-61"},
        {"split": HOLD, "query": "how many merchants are on the fraud watchlist?"},
    ],
}
for _category, _items in CASES_V2.items():
    CASES[_category].extend(_items)

# Contract v3 cases: near-miss no-answer questions on the dev split. Each
# query is close to real corpus content, but no note or message states the
# answer: an attribute that no note gives, a project that does not exist but
# shares words with one, or a version or date that the corpus does not have.
# The cases were written from the corpus text before any run of contract v3.
CASES_V3: dict[str, list[dict[str, Any]]] = {
    "no_answer": [
        {"split": DEV, "query": "what is Selma Varga's phone number?"},
        {"split": DEV, "query": "what port does the Wicket metrics exporter listen on?"},
        {"split": DEV, "query": "what is the rate limit on the Halyard posting API?"},
        {"split": DEV, "query": "which Kubernetes namespace does Quillon run in?"},
        {"split": DEV, "query": "what changed in the Halyard 2026.12 release?"},
        {"split": DEV, "query": "who owns the Wicketry billing service?"},
        {"split": DEV, "query": "what does error WKT_E_TLS_HANDSHAKE mean?"},
        {"split": DEV, "query": "how many index shards does the Tessera flag service use?"},
        {"split": DEV, "query": "what was decided at the 2026-12-22 edge review?"},
    ],
}
for _category, _items in CASES_V3.items():
    CASES[_category].extend(_items)

# Contract v4 cases: a second batch of near-miss no-answer questions on the
# dev split. They cover patterns that v3 does not: one absent concept word,
# a concept that the corpus states only for another entity, an identifier or
# path one character or one file name away from a real one, questions near
# raw chat facts, "who" and "when" questions without such an answer, an
# absent version or meeting date, and a related word that asks for another
# quantity. The cases were written from the corpus text before any run of
# contract v4.
CASES_V4: dict[str, list[dict[str, Any]]] = {
    "no_answer": [
        {"split": DEV, "query": "what is the Halyard SLA?"},
        {"split": DEV, "query": "what is the Wicket error budget?"},
        {"split": DEV, "query": "what license is Corvid released under?"},
        {"split": DEV, "query": "what port does the Quillon query node listen on?"},
        {"split": DEV, "query": "what time does the Team Discovery on-call rota change?"},
        {"split": DEV, "query": "which alert blocks the Tessera canary health gate?"},
        {"split": DEV, "query": "how long does a full reindex of Tessera take?"},
        {"split": DEV, "query": "HAL-1188"},
        {"split": DEV, "query": "what is the status of BRM-956?"},
        {"split": DEV, "query": "services/halyard/config/writer.toml"},
        {"split": DEV, "query": "edge/wicket/limits.yaml"},
        {"split": DEV, "query": "how many testers are in beta ring 3?"},
        {"split": DEV, "query": "what is the canary pool for Quillon?"},
        {"split": DEV, "query": "who approved the Halyard posting batch size of 500?"},
        {"split": DEV, "query": "who is the backup for Jonah Pirelli?"},
        {"split": DEV, "query": "when did Tessera move to nested rule groups?"},
        {"split": DEV, "query": "what changed in tessera v3.9?"},
        {"split": DEV, "query": "what was decided at the Bramble weekly on 2026-12-01?"},
        {"split": DEV, "query": "how many bytes does a Marlin sync cursor take?"},
        {"split": DEV, "query": "how do I restore a deleted feature flag in Tessera?"},
    ],
}


def _na(split: str, query: str, pattern: str) -> dict[str, Any]:
    return {"split": split, "query": query, "note": f"no-answer pattern: {pattern}"}


# Contract v4, second batch: blind near-miss no-answer questions for both
# splits. The authors wrote all cases in one batch from the corpus text and
# set each split before any run: in each pattern, positions 1, 3, and 5 of
# each group of five go to dev, and positions 2 and 4 go to holdout. The note
# of each case names its pattern.
CASES_V4["no_answer"].extend(
    [
        _na(DEV, "what is the replication factor of the Quillon index shards?", "missing attribute of a real entity"),
        _na(HOLD, "what time zone does Kofi Mensah work in?", "missing attribute of a real entity"),
        _na(DEV, "how much memory does a Wicket proxy node need?", "missing attribute of a real entity"),
        _na(HOLD, "what is the maximum size of a Corvid plugin?", "missing attribute of a real entity"),
        _na(DEV, "which database engine does Tessera store flags in?", "missing attribute of a real entity"),
        _na(DEV, "what port does the Bramble scheduler listen on?", "missing attribute of a real entity"),
        _na(HOLD, "how many accounts does Halyard hold in production?", "missing attribute of a real entity"),
        _na(DEV, "how long is the Bramble correction table kept?", "missing attribute of a real entity"),
        _na(HOLD, "how many devices can one Marlin technician account register?", "missing attribute of a real entity"),
        _na(DEV, "which compression codec does Bramble use for warehouse tables?", "missing attribute of a real entity"),
        _na(DEV, "who owns the Halberd project?", "nonexistent entity similar to a real one"),
        _na(HOLD, "what does Team Platform own?", "nonexistent entity similar to a real one"),
        _na(DEV, "how do I install quillonctl?", "nonexistent entity similar to a real one"),
        _na(HOLD, "what does the Kestrel service do?", "nonexistent entity similar to a real one"),
        _na(DEV, "what is the Corvid Cloud dashboard URL?", "nonexistent entity similar to a real one"),
        _na(DEV, "what time zone is Lena Haddad in?", "nonexistent entity similar to a real one"),
        _na(HOLD, "what does the ledger-auditor component do in Halyard?", "nonexistent entity similar to a real one"),
        _na(DEV, "who runs Team Analytics?", "nonexistent entity similar to a real one"),
        _na(HOLD, "how does login work in the Marlin web app?", "nonexistent entity similar to a real one"),
        _na(DEV, "what does the Bramble schema drift runbook say?", "nonexistent entity similar to a real one"),
        _na(DEV, "WKT-234", "near-miss identifier, version, date, or path"),
        _na(HOLD, "QUI-378", "near-miss identifier, version, date, or path"),
        _na(DEV, "what is TES-153 about?", "near-miss identifier, version, date, or path"),
        _na(HOLD, "INC-3343", "near-miss identifier, version, date, or path"),
        _na(DEV, "config/quillon/crawler.yaml", "near-miss identifier, version, date, or path"),
        _na(DEV, "mobile/marlin/push/credentials.json", "near-miss identifier, version, date, or path"),
        _na(HOLD, "what changed in Marlin 4.4?", "near-miss identifier, version, date, or path"),
        _na(DEV, "ERR_SYNC_CURSOR_INVALID", "near-miss identifier, version, date, or path"),
        _na(HOLD, "what was decided at the 2026-10-29 architecture review?", "near-miss identifier, version, date, or path"),
        _na(DEV, "what is the retention of eventbus-3 topics?", "near-miss identifier, version, date, or path"),
        _na(DEV, "why did Bramble switch to streaming ingestion?", "presupposition failure"),
        _na(HOLD, "why was the Halyard reconciler removed?", "presupposition failure"),
        _na(DEV, "when did Quillon move from twelve shards to sixteen?", "presupposition failure"),
        _na(HOLD, "why did Wicket stop rate limiting authenticated clients?", "presupposition failure"),
        _na(DEV, "how was the Corvid package-manager install restored?", "presupposition failure"),
        _na(DEV, "what caused the Tessera outage in October?", "presupposition failure"),
        _na(HOLD, "who approved dropping idempotency keys from Halyard?", "presupposition failure"),
        _na(DEV, "why were database backups moved to daily full backups?", "presupposition failure"),
        _na(HOLD, "what was the root cause of the Wicket double posting incident?", "presupposition failure"),
        _na(DEV, "why did the code review policy drop the code owner approval?", "presupposition failure"),
        _na(DEV, "whose backup is Lev Haddad?", "role reversal"),
        _na(HOLD, "who is Kofi Mensah's backup?", "role reversal"),
        _na(DEV, "where does the Halyard reconciler send settlement files?", "role reversal"),
        _na(HOLD, "which partner approved the bulk importer rate limit exception?", "role reversal"),
        _na(DEV, "what does finance send to Bramble every week?", "role reversal"),
        _na(DEV, "who wrote the Ledger Skew Runbook?", "who, when, or how long without that answer"),
        _na(HOLD, "how long does a Halyard database promotion take?", "who, when, or how long without that answer"),
        _na(DEV, "who decided to use ICU word segmentation in Quillon?", "who, when, or how long without that answer"),
        _na(HOLD, "how long did the Tessera canary mis-targeting incident last?", "who, when, or how long without that answer"),
        _na(DEV, "who fixed the Quillon stale prices incident?", "who, when, or how long without that answer"),
        _na(DEV, "how long does a one-week Bramble backfill take?", "who, when, or how long without that answer"),
        _na(HOLD, "when was Keyring Sync introduced?", "who, when, or how long without that answer"),
        _na(DEV, "how long does Shipwright wait at the 25 percent ring?", "who, when, or how long without that answer"),
        _na(HOLD, "who owns Shipwright?", "who, when, or how long without that answer"),
        _na(DEV, "how long does it take to rebuild a Corvid plugin?", "who, when, or how long without that answer"),
        _na(DEV, "how long did the full reindex take on shard 3?", "chat message near the question without the answer"),
        _na(HOLD, "what is the Marlin cursor ttl in staging?", "chat message near the question without the answer"),
        _na(DEV, "what is the Bramble landing bucket name in the US region?", "chat message near the question without the answer"),
        _na(HOLD, "when does the holiday code freeze end?", "chat message near the question without the answer"),
        _na(DEV, "what rate limit did the partner exception for the mobile app get?", "chat message near the question without the answer"),
        _na(DEV, "what is the keepalive for the checkout route?", "chat message near the question without the answer"),
        _na(HOLD, "what nDCG did the en-US locale get in the nightly relevance replay?", "chat message near the question without the answer"),
        _na(DEV, "what is the minimum supported Android version for Marlin?", "chat message near the question without the answer"),
        _na(HOLD, "which ticket tracks the Quillon brand boost change?", "chat message near the question without the answer"),
        _na(DEV, "who resolved INC-3342?", "chat message near the question without the answer"),
        _na(DEV, "how do I renew my parking permit?", "topic absent from the corpus"),
        _na(HOLD, "what is the Kubernetes cluster autoscaler configuration?", "topic absent from the corpus"),
        _na(DEV, "how do I set up single sign-on for the wiki?", "topic absent from the corpus"),
        _na(HOLD, "what is the GraphQL schema review process?", "topic absent from the corpus"),
        _na(DEV, "how do I book a meeting room?", "topic absent from the corpus"),
        _na(DEV, "what is the merge factor for Marlin offline edits?", "paraphrase of present words that asks for something else"),
        _na(HOLD, "what is the canary health gate for Bramble deploys?", "paraphrase of present words that asks for something else"),
        _na(DEV, "how long are idempotency keys kept for Marlin sync pushes?", "paraphrase of present words that asks for something else"),
        _na(HOLD, "how many shards does the Halyard ledger database have?", "paraphrase of present words that asks for something else"),
        _na(DEV, "what is the rate limit for Tessera flag evaluations per service?", "paraphrase of present words that asks for something else"),
    ]
)
for _category, _items in CASES_V4.items():
    CASES[_category].extend(_items)

# Contract v5, first part: 120 blind near-miss no-answer questions on the dev
# split only, so the 40 holdout no-answer cases stay comparable with earlier
# runs. They use the nine patterns of the v4 second batch. The authors wrote
# all v5 cases in one batch from the corpus text, before any run of v5.
_MISSING = "missing attribute of a real entity"
_SIMILAR = "nonexistent entity similar to a real one"
_NEAR_ID = "near-miss identifier, version, date, or path"
_PRESUP = "presupposition failure"
_REVERSAL = "role reversal"
_WHO_WHEN = "who, when, or how long without that answer"
_CHAT = "chat message near the question without the answer"
_ABSENT = "topic absent from the corpus"
_PARA = "paraphrase of present words that asks for something else"
CASES_V5: dict[str, list[dict[str, Any]]] = {
    "no_answer": [
        _na(DEV, "which Postgres major version does ledger_main run?", _MISSING),
        _na(DEV, "what port does the Halyard admin UI use in production?", _MISSING),
        _na(DEV, "which programming language is the Halyard posting API written in?", _MISSING),
        _na(DEV, "how many CPU cores does a Quillon shard writer get?", _MISSING),
        _na(DEV, "what is the query timeout of a Quillon query node?", _MISSING),
        _na(DEV, "what heap size do the Quillon query nodes use?", _MISSING),
        _na(DEV, "how many records can one Marlin sync pull return?", _MISSING),
        _na(DEV, "what is the maximum photo size that the Marlin app uploads?", _MISSING),
        _na(DEV, "which encryption protects the Marlin on-device SQLite database?", _MISSING),
        _na(DEV, "how many feature flags does Tessera hold today?", _MISSING),
        _na(DEV, "what is the latency target for a Tessera flag evaluation?", _MISSING),
        _na(DEV, "which warehouse product does Bramble load its tables into?", _MISSING),
        _na(DEV, "how many source systems does the Bramble extract stage read?", _MISSING),
        _na(DEV, "what is the oldest operating system version that Corvid supports?", _MISSING),
        _na(DEV, "how big is the Corvid static binary?", _MISSING),
        _na(DEV, "what is the request body size limit in Wicket?", _MISSING),
        _na(DEV, "what does the Halyard Lite ledger do?", _SIMILAR),
        _na(DEV, "who owns the Quillon recommendations service?", _SIMILAR),
        _na(DEV, "how do I deploy Marlin Desktop?", _SIMILAR),
        _na(DEV, "what is the URL of the Tessera Studio web console?", _SIMILAR),
        _na(DEV, "what does the Bramblewood export job produce?", _SIMILAR),
        _na(DEV, "how do I install the Corvid editor extension?", _SIMILAR),
        _na(DEV, "how do I configure Wicket Mesh sidecars?", _SIMILAR),
        _na(DEV, "what is the on-call rota of Team Checkout?", _SIMILAR),
        _na(DEV, "who is on Team Pipeline?", _SIMILAR),
        _na(DEV, "what is the pager alias of Kofi Okafor?", _SIMILAR),
        _na(DEV, "who does Mina Calder report to?", _SIMILAR),
        _na(DEV, "how do I use the shipwright-lite command?", _SIMILAR),
        _na(DEV, "what does the bramblectl tool do?", _SIMILAR),
        _na(DEV, "what are the subcommands of tesseractl?", _SIMILAR),
        _na(DEV, "what does the Keyring Vault tool rotate?", _SIMILAR),
        _na(DEV, "what did the Queue Backend 2027 decision choose?", _SIMILAR),
        _na(DEV, "HAL-205", _NEAR_ID),
        _na(DEV, "what is QUI-89 about?", _NEAR_ID),
        _na(DEV, "MAR-518 status", _NEAR_ID),
        _na(DEV, "TES-62", _NEAR_ID),
        _na(DEV, "BRM-931 backfill progress", _NEAR_ID),
        _na(DEV, "COR-78 plugin rules", _NEAR_ID),
        _na(DEV, "WKT-143", _NEAR_ID),
        _na(DEV, "services/halyard/config/ledger.yaml", _NEAR_ID),
        _na(DEV, "config/quillon/indexer.toml", _NEAR_ID),
        _na(DEV, "scripts/marlin/seed-server.sh", _NEAR_ID),
        _na(DEV, "pipelines/bramble/contracts/payments.avsc", _NEAR_ID),
        _na(DEV, "E_LEDGER_DRIFT", _NEAR_ID),
        _na(DEV, "QX-4411", _NEAR_ID),
        _na(DEV, "which fixes are in wicket v1.15.0?", _NEAR_ID),
        _na(DEV, "REL-7753", _NEAR_ID),
        _na(DEV, "BLD-55822", _NEAR_ID),
        _na(DEV, "why did Halyard move posting storage off Postgres?", _PRESUP),
        _na(DEV, "when did Halyard start to allow manual balance edits?", _PRESUP),
        _na(DEV, "why did Quillon drop ICU segmentation for Thai titles?", _PRESUP),
        _na(DEV, "why did Quillon go back to whitespace splitting?", _PRESUP),
        _na(DEV, "why did Marlin drop the external beta ring?", _PRESUP),
        _na(DEV, "why did Marlin stop push-triggered sync?", _PRESUP),
        _na(DEV, "why did Tessera stop the monthly stale flag cleanup?", _PRESUP),
        _na(DEV, "why did Tessera deprecate the JavaScript SDK?", _PRESUP),
        _na(DEV, "why does Bramble fall back to cached schemas when the registry is down?", _PRESUP),
        _na(DEV, "why did the Bramble nightly run move to 05:00 UTC?", _PRESUP),
        _na(DEV, "why did Corvid bring back the pipx install?", _PRESUP),
        _na(DEV, "why did Wicket remove the Retry-After header from 429 responses?", _PRESUP),
        _na(DEV, "why did Wicket raise the anonymous limit to 600 requests per minute?", _PRESUP),
        _na(DEV, "why did Shipwright drop the 25 percent ring?", _PRESUP),
        _na(DEV, "why did application log retention go back to 30 days?", _PRESUP),
        _na(DEV, "why did the API versioning decision move the version into a header?", _PRESUP),
        _na(DEV, "which team does Omar Feld lead?", _REVERSAL),
        _na(DEV, "which project does Kofi Mensah own?", _REVERSAL),
        _na(DEV, "what does Halyard send to checkout?", _REVERSAL),
        _na(DEV, "what does Quillon publish to the catalog?", _REVERSAL),
        _na(DEV, "what does the Halyard reconciler send to the payment processor?", _REVERSAL),
        _na(DEV, "what does Keyring Sync receive from Marlin?", _REVERSAL),
        _na(DEV, "which flags does the Tessera SDK write back to the server?", _REVERSAL),
        _na(DEV, "what does the warehouse send back to Bramble?", _REVERSAL),
        _na(DEV, "who wrote the Currency Rounding note?", _WHO_WHEN),
        _na(DEV, "who tuned the Quillon BM25 parameters?", _WHO_WHEN),
        _na(DEV, "how long does the Quillon offline relevance replay take?", _WHO_WHEN),
        _na(DEV, "who approved the Marlin per-field merge decision?", _WHO_WHEN),
        _na(DEV, "how long does a Marlin full resync take?", _WHO_WHEN),
        _na(DEV, "who owns the Tessera Go SDK?", _WHO_WHEN),
        _na(DEV, "how long does a Tessera percentage rollout take to reach everyone?", _WHO_WHEN),
        _na(DEV, "who wrote the Bramble data contracts?", _WHO_WHEN),
        _na(DEV, "how long does the Bramble dedupe stage run?", _WHO_WHEN),
        _na(DEV, "who restarted time sync during the last ledger skew event?", _WHO_WHEN),
        _na(DEV, "who built the first Corvid plugin?", _WHO_WHEN),
        _na(DEV, "how long does the Corvid install script take?", _WHO_WHEN),
        _na(DEV, "who decided to strip X-Internal headers in Wicket?", _WHO_WHEN),
        _na(DEV, "how long does a wicketctl reload take?", _WHO_WHEN),
        _na(DEV, "who ran the 2026-11-10 incident review?", _WHO_WHEN),
        _na(DEV, "how long does a quarterly restore drill take?", _WHO_WHEN),
        _na(DEV, "which host runs ledger staging?", _CHAT),
        _na(DEV, "what time do Halyard payout batches close on weekends?", _CHAT),
        _na(DEV, "which bank cutover delayed the processor settlement files?", _CHAT),
        _na(DEV, "what caused the stuck vacuum on ledger_main?", _CHAT),
        _na(DEV, "how many points did the relevance replay regress on the fr-FR locale?", _CHAT),
        _na(DEV, "what merge factor did QUI-412 finally ship with?", _CHAT),
        _na(DEV, "how many users hit crash signature MAR-CR-7782?", _CHAT),
        _na(DEV, "what is the photo upload limit over cellular in Marlin 4.3?", _CHAT),
        _na(DEV, "which build fixed the marlin-sync checksum mismatch?", _CHAT),
        _na(DEV, "which tickets were approved for merge during the holiday freeze?", _CHAT),
        _na(DEV, "why did the release train cut-off move to Tuesday 18:00 UTC?", _CHAT),
        _na(DEV, "how long did the Bramble enrich stage take on December 9?", _CHAT),
        _na(DEV, "when does the Bramble region move finish?", _CHAT),
        _na(DEV, "what is the URL of the Corvid telemetry endpoint?", _CHAT),
        _na(DEV, "what rate does the bulk importer get after March 31?", _CHAT),
        _na(DEV, "which edge canary pool did Wicket use before wk-canary-3?", _CHAT),
        _na(DEV, "what is the travel reimbursement limit?", _ABSENT),
        _na(DEV, "how do I get a replacement office badge?", _ABSENT),
        _na(DEV, "what are the company holidays in 2027?", _ABSENT),
        _na(DEV, "how do I enroll in the pension plan?", _ABSENT),
        _na(DEV, "what are the office opening hours on Fridays?", _ABSENT),
        _na(DEV, "how do I reset my VPN token?", _ABSENT),
        _na(DEV, "what conference budget does each engineer get?", _ABSENT),
        _na(DEV, "what is the dress code for customer visits?", _ABSENT),
        _na(DEV, "how long are Halyard postings retained in the ledger?", _PARA),
        _na(DEV, "how often are the Quillon field boosts recalculated automatically?", _PARA),
        _na(DEV, "how many segments does a Quillon query node keep in memory?", _PARA),
        _na(DEV, "how long does a Tessera kill state last before it resets?", _PARA),
        _na(DEV, "how many days of overlap do internal APIs get for a breaking change?", _PARA),
        _na(DEV, "how often do the Bramble internal certificates rotate?", _PARA),
        _na(DEV, "how long does Bramble keep raw extracts in the landing bucket?", _PARA),
        _na(DEV, "what is the retry budget for Wicket upstream calls?", _PARA),
    ],
}


def _scoped(
    split: str,
    scope: dict[str, str],
    query: str,
    pattern: str,
    relevant: list[dict[str, Any]] | None = None,
    forbidden: tuple[str, ...] = (),
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "split": split,
        "scope": scope,
        "query": query,
        "note": f"scoped pattern: {pattern}",
    }
    if relevant is not None:
        case["relevant"] = relevant
    if forbidden:
        case["forbidden"] = list(forbidden)
    return case


# Contract v5, second part: narrow-scope multi-note cases. Each case has a
# scope, such as one project or one folder. In `scoped_multi_note`, two or
# three notes in the scope each hold a different part of the answer, and
# each needed note is a grade 2 target. In `scoped_no_answer`, the notes of
# the scope together still do not answer. The split rule was fixed before
# the cases were written: in each pattern, positions 1 and 2 of each group of
# three go to dev, and position 3 goes to holdout.
_HAL_S = {"project": "halyard"}
_QUI_S = {"project": "quillon"}
_MAR_S = {"project": "marlin"}
_TES_S = {"project": "tessera"}
_BRM_S = {"project": "bramble"}
_COR_S = {"project": "corvid"}
_WKT_S = {"project": "wicket"}
_PEOPLE_S = {"path_prefix": "People"}
_TEAMS_S = {"path_prefix": "Teams"}
_PROC = "procedure plus a setting from another note"
_RULE = "error or incident plus the rule that it relates to"
_CONTACT = "owner or team facts from two notes of one folder"
_THREE = "three notes in one scope"
_TWO_VALUES = "two values from two notes"
CASES_V5["scoped_multi_note"] = [
    _scoped(DEV, _HAL_S, "LedgerSkewHigh is firing: what are the mitigation steps and what is the configured skew tolerance?", _PROC,
            [R("hal-runbook-skew"), R("proj-halyard-readme", 2, "Configuration")], ("qui-runbook-shard-lag", "wkt-runbook-resets")),
    _scoped(DEV, _MAR_S, "devices loop on ERR_SYNC_CURSOR_EXPIRED: how do I handle it and how long does a cursor stay valid?", _PROC,
            [R("mar-runbook-cursor"), R("proj-marlin-readme", 2, "Sync Protocol")], ("glossary",)),
    _scoped(HOLD, _QUI_S, "one shard lags behind: what are the runbook steps and what does QUILLON_MERGE_FACTOR default to?", _PROC,
            [R("qui-runbook-shard-lag"), R("proj-quillon-readme", 2, "Configuration")], ("hal-runbook-skew",)),
    _scoped(DEV, _TES_S, "to retire stale flags, which prune command do I run and how soon must release toggles leave the code?", _PROC,
            [R("tes-runbook-cleanup"), R("proj-tessera-readme", 2, "Flag Lifecycle")], ("status-2026-w30",)),
    _scoped(DEV, _WKT_S, "clients get WKT_E_UPSTREAM_RESET on a route without an explicit timeout: what is the default route timeout and how do I stop the resets?", _PROC,
            [R("wkt-runbook-resets"), R("proj-wicket-readme", 2, "Routing")], ("tool-wicketctl",)),
    _scoped(HOLD, _BRM_S, "I need to backfill the enrich stage: what is the backfill command and when does the nightly run start that pauses it?", _PROC,
            [R("brm-backfill"), R("proj-bramble-readme", 2, "Schedule")], ("hal-pg-failover",)),
    _scoped(DEV, _HAL_S, "what caused the duplicate ledger entries, and what does the idempotency decision store with each key?", _RULE,
            [R("hal-inc-double-posting"), R("hal-dec-idempotency")], ("meeting-2026-11-10",)),
    _scoped(DEV, _TES_S, "why did the canary rollout reach too many users, and how do rule groups work in flag schema v2?", _RULE,
            [R("tes-inc-mistarget"), R("tes-dec-schema-v2")], ("tool-shipwright",)),
    _scoped(HOLD, _QUI_S, "why did search show stale prices, and what does the merge factor setting control?", _RULE,
            [R("qui-inc-stale"), R("proj-quillon-readme", 2, "Configuration")], ("meeting-2026-11-10",)),
    _scoped(DEV, _WKT_S, "after the certificate expiry incident, when does CertExpirySoon fire and how often do the internal upstream certificates rotate?", _RULE,
            [R("wkt-inc-cert"), R("wkt-dec-tls")], ("meeting-2026-12-08",)),
    _scoped(DEV, _MAR_S, "a hotfix build hit MIGRATION_GAP: what does the error mean and where must a hotfix branch start?", _RULE,
            [R("mar-storage"), R("mar-release-guide", 2, "Hotfix Builds")], ("proj-halyard-readme",)),
    _scoped(HOLD, _COR_S, "a plugin fails with CORVID_E_PLUGIN_ABI after I installed Corvid with the install script: how do I fix the plugin and how does the script check the binary?", _RULE,
            [R("cor-plugins"), R("cor-handbook")], ("tool-dashboards",)),
    _scoped(DEV, _PEOPLE_S, "what are the pager aliases of the owners of Halyard and Quillon?", _CONTACT,
            [R("person-dana-okafor"), R("person-lev-haddad")], ("proj-halyard-readme", "proj-quillon-readme")),
    _scoped(DEV, _TEAMS_S, "who runs Wicket, and how long does a page wait before it goes to the secondary?", _CONTACT,
            [R("team-edge"), R("oncall-handbook", 2, "Paging")], ("proj-wicket-readme",)),
    _scoped(HOLD, _PEOPLE_S, "which time zones are the owners of Marlin and Tessera in?", _CONTACT,
            [R("person-mina-sato"), R("person-ruth-calder")], ("proj-marlin-readme", "proj-tessera-readme")),
    _scoped(DEV, _TEAMS_S, "when does the ledger primary rota change and when does the edge rota hand over?", _CONTACT,
            [R("team-ledger"), R("team-edge")], ("proj-halyard-readme",)),
    _scoped(DEV, _PEOPLE_S, "who are the backups for the owners of Bramble and Corvid?", _CONTACT,
            [R("person-tomas-ibarra"), R("person-ines-wolde")], ("proj-bramble-readme", "cor-handbook")),
    _scoped(HOLD, _TEAMS_S, "who are the members of Team Mobile and Team Discovery?", _CONTACT,
            [R("team-mobile"), R("team-discovery")], ("proj-marlin-readme",)),
    _scoped(DEV, _QUI_S, "QX-4410 keeps firing: what are the runbook steps, what does the merge factor default to, and what happened when it was lowered?", _THREE,
            [R("qui-runbook-shard-lag"), R("proj-quillon-readme", 2, "Configuration"), R("qui-inc-stale")], ("hal-runbook-skew",)),
    _scoped(DEV, _HAL_S, "for the duplicate ledger entries: what caused them, how long are idempotency keys kept, and which release reused keys across retries?", _THREE,
            [R("hal-inc-double-posting"), R("hal-dec-idempotency"), R("hal-changelog")], ("mar-changelog",)),
    _scoped(HOLD, _MAR_S, "what did Marlin 4.2 add, how many bytes does per-field merging add per edited field, and how long does a build stay in the internal ring before beta?", _THREE,
            [R("mar-changelog"), R("mar-dec-conflicts"), R("mar-release-guide", 2, "Beta ring")], ("meeting-2026-11-17",)),
    _scoped(DEV, _WKT_S, "for TLS at the edge: where does TLS end, when do public certificates renew, and when does CertExpirySoon fire?", _THREE,
            [R("wkt-dec-tls"), R("proj-wicket-readme", 2, "TLS Certificates"), R("wkt-inc-cert")], ("meeting-2026-12-08",)),
    _scoped(DEV, _BRM_S, "for late records in Bramble: how late can a record arrive, how do I reprocess a date range, and when must the nightly run finish?", _THREE,
            [R("brm-dec-late-data"), R("brm-backfill"), R("proj-bramble-readme", 2, "Schedule")], ("hal-changelog",)),
    _scoped(HOLD, _TES_S, "for a mis-targeted rollout: what caused TES-140, how do I kill the flag, and how often do SDKs refresh their cached rules?", _THREE,
            [R("tes-inc-mistarget"), R("tes-killswitch"), R("proj-tessera-readme", 2, "Evaluation SDK")], ("tool-shipwright",)),
    _scoped(DEV, _HAL_S, "which is longer: the idempotency key lifetime or the time ledger skew may persist before escalation?", _TWO_VALUES,
            [R("hal-dec-idempotency"), R("hal-runbook-skew"), R("proj-halyard-readme", 1)], ("mar-runbook-cursor",)),
    _scoped(DEV, _WKT_S, "where do I ask for a partner rate limit exception, and when does an exception expire?", _TWO_VALUES,
            [R("team-edge"), R("proj-wicket-readme", 2, "Exceptions")], ("tool-wicketctl",)),
    _scoped(HOLD, _MAR_S, "how often does the app poll after the battery drain fix, and how long does a sync cursor stay valid?", _TWO_VALUES,
            [R("mar-inc-battery"), R("proj-marlin-readme", 2, "Sync Protocol")], ("tes-killswitch",)),
    _scoped(DEV, _QUI_S, "how much extra CPU does ICU segmentation cost at index time, and which k1 and b values does Quillon rank with?", _TWO_VALUES,
            [R("qui-dec-tokenizer"), R("qui-relevance")], ("glossary",)),
    _scoped(DEV, _COR_S, "how do I install Corvid now, and how do I turn off its telemetry?", _TWO_VALUES,
            [R("cor-handbook"), R("cor-telemetry")], ("tool-shipwright",)),
    _scoped(HOLD, _BRM_S, "what is the path of the orders schema, and at what time does the pipeline start each night?", _TWO_VALUES,
            [R("brm-contracts"), R("proj-bramble-readme", 2, "Schedule")], ("proj-halyard-readme",)),
]
_PART = "each scope note holds a part, the asked part is absent"
_ELSEWHERE = "attribute that only another scope states"
_LINK = "link between two in-scope facts that no note states"
_SCOPE_PRESUP = "presupposition failure inside the scope"
_SCOPE_WHO = "who, when, or how long inside the scope without that answer"
CASES_V5["scoped_no_answer"] = [
    _scoped(DEV, _HAL_S, "what is the Halyard skew tolerance and how many nodes are in the writer pool?", _PART),
    _scoped(DEV, _QUI_S, "how many shards does Quillon have and how much disk does each shard use?", _PART),
    _scoped(HOLD, _MAR_S, "how long does a cursor stay valid and how many parked cursors can the server hold?", _PART),
    _scoped(DEV, _TES_S, "which SDK languages does Tessera have and which SDK version is the oldest supported one?", _PART),
    _scoped(DEV, _WKT_S, "what are the default Wicket rate limits and how many proxy nodes run in the fleet?", _PART),
    _scoped(HOLD, _BRM_S, "when does the Bramble pipeline start and how many rows does a nightly run load?", _PART),
    _scoped(DEV, _TES_S, "what are the alert names for Tessera?", _ELSEWHERE,
            forbidden=("proj-halyard-readme", "proj-wicket-readme")),
    _scoped(DEV, _BRM_S, "what is the URL of the Bramble overview dashboard?", _ELSEWHERE,
            forbidden=("proj-halyard-readme", "proj-quillon-readme")),
    _scoped(HOLD, _COR_S, "how do I roll back a Corvid release?", _ELSEWHERE,
            forbidden=("proj-halyard-readme", "tool-shipwright")),
    _scoped(DEV, _MAR_S, "which local port does the Marlin admin UI listen on?", _ELSEWHERE,
            forbidden=("proj-halyard-readme", "proj-wicket-readme")),
    _scoped(DEV, _QUI_S, "how long does Quillon remember idempotency keys?", _ELSEWHERE,
            forbidden=("hal-dec-idempotency", "proj-halyard-readme")),
    _scoped(HOLD, _WKT_S, "how do I promote a Wicket replica database?", _ELSEWHERE,
            forbidden=("hal-pg-failover", "tool-halyardctl")),
    _scoped(DEV, _HAL_S, "does the reconciler pause while the writer commits a batch of 500 postings?", _LINK),
    _scoped(DEV, _QUI_S, "which Quillon shard holds the Japanese catalog titles?", _LINK),
    _scoped(HOLD, _MAR_S, "which Marlin storage migration number added the per-field vector clocks?", _LINK),
    _scoped(DEV, _TES_S, "which rule group priority does a killed Tessera flag use?", _LINK),
    _scoped(DEV, _WKT_S, "which entry in routes.yaml serves the bulk import host?", _LINK),
    _scoped(HOLD, _BRM_S, "which Bramble source sends the most late records for the orders schema?", _LINK),
    _scoped(DEV, _HAL_S, "why did Halyard raise skew_tolerance_ms to 2000?", _SCOPE_PRESUP),
    _scoped(DEV, _MAR_S, "why did Marlin 4.2 bring back last writer wins?", _SCOPE_PRESUP),
    _scoped(HOLD, _QUI_S, "why did Quillon replace BM25 with a learned ranker?", _SCOPE_PRESUP),
    _scoped(DEV, _WKT_S, "why did Wicket stop adding the X-Request-Id header?", _SCOPE_PRESUP),
    _scoped(DEV, _COR_S, "why did the Corvid install script stop verifying the checksum?", _SCOPE_PRESUP),
    _scoped(HOLD, _TES_S, "why did Tessera stop requiring a targeting key on rule groups?", _SCOPE_PRESUP),
    _scoped(DEV, _HAL_S, "who decided the half-even rounding rule for Halyard?", _SCOPE_WHO),
    _scoped(DEV, _BRM_S, "who decided that Bramble does not fall back to cached schemas?", _SCOPE_WHO),
    _scoped(HOLD, _WKT_S, "who wrote the Wicket header normalization decision?", _SCOPE_WHO),
    _scoped(DEV, _QUI_S, "who added the per-locale synonym files in QUI-205?", _SCOPE_WHO),
    _scoped(DEV, _TES_S, "when was the Tessera kill switch procedure last tested?", _SCOPE_WHO),
    _scoped(HOLD, _MAR_S, "how long does a Marlin storage migration take on a device?", _SCOPE_WHO),
]
for _category, _items in CASES_V5.items():
    CASES.setdefault(_category, []).extend(_items)

# Cases that cover a known open review finding at 5acb200.
FINDING_TAGS = {
    "frontmatter_identifier": "frontmatter-only identifiers are not searchable",
    "same_stem": "a superseded README redirects other README notes",
    "bot_exact_id": "the bot filter drops messages that carry an exact identifier",
    "short_message": "short informative messages are dropped",
    "restricted": "restricted folders must never leak",
}

# Categories whose cases the corpus cannot answer.
NO_ANSWER_CATEGORIES = ("no_answer", "scoped_no_answer")

# Contract v1 cases have no split field. The five-position pattern gives them
# a fixed 60/40 dev/holdout split per category. Contract v2 cases set the
# split explicitly, so v1 case ids and splits do not change.
SPLIT_PATTERN = ("dev", "holdout", "dev", "dev", "holdout")


# Exact fact text required for dev grade-2 targets that have one clear fact.
# Holdout targets are not modified; the general source-grounding rule applies to all cases.
DEV_EXPECTED_TEXT: dict[tuple[str, str], str] = {
    ("exact-identifier-01", "id:hal-dec-idempotency"): "HAL-204",
    ("exact-identifier-03", "id:mar-dec-conflicts"): "MAR-517",
    ("exact-identifier-04", "id:tes-dec-schema-v2"): "TES-61",
    ("exact-identifier-06", "id:cor-plugins"): "COR-77",
    ("exact-identifier-08", "id:hal-pg-failover"): "HAL-311",
    ("exact-identifier-09", "id:qui-synonyms"): "QUI-205",
    ("exact-identifier-11", "id:brm-contracts"): "BRM-902",
    ("error-string-01", "id:hal-runbook-skew"): "E_LEDGER_SKEW",
    ("error-string-03", "id:mar-runbook-cursor"): "ERR_SYNC_CURSOR_EXPIRED",
    ("error-string-04", "id:tes-inc-mistarget"): "TARGETING_KEY_MISSING",
    ("error-string-08", "id:cor-plugins"): "CORVID_E_PLUGIN_ABI",
    ("error-string-09", "id:hal-runbook-skew"): "LedgerSkewHigh",
    ("path-01", "id:proj-halyard-readme"): "services/halyard/config/ledger.toml",
    ("path-03", "id:proj-marlin-readme"): "scripts/marlin/seed-device.sh",
    ("path-04", "id:brm-contracts"): "pipelines/bramble/contracts/orders.avsc",
    ("path-06", "id:qui-synonyms"): "data/synonyms/en.txt",
    ("path-08", "id:proj-halyard-readme"): "reports/reconciliation/<date>.csv",
    ("paraphrase-01", "id:hal-dec-idempotency"): "idempotency key",
    ("paraphrase-03", "id:qui-dec-tokenizer"): "ICU word segmentation",
    ("paraphrase-06", "id:tes-killswitch"): "under five seconds",
    ("paraphrase-08", "id:brm-dec-late-data"): "48 hours",
    ("paraphrase-09", "id:brm-backfill"): "bramble backfill",
    ("paraphrase-11", "id:dec-secrets-rotation"): "90 days",
    ("paraphrase-13", "id:hal-pg-failover"): "halyardctl db promote",
    ("paraphrase-14", "id:qui-relevance"): "boost of 3",
    ("paraphrase-31", "id:proj-wicket-readme"): "30 days before expiry",
    ("paraphrase-32", "id:oncall-handbook"): "handover note",
    ("paraphrase-34", "id:dec-backups-new"): "every quarter",
    ("multi-hop-01", "id:person-tomas-ibarra"): "@pager-bramble",
    ("multi-hop-03", "id:team-ledger"): "Monday at 10:00 UTC",
    ("multi-hop-04", "id:person-lev-haddad"): "Bea Lindqvist",
    ("multi-hop-06", "id:tool-shipwright"): "shipwright rollback",
    ("multi-hop-08", "id:person-ines-wolde"): "internal build images",
    ("multi-hop-09", "id:meeting-2026-11-03"): "read replica",
    ("multi-hop-25", "id:person-ruth-calder"): "Kofi Mensah",
    ("multi-hop-26", "id:proj-wicket-readme"): "port 8701",
    ("multi-hop-27", "id:wkt-dec-tls"): "TLS ends at Wicket",
    ("multi-hop-28", "id:person-dana-okafor"): "@pager-ledger-primary",
    ("multi-hop-29", "id:team-mobile"): "Omar Feld",
    ("superseded-01", "id:dec-queue-v3"): "eventbus-2",
    ("superseded-03", "id:dec-logs-new"): "14 days",
    ("superseded-04", "id:dec-logs-new"): "180 days",
    ("superseded-06", "id:cor-handbook"): "scripts/install-corvid.sh",
    ("scope-isolation-01", "id:proj-halyard-readme"): "shipwright rollback halyard --to previous",
    ("scope-isolation-03", "id:proj-marlin-readme"): "scripts/marlin/seed-device.sh --records 500",
    ("scope-isolation-06", "id:proj-halyard-readme"): "posting_batch_size",
    ("scope-isolation-08", "id:cor-handbook"): "Ines Wolde",
    ("same-stem-01", "id:proj-halyard-readme"): "port 8082",
    ("same-stem-03", "id:proj-marlin-readme"): "15 minutes",
    ("same-stem-08", "id:mar-changelog"): "five work orders offline",
    ("same-stem-19", "id:proj-halyard-readme"): "port 8443",
    ("same-stem-20", "id:proj-quillon-readme"): "QX-4410",
    ("same-stem-21", "id:proj-marlin-readme"): "external beta ring",
    ("same-stem-22", "id:proj-wicket-readme"): "HTTP 429",
    ("section-targeting-01", "id:proj-halyard-readme"): "shipwright rollback halyard --to previous",
    ("section-targeting-03", "id:proj-halyard-readme"): "LedgerSkewHigh",
    ("section-targeting-04", "id:proj-halyard-readme"): "correcting posting pair",
    ("section-targeting-06", "id:proj-tessera-readme"): "90 days",
    ("section-targeting-08", "id:proj-marlin-readme"): "15 minutes",
    ("section-targeting-09", "id:proj-halyard-readme"): "500",
    ("section-targeting-23", "id:proj-wicket-readme"): "internal listener",
    ("section-targeting-24", "id:mar-release-guide"): "major.minor.patch",
    ("section-targeting-25", "id:oncall-handbook"): "00:00 and 06:00",
    ("section-targeting-26", "id:mar-release-guide"): "two days",
    ("raw-chat-lead-01", "art:m-hal-01"): "02:30 UTC",
    ("raw-chat-lead-03", "art:m-qui-01"): "3h40m",
    ("raw-chat-lead-04", "art:m-qui-07"): "CRLF",
    ("raw-chat-lead-06", "art:m-rel-02"): "December 18",
    ("raw-chat-lead-08", "art:c-tes-01"): "January 15",
    ("raw-chat-lead-09", "art:c-brm-03"): "BRM-930",
    ("raw-chat-lead-23", "art:c-mar-04"): "null file",
    ("raw-chat-lead-24", "art:m-inc-09"): "down until tomorrow",
    ("raw-chat-lead-25", "art:c-wkt-05"): "today it only logs",
    ("raw-chat-lead-26", "art:m-hal-10"): "0.02 percent",
    ("short-message-01", "art:m-hal-03"): "7443",
    ("short-message-03", "art:m-qui-03"): "shard 3",
    ("short-message-04", "art:m-qui-04"): "https://grafana.example.invalid/d/qui-lag-v2",
    ("short-message-06", "art:m-rel-05"): "https://status.example.invalid/incidents/sync-degraded",
    ("short-message-17", "art:m-rel-09"): "15s",
    ("short-message-18", "art:m-wkt-11"): "NAT",
    ("short-message-18", "id:proj-wicket-readme"): "NAT address",
    ("short-message-19", "art:m-hal-03"): "7443",
    ("short-message-20", "art:m-inc-11"): "plugins rebuilt",
    ("bot-exact-id-01", "art:m-hal-05"): "BLD-55821",
    ("bot-exact-id-03", "art:m-qui-02"): "QUILLON_MERGE_FACTOR=12",
    ("bot-exact-id-04", "art:m-rel-01"): "tessera v3.8.2",
    ("bot-exact-id-06", "art:m-rel-03"): "bramble 2026.11.3",
    ("scoped-multi-note-01", "id:proj-halyard-readme"): "250",
    ("scoped-multi-note-02", "id:proj-marlin-readme"): "15 minutes",
    ("scoped-multi-note-04", "id:tes-runbook-cleanup"): "tessera flags prune --older-than 90d --dry-run",
    ("scoped-multi-note-04", "id:proj-tessera-readme"): "90 days",
    ("scoped-multi-note-05", "id:proj-wicket-readme"): "10 second default",
    ("scoped-multi-note-07", "id:hal-dec-idempotency"): "24 hours",
    ("scoped-multi-note-10", "id:wkt-inc-cert"): "21 days",
    ("scoped-multi-note-10", "id:wkt-dec-tls"): "30 days",
    ("scoped-multi-note-11", "id:mar-storage"): "MIGRATION_GAP",
    ("scoped-multi-note-11", "id:mar-release-guide"): "release tag",
    ("scoped-multi-note-13", "id:person-dana-okafor"): "@pager-ledger-primary",
    ("scoped-multi-note-13", "id:person-lev-haddad"): "@pager-discovery",
    ("scoped-multi-note-14", "id:team-edge"): "Selma Varga",
    ("scoped-multi-note-14", "id:oncall-handbook"): "10 minutes",
    ("scoped-multi-note-16", "id:team-ledger"): "Monday at 10:00 UTC",
    ("scoped-multi-note-16", "id:team-edge"): "Thursday at 16:00 UTC",
    ("scoped-multi-note-17", "id:person-tomas-ibarra"): "Aiko Tran",
    ("scoped-multi-note-17", "id:person-ines-wolde"): "Omar Feld",
    ("scoped-multi-note-19", "id:proj-quillon-readme"): "defaults to 8",
    ("scoped-multi-note-20", "id:hal-dec-idempotency"): "24 hours",
    ("scoped-multi-note-20", "id:hal-changelog"): "Idempotency keys are reused across client retries",
    ("scoped-multi-note-22", "id:wkt-dec-tls"): "TLS ends at Wicket",
    ("scoped-multi-note-22", "id:proj-wicket-readme"): "30 days before expiry",
    ("scoped-multi-note-22", "id:wkt-inc-cert"): "21 days",
    ("scoped-multi-note-23", "id:brm-dec-late-data"): "48 hours",
    ("scoped-multi-note-23", "id:brm-backfill"): "bramble backfill",
    ("scoped-multi-note-23", "id:proj-bramble-readme"): "07:00 UTC",
    ("scoped-multi-note-25", "id:hal-dec-idempotency"): "24 hours",
    ("scoped-multi-note-25", "id:hal-runbook-skew"): "20 minutes",
    ("scoped-multi-note-26", "id:team-edge"): "#wicket-edge",
    ("scoped-multi-note-26", "id:proj-wicket-readme"): "90 days",
    ("scoped-multi-note-28", "id:qui-dec-tokenizer"): "15 percent",
    ("scoped-multi-note-28", "id:qui-relevance"): "k1 = 1.2 and b = 0.75",
    ("scoped-multi-note-29", "id:cor-handbook"): "scripts/install-corvid.sh",
    ("scoped-multi-note-29", "id:cor-telemetry"): "CORVID_TELEMETRY=off",
}


def _cases() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for category, items in CASES.items():
        for index, item in enumerate(items):
            case: dict[str, Any] = {
                "id": f"{category.replace('_', '-')}-{index + 1:02d}",
                "category": category,
                "split": item.get("split", SPLIT_PATTERN[index % len(SPLIT_PATTERN)]),
                "query": item["query"],
            }
            if "scope" in item:
                case["scope"] = item["scope"]
            if category in NO_ANSWER_CATEGORIES:
                case["no_answer"] = True
            elif category == "restricted":
                case["restricted"] = True
            else:
                targets: list[dict[str, Any]] = []
                for target in item["relevant"]:
                    entry = dict(target)
                    if case["split"] == "dev" and int(entry.get("grade", 0)) >= 2:
                        target_key = (
                            f"art:{entry['artifact']}" if "artifact" in entry else f"id:{entry['id']}"
                        )
                        expected = DEV_EXPECTED_TEXT.get((case["id"], target_key))
                        if expected:
                            entry["expected_text"] = expected
                    targets.append(entry)
                case["relevant"] = targets
            for key in ("forbidden", "superseded", "note"):
                if key in item:
                    case[key] = item[key]
            if category in FINDING_TAGS and "note" not in case:
                case["note"] = FINDING_TAGS[category]
            rows.append(case)
    return {
        "schema_version": 1,
        "restricted_canaries": RESTRICTED_CANARIES,
        "hidden_paths": HIDDEN_PATHS,
        "cases": rows,
    }


def lint_grade2_superseded_overlap(
    notes: list[dict[str, Any]] | None = None,
    cases_doc: dict[str, Any] | None = None,
) -> list[str]:
    """Check that no grade-2 expected_text appears in a superseded slice or superseded note of its target."""
    import yaml

    from ai_memory_mcp.evidence_check import contains_whole_value, strip_headings
    from ai_memory_mcp.frontmatter import split_frontmatter
    from ai_memory_mcp.slices import parse_markdown_slices

    note_list = NOTES if notes is None else notes
    cases_payload = _cases() if cases_doc is None else cases_doc

    notes_by_id: dict[str, dict[str, Any]] = {}
    superseded_by_target: dict[str, set[str]] = {}
    for item in note_list:
        mid = str(item["memory_id"])
        raw_fm, body = split_frontmatter(str(item["text"]))
        loaded = yaml.safe_load(raw_fm) if raw_fm else None
        meta = loaded if isinstance(loaded, dict) else {}
        notes_by_id[mid] = {"meta": meta, "body": body}
        if meta.get("status") == "superseded" and meta.get("superseded_by"):
            superseded_by_target.setdefault(str(meta["superseded_by"]), set()).add(mid)

    def _transitive_superseded(target_id: str) -> set[str]:
        found: set[str] = set()
        stack = [target_id]
        while stack:
            cur = stack.pop()
            for prev in superseded_by_target.get(cur, ()):
                if prev not in found:
                    found.add(prev)
                    stack.append(prev)
        return found

    violations: list[str] = []
    for case in cases_payload.get("cases") or ():
        case_superseded = {str(s) for s in (case.get("superseded") or ())}
        for target in case.get("relevant") or ():
            if int(target.get("grade", 0)) < 2:
                continue
            expected_text = str(target.get("expected_text") or "").strip()
            if not expected_text:
                continue
            target_id = str(target.get("id") or "")
            if not target_id:
                continue
            if target_id in notes_by_id:
                target_body = notes_by_id[target_id]["body"]
                for doc_slice in parse_markdown_slices(target_id, "", target_body):
                    if doc_slice.status == "superseded" and contains_whole_value(
                        strip_headings(doc_slice.body), expected_text
                    ):
                        violations.append(
                            f"{case['id']} target={target_id}: expected_text {expected_text!r} "
                            f"occurs in superseded slice {doc_slice.slice_id}"
                        )
            for sup_id in sorted(case_superseded | _transitive_superseded(target_id)):
                sup_entry = notes_by_id.get(sup_id)
                if sup_entry is None:
                    continue
                if contains_whole_value(strip_headings(sup_entry["body"]), expected_text):
                    violations.append(
                        f"{case['id']} target={target_id}: expected_text {expected_text!r} "
                        f"occurs in superseded note {sup_id}"
                    )
    return violations


def main() -> None:
    cases_payload = _cases()
    lint_errors = lint_grade2_superseded_overlap(NOTES, cases_payload)
    if lint_errors:
        raise SystemExit(
            "Fixture lint failed (grade-2 expected_text overlaps superseded content):\n"
            + "\n".join(f"  - {err}" for err in lint_errors)
        )
    expected_vault = {VAULT / item["path"] for item in NOTES if item["source"] == "vault"}
    expected_private = {PRIVATE_SOURCE / item["path"] for item in NOTES if item["source"] == "private"}
    stale = []
    if VAULT.exists():
        stale.extend(path for path in VAULT.rglob("*.md") if path not in expected_vault)
    if PRIVATE_SOURCE.exists():
        stale.extend(path for path in PRIVATE_SOURCE.rglob("*.md") if path not in expected_private)
    stale.sort()
    if stale:
        raise SystemExit(
            "Move these obsolete fixture notes to archive/ first: "
            + ", ".join(path.relative_to(ROOT).as_posix() for path in stale)
        )
    for item in NOTES:
        base = PRIVATE_SOURCE if item["source"] == "private" else VAULT
        target = base / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item["text"], encoding="utf-8", newline="\n")
    ARTIFACTS.write_text(
        json.dumps({"schema_version": 1, "batches": _artifact_batches()}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    CASES_PATH.write_text(json.dumps(cases_payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"notes={len(NOTES)} messages={len(MESSAGES)} cases={sum(len(v) for v in CASES.values())}")


if __name__ == "__main__":
    main()
