---
schema_version: 2
memory_id: proj-halyard-readme
title: "Halyard"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: halyard
related:
  - "[[Dana Okafor]]"
  - "[[Team Ledger]]"
  - "[[Shipwright]]"
  - "[[Currency Rounding]]"
tags:
  - project
  - payments
provenance:
  - source: synthetic
    reference: eval:proj-halyard-readme
---

# Halyard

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
