---
schema_version: 2
memory_id: hal-pg-failover
title: "Ledger Database Failover"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: halyard
related:
  - "[[Halyard]]"
provenance:
  - source: synthetic
    reference: eval:hal-pg-failover
---

# Ledger Database Failover

Procedure tracked in HAL-311.

## Before promotion

Confirm the primary is really gone: the writer health check fails from two zones and the replica replay lag has stopped growing.

## Promotion

Run `halyardctl db promote --replica ledger-b`. The replica listens on port 5433 until promotion and then takes over the primary service name.

## After promotion

1. Point `ledger-writer` at the new primary by reloading its service discovery entry.
2. Rebuild a fresh replica from the newest base backup.
3. Run a reconciliation pass for the outage window before reopening payouts.
