---
schema_version: 2
memory_id: mar-runbook-cursor
title: "Cursor Expired"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: marlin
related:
  - "[[Marlin]]"
provenance:
  - source: synthetic
    reference: eval:mar-runbook-cursor
---

# Cursor Expired

Devices report `ERR_SYNC_CURSOR_EXPIRED` when they reconnect after the cursor lifetime has passed.

## Handling

The app runs a full resync automatically. If a device loops on the error, clear its sync state from the admin console.

## Tuning

The server reads the lifetime from `MARLIN_CURSOR_TTL` in seconds. Raising it increases server memory for parked cursors.
