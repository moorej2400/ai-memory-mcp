---
schema_version: 2
memory_id: mar-storage
title: "Offline Storage Schema"
type: memory
record_type: reference
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: marlin
provenance:
  - source: synthetic
    reference: eval:mar-storage
---

# Offline Storage Schema

The app stores records in an on-device SQLite database. Migrations are numbered and must run in order.

## Errors

`MIGRATION_GAP` means the app found migration 14 but not 13, usually because a hotfix build skipped one. Ship a build that contains every intermediate migration.
