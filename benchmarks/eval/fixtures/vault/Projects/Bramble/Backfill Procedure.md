---
schema_version: 2
memory_id: brm-backfill
title: "Backfill Procedure"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: bramble
provenance:
  - source: synthetic
    reference: eval:brm-backfill
---

# Backfill Procedure

Reprocess a date range for one stage with:

`bramble backfill --from 2026-10-01 --to 2026-10-07 --stage enrich`

Backfills run with low priority and pause automatically while the nightly run is active.
