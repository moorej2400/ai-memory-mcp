---
schema_version: 2
memory_id: mar-dec-lww
title: "Last Writer Wins"
type: memory
record_type: decision
kind: decision
domain: work
status: superseded
created: 2026-06-01
updated: 2025-08-10
scope_kind: project
scope_id: marlin
superseded_by: mar-dec-conflicts
provenance:
  - source: synthetic
    reference: eval:mar-dec-lww
---

# Last Writer Wins

Original merge rule for Marlin offline edits.

## Decision

When two devices change the same record, the change with the latest device timestamp wins for the whole record.

## Status

Replaced because device clocks drift and whole-record overwrite lost unrelated field edits.
