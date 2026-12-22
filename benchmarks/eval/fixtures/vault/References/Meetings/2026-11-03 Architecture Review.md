---
schema_version: 2
memory_id: meeting-2026-11-03
title: "2026-11-03 Architecture Review"
type: memory
record_type: meeting
kind: log
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
related:
  - "[[Ledger Database Failover]]"
  - "[[Acquisition Planning]]"
provenance:
  - source: synthetic
    reference: eval:meeting-2026-11-03
---

# 2026-11-03 Architecture Review

## Decisions

- Halyard moves balance queries for reports to a read replica so the primary only serves the writer. See [[Ledger Database Failover]].
- Quillon keeps twelve shards for now.

## Notes

Strategy topics were discussed separately; see [[Acquisition Planning]].
