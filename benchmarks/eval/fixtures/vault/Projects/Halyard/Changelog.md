---
schema_version: 2
memory_id: hal-changelog
title: "Changelog"
type: memory
record_type: reference
kind: log
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: halyard
provenance:
  - source: synthetic
    reference: eval:hal-changelog
---

# Changelog

## 2026.11

- Writer batches postings in groups of 500.
- Reconciliation report gained a currency column.

## 2026.10

- Idempotency keys are reused across client retries.
