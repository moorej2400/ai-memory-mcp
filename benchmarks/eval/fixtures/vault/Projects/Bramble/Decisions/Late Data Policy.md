---
schema_version: 2
memory_id: brm-dec-late-data
title: "Late Data Policy"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: bramble
provenance:
  - source: synthetic
    reference: eval:brm-dec-late-data
---

# Late Data Policy

## Decision

Bramble accepts records that arrive up to 48 hours after their business date. Later records go to a correction table that finance reviews weekly.

## Related work

BRM-930 backfills the correction table for October.
