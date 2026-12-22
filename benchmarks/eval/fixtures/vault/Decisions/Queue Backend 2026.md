---
schema_version: 2
memory_id: dec-queue-v3
title: "Queue Backend 2026"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-08-30
supersedes:
  - "dec-queue-v2"
provenance:
  - source: synthetic
    reference: eval:dec-queue-v3
---

# Queue Backend 2026

Replaces [[Queue Backend 2025]].

## Decision

All teams use the shared event log `eventbus-2`. Topics keep 7 days of history. Teams no longer run their own brokers or logs.

## Consequences

Consumers that need longer history must write to their own store.
