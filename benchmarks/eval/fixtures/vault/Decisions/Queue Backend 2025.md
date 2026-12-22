---
schema_version: 2
memory_id: dec-queue-v2
title: "Queue Backend 2025"
type: memory
record_type: decision
kind: decision
domain: work
status: superseded
created: 2026-06-01
updated: 2025-03-14
supersedes:
  - "dec-queue-v1"
superseded_by: dec-queue-v3
provenance:
  - source: synthetic
    reference: eval:dec-queue-v2
---

# Queue Backend 2025

Replaces [[Queue Backend 2024]].

## Decision

Move asynchronous messaging to a partitioned commit log so consumers can replay history.
