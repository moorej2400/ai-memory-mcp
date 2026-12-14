---
schema_version: 2
memory_id: dec-queue-v1
title: "Queue Backend 2024"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2024-02-10
superseded_by: dec-queue-v2
provenance:
  - source: synthetic
    reference: eval:dec-queue-v1
---

# Queue Backend 2024

## Decision

Services exchange asynchronous messages through a managed AMQP broker with one queue per consumer.

## Reason

The broker was the quickest option to run with a small team.
