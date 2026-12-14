---
schema_version: 2
memory_id: hal-dec-idempotency
title: "Idempotency Keys for Postings"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-05-20
scope_kind: project
scope_id: halyard
related:
  - "[[Halyard]]"
provenance:
  - source: synthetic
    reference: eval:hal-dec-idempotency
---

# Idempotency Keys for Postings

Decision record for HAL-204.

## Context

Checkout retries a posting call when the network drops. Without protection, one purchase can create two ledger entries.

## Decision

Every posting request carries a client-supplied idempotency key. The writer stores the key with the resulting posting ids for 24 hours. A repeated key returns the stored result instead of writing again.

## Consequences

- Clients must generate keys per business operation, not per HTTP attempt.
- Keys expire after `idempotency_ttl_hours`; later duplicates are caught only by reconciliation.
