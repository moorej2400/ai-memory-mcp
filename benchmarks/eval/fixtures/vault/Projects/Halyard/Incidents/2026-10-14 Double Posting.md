---
schema_version: 2
memory_id: hal-inc-double-posting
title: "Duplicate ledger entries after gateway timeout"
type: memory
record_type: incident
kind: incident
domain: work
status: active
created: 2026-06-01
updated: 2026-10-20
scope_kind: project
scope_id: halyard
identifiers:
  - HAL-1187
related:
  - "[[Idempotency Keys for Postings]]"
provenance:
  - source: synthetic
    reference: eval:hal-inc-double-posting
---

# Duplicate ledger entries after gateway timeout

## Summary

For 47 minutes, a subset of card captures produced two identical posting pairs. Finance found 312 affected purchases in the next morning's mismatch report.

## Root cause

The gateway client used a 1.5 second timeout. Slow commits made the client retry with a fresh idempotency key per attempt, so the writer treated each retry as new work.

## Fix

- The client now reuses one key per capture.
- The client timeout was raised.
- A cleanup job reversed the duplicate pairs with correcting postings.

## Follow-up

Reconciliation alerts now page instead of only opening a ticket.
