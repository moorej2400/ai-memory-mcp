---
schema_version: 2
memory_id: marigold-receipt-clearance
title: "Supplier Statement Clearance"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-01-19
updated: 2026-03-27
scope_kind: project
scope_id: marigold
tags:
  - marigold
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:marigold-receipt-clearance
---

# Supplier Statement Clearance

## Accounts Payable

Clerks match incoming merchant statements against signed purchase authorizations before queuing wire payouts. Duplicate reference numbers halt automatically inside the intake queue.

## Endorsement Tiers

Any single outlay exceeding 15,000 dollars requires dual executive signoff from both department director and comptroller. Smaller outlays clear with single team lead endorsement.

## Archival Receipts

Scanned PDF vouchers remain immutable inside cold object buckets for seven fiscal years.
