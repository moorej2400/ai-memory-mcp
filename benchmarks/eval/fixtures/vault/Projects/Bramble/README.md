---
schema_version: 2
memory_id: proj-bramble-readme
title: "Bramble"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: bramble
related:
  - "[[Tomas Ibarra]]"
provenance:
  - source: synthetic
    reference: eval:proj-bramble-readme
---

# Bramble

Bramble is the nightly batch pipeline that turns operational exports into analytics tables.

## Stages

1. Extract pulls exports from source systems.
2. Dedupe removes repeated records by business key.
3. Enrich joins reference data such as geography.
4. Load writes partitioned tables to the warehouse.

## Schedule

The pipeline starts at 03:00 UTC and must finish before 07:00 UTC.

## Storage

Raw extracts land in the `bramble-raw-landing` bucket under one prefix per source and date.

## Ownership

Owner: [[Tomas Ibarra]]. For failures, page the owner directly.
