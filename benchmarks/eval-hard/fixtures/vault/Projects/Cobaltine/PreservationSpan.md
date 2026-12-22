---
schema_version: 2
memory_id: cobaltine-preservation-span
title: "Dispensary Record Preservation"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-07-12
updated: 2026-10-28
scope_kind: project
scope_id: cobaltine
tags:
  - cobaltine
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:cobaltine-preservation-span
---

# Dispensary Record Preservation

## Prescription Logs

Electronic dispensing journals bind prescriber identifiers, batch numbers, and counseling notes for each filled order. Nightly digests sign every daily batch with SHA-256 hashes.

## Statutory Lifespan

Completed dispensing records stay locked in immutable cold storage for 7 years to satisfy regional health inspectors. Destruction certificates require board secretary countersignature.

## Export Format

Inspectors receive CSV bundles encrypted with public PGP keys.
