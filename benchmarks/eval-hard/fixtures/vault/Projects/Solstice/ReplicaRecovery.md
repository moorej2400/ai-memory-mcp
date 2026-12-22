---
schema_version: 2
memory_id: solstice-replica-recovery
title: "Clinical Chart Preservation"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-01-19
updated: 2026-03-27
scope_kind: project
scope_id: solstice
tags:
  - solstice
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:solstice-replica-recovery
---

# Clinical Chart Preservation

## Record Storage

Electronic patient charts live on mirrored NVMe clusters inside twin subterranean server closets. Audit trails log every chart view with clinician badge identifiers.

## Offsite Replica Cadence

Encrypted recovery images transmit to the secondary regional bunker every 6 hours with automated checksum validation. Quarterly restore drills verify full recovery within forty minutes.

## Retention Span

Adult clinical charts stay accessible for ten calendar years past final visit.
