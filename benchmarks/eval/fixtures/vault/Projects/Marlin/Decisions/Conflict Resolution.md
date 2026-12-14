---
schema_version: 2
memory_id: mar-dec-conflicts
title: "Conflict Resolution"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-09-01
scope_kind: project
scope_id: marlin
supersedes:
  - "mar-dec-lww"
provenance:
  - source: synthetic
    reference: eval:mar-dec-conflicts
---

# Conflict Resolution

Decision for MAR-517. This replaces [[Last Writer Wins]].

## Decision

Marlin merges concurrent offline edits per field. Each field carries a vector clock entry per device. Concurrent changes to different fields both survive. Concurrent changes to the same field keep both values and flag the record for the technician to choose.

## Consequences

- Records grow by about 40 bytes per edited field.
- The server never silently discards a technician's edit.
