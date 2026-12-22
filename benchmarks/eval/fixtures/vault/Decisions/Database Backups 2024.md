---
schema_version: 2
memory_id: dec-backups-old
title: "Database Backups 2024"
type: memory
record_type: decision
kind: decision
domain: work
status: superseded
created: 2026-06-01
updated: 2024-09-12
superseded_by: dec-backups-new
provenance:
  - source: synthetic
    reference: eval:dec-backups-old
---

# Database Backups 2024

## Decision

Production databases take a full backup every night and keep 14 days of backups.
