---
schema_version: 2
memory_id: dec-backups-new
title: "Database Backups"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-03-30
supersedes:
  - "dec-backups-old"
provenance:
  - source: synthetic
    reference: eval:dec-backups-new
---

# Database Backups

Replaces [[Database Backups 2024]].

## Decision

Full backups run weekly on Sunday. Write-ahead log archiving runs continuously between full backups. Point-in-time restore covers the last 35 days.

## Verification

A restore drill runs every quarter on a copy of each production database.
