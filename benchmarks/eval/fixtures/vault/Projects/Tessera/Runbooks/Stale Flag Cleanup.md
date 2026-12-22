---
schema_version: 2
memory_id: tes-runbook-cleanup
title: "Stale Flag Cleanup"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: tessera
provenance:
  - source: synthetic
    reference: eval:tes-runbook-cleanup
---

# Stale Flag Cleanup

Run `tessera flags prune --older-than 90d --dry-run` monthly, review the list with flag owners, then run it without `--dry-run`.
