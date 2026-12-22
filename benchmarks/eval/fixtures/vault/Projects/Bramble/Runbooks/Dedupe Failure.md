---
schema_version: 2
memory_id: brm-runbook-dedupe
title: "Dedupe Failure"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: bramble
identifiers:
  - BRM-955
related:
  - "[[Bramble]]"
provenance:
  - source: synthetic
    reference: eval:brm-runbook-dedupe
---

# Dedupe Failure

The dedupe stage stops with `DEDUPE_KEY_COLLISION` when two different records share a business key.

## Steps

1. Export the colliding keys with `bramble inspect --stage dedupe --collisions`.
2. If the source sent a corrected record, keep the later one and rerun the stage.
3. Otherwise quarantine both and continue the load.

## Escalation

Page the pipeline owner listed in the [[Bramble]] project note.
