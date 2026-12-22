---
schema_version: 2
memory_id: tes-killswitch
title: "Kill Switch Procedure"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: tessera
identifiers:
  - TES-152
provenance:
  - source: synthetic
    reference: eval:tes-killswitch
---

# Kill Switch Procedure

Run `tessera kill <flag>` to force a flag to its safe default everywhere.

## Propagation

The kill state is pushed to SDKs over the streaming channel and takes effect in under five seconds. SDKs that only poll see it within 30 seconds.
