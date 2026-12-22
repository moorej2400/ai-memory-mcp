---
schema_version: 2
memory_id: cor-telemetry
title: "Telemetry Opt-out"
type: memory
record_type: reference
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: corvid
provenance:
  - source: synthetic
    reference: eval:cor-telemetry
---

# Telemetry Opt-out

Per COR-91, Corvid reports command names and durations. Set `CORVID_TELEMETRY=off` in your shell profile to disable reporting.
