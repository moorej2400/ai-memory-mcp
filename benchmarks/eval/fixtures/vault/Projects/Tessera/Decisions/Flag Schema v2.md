---
schema_version: 2
memory_id: tes-dec-schema-v2
title: "Flag Schema v2"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: tessera
provenance:
  - source: synthetic
    reference: eval:tes-dec-schema-v2
---

# Flag Schema v2

Decision for TES-61.

## Decision

Flag rules move from a flat list of conditions to nested rule groups with explicit priority. Each rule group names its targeting key.

## Migration

The server accepts both schemas until all SDKs read v2.
