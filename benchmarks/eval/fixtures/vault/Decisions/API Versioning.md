---
schema_version: 2
memory_id: dec-api-versioning
title: "API Versioning"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
provenance:
  - source: synthetic
    reference: eval:dec-api-versioning
---

# API Versioning

## Decision

Public HTTP endpoints carry the major version in the path, such as `/v2/orders`. Breaking changes need a new major version and six months of overlap.
