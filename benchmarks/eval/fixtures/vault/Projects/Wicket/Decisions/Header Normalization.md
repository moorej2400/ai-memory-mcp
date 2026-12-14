---
schema_version: 2
memory_id: wkt-dec-headers
title: "Header Normalization"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-06-18
scope_kind: project
scope_id: wicket
provenance:
  - source: synthetic
    reference: eval:wkt-dec-headers
---

# Header Normalization

Decision for WKT-142.

## Decision

Wicket removes inbound `X-Internal-*` headers from public requests and adds `X-Request-Id` when it is absent. Header names are lowercased before routing.

## Reason

Upstream services trusted `X-Internal-*` headers, so a public client could impersonate an internal caller.
