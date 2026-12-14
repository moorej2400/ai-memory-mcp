---
schema_version: 2
memory_id: dec-logs-new
title: "Log Retention Policy"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-07-01
supersedes:
  - "dec-logs-old"
provenance:
  - source: synthetic
    reference: eval:dec-logs-new
---

# Log Retention Policy

## Decision

Application logs stay 14 days in the hot store and 180 days in cold storage. Audit logs follow the finance policy instead.
