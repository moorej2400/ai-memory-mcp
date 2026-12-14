---
schema_version: 2
memory_id: dec-secrets-rotation
title: "Secrets Rotation"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
related:
  - "[[Keyring Sync]]"
provenance:
  - source: synthetic
    reference: eval:dec-secrets-rotation
---

# Secrets Rotation

## Decision

Service credentials rotate every 90 days through [[Keyring Sync]]. Signing keys for third-party platforms rotate yearly.
