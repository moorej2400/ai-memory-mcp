---
schema_version: 2
memory_id: mar-push
title: "Push Notification Setup"
type: memory
record_type: reference
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: marlin
related:
  - "[[Keyring Sync]]"
provenance:
  - source: synthetic
    reference: eval:mar-push
---

# Push Notification Setup

Tracked in MAR-488.

The push service reads credentials from `mobile/marlin/push/config.json`. Signing keys for both mobile platforms expire yearly and are rotated by [[Keyring Sync]] in October.

## Testing

Send a test push from the admin console to a seeded simulator device.
