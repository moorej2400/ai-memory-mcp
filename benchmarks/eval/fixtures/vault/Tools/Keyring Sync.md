---
schema_version: 2
memory_id: tool-keyring-sync
title: "Keyring Sync"
type: memory
record_type: tool
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
related:
  - "[[Marlin]]"
  - "[[Secrets Rotation]]"
provenance:
  - source: synthetic
    reference: eval:tool-keyring-sync
---

# Keyring Sync

Keyring Sync stores service credentials and rotates them on a schedule. It also rotates the mobile push signing keys used by [[Marlin]].

## Usage

Run `keyring-sync rotate <secret-path>` to force a rotation.
