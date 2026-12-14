---
schema_version: 2
memory_id: tool-shipwright
title: "Shipwright"
type: memory
record_type: tool
kind: reference
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
provenance:
  - source: synthetic
    reference: eval:tool-shipwright
---

# Shipwright

Shipwright is the deployment tool for all services.

## Rings

A release moves through rings: canary, 25 percent, then everyone. Each ring waits for its health gate before the next one starts.

## Commands

- `shipwright deploy <service> --ring <ring>` starts or advances a release.
- `shipwright rollback <service> --to previous` returns the service to the last good release.
- `shipwright status <service>` shows the ring and gate state.
