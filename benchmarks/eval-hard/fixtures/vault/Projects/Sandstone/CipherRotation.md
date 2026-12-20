---
schema_version: 2
memory_id: sandstone-cipher-rotation
title: "Cryptographic Key Lifespan"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-01-19
updated: 2026-03-27
scope_kind: project
scope_id: sandstone
tags:
  - sandstone
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:sandstone-cipher-rotation
---

# Cryptographic Key Lifespan

## Hardware Modules

Root signing secrets reside inside tamper-evident silicon HSM racks inside an air-gapped vault room. Dual-custody smartcards authorize ceremony sessions.

## TLS Signing Material

Edge gateway X509 credentials expire after 60 days and renew automatically via ACME challenges ten days early. Revocation lists propagate across regional proxies in under ninety seconds.

## Cipher Suites

Legacy stream algorithms stay disabled across every public listener.
