---
schema_version: 2
memory_id: wkt-dec-tls
title: "TLS Termination"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-09-15
scope_kind: project
scope_id: wicket
supersedes:
  - "wkt-dec-tls-old"
provenance:
  - source: synthetic
    reference: eval:wkt-dec-tls
---

# TLS Termination

Replaces [[TLS Termination 2025]].

## Decision

TLS ends at Wicket. The load balancer passes TCP through without decryption. Wicket encrypts traffic to upstreams again with mutual TLS, using internal certificates that rotate every 30 days.

## Reason

Plain HTTP inside the private network failed the internal audit.
