---
schema_version: 2
memory_id: wkt-dec-tls-old
title: "TLS Termination 2025"
type: memory
record_type: decision
kind: decision
domain: work
status: superseded
created: 2026-06-01
updated: 2025-04-02
scope_kind: project
scope_id: wicket
superseded_by: wkt-dec-tls
provenance:
  - source: synthetic
    reference: eval:wkt-dec-tls-old
---

# TLS Termination 2025

## Decision

TLS ends at the public load balancer. Traffic from the load balancer to Wicket is plain HTTP inside the private network.
