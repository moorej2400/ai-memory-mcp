---
schema_version: 2
memory_id: sandstone-syn-flood-guard
title: "Half-Open Connection Exhaustion"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2025-01-14
updated: 2025-03-18
scope_kind: project
scope_id: sandstone
tags:
  - sandstone
  - troubleshooting
provenance:
  - source: synthetic
    reference: eval-hard:sandstone-syn-flood-guard
---

# Half-Open Connection Exhaustion

## Edge Routers

Spoofed TCP handshakes saturate kernel backlog tables until legitimate shoppers time out waiting for socket allocation. Stateless packet scrubbers inspect inbound headers at line rate.

## Cookie Activation Threshold

SYN cookies engage automatically once unacknowledged handshakes cross 12,000 per second on any public ingress interface. Telemetry dashboards chart drop ratios per autonomous system.

## Blackhole Routes

Upstream transit providers honor community-tagged null routes within thirty seconds.
