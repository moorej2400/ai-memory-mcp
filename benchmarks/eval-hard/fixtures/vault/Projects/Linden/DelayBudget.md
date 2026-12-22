---
schema_version: 2
memory_id: linden-delay-budget
title: "Relay Protection Slowness"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-07-12
updated: 2026-10-28
scope_kind: project
scope_id: linden
tags:
  - linden
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:linden-delay-budget
---

# Relay Protection Slowness

## Fiber Ring

Dedicated dark-fiber rings interconnect differential relays between neighboring transmission yards. Optical transceivers run redundant east and west paths.

## Trip Lag Ceiling

End-to-end fault signaling lag must remain under 18 milliseconds so circuit breakers isolate shorted feeders cleanly. Packet jitter above four milliseconds raises an engineering ticket.

## Clock Sync

GPS grandmaster clocks discipline substation time within one microsecond.
