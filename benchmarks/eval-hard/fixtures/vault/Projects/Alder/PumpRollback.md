---
schema_version: 2
memory_id: alder-pump-rollback
title: "Controller Firmware Downgrade"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-07-12
updated: 2026-10-28
scope_kind: project
scope_id: alder
tags:
  - alder
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:alder-pump-rollback
---

# Controller Firmware Downgrade

## PLC Cabinets

Programmable logic controllers regulate variable-speed intake impellers across six concrete pump vaults. Engineers stage firmware packages on isolated lab benches prior to field rollout.

## Fallback Image Procedure

Technicians restore the golden factory firmware partition within 9 minutes if discharge pressure oscillates abnormally post-upgrade. Manual bypass valves maintain city pressure during controller reboot.

## Serial Console

Local RS-232 ports remain available whenever Ethernet links drop.
