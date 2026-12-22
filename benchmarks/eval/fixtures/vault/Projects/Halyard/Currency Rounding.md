---
schema_version: 2
memory_id: hal-rounding
title: "Currency Rounding"
type: memory
record_type: reference
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: halyard
related:
  - "[[Halyard]]"
provenance:
  - source: synthetic
    reference: eval:hal-rounding
---

# Currency Rounding

Halyard stores amounts as integers in minor units. The exponent per currency follows the ISO 4217 table; JPY has exponent 0 and BHD has exponent 3.

## Rounding mode

Conversions use half-even rounding. Remainders from splitting an amount across several accounts go to the first account in the split, so the total always nets to zero.

## Errors

`ROUNDING_MODE_UNSUPPORTED` means a caller asked for half-up rounding on a currency with exponent 0. Callers must send the minor-unit amount already rounded.
