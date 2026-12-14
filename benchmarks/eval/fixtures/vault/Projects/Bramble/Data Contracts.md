---
schema_version: 2
memory_id: brm-contracts
title: "Data Contracts"
type: memory
record_type: reference
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: bramble
provenance:
  - source: synthetic
    reference: eval:brm-contracts
---

# Data Contracts

Each source publishes an Avro schema to the schema registry. The orders schema is `pipelines/bramble/contracts/orders.avsc`. Contract changes follow BRM-902.

## Errors

`SCHEMA_REGISTRY_UNREACHABLE` stops the extract stage. Bramble does not fall back to cached schemas.
