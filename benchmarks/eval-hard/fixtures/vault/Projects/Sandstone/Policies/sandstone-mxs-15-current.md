---
schema_version: 2
memory_id: sandstone-mxs-15-current
title: "Sinkhole Feed Refresh Cadence"
type: memory
record_type: decision
kind: fact
domain: work
status: active
created: 2026-10-14
updated: 2026-10-14
scope_kind: project
scope_id: sandstone
tags:
  - sandstone
  - policy
provenance:
  - source: synthetic
    reference: eval-hard:sandstone-mxs-15-current
---

# Sinkhole Feed Refresh Cadence

## Blocklist Pull

Sandstone perimeter resolvers pull DNS sinkhole threat lists every 15 minutes from signed mirrors.
