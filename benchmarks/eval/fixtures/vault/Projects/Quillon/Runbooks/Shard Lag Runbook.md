---
schema_version: 2
memory_id: qui-runbook-shard-lag
title: "Shard Lag Runbook"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
primary_scope:
  kind: project
  id: quillon
related:
  - "[[Quillon]]"
  - "[[Team Discovery]]"
provenance:
  - source: synthetic
    reference: eval:qui-runbook-shard-lag
---

# Shard Lag Runbook

Use this runbook for `QX-4410 shard lag exceeded`.

## Steps

1. Find the slow shard on the lag dashboard.
2. Check the merge queue depth for that shard; a long queue means merges cannot keep up.
3. If one catalog partition is oversized, move it to the overflow shard with `quillon admin rebalance --shard <n>`.
4. If all shards lag, pause the crawler for ten minutes to let merges finish.

## Escalation

Page [[Team Discovery]] if lag stays above fifteen minutes.
