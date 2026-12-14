---
schema_version: 2
memory_id: hal-runbook-skew
title: "Ledger Skew Runbook"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: halyard
related:
  - "[[Halyard]]"
  - "[[Team Ledger]]"
tags:
  - runbook
provenance:
  - source: synthetic
    reference: eval:hal-runbook-skew
---

# Ledger Skew Runbook

Use this runbook when the writer rejects postings with `E_LEDGER_SKEW` or when the `LedgerSkewHigh` alert fires.

## Symptoms

- Posting requests fail with `E_LEDGER_SKEW: posting timestamp outside tolerance`.
- Writer lag climbs while the posting API stays healthy.

## Diagnosis

1. Compare the host clock offset on the writer nodes with `chronyc tracking`.
2. Check whether one upstream producer sends stale timestamps; the `producer` label on the alert names it.

## Mitigation

- Restart time sync on the drifting node and drain it from the writer pool.
- Do not raise `skew_tolerance_ms` above 1000; finance exports assume ordered postings.

## Escalation

Escalate to [[Team Ledger]] through the primary rota if the skew persists for more than 20 minutes.
