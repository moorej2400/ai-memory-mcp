---
schema_version: 2
memory_id: dec-review-new
title: "Code Review Policy"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-05-04
supersedes:
  - "dec-review-old"
provenance:
  - source: synthetic
    reference: eval:dec-review-new
---

# Code Review Policy

Replaces [[Code Review Policy 2025]].

## Decision

Every change needs one approval from a code owner of the changed path. Changes to database migrations need two approvals.

## Reason

Approvals from engineers outside the owning team missed context about data migrations.
