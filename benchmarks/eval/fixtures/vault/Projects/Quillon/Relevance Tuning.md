---
schema_version: 2
memory_id: qui-relevance
title: "Relevance Tuning"
type: memory
record_type: reference
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
primary_scope:
  kind: project
  id: quillon
provenance:
  - source: synthetic
    reference: eval:qui-relevance
---

# Relevance Tuning

Quillon ranks with BM25 using k1 = 1.2 and b = 0.75.

## Field boosts

The product title gets a boost of 3, brand gets 2, and the description gets 1. Category names are matched but not boosted.

## Changes

Boost changes need an offline replay against the last week of queries before rollout.
