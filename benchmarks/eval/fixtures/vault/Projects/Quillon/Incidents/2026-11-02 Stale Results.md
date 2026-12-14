---
schema_version: 2
memory_id: qui-inc-stale
title: "Search returned stale prices"
type: memory
record_type: incident
kind: incident
domain: work
status: active
created: 2026-06-01
updated: 2026-11-05
primary_scope:
  kind: project
  id: quillon
identifiers:
  - QUI-377
provenance:
  - source: synthetic
    reference: eval:qui-inc-stale
---

# Search returned stale prices

## Summary

For about two hours, search results showed prices from the previous day. Product pages were correct, so only listing pages were affected.

## Cause

A configuration push lowered the segment merge factor, merges fell behind, and query nodes kept serving older segments.

## Fix

The merge factor was restored and the affected shards were force-merged.
