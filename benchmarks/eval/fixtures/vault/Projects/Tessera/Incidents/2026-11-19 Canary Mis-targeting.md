---
schema_version: 2
memory_id: tes-inc-mistarget
title: "Canary mis-targeting"
type: memory
record_type: incident
kind: incident
domain: work
status: active
created: 2026-06-01
updated: 2026-11-22
scope_kind: project
scope_id: tessera
provenance:
  - source: synthetic
    reference: eval:tes-inc-mistarget
---

# Canary mis-targeting

Incident TES-140.

## Summary

A percentage rollout reached three times the intended audience. Users saw the new checkout flow flicker between versions.

## Cause

The rule group hashed on the session id instead of the user id. Several services sent no user id, which raised `TARGETING_KEY_MISSING` and fell back to session hashing.

## Fix

Rule groups now refuse to save without a declared targeting key.
