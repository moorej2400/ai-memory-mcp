---
schema_version: 2
memory_id: proj-tessera-readme
title: "Tessera"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: tessera
related:
  - "[[Ruth Calder]]"
  - "[[Shipwright]]"
provenance:
  - source: synthetic
    reference: eval:proj-tessera-readme
---

# Tessera

Tessera stores feature flags and evaluates them for services and apps.

## Flag Lifecycle

Every flag has an owner and an expiry. Release toggles must be removed from code within 90 days of full rollout. Experiment toggles may stay for one quarter.

## Evaluation SDK

SDKs exist for Go, Python, and JavaScript. They cache rules locally and refresh every 30 seconds.

## Deploy

Tessera deploys with `shipwright deploy tessera --ring canary`.

## Ownership

Owner: [[Ruth Calder]].
