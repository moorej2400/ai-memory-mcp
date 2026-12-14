---
schema_version: 2
memory_id: proj-marlin-readme
title: "Marlin"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: marlin
related:
  - "[[Mina Sato]]"
  - "[[Team Mobile]]"
  - "[[Conflict Resolution]]"
provenance:
  - source: synthetic
    reference: eval:proj-marlin-readme
---

# Marlin

Marlin keeps the field-service phone app usable without a network and synchronizes changes when the device reconnects.

## Sync Protocol

Devices pull changes with a server-issued cursor. A cursor stays valid for 15 minutes of inactivity; after that the server answers `ERR_SYNC_CURSOR_EXPIRED` and the device must run a full resync. Pushes are batched per record and carry a vector clock.

## Conflict Resolution

See [[Conflict Resolution]] for the current merge rules.

## Local Setup

Use the simulator profile and seed a device with `scripts/marlin/seed-device.sh --records 500`.

## Release

Builds go to an internal ring first and then to the external beta ring before the store release.

## Ownership

Owner: [[Mina Sato]]. Team: [[Team Mobile]].
