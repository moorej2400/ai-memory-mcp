---
schema_version: 2
memory_id: mar-inc-battery
title: "Background sync drained batteries"
type: memory
record_type: incident
kind: incident
domain: work
status: active
created: 2026-06-01
updated: 2026-09-28
scope_kind: project
scope_id: marlin
identifiers:
  - MAR-602
provenance:
  - source: synthetic
    reference: eval:mar-inc-battery
---

# Background sync drained batteries

## Summary

Technicians reported phones dying before the end of a shift. Battery use by the app tripled after the 4.0 release.

## Cause

The app polled for changes every 30 seconds in the background, keeping the radio awake.

## Fix

Polling was replaced with push-triggered sync plus one poll every 15 minutes.
