---
schema_version: 2
memory_id: oncall-handbook
title: "On-call Handbook"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
provenance:
  - source: synthetic
    reference: eval:oncall-handbook
---

# On-call Handbook

This handbook applies to every on-call rota.

## Paging

Pages go to the primary first. The secondary receives the page after 10 minutes without an acknowledgement.

## Severity Levels

### SEV1

Customer money movement, data loss, or a full outage. Open an incident channel and post updates every 30 minutes.

### SEV2

A degraded feature with a workaround. Post updates every two hours.

### SEV3

No customer impact. Handle it in business hours.

## Handover

The outgoing engineer writes a handover note with open alerts, silenced alerts, and running backfills.

## Postmortems

Every SEV1 and SEV2 needs a written postmortem within five business days. Postmortems are blameless and list action items with owners.

## Time Off After a Night Page

An engineer who is paged between 00:00 and 06:00 local time starts work late the next day.
