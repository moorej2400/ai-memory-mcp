---
schema_version: 2
memory_id: meeting-2026-12-08
title: "2026-12-08 Edge Review"
type: memory
record_type: meeting
kind: log
domain: work
status: active
created: 2026-06-01
updated: 2026-12-08
related:
  - "[[Wicket]]"
  - "[[Partner API calls failed on an expired certificate]]"
provenance:
  - source: synthetic
    reference: eval:meeting-2026-12-08
---

# 2026-12-08 Edge Review

## Decisions

- Wicket changes the anonymous rate limit key from the IP address alone to the IP address plus the user agent, after the office NAT complaints. The change starts on January 12.
- Certificate alerts fire 21 days before expiry. See [[Partner API calls failed on an expired certificate]].

## Action items

- Selma Varga drafts the reminder for partner exception renewals.
