---
schema_version: 2
memory_id: wkt-runbook-resets
title: "Upstream Resets"
type: memory
record_type: runbook
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: wicket
related:
  - "[[Wicket]]"
  - "[[Team Edge]]"
tags:
  - runbook
provenance:
  - source: synthetic
    reference: eval:wkt-runbook-resets
---

# Upstream Resets

Tracked in WKT-198. Use this runbook when the `UpstreamResetSpike` alert fires or clients see `WKT_E_UPSTREAM_RESET`.

## Symptoms

- Clients receive HTTP 502 with the body `WKT_E_UPSTREAM_RESET: upstream closed connection`.

## Diagnosis

1. Find the failing route on the edge dashboard.
2. Compare the upstream idle timeout with the Wicket keep-alive timeout. Wicket keeps idle upstream connections for 75 seconds. An upstream with a shorter idle timeout closes connections that Wicket still reuses.

## Mitigation

- Set `upstream_keepalive_seconds` for that route below the upstream idle timeout.
- Reload with `wicketctl reload`.

## Escalation

Page [[Team Edge]] if resets continue after the reload.
