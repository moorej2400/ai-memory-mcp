---
schema_version: 2
memory_id: wkt-inc-cert
title: "Partner API calls failed on an expired certificate"
type: memory
record_type: incident
kind: incident
domain: work
status: active
created: 2026-06-01
updated: 2026-12-05
scope_kind: project
scope_id: wicket
identifiers:
  - WKT-233
related:
  - "[[Wicket]]"
provenance:
  - source: synthetic
    reference: eval:wkt-inc-cert
---

# Partner API calls failed on an expired certificate

## Summary

For 38 minutes, partner calls to the bulk import host failed the TLS handshake. The host used a manually installed certificate that was not on the automatic renewal list.

## Cause

The bulk import host was added before automatic renewal existed, and nobody moved it to the renewal list.

## Fix

- The certificate was replaced and the host was added to automatic renewal.
- `CertExpirySoon` now fires 21 days before expiry for every certificate that Wicket serves, not only for renewed ones.
