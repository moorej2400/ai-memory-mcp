---
schema_version: 2
memory_id: proj-wicket-readme
title: "Wicket"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: wicket
related:
  - "[[Selma Varga]]"
  - "[[Team Edge]]"
  - "[[Shipwright]]"
  - "[[TLS Termination]]"
tags:
  - project
  - edge
provenance:
  - source: synthetic
    reference: eval:proj-wicket-readme
---

# Wicket

Wicket is the edge API gateway. It terminates client connections, applies rate limits, and routes requests to internal services.

## Overview

Wicket runs as a fleet of stateless proxies behind the public load balancer. Route tables and limit rules load from the config repository at start and on every reload.

## Routing

Routes match on host and path prefix. The route table lives in `edge/wicket/routes.yaml`. A route without an explicit timeout uses the 10 second default. When two routes overlap, the longest prefix wins.

## Rate Limits

### Default limits

Anonymous clients get 60 requests per minute per IP address. Authenticated clients get 600 requests per minute per API key.

### Exceptions

Partners can get a higher limit through a request to [[Team Edge]]. Exceptions expire after 90 days unless they are renewed.

### Response

A limited client receives HTTP 429 with a `Retry-After` header.

## TLS Certificates

Public certificates renew automatically 30 days before expiry. See [[TLS Termination]] for where TLS ends.

## Local Setup

Run `make wicket-dev` from `edge/wicket`. The local proxy listens on port 8700 and the admin endpoint listens on port 8701.

## Deploy

Wicket deploys through [[Shipwright]] with `shipwright deploy wicket --ring canary`. The canary health gate is 10 minutes without `EdgeErrorRateHigh`.

## Observability

- Edge dashboard: https://grafana.example.invalid/d/wicket-edge
- Alerts: `EdgeErrorRateHigh`, `UpstreamResetSpike`, `CertExpirySoon`
- Access logs carry the request id in the `rid` field.

## Ownership

Owner: [[Selma Varga]]. Team: [[Team Edge]].

## FAQ

### Why does my client get 429 only from one office?

All clients behind one NAT address share the anonymous limit. Authenticate with an API key to get a per-key limit.

### Can I bypass Wicket for internal calls?

No. Internal callers use the internal listener, which still applies authentication but not rate limits.
