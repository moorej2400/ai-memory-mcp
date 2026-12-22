---
schema_version: 2
memory_id: sandstone-passphrase-vault
title: "Operator Passphrase Standards"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-01-19
updated: 2026-03-27
scope_kind: project
scope_id: sandstone
tags:
  - sandstone
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:sandstone-passphrase-vault
---

# Operator Passphrase Standards

## Identity Directory

Workforce login portals require hardware security keys paired with phishing-resistant FIDO2 challenges. Inactive contractor accounts lock automatically after thirty idle days.

## Minimum Entropy

Administrative passphrases require at least 20 characters drawn from random dictionary words without reuse across realms. Recovery codes print onto sealed envelopes stored inside office safes.

## Session Timeout

Elevated console tokens lapse after four quiet hours.
