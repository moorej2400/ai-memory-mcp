---
schema_version: 2
memory_id: qui-synonyms
title: "Synonyms Pipeline"
type: memory
record_type: reference
kind: procedure
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
primary_scope:
  kind: project
  id: quillon
provenance:
  - source: synthetic
    reference: eval:qui-synonyms
---

# Synonyms Pipeline

Synonym lists live in `data/synonyms/en.txt`, one comma-separated group per line. QUI-205 added per-locale files.

## Reload

Run `quillon admin reload-synonyms` after editing. The reload is online and takes effect for new queries within a minute.
