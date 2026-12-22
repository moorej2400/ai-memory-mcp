---
schema_version: 2
memory_id: qui-dec-tokenizer
title: "Tokenizer Choice"
type: memory
record_type: decision
kind: decision
domain: work
status: active
created: 2026-06-01
updated: 2026-04-02
primary_scope:
  kind: project
  id: quillon
provenance:
  - source: synthetic
    reference: eval:qui-dec-tokenizer
---

# Tokenizer Choice

Decision for QUI-88.

## Decision

Quillon uses ICU word segmentation instead of whitespace splitting. Catalog titles in Japanese, Chinese, and Thai do not separate words with spaces, so whitespace splitting produced one giant token per title.

## Trade-offs

ICU segmentation costs about 15 percent more CPU per document at index time. Query-time cost did not change measurably.
