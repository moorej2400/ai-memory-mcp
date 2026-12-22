---
schema_version: 2
memory_id: proj-quillon-readme
title: "Quillon"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
primary_scope:
  kind: project
  id: quillon
related:
  - "[[Lev Haddad]]"
  - "[[Team Discovery]]"
  - "[[Shipwright]]"
provenance:
  - source: synthetic
    reference: eval:proj-quillon-readme
---

# Quillon

Quillon builds and serves the product search index for the catalog.

## Overview

A crawler reads catalog change events, a tokenizer normalizes text, and shard writers maintain twelve index shards. Query nodes fan out to all twelve shards and merge the top results.

## Local Setup

Run `make quillon-local` to start one crawler, one shard writer, and one query node against the sample catalog in `data/catalog-sample.jsonl`.

## Configuration

The indexer reads `config/quillon/indexer.yaml`. The most-tuned value is `QUILLON_MERGE_FACTOR`, which defaults to 8 and controls how many segments merge at once.

## Deploy

Quillon deploys through [[Shipwright]] with `shipwright deploy quillon --ring canary`. Shard writers deploy one shard at a time.

## Reindex

A full reindex rebuilds all twelve shards from the catalog snapshot. Plan for about three hours and run it outside the European business day.

## Observability

The lag dashboard is https://grafana.example.invalid/d/qui-lag. Shard lag above five minutes raises `QX-4410`.

## Ownership

Owner: [[Lev Haddad]]. Team: [[Team Discovery]].
