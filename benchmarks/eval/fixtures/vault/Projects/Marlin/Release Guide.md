---
schema_version: 2
memory_id: mar-release-guide
title: "Marlin Release Guide"
type: memory
record_type: reference
kind: hub
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: marlin
related:
  - "[[Marlin]]"
  - "[[Mina Sato]]"
  - "[[Offline Storage Schema]]"
provenance:
  - source: synthetic
    reference: eval:mar-release-guide
---

# Marlin Release Guide

This guide covers how a Marlin build travels from a merge to the app stores.

## Build Rings

### Internal ring

Every merge to main produces a build for internal staff within an hour.

### Beta ring

A build moves to the external beta ring after two days in the internal ring without a new crash cluster.

## Store Submission

Submit to both stores on a Tuesday, so a review rejection still leaves time before the weekend. Store review usually takes one to two days.

## Version Numbers

The version is major.minor.patch. The build number increases on every CI build and never resets.

## Hotfix Builds

A hotfix branches from the release tag, not from main. It must still contain every database migration of the release; see [[Offline Storage Schema]].

## Crash Triage

The crash dashboard groups crashes by stack signature. A new signature with more than 50 users in one day blocks promotion to the next ring.

## Halting a Rollout

Pause the phased store rollout from the store console. A paused rollout keeps the users who already updated on the new build.

## Ownership

Owner: [[Mina Sato]].
