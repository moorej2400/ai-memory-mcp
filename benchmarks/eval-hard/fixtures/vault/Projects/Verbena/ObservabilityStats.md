---
schema_version: 2
memory_id: verbena-observability-stats
title: "Glasshouse Climate Measurements"
type: memory
record_type: note
kind: fact
domain: work
status: active
created: 2026-07-12
updated: 2026-10-28
scope_kind: project
scope_id: verbena
tags:
  - verbena
  - operations
provenance:
  - source: synthetic
    reference: eval-hard:verbena-observability-stats
---

# Glasshouse Climate Measurements

## Wireless Nodes

Solar-powered LoRa motes hang from steel trusses across four botanical wings to monitor carbon dioxide and soil moisture. Gateway receivers sit inside the potting shed.

## Sampling Cadence

Environmental measurements transmit every 300 seconds into the central time-series store for seasonal graphing. Battery voltage warnings appear whenever solar cells drop under 3.4 volts.

## Calibration Logs

Horticulture interns compare hand-held hygrometers against wall displays monthly.
