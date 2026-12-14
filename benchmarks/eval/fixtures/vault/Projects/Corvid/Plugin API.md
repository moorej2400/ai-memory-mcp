---
schema_version: 2
memory_id: cor-plugins
title: "Plugin API"
type: memory
record_type: reference
kind: fact
domain: work
status: active
created: 2026-06-01
updated: 2026-11-15
scope_kind: project
scope_id: corvid
provenance:
  - source: synthetic
    reference: eval:cor-plugins
---

# Plugin API

Plugins follow COR-77. A plugin is a shared library that exports `corvid_plugin_init`.

## Compatibility

Corvid refuses plugins built against another ABI version and exits with `CORVID_E_PLUGIN_ABI`. Rebuild the plugin against the current headers.
