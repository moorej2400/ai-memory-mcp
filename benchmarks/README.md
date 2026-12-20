# Frozen retrieval benchmark

`cases.json`, `fixtures/vault/**/*.md`, and `fixtures/graph.json` form the
benchmark contract. `benchmark-lock.json` records their combined SHA-256.

After the lock is created, performance work changes the implementation—not
these cases. The runner refuses to execute if any contract file drifts.

The suite covers exact identifiers, paths, error strings, paraphrases,
multi-hop relationships, active versus superseded facts, scope isolation,
citations, missing answers, and graph neighbors.

The [mixed real-world benchmark](real-world/README.md) generates larger Markdown and artifact workloads.
It measures the complete recall pipeline with neutral synthetic data.

The [end-to-end lifecycle benchmark](e2e/README.md) runs real agent workflows across multiple sessions.
It tests saving, recall, updates, feedback, chat ingest, redaction, sync, dream, briefings, and restarts.
