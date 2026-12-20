# End-to-End Agent Lifecycle Benchmark

This benchmark runs fourteen synthetic scenarios against the real `MemoryService` and the real MCP server.
Each scenario exercises operations across multiple sessions and fresh restarts.
The suite uses neutral synthetic data and contains no real user records.

The benchmark covers saving notes, saving slices, ranked recall, exact recall, note reads, and raw artifact reads.
It also covers updates, supersession, feedback signals, chat ingest, redaction, outside edits, dream maintenance, briefings, and sync recovery.
Each step checks its result and records its latency in milliseconds.

## Run the benchmark

On macOS or Linux, run the release command:

```bash
./.venv/bin/ai-memory-e2e-benchmark
```

On Windows, run the release command:

```powershell
.\.venv\Scripts\ai-memory-e2e-benchmark.exe
```

If no GPU is available on the host, add `--allow-cpu`:

```bash
./.venv/bin/ai-memory-e2e-benchmark --allow-cpu
```

To run the fast offline check for automated tests, use `--quick`:

```bash
./.venv/bin/ai-memory-e2e-benchmark --quick
```

To write the JSON report to a specific path, pass `--output`:

```bash
./.venv/bin/ai-memory-e2e-benchmark --quick --output benchmarks/runs/e2e-local.json
```

## Modes and exit codes

Release mode uses the shipping `model2vec` embedding provider and the `gte` reranker.
Quick mode uses the offline `hashed` provider with no reranker.
Both modes set `AI_MEMORY_RETRIEVAL_SOURCES` to `{}` and write all vault, state, and raw data to a temporary directory.

When `--output` is absent, the command writes a JSON report to `benchmarks/runs/`.
It prints a summary table with scenario IDs, pass or fail status, latency in milliseconds, and short details.
When all scenarios pass, the command exits with code `0`.
When any scenario fails, the command exits with code `1`.

## Scenario list

| Scenario ID | Coverage |
|---|---|
| `S01_contradiction_visibility` | Contradiction visibility in ranked recall, exact recall, and `memory_read`, plus rejection of sidecar `superseded` feedback. |
| `S02_whole_word_quoted_phrase` | Whole-word boundary matching and quoted-only exact phrase pinning. |
| `S03_chat_redaction_scrub` | Chat redaction and checks that no active `artifact-segment-*.sqlite` file keeps the text. |
| `S04_no_relationship_hijack` | Normal search for troubleshooting queries that name two services with `connect to` or `related to`. |
| `S05_identifier_note_and_chat` | Identifier recall that returns both the canonical note and the matching raw chat message. |
| `S06_memory_remember_edges` | Project-folder note updates, heading sanitization, H2/H3 claim isolation, supersede kind preservation, and idempotent repeats. |
| `S07_frontmatter_isolation` | Parse errors for invalid YAML and `schema_version: v2` while valid edits still index. |
| `S08_dream_demote_rollback` | Placeholder archival during dream demotion and clean vault recovery after `rollback_dream`. |
| `S09_needs_review_recall` | Default `memory_recall` visibility and `needs review` reason for `needs-review` notes. |
| `S10_mcp_tool_surface` | Compact `tools/list` output schemas, removal of dead parameters, feedback reason logging, clean upsert errors, and valid `evidence_uri` values. |
| `S11_feedback_mixups` | Edit auto-clear across briefing and dream, pre-sync disk hashing, rewrite promotion guard, and single-prefix slice IDs. |
| `S12_chat_ingest_secrets` | Acceptance of benign URLs and prose lines alongside rejection of real credentials. |
| `S13_sync_journal_resilience` | Recovery from a torn trailing line in `sync-jobs.jsonl` and zero leftover `sync-job-*.json` files. |
| `S14_usage_lifecycle_60` | Sixty-fact agent lifecycle with 520 filler notes, lookalikes, chat updates, reworded questions, and time-to-findable probes. |

## Usage lifecycle scenario

Scenario `S14_usage_lifecycle_60` tests a three-session agent workflow on sixty synthetic facts across twelve topics.
Before the first sync, the scenario seeds 520 synthetic filler notes and 18 competing lookalike notes on disk.

- In Session 1, the benchmark saves sixty facts through `memory_remember` and `memory_upsert`.
- It measures `time_to_findable_ms` on six newly saved facts by polling `memory_recall` until each value enters the top five.
- In Session 2, the benchmark restarts the server and updates twenty-eight facts.
- Seven updates use `replace`, seven use `supersede`, six edit Markdown files on disk, and eight arrive as newer chat messages.
- In Session 3, the benchmark restarts the server and asks sixty questions across four question types through `memory_recall`.

The sixty questions split into four categories: `direct` (12), `reworded` (28), `lookalike` (12), and `chat_update` (8).
The `reworded` questions use low lexical overlap with the stored note text.

The report stores these measurements in `report["usage_metrics"]` and prints them in the summary table:

| Metric | Meaning |
|---|---|
| `current_first_rate` | Share of the sixty questions where the first evidence item contains the current value. |
| `current_top5_rate` | Share of the sixty questions where any of the top five evidence items contains the current value. |
| `stale_before_current_rate` | Share of the twenty updated note facts where an old value ranks ahead of the current value. |
| `stale_unmarked_rate` | Share of the twenty updated note facts where an old value appears without a `superseded` or `contradicted` signal. |
| `chat_update_found_rate` | Share of the eight chat-update questions where the newer chat value appears in the top five. |
| `chat_update_first_rate` | Share of the eight chat-update questions where the newer chat value ranks first. |
| `chat_update_old_note_first_unmarked_rate` | Share of the eight chat-update questions where the old note ranks ahead of the chat update without a stale signal. |
| `time_to_findable_ms` | Count, `p50`, `p95`, `found_within_5s_rate`, and `found_within_30s_rate` after `memory_remember` triggers background sync. |
| `by_question_type` | Per-category breakdown for `direct`, `reworded`, `lookalike`, and `chat_update` questions. |
| `latency_ms` | Count, `p50`, and `p95` latency in milliseconds for `remember`, `recall`, `read`, `feedback`, and `sync`. |

The scenario fails if `current_first_rate` drops below `0.40` or `current_top5_rate` drops below `0.60`.
It fails if `stale_before_current_rate` or `stale_unmarked_rate` rises above `0.05`.
It also fails if `chat_update_found_rate` drops below `0.75` or `found_within_30s_rate` drops below `0.80`.
