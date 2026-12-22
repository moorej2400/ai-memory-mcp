# Operations

This guide gives the common operating procedures.

Each procedure shows the PowerShell form first and the POSIX shell form second.
Both wrappers call the same cross-platform Python implementation, so either form
produces the same result on any supported platform.

The console scripts live in `.venv\Scripts` on Windows and `.venv/bin` on macOS
and Linux.

## Update the coordinated generation

Use `memory_sync` after canonical Markdown or raw artifact data changes.
The tool stages the Markdown index, the artifact index, and the note graph together.
AI Memory builds the note graph from the Markdown index without an external service.
The tool validates every component before it changes the generation pointer.
The previous generation stays active when one component fails.

Use the `ai-memory-sync` command when no MCP client is available:

```powershell
.\.venv\Scripts\ai-memory-sync.exe
```

```bash
./.venv/bin/ai-memory-sync
```

The command publishes the same generation as `memory_sync`.
The command prints the sync result as JSON.
The command exits with status 1 when publication fails.

Use `ai-memory-index` only for isolated Markdown index maintenance:

```powershell
.\.venv\Scripts\ai-memory-index.exe
```

```bash
./.venv/bin/ai-memory-index
```

The command reads Markdown from all configured memory sources.
The command publishes one Markdown SQLite snapshot.
The command does not change the Markdown files.
The command skips publication when no Markdown file changed.
If a note has a read error, a parse error, or a duplicate `memory_id`, the command publishes nothing and exits with status 1.
The error names a maximum of five of these files. Correct or move each file, then sync again.
The indexer skips a symbolic link to a file, because its target can be a hidden file or a file outside the vault.
To add notes from a different folder, use `AI_MEMORY_RETRIEVAL_SOURCES`.

This maintenance command does not publish a coordinated generation.

Concurrent commands wait for the current index publisher.
The default wait limit is 300 seconds.

## Create a collection

Initialize a new generic vault first when no structure exists:

```text
ai-memory-vault --root <vault>
```

The command creates `Home.md`, `Notes/`, and three operational Bases.
The command preserves each existing file.

Create a collection only after its first useful record exists.

```powershell
.\.venv\Scripts\ai-memory-collection.exe --root <vault> --name Links --record-type link
```

```bash
./.venv/bin/ai-memory-collection --root <vault> --name Links --record-type link
```

The command creates one `Records` directory and one Obsidian Base.
The command does not replace a changed Base.

## Migrate a Markdown vault

Use the [vault migration procedure](migrations.md) for a layout or schema migration.
The AI reads the notes and selects their structure and destinations.
Use the migration commands to record and protect each file operation.
Use one stable migration ID for all commands in one run.

## Manage raw artifacts

Put the artifact database and object directory on local storage.
Do not put the active SQLite database on a network file system.
The default paths are under `AI_MEMORY_WORK_DIR/.ai-memory/raw/`.

Initialize a new artifact database:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe init
```

```bash
./.venv/bin/ai-memory-artifact init
```

The command applies each required schema migration once.

Ingest one complete JSONL batch:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe ingest --input batch.jsonl
```

```bash
./.venv/bin/ai-memory-artifact ingest --input batch.jsonl
```

Use `--input -` to read the complete batch from standard input.
The command validates the complete batch before it changes SQLite.
The intake receipt confirms a durable database commit.
The receipt contains the exact batch ID and input hash.
An idempotent retry returns the stored receipt.
The receipt is not a provider fetch cursor.

Check the database status:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe status
```

```bash
./.venv/bin/ai-memory-artifact status
```

Search active raw artifacts:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe search --query "rotation procedure" --source chat-source
```

```bash
./.venv/bin/ai-memory-artifact search --query "rotation procedure" --source chat-source
```

Read ordered context from one stable citation:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe read --reference artifact://message/<artifact-id> --limit 20
```

```bash
./.venv/bin/ai-memory-artifact read --reference artifact://message/<artifact-id> --limit 20
```

Use `pending` to list artifacts that need Markdown distillation.
Use `mark-distilled` after you validate the current Markdown note.
Use `mark-no-durable-memory` for a reviewed meeting or conversation.
Use `backup` to create a consistent SQLite database backup.
Use `migrate-legacy` to stage a supported legacy import.

The `search`, `read`, and `pending` commands mask secret-like values by default.
Pass `--include-secrets` to return unmasked values from those commands.

## Back up and check raw artifacts

Treat the active database file and its WAL files as one database unit.
Do not copy an active SQLite file with a normal file-copy command.
The copy can omit committed WAL data or contain an inconsistent page set.

Create a consistent database backup:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe backup
```

```bash
./.venv/bin/ai-memory-artifact backup
```

The command uses the SQLite backup API.
The command checks database integrity and foreign keys before publication.
The command does not remove an older backup.
The database backup does not contain attachment object files.
Back up `<AI_MEMORY_DATA_DIR>/raw/objects` (default `<AI_MEMORY_WORK_DIR>/.ai-memory/raw/objects`) with the applicable filesystem backup.

Check the active artifact database:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe check
```

```bash
./.venv/bin/ai-memory-artifact check
```

Restore a verified backup to a new staging path:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe restore --backup <backup-file> --destination <new-database-file>
```

```bash
./.venv/bin/ai-memory-artifact restore --backup <backup-file> --destination <new-database-file>
```

The restore command rejects an existing destination.
The restore command does not replace the active database.
Stop all writers before an operator-controlled cutover.
Keep the source backup until the restored database passes operational checks.

## Import legacy artifacts

Keep each legacy source active until all verification checks pass.
The migration opens the legacy SQLite database in read-only mode.
The migration creates a stable logical snapshot with the SQLite backup API.
The snapshot includes committed WAL data.
The migration does not change the database or Markdown notes.

Run a dry-run check on Windows:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe migrate-legacy --source chat-source --source-instance workspace --sync-db <sync-database> --chat-notes <chat-notes> --meeting-notes <meeting-notes> --dry-run
```

Run a dry-run check on macOS or Linux:

```bash
./.venv/bin/ai-memory-artifact migrate-legacy --source chat-source --source-instance workspace --sync-db <sync-database> --chat-notes <chat-notes> --meeting-notes <meeting-notes> --dry-run
```

Check the reported counts and unresolved identities.
Check `synthetic_note_identities` when old Markdown has no provider identity.
Each synthetic identity uses the note name and content SHA-256.
Treat synthetic identities as separate review records.
Check `duplicate_note_mappings` for multiple notes linked to one provider record.
The migration keeps each duplicate note as a separate transcript identity.
The `database_sha256` value identifies the logical database snapshot.
Stop the import if a required count is incorrect.

Import the checked sources on Windows:

```powershell
.\.venv\Scripts\ai-memory-artifact.exe migrate-legacy --source chat-source --source-instance workspace --sync-db <sync-database> --chat-notes <chat-notes> --meeting-notes <meeting-notes>
```

Import the checked sources on macOS or Linux:

```bash
./.venv/bin/ai-memory-artifact migrate-legacy --source chat-source --source-instance workspace --sync-db <sync-database> --chat-notes <chat-notes> --meeting-notes <meeting-notes>
```

Use `--immutable` only with a closed database copy that has no active WAL file.
Do not use `--immutable` with the active provider database.

The import keeps manual summaries as distillation candidates.
The canonical database stores raw messages, meetings, transcripts, and transcript cues.
The migration does not create transcript-heavy Markdown notes.

Compare the receipt with the dry-run counts after the import.
Keep the legacy sources in backup coverage during the transition.
After approval, move obsolete outputs to a recoverable archive.
Do not automate the archive move.
Do not delete the legacy database or notes.

## Switch a provider pipeline

Use one complete JSONL batch as the handoff boundary.
Keep provider state separate from the canonical artifact database.

Before the switch, create a verified artifact backup.
Before the switch, complete the legacy migration dry run.

1. Run the provider fetch.
2. Publish one complete JSONL batch.
3. Let the provider call `ai-memory-artifact ingest`.
4. Verify the exact receipt in provider state.
5. If message or cue data changed, run `memory_sync`.
6. Queue agent distillation for pending meetings and conversations.

Do not use the intake receipt as a provider fetch cursor.
Do not point the provider at the canonical artifact database.
Do not remove the handoff before receipt validation.
Keep the old scheduled process available for rollback.

Test one provider batch before the scheduled switch.
Verify that the receipt has no conflict.
Verify that raw search returns the expected text.
Verify that artifact read returns ordered context.
Verify that each new meeting enters the pending queue.
Verify that Markdown does not contain a full transcript.

Run one bounded reconciliation after the scheduled switch.
Stop the cutover if the provider reports incomplete coverage as complete.
Check each expected tombstone and unchanged record.

After all checks pass, request approval for the archive move.
Move legacy outputs only after approval.
Keep the archive recoverable.

## Validate artifact performance

Run the synthetic artifact benchmark on macOS or Linux:

```bash
PYTHONPATH=src ./.venv/bin/python benchmarks/artifacts/generate_fixture.py
```

Run the frozen retrieval benchmark:

```bash
./.venv/bin/ai-memory-benchmark --label artifact-store-validation
```

The benchmark calls the complete `memory_recall` pipeline.
It reports recall, MRR, ANN candidate recall, source safety, resource use, and layer latency.
The benchmark writes generated data under the ignored `benchmarks/runs/` directory.
The benchmark does not use live messages, meetings, or memory notes.
Do not use one benchmark run as a strict performance limit.

Run the regression profile before release:

```bash
./.venv/bin/ai-memory-real-world-benchmark --profile regression --repeats 3
```

Use `workload` and `growth` only for separate capacity tests.
An interrupted run writes an incomplete report.
An incomplete report cannot pass a release gate.

## Run the MCP server

Use the standard input and output transport for local agents:

```powershell
.\.venv\Scripts\ai-memory-mcp.exe --transport stdio
```

```bash
./.venv/bin/ai-memory-mcp --transport stdio
```

Use the HTTP transport when a local client needs an endpoint:

```powershell
.\.venv\Scripts\ai-memory-mcp.exe --transport streamable-http
```

```bash
./.venv/bin/ai-memory-mcp --transport streamable-http
```

The default HTTP endpoint is `http://127.0.0.1:4334/mcp`.
The server rejects non-loopback hosts because this transport has no authentication.

## Manage the model host

The model host is a background process that loads the reranker model one time.
All recall workers of one state directory use it.
See [Models and defaults](configuration.md#models-and-defaults) for the defaults.

The first recall that needs the reranker starts the model host.
You do not start it manually.

To show the state of the model host, run this command:

```bash
./.venv/bin/ai-memory-model-host status
```

```powershell
.\.venv\Scripts\ai-memory-model-host.exe status
```

The command writes JSON.
The `running` field shows whether a model host runs.
The `fingerprint_matches` field shows whether the model host uses the current model configuration.
The `host` field shows the process ID, request count, model load time, and peak memory.

To stop the model host, run this command:

```bash
./.venv/bin/ai-memory-model-host stop
```

```powershell
.\.venv\Scripts\ai-memory-model-host.exe stop
```

Stop the model host after you change the reranker package or the model files.
The next recall starts a new model host.

The model host writes start and stop events to `host.log` in its directory.
The log does not contain query text.
When the log becomes larger than 1 MB, the next start moves it to `host.previous.log`.

If recall reports `reranker_unavailable`, do these steps:

1. Run the `status` command.
2. Read `host.log` in the `model-host` directory of the derived index directory.
3. Run the `stop` command.
4. Run a recall again.

The model host runs by default (`MODEL_HOST_MODE = "auto"` in `src/ai_memory_mcp/constants.py`).

## Interpret recall results

`execution` is `complete`, `partial`, or `failed`.
`result_kind` is `exact`, `ranked`, or `empty`.
Do not interpret failed execution as an absent memory.

Results are evidence, not verified answers.
Read the cited text before you use a fact.
Only an empty result from a complete recall means that nothing was found within the filters.
To get an unmasked secret value, set `include_secrets` only when the user asks for it.

After an update of the package, restart the MCP server.
Until the restart, a recall can fail.

`memory_status` shows the embedding provider of each index in `embedding_provider`.
The value `hashed` means that similarity uses word and character features, not a language model.
Recall does not repeat this information.

An ID or a path with the label `[REDACTED_SECRET]` contains a secret value.
Other tools reject this ID or path.
To get the full ID, recall again with `include_secrets=True`.

Read `reason_codes` when execution is partial or failed.
Read `coverage` for semantic lag, source availability, and representation counts.
Use `memory_artifact_read` to inspect a raw citation. It masks secret values in the same way as recall.
Use `supporting_artifact_uris` to inspect evidence for a distilled memory.

## Update client registrations

Run this command after you move the repository:

```powershell
.\scripts\install-clients.ps1
```

```bash
./scripts/install-clients.sh
```

The installer updates each command path.
The installer preserves the previous configuration in a timestamped backup.
Restart each configured client after the command finishes.

## Manage derived generation retention

Use `memory_sync` after canonical Markdown or artifact data changes.
The tool publishes one generation for Markdown, artifact vectors, and the note graph.
The system keeps the latest 2 valid generations and up to 4 older valid copies across age windows.
An active recall lease prevents the deletion of its pinned generation.
Retention never removes raw artifacts, revisions, tombstones, or required attachment objects.
Retention never touches notes, backups, logs, metadata, symlinks, or unknown files.

Sync keeps these valid generations after each publication:

- The latest 2 valid generations (configured by `GENERATION_RETENTION_COUNT`).
- The oldest valid generation in `[0, 1)` days.
- The oldest valid generation in `[1, 7)` days.
- The oldest valid generation in `[7, 30)` days.
- The newest valid generation at 30 days or older.

When a copy ages out of a window, the `[1, 7)` day window can be empty for up to 0.9 days.
The `[7, 30)` day window can be empty for up to 4.6 days.
In both cases, the next younger kept copy is close to that age.

A generation from before a redaction never survives in any retention slot.
If a recall lease pins a pre-redaction generation during a redaction sync, that copy stays until the lease ends.
After the lease ends, the next sync or `ai-memory-prune-generations --apply` removes that copy.

Tiered compaction merges small delta segments together while keeping a large base segment unchanged.
Recall hides deleted and edited rows immediately through newer segment tombstones.
Compaction rewrites the base segment when delta segments reach 25% of the base size or replace 25% of base anchors.
Compaction also rewrites any segment that is at least 7 days old when a newer segment replaces or deletes at least one of its rows.
Deleted or edited text leaves active segment files at the first merge after 7 days.
A merge runs only when new chat changes arrive.
An append to an older conversation replaces that conversation anchor, so expect a full base rewrite about once each week.
Older dated index copies can still hold pre-rewrite segments until retention removes those copies.
Redaction still rebuilds the base immediately and removes redacted text from every active file at the next sync.

After each successful publication, sync permanently deletes other unreferenced derived index files.
Sync deletes derived files in the index directory and in any legacy `retired-generations` directory.
Sync runs validation and deletion outside the retention lock so recall queries do not wait.
A file deletion error does not fail sync or roll back the published generation.

A read error can occur when sync checks a previous generation.
In that condition, sync deletes no file and tries again at the next publication.
The `retention` record in `generation-health.json` then contains `deferred` with the value `true`.

### Restore a kept index copy

To switch recall to a kept generation in the index directory or in `retired-generations/`, do these steps:

1. Stop all processes that run `ai-memory-mcp` or `ai-memory-sync`.
2. Find the target manifest file `generation-<id>.json` in the index directory or in `retired-generations/`.
3. If the target manifest is in `retired-generations/`, copy the manifest and its referenced snapshot files into the index directory.
   The manifest lists `markdown_snapshot`, `artifact_snapshot`, and `graph_snapshot`.
   If `artifact_snapshot` references `artifact-segment-*.sqlite` files in `retired-generations/`, copy those segments into the index directory too.
4. Write `current-generation.json` in the index directory with these fields:

   ```json
   {
     "schema": "ai-memory/generation-pointer@1",
     "generation_id": "<id>",
     "manifest": "generation-<id>.json"
   }
   ```

5. Start `ai-memory-mcp` and run one recall query to verify the restored copy.

The next `memory_sync` or `ai-memory-sync` builds a new generation from the canonical notes and artifact database.

### Reclaim disk space on demand

The `ai-memory-prune-generations` command runs the same retention plan on demand.
The command finds obsolete derived index files in the index directory and in `retired-generations`.

The command never selects a generation kept by the retention rule.
The command also never selects a generation that an active recall lease pins.
The command leaves unknown files and symlinks untouched.

The command makes no change by default.
The command shows each candidate with its size and kind, and the total size.

To reclaim disk space on demand, do these steps:

1. Show the candidates:

   ```bash
   ai-memory-prune-generations
   ```

2. Examine the list of candidates.
3. Delete the candidates permanently:

   ```bash
   ai-memory-prune-generations --apply
   ```

You cannot recover a candidate after a permanent deletion.
With `--apply`, the command waits for a sync that runs.
Sync cannot publish while the command deletes candidates.
Use `--json` to show the result as JSON.

The command stops before it changes a file when a generation check fails.
The command then exits with status 2.
Run the command again after the cause of the error is gone.

## Recover from a damaged graph

AI Memory validates the graph snapshot each time it reads the snapshot.
A snapshot is not valid when, for example, it has no node list or a duplicate node `id`.
An edge to a missing node also makes the snapshot not valid.

When the snapshot is not valid, `memory_status` reports `false` for `ok` and for `graph.available`.
The `graph.error` field then contains the validation error.
Recall continues with lexical and semantic results.
The recall response contains the warning `The graph component is unavailable.`

To publish a new valid graph, do these steps:

1. Call `memory_status` and read `graph.error`.
2. Call `memory_sync`, or run the `ai-memory-sync` command.
3. Call `memory_status` again.
4. Make sure that `graph.available` is `true`.

If publication fails, the previous generation stays active.
Read the sync result and the generation log for the failed component.

## Run the retrieval evaluation

The retrieval evaluation sends real questions through the `memory_recall` pipeline.
Each case contains one question and one expected evidence marker.

Use real questions and expected evidence markers from the configured vault.
Set `AI_MEMORY_RETRIEVAL_EVAL_CASES` before you run the script.
The [configuration guide](configuration.md#developer-only-variables) gives the value format.

Run the retrieval evaluation:

```powershell
.\scripts\run-retrieval-eval.ps1
```

```bash
./scripts/run-retrieval-eval.sh
```

The script prints a JSON summary.
The summary contains the `passed`, `generationConsistent`, and `graphAvailable` fields.
The script exits with status 1 when a case does not return its marker.

## Review local logs

The generation log records component latency, corpus size, bytes, growth, generation IDs, and sanitized failures.
The index log records source counts, changes, errors, lock waits, and elapsed time.
The retrieval log records safe counts, digests, component latency, and generation IDs.
Artifact routes record query hashes, evidence digests, and metadata.
Intake and distillation logs record counts, latency, storage size, and sanitized failures.

Read these files under `<AI_MEMORY_DATA_DIR>/logs` (default `<AI_MEMORY_WORK_DIR>/.ai-memory/logs`):

- `index.jsonl`
- `generation.jsonl`
- `artifact-intake.jsonl`
- `distillation.jsonl`
- `retrieval.jsonl`

The logger moves a full active log to a timestamped local archive.

The standard audit logs do not contain raw artifact text or sensitive queries.
The optional [private query log](query-logging.md) contains full query arguments and returned values.
Do not copy these logs into the repository.

## Upgrade an installation that used Graphify

Earlier releases installed the external Graphify package.
These releases published the note graph to a Graphify MCP service on port 4324.
A login launcher started that service.
AI Memory does not use Graphify, the service, or the launcher.
The earlier scripts are in the [Graphify pipeline archive](../archive/graphify-memory-pipeline/README.md).
AI Memory does not use the archived scripts.

1. Get the current release of the repository:

   ```bash
   git pull
   ```

2. Run the setup command with the memory root that `AI_MEMORY_WORK_DIR` sets:

   ```powershell
   .\scripts\setup.ps1 -MemoryRoot <memory-root>
   ```

   ```bash
   ./scripts/setup.sh --memory-root <memory-root>
   ```

   The setup command keeps the existing `.env` file.
   The setup command does not install Graphify.
   The setup command runs `ai-memory-sync` and publishes a native generation.
   The first synchronization parses every note again, because the index schema changed.

3. If you updated the package without the setup command, run `ai-memory-sync`.
4. Restart each configured client.
5. Call `memory_status` from an MCP client.
6. Make sure that `generation.consistent` and `graph.available` are `true`.
7. Run the retirement script without the apply option:

   ```powershell
   .\scripts\retire-graphify-memory.ps1
   ```

   ```bash
   ./scripts/retire-graphify-memory.sh
   ```

   The script reports each earlier Graphify item.
   The script makes no change in this mode.

8. Examine the report.
9. Run the retirement script with the apply option:

   ```powershell
   .\scripts\retire-graphify-memory.ps1 -Apply
   ```

   ```bash
   ./scripts/retire-graphify-memory.sh --apply
   ```

10. If the script keeps the legacy state, run `ai-memory-sync` and do step 9 again.
11. If the report lists `GRAPHIFY_*` keys in `.env`, remove the keys that no other tool uses.

With the apply option, the script stops a `graphify-mcp` process that serves the legacy `global-graph.json` file.
The script unregisters the earlier login launcher and moves the launcher file to the `launchers/` archive directory.
The script changes a launcher only when the launcher starts a script in this repository.
The script reports and keeps a launcher that starts another checkout.
The script moves the legacy Graphify state directory to the `provider-state/` archive directory.
Both archive directories are under `<AI_MEMORY_DATA_DIR>/backups/graphify-retirement/<stamp>/` (default `AI_MEMORY_WORK_DIR/.ai-memory/backups/graphify-retirement/<stamp>/`).
The script does not delete a file.

The script looks for the earlier login launcher at these locations:

| Platform | Mechanism | Location |
| --- | --- | --- |
| Windows | Startup folder script | `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\graphify-global-mcp-start.vbs` |
| macOS | launchd LaunchAgent | `~/Library/LaunchAgents/com.graphify-global-mcp.plist` |
| Linux | systemd user unit | `~/.config/systemd/user/graphify-global-mcp.service` |
| Linux | XDG autostart entry | `~/.config/autostart/graphify-global-mcp.desktop` |

The script keeps the legacy state when no native generation exists.
Recall reads the legacy graph until a native generation exists.

The script does not change `.env`.
The script does not change `.graphify-runtime`.
The independent Graphify Codebase skill can use that runtime.

## Check health

Call `memory_status` from an MCP client.
Check the `canonical_memory_root`, `retrieval_sources`, `index`, `generation`, `graph`, and `runtime` fields.
The `graph` field reports the native note graph of the active generation.

A saved Markdown file can exist before its derived indexes change.
Report the Markdown and index results as separate results.
