# Architecture

The [retrieval reliability design](retrieval-reliability-design.md) defines complex-query, historical-message, meeting, and large-collection behavior.
The [implementation plan](retrieval-reliability-implementation-plan.md) records the reliability work and remaining evaluation.
This work excludes sentence-derived criterion filtering.

## Decision

AI Memory MCP builds its note graph natively in each retrieval generation.
AI Memory does not use the external Graphify package.
The [archived Graphify memory pipeline](../archive/graphify-memory-pipeline/README.md) records the earlier design.

The Graphify Codebase skill in `graphify-codebase/` is independent from AI Memory.
That skill does not supply data to AI Memory retrieval.

Agents use the stable AI Memory MCP tools.
The MCP server owns scope, ranking, freshness, evidence, health, and refresh control.

## Source authority

Markdown files in all configured vaults are durable-memory source data.
The primary vault is the only Markdown write authority.
Additional vaults are retrieval-only sources.
The canonical artifact database is the write authority for raw external artifacts.

The system derives memory indexes from Markdown.
The system derives artifact search and semantic representation indexes from the canonical artifact database.

Raw artifacts never make a Markdown file authoritative for a transcript or chat log.
Distilled Markdown never makes the artifact database authoritative for an agent summary.

A failed refresh does not change either authority.

## Four-layer memory model

AI Memory organizes durable context across four layers.
Each layer serves a distinct retrieval and maintenance role.

| Layer | Name | Storage | Purpose |
|---|---|---|---|
| Layer 1 | Raw artifacts | `.ai-memory/raw/artifacts.sqlite3` | Stores immutable chats, meetings, transcripts, and attachments with `artifact://` citations. |
| Layer 2 | Vertical slices | Sections inside canonical Markdown notes | Stores atomic facts, procedures, preferences, decisions, and state updates. |
| Layer 3 | Entity and concept notes | Primary and retrieval-only Markdown vaults | Connects durable topic pages through frontmatter scopes, `related` entries, and wikilinks. |
| Layer 4 | Bounded briefings | `MEMORY.md` and `Briefings/<scope>.md` | Provides compact startup context without context rot. |

Layer 4 enforces strict size limits during generation.
The global `MEMORY.md` index stays at or below 200 lines and 20 KB.
Each scoped `Briefings/<scope>.md` file stays at or below 120 lines and 12 KB.
Briefing generation and `ai-memory-dream` reuse fresh index rows for unchanged notes through `primary_notes`.
Any note that changed after the last sync parses from disk so output stays current.
`memory_status` uses the shared `load_yaml_frontmatter` loader to inspect vault quality.
`memory_briefing` always builds the briefing in memory from the current notes and feedback.
It does not read or write the stored files.
The `ai-memory-dream` command writes the stored files.
It never writes over a file that is not a generated briefing, and reports a warning instead.
Recall ignores a file at these paths only when its `memory_id` identifies a generated briefing.
A generated briefing has the ID `mem-briefing-global` or an ID that starts with `mem-briefing-scope-`.
A hand-written note at one of these paths is a normal note.

## Internal data layout

`AI_MEMORY_WORK_DIR` is the single configured root for Markdown and internal data.
AI Memory stores implementation data in the hidden `.ai-memory` directory.

```text
AI_MEMORY_WORK_DIR/
├── <Markdown memory directories>
└── .ai-memory/
    ├── raw/
    │   ├── artifacts.sqlite3
    │   └── objects/
    ├── backups/
    ├── migration/
    ├── provider-state/
    ├── indexes/
    └── logs/
```

The indexer excludes hidden directories from Markdown discovery.
Explicit environment overrides remain available for existing and advanced installations.

## System flow

```mermaid
flowchart TB
    C["Provider adapter"] --> D["Canonical artifact database"]
    P["Primary writable vault"] --> I["Memory indexer"]
    A["Retrieval-only vaults"] --> I
    I --> MdSignals["Markdown signals<br/>exact, lexical, semantic"]
    D --> ArtSignals["Artifact signals<br/>raw FTS and source representations"]
    Q["Agent query"] --> S["AI Memory MCP"]
    S --> MdSignals
    S --> ArtSignals
    MdSignals --> F["RRF fusion"]
    ArtSignals --> F
    F --> R["Rerank and context"]
    R --> E["Evidence with citations"]
    E -. agent distillation .-> P
```

Each signal group supplies its own ranked view.
Fusion combines those views, and no group receives a rank penalty from list order.
Markdown fusion blends reciprocal rank fusion with each channel score relative to the top score of that channel.
Mixed-source fusion between Markdown and raw artifacts compares producer ranks, not embedding score magnitudes.
Sender names are available during ranking and in the returned evidence.
Explicit sender and conversation filters apply before candidate limits.

## Components

### Markdown memory

The configured primary vault receives all new records.
Named additional vaults supply retrieval-only records.
Each durable record has an identity, domain, record type, status, dates, and provenance.
Optional collections provide typed Obsidian Bases views.
The folder path does not define record meaning.

### Memory indexer

The indexer reads changed Markdown files from all configured vaults.
It validates identity and metadata.
It skips unchanged content.
It publishes a versioned SQLite snapshot.
It prefixes each indexed path with its source ID.
It creates compact aliases for memory identities and scopes.
It does not modify a configured vault.
It updates vectors only for changed Markdown chunks.
Large vector searches use an ANN candidate index before exact reranking.
Portable installations use exact search when the ANN backend is unavailable.

Artifact vector schema `7` adds a compact covering index to each immutable segment.
Candidate counts and compact-vector scans use this index without reading full vectors or source text.
The index includes scope fields and source identities for segment visibility checks.
For large artifact vector indexes, each recall worker keeps one contiguous `int8` matrix and `int64` rowid array for each immutable segment in memory up to a 256 MiB manifest cap.
The worker caches the allowed-row mask for each manifest and scope while the canonical store stays unchanged.
When the manifest total exceeds the 256 MiB cap, the worker skips matrix loading and uses the covering-index scan from SQLite.
After scoring, exact repeats with the same parent, entity, title, author, and anchor text keep at most 5 copies before candidate limits in both vector and full-text artifact search.
When repeat copies have different scores, the highest-scoring 5 stay; among copies with equal scores, the newest copies stay.
Repeat collapse scans at most 20,000 scored rows, so a flood larger than 20,000 copies can hide other matches.
Records with empty text do not collapse.
The next successful synchronization rebuilds incompatible derived vector indexes.
Canonical Markdown and artifact records do not change.

The [historical message retrieval guide](historical-message-retrieval.md) explains sender filters and local model setup.

### Exact and lexical retrieval

SQLite FTS5 supplies exact and lexical results.
Exact matches get priority for identifiers, paths, filenames, and error text.
Repository filters accept the canonical ID, owner and repository, repository name, or encoded folder name.

### Semantic retrieval

A local embedding provider supplies paraphrase results.
The default provider is Model2Vec with the `minishlab/potion-base-8M` model.
Setup caches the model in the local Hugging Face cache before normal use.
Normal indexing and recall load the cached model without network access.
If the model is not in the cache, the provider reports an error without a download.

The hashed feature provider acts as the automatic fallback.
Recall reports this limited word and character similarity in its warnings.
Recall does not describe hashed features as equivalent to language embeddings.
The semantic index stays local and needs no external API.

The index records the embedding provider that built it.
A query always uses the recorded provider.
A provider change makes the indexer build all vectors again.
If the recorded provider is not available, recall disables the semantic signal and gives a warning.

Each nonempty message and transcript passage gets a base representation.
Long source text uses overlapping segments that cover the complete text.
Timestamp-free transcript passages use provider order or stable source order.
Reply-aware representations include the explicit reply target before nearby messages.
Each result still cites its canonical anchor record.

### Note graph

The note graph supplies graph nodes, edges, neighbors, and paths.
`src/ai_memory_mcp/graph_builder.py` builds the graph with `build_memory_graph`.
`src/ai_memory_mcp/memory_graph.py` uses `MemoryGraph` to find neighbors and paths.
Recall uses the links between notes for a question that needs two linked notes.
When the first note and a linked note cover more query words than any single result, the linked note follows directly after the first note.
The linked note never ranks above the first note.
The graph does not change the score of other results, because a benchmark showed no benefit.

Each `memory_sync` builds the graph from the Markdown index snapshot of the same generation.
The build covers all configured memory sources.
The build does not use an external tool or an external API.

The graph contains one node for each indexed note.
The graph also contains one scope node for each `scope_kind` and `scope_id` pair.

The graph build makes an edge from three sources.
A generic scope value makes a `belongs-to` edge.
A frontmatter `related` entry makes a `declared-related` edge.
A body wikilink makes a `body-link` edge.
The build does not add a `body-link` edge when a `declared-related` edge already connects the two notes.
For body links, the build reports unresolved and ambiguous counts separately.
For `related` entries, one count includes unresolved and ambiguous targets.

Each edge has the `DECLARED` confidence.
The graph does not contain inferred or semantic relationships.

#### Link parsing

The wikilink parser ignores fenced code blocks, inline code, HTML comments, and Obsidian `%% %%` comments.
The parser uses the CommonMark fence rules for fenced code blocks.
The parser reads a `[[Note\|Label]]` link in a table.
The parser ignores an escaped `\[[...]]` link.
A link cannot continue across two lines.
Intake link validation uses the same parser.

A `related` entry can be a quoted `"[[Note]]"` link.
A `related` entry can also be an unquoted `- [[Note]]` YAML item.
YAML reads the unquoted item as a nested list, and the parser changes it back into a link.
One `related` entry can contain more than one link.
A `related` entry can also be a plain note name.

A frontmatter fence must be a complete line.
A `---` line opens the frontmatter.
A `---` line or a `...` line closes the frontmatter.

#### Snapshot format

The graph snapshot uses NetworkX node-link JSON with `nodes` and `links` keys.
The reader also accepts the older `edges` key.
The metadata contains `provider: "ai-memory"`, `format: "ai-memory-graph@1"`, and `build_mode: "deterministic-memory-index"`.
The metadata also contains `index_snapshot`, `built_at`, and `memory_sources`.

`parse_graph_snapshot` validates each snapshot before traversal.
The function rejects a payload that is not a JSON object or that has no node list.
The function rejects a node without an identifier and a duplicate node identifier.
The function rejects an edge without two endpoints and an edge to a missing node.
Each rejection raises `GraphSnapshotError`, which is a `ValueError`.

`memory_status` reports a malformed graph as unavailable and gives the cause in `graph.error`.
Recall keeps the lexical and semantic results and gives a warning.

#### Traversal

Graph ranking starts from seed notes.
Label-token overlap with the query selects seed notes.
The lexical and semantic results also supply seed notes.
A bounded best-first expansion then follows the edges from each seed note.
The default expansion depth is `GRAPH_DEPTH` (2) in `src/ai_memory_mcp/constants.py`, with a maximum of 4.
Each step multiplies the score by the edge confidence weight and by a 0.45 decay.

Neighbor lookup uses breadth-first search.
Path lookup uses breadth-first search with a maximum depth of 6.

Graph traversal applies all requested scopes before it follows an edge.
Traversal never visits a note node outside the allowed paths, and never uses that node as an intermediate node.
A scope node has no source note, so a scope node can connect two allowed notes.
Weighted traversal permits controlled multi-hop evidence inside that scope.
The MCP tools do not expose the graph snapshot format.

### MCP facade

The MCP facade gives agents ten public tools.
The facade applies scope rules before retrieval.
The facade returns source paths and retrieval evidence.
The facade runs recall in a bounded pool of supervised worker processes.
Each worker keeps immutable generation data and local models warm.
Queue time is part of the recall deadline.

The facade rejects work when the bounded queue is full.
The facade stops and reaps the worker when the recall deadline expires.
The facade also stops the assigned worker after client cancellation.
Process termination closes the worker generation lease and SQLite snapshot.

The worker request specifies an internal response schema version.
The worker rejects a request with a different version, and the error tells the user to restart the MCP server.
An MCP parent also needs a restart before it can expose new tool arguments.

| Tool | Function |
|---|---|
| `memory_recall` | Returns cited Markdown and artifact evidence with default secret masking. |
| `memory_read` | Reads one canonical note, one slice, or the saved version history of a note. |
| `memory_remember` | Saves one concise durable claim to canonical Markdown and queues a sync. |
| `memory_restore` | Restores a complete note or one section from a saved history version and queues a sync. |
| `memory_feedback` | Records use, validation, contradiction, or supersession feedback for a memory. It cannot pin a memory. |
| `memory_briefing` | Builds the bounded global memory index or a scoped briefing from the current notes. |
| `memory_artifact_read` | Returns ordered raw context for one artifact reference. |
| `memory_upsert` | Creates or updates one validated schema-version-2 record or slice. |
| `memory_sync` | Publishes one coordinated derived generation. |
| `memory_sync_status` | Reads the state of one sync job by its identifier. |
| `memory_status` | Reports strict health for each required layer. |

`memory_status` marks the index as stale when canonical Markdown differs from the published snapshot.
`memory_status` reports the note graph in the `graph` field.
The graph is stale when it does not match the published generation or the current Markdown index snapshot.

### Slices and `memory_remember` write modes

Each H2 or H3 section of a note is one slice.
A later H1 section after the first H2 or H3 section is also one slice.
H4, H5, and H6 headings stay inside their parent slice.
A note without H2 or H3 headings has one preface slice with the anchor `#_overview`.
The text between the title and the first section is also a slice with this anchor.
`memory_remember` writes a claim only in its section.
Earlier releases also copied the first claim line below the title.
If a section contains all of that text, the index, the exact route, and the briefings ignore the copy.
A replace removes the copy of the old claim from the note.
The parser gives each slice a unique identifier, for example `#notes`, `#notes-2`, and `#notes-3`.
The `line_start` and `line_end` values are 1-based line numbers of the Markdown file.

`memory_remember` accepts the `mode` argument with one of these values:

| Mode | Result |
|---|---|
| `append` | Adds the claim as a new section. The server keeps all existing text. |
| `replace` | Rewrites one existing section. The call requires the current `slice_sha256` in `expected_sha256`. |
| `supersede` | Adds the claim as a new section and marks the old section `superseded`. The server keeps the old text. |

When the call has no `mode`, the server selects the mode in this sequence:

1. A `supersedes_slice_id` value selects `supersede`.
2. A `slice_id` value selects `replace`.
3. The kinds `state`, `preference`, and `procedure` select `replace`.
4. All other kinds, and a call without a kind, select `append`.

A replace with a missing or stale digest writes nothing.
The result then has `applied: false`, `current_slice_content`, and `current_slice_sha256`.
The agent reads the current text first, then decides whether to keep it or update it.
A replace never rewrites a heading-less note or its preface.
When no section matches, the server appends a new section and reports `mode: append`.
When a tool writes a section, the section comment records the local date as `updated=YYYY-MM-DD`.
The `slice_sha256` value does not include this date.
A slice ID, as in `mem-cache#size`, selects the note that has the memory ID before the `#`.
The topic does not change this selection.
If no note has this memory ID, the server writes nothing and returns an error.
A supersede writes the `%% slice: ... status=superseded superseded_by=... %%` comment under the old heading.

If a note has sections, the slice ID `#_overview` opens the complete note in `memory_read`.
The `preface` value of the result then has the digest of the text above the first section.
`memory_read` finds a note by `memory_id` before the next sync.
The server first checks the recent capture record.
Then it scans the vault with the same folder rules as the indexer, up to a fixed file limit.

### Note history and restore

Each tool that changes a note uses one locked write step.
The step first saves the exact old bytes in `.history/<safe-memory-id>/` in the vault.
Then it replaces the note in one operation.
If the server cannot save the history, it refuses the write and does not change the note.
Recall never returns this history, because the indexer skips folders that start with a dot.

Each version is one file.
The file name contains the UTC time and the start of the SHA-256 digest.
The file `history.jsonl` adds details to the versions, for example the action and a summary.
The server writes these details after it replaces the note.
A missing or damaged line in `history.jsonl` does not hide a version.
The generated files `MEMORY.md` and `Briefings/*.md` have no history.

To list the versions of a note, call `memory_read` with `history=true`.
To read one version, call `memory_read` with its `version` value.
To undo a change, call `memory_restore` with that `version` value.
A restore is also a write, so you can undo it.

A section restore uses only the exact slice ID.
If the note does not contain that slice, the server adds the section at the end of the note.
A full restore cannot change the memory ID of the note.

The history has these limits:

- An editor does not use the lock of the server. The server compares the note again immediately before it replaces the note. If an editor saves the note between these two operations, the server can overwrite that save. This interval is usually less than one millisecond.
- The history of a note without a `memory_id` uses the path of the note. If a person renames such a note, the new path starts with an empty history. The old versions stay in `.history/`.
- When a tool adds or changes the `memory_id`, the new history refers to the old history. `memory_read` then lists the versions of the two IDs. If the server stops before it writes this reference, the old versions stay in `.history/`, but `memory_read` does not list them.
- The history keeps the exact old text, and this text can include secrets. If the vault is a Git repository, a commit includes `.history/`. To prevent this, add `.history/` to the `.gitignore` file of the vault.

### Feedback for an exact text

A feedback mark applies to the exact text that it names.
If a person or a tool changes the text, the mark does not apply to the new text.
If the old text comes back, its mark also comes back.
An agent can send the `slice_sha256` or `doc_sha256` of the text that it read as `content_sha256`.
For a `slice_sha256`, the call must also include the `slice_id`.
If no current or saved text has this digest, the server stores nothing and returns an error.

### Secret masking and bounded reinforcement

`memory_recall` and `memory_artifact_read` mask secret-like values by default.
Callers set `include_secrets=True` only when they explicitly request unmasked values.

The module `src/ai_memory_mcp/masking.py` finds the parts of the original text that recall redacts.
It uses two groups of rules and redacts the union of their results:

- The base rules find known token formats and the values of usual secret keys. They are a fixed contract.
- The extended rules find more key forms. They can only redact more text, and never less.

Examples of the extended key forms are `API key`, `private key`, `passphrase`, `DEPLOY_TOKEN`, and `sampleApiKey`.
The extended rules do not redact plain words or a number of fewer than eight digits, as in `API key: missing` or `MAX_TOKEN=100000`.
A passphrase of two or more words in quotes is an exception.
A value after a usual secret key is also an exception, as in a `password` line below a `secret` line.
A quoted value of a password key, or a value after `=`, has no plain-word exception.
After `=`, the password value continues to the end of the line, as in `DB_PASSWORD=lunar river`.
After `:`, an unquoted password value is one word.
The extended rules also find keys in Markdown emphasis, signed URL parameters, cookie headers, and YAML blocks.
They also mask `Basic`, `Digest`, `Negotiate`, and `Token` authorization headers, URL user parts, and protocol-relative URL passwords.
The base rules redact each value of six characters or more, also a plain word.
All rules have linear run time on long text.

Known masking limits apply to values that look like usual text or short strings:

- Values shorter than six characters, such as short passwords or PINs, stay visible.
- `Bearer` tokens shorter than 16 characters stay visible.
- Parameters and keys with usual plain meanings (`code`, `key`, `auth`, `state`) stay visible.
- URL passwords that contain an unencoded `/` character stay visible.

Recall returns an excerpt of a note or a raw message.
The rules read the complete text first, and then the excerpt shows the masked form of its lines.
Thus, a cut or a hidden section cannot remove the key or the quote that shows a secret value.

A secret value can also be in metadata that comes from the text, such as a slice ID from a heading.
The module `src/ai_memory_mcp/recall_masking.py` removes the redacted values from all fields of the response.
These fields include IDs, paths, titles, headings, and relationship labels.
A plain word, a number, or a secret key word is removed only from the metadata of its own note.
The same module masks the briefings and the results of `memory_feedback` and `memory_remember`.
`memory_read` returns unmasked text.

Known limit: a relationship can name a note that recall does not return.
For such a note, recall reads only the title or the label and the path to find secret values.
If only the body of that note has the key of a secret value, the value can stay visible in the path or the ID.

The stored IDs do not change.
Only an ID that holds a secret value looks different in a default response, as in `mem-door#password-[REDACTED_SECRET]`.
`memory_read`, `memory_feedback`, and `memory_remember` reject such an ID or path.
The error tells the caller to recall again with `include_secrets=True` to get the full ID.

When recall masks a value in the response, a warning names the `include_secrets` argument.
When recall masks nothing, no warning names it.

The server never copies raw local coding transcripts into `artifacts.sqlite3`.

`memory_feedback` records outcome signals in derived feedback rollups.
The tool rejects a memory ID that no note has.
Supported signals are `used`, `validated`, `confirmed`, `helpful`, and `contradicted`.
The `validated` and `contradicted` signals require an external `evidence_uri`.
Markdown frontmatter and slice markers are the only authority for supersession.
The MCP tool records each event with the `agent` actor.
The MCP tool cannot pin or unpin a memory.
To pin or unpin a memory, the user runs the `ai-memory-pin` command.
Rollups deduplicate repeated positive signals within one session episode.
Recall and `memory_read` surface active contradictions as reasons and warnings without applying ranking boosts.
A note edit clears a contradiction only when the note body text changes.
Pinned entries promote into the bounded `MEMORY.md` briefing.
An entry that is not pinned promotes only after validation in two distinct episodes.
The feedback rollups and the `MEMORY.md` promotion use the same episode rule.
A signal starts a new episode only when its session id is new.
The signal must also be at least 24 hours after the last counted episode.
Generated briefings never include a note inside a path listed in `AI_MEMORY_HIDDEN_PATHS`.

### Offline maintenance and evaluation

The `ai-memory-dream` command runs deterministic offline maintenance.
It scans vault notes for placeholder candidates and checks audit exposure counts.
It reads local coding transcript directories in place with watermarks and never copies them into SQLite.
It marks empty pending chat and meeting artifacts as `no-durable-memory` in SQLite without creating empty Markdown files.

It refreshes `MEMORY.md` and scoped briefings.
Optional placeholder demotion moves verified placeholder notes to `Archive/Demoted/` instead of deleting them.
The command does not call a paid model, so it has no spend budget option.

Without `--apply`, the command writes only to its run directory below `<state>/dream-runs/<run_id>/`.
With `--apply`, the command uses this sequence:

1. It writes each output to the `staging/` directory of the run.
2. It writes `diff.patch`, which compares the staged files with the vault.
3. It parses and inspects each staged file. A staged error stops the run before any vault write.
4. It compares the sha256 of each target with the value from the first read. A changed target stops the run before any vault write.
5. It writes each file through a temporary file and `os.replace()`. A failure undoes the completed writes.
6. It marks empty pending artifacts as `no-durable-memory` in SQLite only after the vault writes succeed.
7. It runs one coordinated sync.

The `rollback` subcommand undoes the vault writes and the SQLite marks of one run.
It restores a file only if the file still has the sha256 that the dream run wrote.
It reports a file that changed after the run as a conflict and does not change that file.
It moves a created file to `Archive/RolledBack/<run_id>/` and does not delete it.
The `rollback` subcommand returns a nonzero exit code when it reports a conflict.

The `ai-memory-eval` command runs the offline retrieval and lifecycle evaluation suite.
The `ai-memory-retrieval-eval` command runs the graded retrieval evaluation and its regression gate.
The `ai-memory-prune-generations` command lists obsolete index generations. With `--apply`, it deletes them permanently.
It validates recall precision, scope isolation, secret masking, feedback reinforcement, and briefing bounds against synthetic fixtures.

## Query procedure

1. Pin one current generation manifest.
2. Open one artifact database read snapshot.
3. Resolve each explicit source, domain, collection, record type, and generic scope.
4. Apply each explicit scope filter.
5. Send the complete query to each applicable provider.
6. Fuse Markdown ranks and relative channel scores with blended reciprocal rank fusion.
7. Remove duplicate source identities.
8. Preserve the winning passage and offsets.
9. Add bounded context after ranking.
10. Return evidence, citations, coverage, and execution state.

Graph traversal is one retrieval signal.
Graph traversal is not the only retrieval method.

Fusion adds a bounded freshness bonus from the `updated` date.
An expired `review_after` date applies a bounded penalty and adds a `review overdue` reason.
A date without a time starts at local midnight.
Raw artifacts do not receive an age penalty.
The service does not infer ticket, person, date, decision, or exclusion filters from a sentence.

## Refresh procedure

1. Validate all configured memory sources.
2. Stage the Markdown vector snapshot.
3. Read artifact changes from the committed journal.
4. Rebuild changed source segments and bounded dependent context.
5. Build the note graph from the staged Markdown snapshot.
6. Validate all staged components.
7. Publish one generation manifest atomically.
8. Record the generation health.
9. Retain the active and verified previous generations.

Before the pointer changes, publication validates the graph structure and the Markdown snapshot name.
The manifest records the graph sha256 checksum, byte count, node count, and edge count.
Retention compares each retained graph with these recorded values.
The manifest and health files name the layers `markdown`, `artifact_vector`, and `graph`.
Older generations name the graph layer `graphify`, and readers accept both names.

The update keeps the previous generation after any component failure.
The `memory_sync` MCP tool schedules this procedure in a separate worker and returns a job state.
The `memory_sync_status` tool reads a job by ID.
The `memory_status` tool reports the latest job.
A queued job is not a published generation.
The `ai-memory-sync` console command runs the procedure synchronously for scripts.
An ordinary Markdown change uses `memory_sync`.
An artifact data change also uses `memory_sync`.
Each recall keeps one generation lease until retrieval finishes.
Retention removes only derived snapshots that no active lease uses.

## Provider boundary

The MCP contract must not depend on the graph snapshot format.
The note graph can change without an MCP tool change.

The note graph does not need an external graph engine.
The setup procedure installs the pinned Graphify runtime only with `--with-graphify-codebase`.
Only the independent Graphify Codebase skill uses that runtime.
`scripts/retire_graphify_memory.py` retires the earlier Graphify listener, launcher, and state on an upgraded installation.

## Performance rules

- Apply scope filters before ranking.
- Resolve scope aliases through indexed lookup tables.
- Use exact matches for stable identifiers.
- Use indexed identity lookups before hybrid retrieval.
- Use reciprocal rank fusion for provider results.
- Limit reranking to a bounded candidate set.
- Load context for all results in one database query.
- Keep normal recall responses compact.
- Process only changed Markdown files during normal refreshes.
- Build the note graph from the indexed Markdown snapshot, not from the Markdown files.
- Update only changed Markdown chunks and affected artifact representations.
- Use ANN candidates before exact vector reranking for large corpora.
- Use exact vector search when ANN support is unavailable.
- Store semantic vectors in a compact binary form.
- Combine adjacent short sections before indexing chat exports.
- Rank the keyword matches by ID first, and then read the text of the best matches.

## Reliability rules

- Validate each graph snapshot before traversal.
- Pin every recall to one coordinated generation.
- Keep one artifact database read snapshot for each recall.
- Keep the CLI, library, MCP server, and health data consistent.
- Validate staged data before publication.
- Preserve the last satisfactory generation.
- Report health and freshness for every required layer.
- Record privacy-safe latency, corpus, storage, growth, and failure metrics.
- Return source paths for evidence.
- Delete obsolete derived snapshots automatically after publication while keeping recent, day, week, and month copies.
- Preserve canonical Markdown, raw artifacts, and stored objects during retention.
- Stop and reap a recall worker when its deadline expires.

## Public tools

| Tool | Function |
|---|---|
| `memory_recall` | Returns cited evidence, applicable relationships, and default secret masking. |
| `memory_read` | Reads one canonical note, slice, or version history by identifier or path. |
| `memory_remember` | Saves one durable claim to canonical Markdown and queues a sync. |
| `memory_restore` | Restores one canonical note or section from a saved history version and queues a sync. |
| `memory_feedback` | Records bounded validation, correction, contradiction, or superseded feedback. |
| `memory_briefing` | Builds the bounded global memory index or a scoped briefing from the current notes. |
| `memory_artifact_read` | Returns ordered raw context for one artifact reference. |
| `memory_upsert` | Creates or updates one validated canonical Markdown record or slice. |
| `memory_sync` | Publishes one coordinated generation after canonical data changes. |
| `memory_sync_status` | Reads the state of one sync job by its identifier. |
| `memory_status` | Reports strict health for each required layer and generation. |

`memory_recall` selects retrieval providers from the query and explicit scope arguments.
An exact identity returns the record, up to 20,000 characters.
When the source has more text than the evidence shows, the evidence has `continuation: true`.
A relationship question returns a graph path when a path exists.
A general question runs lexical and semantic retrieval.

The response reports execution and result kind separately.
The result kind is `exact`, `ranked`, or `empty`.
Execution is `complete`, `partial`, or `failed`.
Coverage reports source availability, semantic lag, processing counts, and observed date bounds.
A wrong argument, such as a note filter together with a raw artifact filter, gives a tool error with its own message.
A server failure gives a response with the execution `failed`.

A note filter, such as `repository`, searches only notes.
A `repository` or `project` filter finds only the notes that declare that value.
A raw artifact filter, such as `artifact_kind`, searches only raw artifacts.

### Changes in a period

The arguments `date_from` and `date_to` select a period.
A period selects note sections by their date and messages by their time.
A date without a time is a complete local day, and both days are included.
A day ends when the next local day starts, also on a day with a clock change.
The caller can combine a period with note filters or with raw artifact filters.

A section has its own date or the date of its note, as the `updated` and `date_scope` fields show.
For a time in the period, a section with only a date matches when a part of that day is in the period.
Text beside a section has the same date as the section, so older text does not appear below a new date.

Recall ranks the sections in the period by relevance.
When places stay empty, recall adds the other changed sections, the newest first, with the reason `changed in this period`.
A section without its own date can be in a note whose date comes from another section.
Such a section can be unchanged, so it comes after the other results.
Recall also adds the certain changes before it adds such a section.
A message comes before each note that covers less of the query.

A period does not make a replaced note look current.
Recall looks for the replacement in the complete scope, and not only in the period.
When the replacement is active, recall leaves the old note out, as it does without a period.
When that replacement did not change in the period, a warning gives the number of old notes and names up to three current notes.
When the replacement needs review, recall returns the old note with the usual warning.

A query that is only an ID or a quoted phrase gets only its matches, and the result can be empty.
An ID is a ticket, a pull request, a file path, or the identity of a note or a message that exists.
A name such as `UTF-8` or `v2.7`, and a sentence that contains a quoted phrase, are ordinary questions.
The ID of a message returns only that message, unless a note has the same identity.

A message has no repository, project, or ticket field.
With a note filter, recall thus searches only notes, and a warning tells this.
A warning also gives the number of changed sections and the number of notes without a valid date.
A period finds a manual change only when the person also changed the date in the note.
With a period, only the memory ID or the path of a note names that note, also when the note is superseded.
Recall then returns the changed sections of the note and of its replacement, and not the complete note.
A ticket or a quoted phrase returns only the sections that hold it, or whose note declares it.
When another note replaced a note that holds it, recall returns the changed sections of the replacement.

The MCP does not expose provider diagnostics in normal recall results.
Each `memory_sync` rebuilds the complete note graph.
The note graph does not need a separate maintenance rebuild.

Each recall result contains `response_version`, `execution`, `result_kind`, `intent`, `query`, `evidence`, `citations`, `relationships`, `reason_codes`, `coverage`, and `warnings`.

### Response version 3

The server has one response contract, and `response_version` is always `3`.
Version 1 and version 2 are not available.
The `response_version` argument does not exist, and the server ignores it when a client sends it.
A client of version 1 must read `execution` and `evidence` instead of `status`.

The arrays `evidence` and `citations` have the same length and the same order.
A citation contains only `memory_id`, `slice_id`, `path`, and `title`.
The other source data, such as `source_id`, `author_name`, and `occurred_at`, are in the evidence.
Evidence, citations, and relationships do not contain an optional field without a value.
Such a value is `null`, an empty text, an empty list, `false`, or the line number 0.

A server process keeps its code in memory during an update.
After an update from an earlier version, restart the MCP server.
Until the restart, a recall can fail.

## Evidence, not an answer

Recall returns evidence and does not tell if the evidence answers the question.
The caller reads the cited text and verifies each requested fact.
If the text does not state a fact, the caller says so.
An exact match identifies a record, not an answer.
Only an empty result from a complete recall means that nothing was found within the filters.

### Decision: no answer label

Earlier versions set a label on each response: `answered` or `no_answer`.
The label came from score thresholds, which the evaluation cases calibrated.
The project removed the label after two tests.

In each test, two calling models got the same evidence with the label and without the label.
The prompts told the callers to say when the evidence does not state a fact.
A program scored each reply.
For a question with an answer, a correct reply cited a relevant source and quoted text from that source.
For a no-answer case, an unsupported reply stated a fact as an answer.
The program did not check that the stated fact was true.
The table shows the result without the label minus the result with the label, in percentage points with 95% intervals:

| Test | Correct replies | Unsupported replies |
|---|---|---|
| Run 1 | +1.25 [-0.83, +3.33] | +4.17 [+1.25, +7.08] |
| Run 2 | -0.83 [-2.92, +1.25] | 0.00, with no unsupported reply in the two conditions |

By its rule, run 1 kept the label, but its scorer was incorrect.
A check of 30 replies found 3 incorrect scores.
It also counted a reply such as "the notes do not state this" as unsupported.
Run 2 used a corrected scorer and was the final test.
It used 120 answerable dev cases and 100 no-answer dev cases.
In run 2, the callers gave 0.83 points fewer correct replies without the label.
This loss was inside the limit of 3 points, which was set before the test, so the rule of that test removed the label.

The label was also often wrong.
With the `gte` reranker, 85 answerable dev questions had the label `no_answer`.
For 71 of these questions, the first result was the correct note.

These tests have limits:

- The score, the no-answer warning, and the tool description changed together with the label. The tests do not show the effect of the label alone.
- Public recall evidence omits `score` because first-stage scores do not match the order after the reranker runs. Recall keeps scores in internal diagnostics.
- They used only the synthetic dev cases and the results of the `gte` reranker.
- They used two calling models.
- The prompts were strict. A caller without such a prompt can give a different result.
- The no-answer cases of run 2 had no scope filter.

## Identifiers and exact matches

An exact identifier match or an exact phrase match keeps the first position.

An identifier matches only as a complete identifier.
Thus, `EX-12` does not match `EX-123` or `EX-12_debug`, and `v2.3` does not match `v2.30` or `v2.3_beta`.
`PR #42` does not match `PR #42beta`.
The path `src/a.py` does not match `x/src/a.py`, but it matches `./src/a.py`.
The same rule applies to notes, raw messages, and the index.
In a matched phrase, the first and last words must be complete when they contain a digit or a symbol.

A query that is only an identity, such as `HAL-204` or a note title, can select a note without a search.
A query of more than 10 words or 160 characters, or a query that ends with `?`, uses the search.
A query that starts with a command word, such as `show` or `open`, is an exception.
A title, a file name, or an alias that more than one note has always uses the search.
An identifier that more than one eligible note holds also uses the search, so recall returns each of these notes.
In a recall of active notes, an identifier selects a note only when an eligible part of the note contains it.
The eligible parts are the title, the path, the frontmatter, and the sections that are not superseded or archived.
An identifier that the frontmatter declares always counts.
A declared value with a space, such as `PR 42`, is one identifier.

The index stores this information since schema version 18.
An index of an earlier version needs one `memory_sync`, which rebuilds the index automatically.
Until then, recall reports `index_upgrade_required`, and Markdown recall is not available.
If the rebuild fails or stops, the server ignores the incomplete index and keeps the published index.
Duplicate-ID checks continue to use the published index, and the next `memory_sync` starts the rebuild again.
The rebuild keeps the embedding provider of the published index.

The evidence of such a match does not contain the superseded and archived sections of the note.
If the note has no other text, recall uses the search.
`memory_read` returns the complete note.

## Order of notes and raw messages

Without a reranker, the notes that match the query take the first places.
Raw excerpts fill the remaining free places up to `limit`.
With a reranker, recall keeps the complete note window and appends bounded raw excerpts.
Each raw excerpt combines the matching message, its reply links, and nearby thread messages in time order.
Excerpt expansion reads only the bounded rows before and after each match through the `artifact_source_order_neighbors` index.
Messages from one thread stretch collapse into one excerpt.
Every included message obeys scope, status, and secret masking rules.
The reranker scores the notes and raw excerpts together, and recall cuts the list to `limit`.

A raw message can come before the notes in these conditions:

- The query asks for a message, a meeting, or a date.
- The message is an exact match. The notes then follow it, also when the query is the ID of the message.
- The notes match the query only weakly, and the message contains more words of the query.

A message that is newer than the first note can come directly after that note.
A message that contains more words of the query than every shown note also comes directly after the first note.
In all these conditions, a message can take the place of a lower note.
When the notes match only weakly, a raw message that shares no word with the query does not reduce the number of notes.
That message follows the notes only when places stay empty.

Recall adds the `newer message` reason to a returned note when a newer returned message covers the query and is not in `supporting_artifact_uris`.
This check runs after ranking and before context expansion, so the `none` and `gte` reranker paths apply the same rule.
Recall keeps result order and scores unchanged for recency alone.
Recall cannot determine whether a newer message corrects the note or only mentions the subject.
A returned note includes `updated` when a valid date is available.
Recall uses the date of the section first, then the `updated` date of the note, then its `created` date.
The value `date_scope: note` shows that the date belongs to the full note and not to the section.
Recall ignores a value that is not an ISO date, and a date more than 26 hours in the future.
Ranked recall and exact recall use the same dates for `review overdue` and `newer message`.
The caller then reads each returned message whose `occurred_at` is later than `updated`.

When `updated` has only a date, any message on that local date counts as newer.
The caller compares the text to decide whether the message corrects the note.

### Replaced notes

Recall follows `superseded_by` and `supersedes` to the last active note.
A known memory ID always identifies the replacement.
When `superseded_by` contains a shared title, recall prefers the note whose `supersedes` names the old note.
Otherwise, recall uses the only active note with that title.
If the target stays unclear, recall keeps the old note and adds a warning.
If a later replacement has the status `needs-review`, recall adds it after the active note with a warning.
The warning states whether the result contains both notes.

## Second-stage reranker

Before the first-stage cut, recall protects the top distinct notes of each retrieval channel (`RERANK_QUOTA_SHARES`: 0.2 of the window for full text and 0.7 for vectors).
Without a reranker, the window is the result list, and each channel gets 0.4 (`CHANNEL_QUOTA_SHARES`).
A copy of a better passage uses a protected place only if its text, without the heading, holds a query term.
Thus, template text that many notes repeat does not fill the protected places.
An unprotected note cannot push a protected note out of the window.
Protected notes that start outside the window enter at the end of the window in score order, while notes that stay keep their order.

With the `gte` reranker, the model scores each free result in its window and sorts these results.
The score is a probability from 0 to 1.
Results with an exact identifier match or an exact phrase match stay ahead of results without one.
For a bare lookup of an identifier, name, or quoted phrase, those results keep their first-stage order.
When a question adds words beyond an identifier or quoted phrase, the reranker orders multiple exact matches among themselves.
A superseded-note redirect and a multi-hop bridge result keep their first-stage positions.

When the reranker is not available or fails, recall keeps the first-stage order and adds a warning.
A runtime error of the model and a wrong number of scores have the same effect.
A score that is not a finite number from 0 to 1 also has this effect.
The [configuration guide](configuration.md#models-and-defaults) describes the models and defaults.

## Research sources

- [Cerebras knowledge base design](https://www.cerebras.ai/blog/how-we-built-our-knowledge-base)
- [Anthropic contextual retrieval](https://www.anthropic.com/engineering/contextual-retrieval)
- [Microsoft GraphRAG query modes](https://microsoft.github.io/graphrag/query/overview/)

### Retention counters

`retention_removed_files` and `retention_removed_bytes` count obsolete derived index files deleted automatically after publication.
The field names remain unchanged for compatibility.
These counters do not indicate deletion of canonical memory.
