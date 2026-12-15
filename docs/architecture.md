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
Agents read these briefings through `memory_briefing`.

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
    I --> MdSignals["Markdown signals<br/>exact, lexical, semantic, graph"]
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
Mixed-source fusion compares producer ranks, not embedding score magnitudes.
A bounded bonus preserves an answer-checked leading note.
Sender names remain available during ranking and in source citations.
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
The next successful synchronization rebuilds incompatible derived vector indexes.
Canonical Markdown and artifact records do not change.

The [historical message retrieval guide](historical-message-retrieval.md) explains sender filters and local model setup.

### Exact and lexical retrieval

SQLite FTS5 supplies exact and lexical results.
Exact matches get priority for identifiers, paths, filenames, and error text.
Repository filters accept the canonical ID, owner and repository, repository name, or encoded folder name.
Narrow scopes can combine independently corroborated evidence from multiple notes.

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
`src/ai_memory_mcp/memory_graph.py` uses `MemoryGraph` to rank notes, find neighbors, and find paths.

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
`AI_MEMORY_MCP_GRAPH_DEPTH` sets the expansion depth, with a default of 2 and a maximum of 4.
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
An unversioned request receives version 1 without the new sender and parent-conversation fields.
This compatibility lets an existing MCP parent replace an old worker without a connection restart.
New parents request version 2 and receive these fields.
An existing parent needs a restart before it can expose new tool arguments.

| Tool | Function |
|---|---|
| `memory_recall` | Returns cited Markdown and artifact evidence with default secret masking. |
| `memory_read` | Reads one full canonical note or one slice by identifier or path. |
| `memory_remember` | Saves one concise durable claim to canonical Markdown and queues a sync. |
| `memory_feedback` | Records use, validation, contradiction, or supersession feedback for a memory. It cannot pin a memory. |
| `memory_briefing` | Reads the bounded global `MEMORY.md` index or a scoped briefing. |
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
The agent reads the current text and calls again with that digest.
A replace never rewrites a heading-less note or its preface.
When no section matches, the server appends a new section and reports `mode: append`.
Before a replace, the server appends the old section text to `.history/<memory_id>.md` in the vault.
The indexer skips directories that start with a dot, so recall never returns this history.
A supersede writes the `%% slice: ... status=superseded superseded_by=... %%` comment under the old heading.

If a note has sections, the slice ID `#_overview` opens the complete note in `memory_read`.
`memory_read` finds a note by `memory_id` before the next sync.
The server first checks the recent capture record.
Then it scans the vault with the same folder rules as the indexer, up to a fixed file limit.

### Secret masking and bounded reinforcement

`memory_recall` masks secret-like values in returned snippets by default.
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
The extended rules also find a key in Markdown emphasis, a Basic authorization header, and a YAML block below a key.
The base rules redact each value of six characters or more, also a plain word.
All rules have linear run time on long text.

Recall returns an excerpt of a note or a raw message.
The rules read the complete text first, and then the excerpt shows the masked form of its lines.
Thus, a cut or a hidden section cannot remove the key or the quote that shows a secret value.

A secret value can also be in metadata that comes from the text, such as a slice ID from a heading.
The module `src/ai_memory_mcp/recall_masking.py` removes the redacted values from all fields of the response.
These fields include IDs, paths, titles, headings, relationship labels, and diagnostics.
A plain word, a number, or a secret key word is removed only from the metadata of its own note.
The same module masks the briefings and the results of `memory_feedback` and `memory_remember`.
`memory_read` returns unmasked text.

Known limit: a relationship or the diagnostics can name a note that recall does not return.
For such a note, recall reads only the title or the label and the path to find secret values.
If only the body of that note has the key of a secret value, the value can stay visible in the path or the ID.

The stored IDs do not change.
Only an ID that holds a secret value looks different in a default response, as in `mem-door#password-[REDACTED_SECRET]`.
`memory_read`, `memory_feedback`, and `memory_remember` reject such an ID or path.
The error tells the caller to recall again with `include_secrets=True` to get the full ID.

The answer status agrees with the masked response.
A query that asks for a secret value gives `no_answer` when `include_secrets` is `False`.
The section [Secret requests](#secret-requests) describes this rule.

The server never copies raw local coding transcripts into `artifacts.sqlite3`.

`memory_feedback` records outcome signals in derived feedback rollups.
The tool rejects a memory ID that no note has.
Supported signals are `used`, `validated`, `confirmed`, `helpful`, `contradicted`, and `superseded`.
The `superseded` signal requires a `superseded_by` value that names an existing memory ID or note path.
The `validated`, `contradicted`, and `superseded` signals require an external `evidence_uri`.
The `superseded_by` value is not evidence.
The MCP tool records each event with the `agent` actor.
The MCP tool cannot pin or unpin a memory.
To pin or unpin a memory, the user runs the `ai-memory-pin` command.
Rollups deduplicate repeated positive signals within one session episode.
When `AI_MEMORY_FEEDBACK_RANKING_ENABLED` is `true`, ranking applies bounded bonuses and penalties.
Validated items get bonuses, and contradicted or superseded items get penalties.
A note edit clears a contradiction only when the note body text changes.
Pinned entries promote into the bounded `MEMORY.md` briefing.
An entry that is not pinned promotes only after validation in two distinct episodes.
The feedback rollups and the `MEMORY.md` promotion use the same episode rule.
A signal starts a new episode only when its session id is new.
The signal must also be at least 24 hours after the last counted episode.
Generated briefings never include a note that has a path segment named `Restricted` in any letter case.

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
The `ai-memory-prune-generations` command lists retired index generations. With `--apply`, it moves them to the Trash.
It validates recall precision, scope isolation, secret masking, feedback reinforcement, and briefing bounds against synthetic fixtures.

## Query procedure

1. Pin one current generation manifest.
2. Open one artifact database read snapshot.
3. Resolve each explicit source, domain, collection, record type, and generic scope.
4. Apply each explicit scope filter.
5. Send the complete query to each applicable provider.
6. Fuse provider ranks with reciprocal rank fusion.
7. Remove duplicate source identities.
8. Preserve the winning passage and offsets.
9. Add bounded context after ranking.
10. Return evidence, citations, coverage, and execution state.

Graph traversal is one retrieval signal.
Graph traversal is not the only retrieval method.

Fusion adds a bounded freshness bonus from the `updated` date.
An expired `review_after` date applies a bounded penalty and adds a `review overdue` reason.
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
- Load graph candidate documents in one index query.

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
- Archive old derived snapshots in `retired-generations` through the retention process.
- Preserve canonical Markdown, raw artifacts, and stored objects during retention.
- Stop and reap a recall worker when its deadline expires.

## Public tools

| Tool | Function |
|---|---|
| `memory_recall` | Returns cited evidence, applicable relationships, and default secret masking. |
| `memory_read` | Reads one canonical note or slice by identifier or path. |
| `memory_remember` | Saves one durable claim to canonical Markdown and queues a sync. |
| `memory_feedback` | Records bounded validation, correction, contradiction, or superseded feedback. |
| `memory_briefing` | Reads the bounded global `MEMORY.md` index or a scoped briefing. |
| `memory_artifact_read` | Returns ordered raw context for one artifact reference. |
| `memory_upsert` | Creates or updates one validated canonical Markdown record or slice. |
| `memory_sync` | Publishes one coordinated generation after canonical data changes. |
| `memory_sync_status` | Reads the state of one sync job by its identifier. |
| `memory_status` | Reports strict health for each required layer and generation. |

`memory_recall` selects retrieval providers from the query and explicit scope arguments.
An exact identity returns the complete record.
A relationship question returns a graph path when a path exists.
A general question runs lexical, semantic, and graph retrieval.

Response version 2 reports execution and result kind separately.
The result kind is `exact`, `ranked`, or `empty`.
Execution is `complete`, `partial`, or `failed`.
Coverage reports source availability, semantic lag, processing counts, and observed date bounds.
A wrong argument, such as a note filter together with a raw artifact filter, gives a tool error with its own message.
A server failure gives a response with the execution `failed`.

A `no_answer` status still returns ranked evidence.
It means that the server cannot confirm the answer, but the evidence can still contain it.
A warning tells the caller to read the evidence.
Only an empty result from a complete recall means that nothing was found within the filters.

A note filter, such as `repository`, searches only notes.
A `repository` or `project` filter finds only the notes that declare that value.
A raw artifact filter, such as `artifact_kind` or `date_from`, searches only raw artifacts.

The MCP does not expose provider diagnostics in normal recall results.
Each `memory_sync` rebuilds the complete note graph.
The note graph does not need a separate maintenance rebuild.

Each response version 2 recall result contains `execution`, `result_kind`, `intent`, `query`, `evidence`, `citations`, `relationships`, `reason_codes`, `coverage`, and `warnings`.
It also contains `status` and `decision`.

## Answer status

The answer status applies to the first result.
Outside a narrow scope, the first result alone must answer the question.
An answer that needs facts from two or more notes then gives `no_answer`.
The results still contain those notes as leads.
In a narrow scope, the first two or three notes can answer together.
The section [Scoped union answers](#scoped-union-answers) describes this rule.

An exact identifier match or an exact phrase match in the first result keeps the first position.
For a lookup query, this match also gives `answered`.
For a question, the answer score of the first result sets the status.
A lookup is, for example, `HAL-204` or `HAL-204 retry budget`.
The function `is_exact_lookup` in `src/ai_memory_mcp/retrieval.py` applies this rule.

A query is not a lookup when one of these conditions is true:

- The query contains a question mark at any position. The marks are `?`, `？`, `؟`, and `¿`.
- The query contains a question word: `how`, `what`, `when`, `where`, `which`, `who`, `whom`, `whose`, or `why`.
- The query contains more than three words that are not formal identifiers.

The rule does not read URLs or the text in double quotes.
Thus, a `?` in a URL does not count.
The word limit finds questions that have no question mark, also in other languages.
Commas and similar marks separate words.
In a script without spaces, such as Chinese, each character counts as one word.
A question mark directly after a URL is not part of the URL, so it counts.
A slash separates question words, as in `when/why`.
To look up a longer phrase, put the phrase in double quotes.
The complete phrase must then match, and an identifier in the phrase does not match alone.
A short question without a mark in another language can still be a lookup.

The lookup rule changes only the status, and the order of the results does not change.

A formal identifier in the query that the first result does not contain gives `no_answer`.
This identifier rule applies to a note and to a raw message.

An identifier matches only as a complete identifier.
Thus, `EX-12` does not match `EX-123` or `EX-12_debug`, and `v2.3` does not match `v2.30` or `v2.3_beta`.
`PR #42` does not match `PR #42beta`.
The path `src/a.py` does not match `x/src/a.py`, but it matches `./src/a.py`.
The same rule applies to notes, raw messages, and the index.
In a matched phrase, the first and last words must be complete when they contain a digit or a symbol.
For a raw message, the rule also reads the artifact ID, the artifact URI, the external ID, and the matched provider alias.
The identifier rule also applies after an exact match of a different identifier.

A query that is only an identity, such as `HAL-204` or a note title, can select a note without a search.
In a recall of active notes, an identifier selects a note only when an eligible part of the note contains it.
The eligible parts are the title, the path, the frontmatter, and the sections that are not superseded or archived.
An identifier that the frontmatter declares always counts.
A declared value with a space, such as `PR 42`, is one identifier.
The index stores this information since schema version 17.
An index of an earlier version needs one `memory_sync`, which rebuilds the index automatically.
Until then, recall reports `index_upgrade_required`, and Markdown recall is not available.
If the rebuild fails or stops, the server ignores the incomplete index and keeps the published index.
Duplicate-ID checks continue to use the published index, and the next `memory_sync` starts the rebuild again.
The rebuild keeps the embedding provider of the published index.

The evidence of such an answer does not contain the superseded and archived sections of the note.
If the note has no other text, recall uses the search.
`memory_read` returns the complete note.

A query with a question mark or a question word always uses the search, also when it is equal to a title.
The word limit does not apply to a query that is equal to a note title.

A formal identifier is a ticket ID, a PR number, a path, a version, an ISO date, an error code, or a `#` number.
Words that only look like identifiers are not formal identifiers.
Examples are `CI/CD`, `read/write`, `24/7`, `UTF-8`, `tier-1`, `3rd`, `30s`, `2GB`, `3pm`, `Q3`, `09:00`, and `p99`.
A version matches with or without the `v` prefix.
A PR number also matches `PR 42`, `PR#42`, `pull request 42`, and `#42`.

For other queries and for questions, an answer score of the first result sets the status.
The score has three parts:

- `idf_coverage`: the share of the query term weight that the first note contains. The weight of a term is its BM25+ IDF over the active indexed notes.
- `title_idf_coverage`: the same share for the title of the first note. Its weight in the score is 0.5.
- `margin`: the score lead of the first result over the first result from a different note. Its weight in the score is 1.0. A negative lead counts as 0.

The status is `answered` when the score is more than `ANSWER_SCORE_THRESHOLD` in `src/ai_memory_mcp/retrieval.py`.
The threshold is the score of the dev no-answer case at rank 217 of 220, from low to high.
The section [Threshold calibration](#threshold-calibration) describes the rule for this rank.
The 220 dev no-answer cases are the `no_answer` and `scoped_no_answer` cases of evaluation contract version 5.
The calibration uses the evaluation contract with the hashed provider and no reranker.
The weights and the threshold do not use word lists, so the rule does not depend on one language.
A change to the score, the cases, or the ranking needs a new calibration of the threshold.

A common word has a small IDF, so it adds little to the score.
A query word that no active note contains has the weight 0.
No note can contain such a word, so the word cannot separate an answer from a near miss.
A word counts as contained when the note has the word or a word with the same light stem.
The document frequency uses the same light stem rule.
Only active notes count, and notes in the archive sources do not count.
In a recall of active notes, superseded and archived slices do not count.

When no result from a different note exists, the margin is 0.
Thus, a scope with one note or a query with one result does not get the full fusion score as a margin.
In such a scope, a note needs almost full word coverage and a title that matches part of the query.

The threshold comes from the evaluation fixture corpus.
The IDF of a rare word increases with the number of notes, but the IDF of a common word does not.
Thus, the threshold does not transfer exactly to a vault of a different size.
Without a reranker, the answer status is a conservative fallback.
In the current calibration, the reranker configurations give a higher answered rate on the dev split and on the holdout split.
Without a reranker, the answered rate is 0.250 on dev and 0.230 on holdout.
With `gte`, it is 0.292 and 0.279, and with `qwen`, it is 0.358 and 0.273.
This result can change with a new calibration.
In the earlier calibration, the holdout answered rate with `gte` was less than the rate without a reranker.

The answer score does not move a raw message before a note.
The order of notes and raw messages uses a separate ranking status from the older word-overlap rule.
When the first note does not answer alone, the raw messages stay in the list as leads after the notes.
For this order, an exact match of the first note counts as an answer, also for a question.
A scoped union answer does not count as an answer for this order.
The diagnostics field `first_note_answered` shows the value that the order uses.
Without a reranker, a raw message at rank 1 gives `answered` only for an exact match and a lookup query.
A note at a lower rank does not change the status of a raw message at rank 1.

The engine diagnostics show the score and its parts in `answerability`.
The `decision` field tells which rule set the status: `exact`, `identifier_veto`, `score`, `scoped_union`, `raw_lead`, or `empty`.
With a reranker, the values `first_stage` and `first_stage_changed` are also possible.
The value `exact_route` tells that the query is the identity of a note, so recall used no score.
The value `secret_request_masked` tells that the [secret request rule](#secret-requests) set the status.
The `first_result` field tells if the first result is a note (`markdown`) or a raw message (`raw`).
The signals of the first hit also contain the score and its parts.
An exact match of a lookup sets the status without the score, so the score parts are then `null`.
The field `exact` tells if the first result has an exact match.
The field `exact_lookup` tells if that match set the status.

The value of `answer_basis` in `answerability` tells why the status is `answered`.
The values are `exact`, `answer_score`, `rerank`, `raw_artifact`, and `scoped_union`.
The value is `null` when the status is `no_answer`.
The `answer_basis` value is in the diagnostics only.

Response version 2 contains two fields for the answer status:

- `status`: `answered` or `no_answer`
- `decision`: the rule that set the status

When the execution failed, `status` and `decision` are `null`.

The digest-only `retrieval.jsonl` log does not contain query words or memory IDs.
In this log, the lists `unmatched_identifiers`, `unmatched_query_concepts`, and `first_note_unmatched_identifiers` change to counts with the suffix `_count`.
Each `memory_id` field in the diagnostics changes to an `identity_sha256` field with the SHA-256 digest of the ID.
The audit evidence of the log uses the same digest.
The opt-in query log keeps the query words and the memory IDs, but not the values that masking removes.
The log also masks secret-like values in the text of the query.

### Secret requests

Recall masks secret values by default.
A masked note cannot answer a query that asks for the secret value.
Thus, such a query gives `no_answer` when `include_secrets` is `False`.
The evidence stays in the response with masked values.
When recall masked a value in the response, a warning names the `include_secrets` argument.
When recall masked nothing, no warning names it.

With `include_secrets=True`, the usual rules of this section set the status.

One of two signals is sufficient:

- The query clearly asks for a secret value.
- The query contains a secret key word, and masking changed the first result.

The function `is_secret_request` in `src/ai_memory_mcp/text.py` gives the first signal.
It is a small grammar that ignores case, for queries such as `What is the production database password?` and `show APIKey`.
The query starts with `what is` and a definite word, or with `show`, `give`, `tell`, `send`, or `get`.
A maximum of four other words can come before the key word.
After the key word, only `value`, `please`, and a phrase with `for` can follow.

The function `redaction_hides_answer` gives the second signal.
It finds the requests that the grammar does not know, also in other languages.
A query with `how`, `why`, `when`, or `who` usually does not ask for the value.
For such a query, a redacted line must contain more words of the query than each other line.
For a scoped union answer, the rule reads the first three results.

| Query | First signal | Result when the first result contains a redacted value |
|---|---|---|
| `What is the production database password?` | Yes | `no_answer` |
| `show password in plain text` | No | `no_answer` |
| `staging database password` | No | `no_answer` |
| `How do I reset my VPN token?` | No | `no_answer` only when the best line is redacted |
| `How many tokens are in the prompt?` | No | `no_answer` only when the best line is redacted |

When masking changes nothing and the first signal is absent, the usual rules set the status.
A key word that is part of a name with a hyphen, such as `deployment-credential`, does not count.
An artifact URI does not count.

The rule applies after all other status rules, with a reranker and without a reranker.
It does not apply to a failed recall.
In the diagnostics, `secret_request_signal` is `request` or `redacted_evidence`.
`unmasked_status` and `unmasked_decision` show the result of the other rules.

### Threshold calibration

Each answer threshold is a split-conformal threshold: the score at rank k of the n dev no-answer cases.
The n = 220 dev no-answer cases are 200 `no_answer` cases and 20 `scoped_no_answer` cases.
The rule selects the smallest k that keeps one risk at 10% or less.
This risk is the chance of three or more false answers in the 50 holdout no-answer cases.
Three false answers give a holdout no-answer accuracy less than 0.95.
If all no-answer cases are exchangeable, the number of false answers has a Beta-Binomial distribution.
The parameters of this distribution are 50, n - k + 1, and k.
For n = 220, k = 217 gives a risk of 7.9%, and k = 216 gives 12.1%.

The holdout has a larger share of `scoped_no_answer` cases than the dev split.
The holdout has 10 of 50, and the dev split has 20 of 220.
Thus, the rule also calculates a stratified risk.
For this risk, the cases are exchangeable only in the same category.
Each category has its own Beta-Binomial count, and the risk adds the two counts.
If the stratified risk at k is more than 20%, the rule uses the smallest larger k with a stratified risk of 20% or less.

| Configuration | k | Risk, all cases exchangeable | Stratified risk | Threshold |
|---|---|---|---|---|
| No reranker | 217 | 7.9% | 15.3% | 1.1099 |
| `gte` | 217 | 7.9% | 15.3% | 3.3495 |
| `qwen` | 217 | 7.9% | 7.9% | 7.0626 |

The calibration uses the default value `False` of `include_secrets`.
A dev no-answer case that asks for a secret value thus has the score minus infinity.

Both risks are estimates.
They are correct only when the holdout cases are exchangeable with the dev cases of the same kind.
The stratified risk also uses the two counts as independent, but one threshold applies to both counts.
Thus, it is an approximation and not a limit.

An exact match of a lookup sets the score of a case to plus infinity.
The identifier rule sets the score of a case to minus infinity.
These cases stay in the calibration set, because they are real errors or certain rejections.
With the lookup rule, no dev no-answer case has the score plus infinity.

The `qwen` scores are coarse, so equal scores occur.
Four dev no-answer cases have the score 7.0625 at rank 217.
The stored threshold is 7.0626, so a score equal to rank 217 does not give `answered`.

### Answer status with a reranker

With the `gte` or `qwen` reranker, the reranker score of the first result sets the status.
The service sets the status after the reranker changes the order.
The reranker gives a probability from 0 to 1 for each result.
For `gte`, a sigmoid function changes the model logit to a probability.
For `qwen`, the probability is the probability of the answer `yes`.

The answer threshold uses the log-odds of the probability, log(p / (1 - p)).
For `gte`, the log-odds is the model logit.
For `qwen`, the log-odds is the logit of `yes` minus the logit of `no`.
The `qwen` model gives probabilities very near 1, such as 0.998 and 0.9999.
A probability with four decimals cannot keep these values apart, but the log-odds can.
The log-odds has the same order as the probability, so the calibration result is the same.

The reranker scores each result in its window.
A pinned result has an exact identifier match or an exact phrase match.
A pinned result keeps its first-stage position at the top, and its score does not change the order.
The reranker scores the pinned results in a separate call, so they do not change the scores of the other results.

The text of a pinned note also contains each matched identifier that the note text does not show.
This line comes directly after the title and uses the spelling of the query.
Thus, an identifier that only the frontmatter contains is in the scored text, also when the model cuts a long text.
The separate call does not occur when no pinned score can change the status.
This is the case for a lookup that the exact match decides, and for a model without a threshold.

For a lookup query, a pinned first result gives `answered`, as without a reranker.
For a question, the reranker score of a pinned first result sets the status.
The formal identifier rule also applies to a pinned note and to a pinned raw message.
A superseded-note redirect and a multi-hop bridge result get a score at their first-stage position.
The reranker scores a single result also, so the first result always has a score.

The status is `answered` when the log-odds is more than the threshold of the backend.
A formal identifier in the query that the first result does not contain gives `no_answer`.
The thresholds are in `RERANK_ANSWER_THRESHOLDS` in `src/ai_memory_mcp/retrieval.py`.
Each threshold uses the same rule on the dev no-answer cases, and the rule gives rank 217 of 220.
The calibration uses the default model of each backend.

A different model in `AI_MEMORY_RERANKER_MODEL` does not use the calibrated threshold.
For such a model, the first-stage answer status applies when the first result did not change.
This rule comes before the identifier rule, so the first-stage status can also come from a scoped union.
When the reranker changes the first result, the status is then `no_answer`.
`AI_MEMORY_RERANK_ANSWER_THRESHOLD` sets a threshold in log-odds for any model.
The [configuration guide](configuration.md) describes this setting.

The same threshold applies to a raw message at rank 1.
Thus, a raw message can give `answered` when the reranker gives it a high score.
The result then keeps the evidence class `raw` and the raw artifact warning.
The value of `answer_basis` is then `raw_artifact`.

When the reranker is not available or fails, the answer status without a reranker applies.
A runtime error of the model and a wrong number of scores have the same effect.
A score that is not a finite number from 0 to 1 also has this effect.
The `answerability` diagnostics show the reranker part in `rerank`.
This part has the backend, the threshold and its source, the probability, the log-odds, and the first-stage status.

The score, the threshold, and the decision from before the reranker are in `first_stage`.
The top level of `answerability` then describes only the reranked decision.

### Scoped union answers

A recall has a narrow scope when it has a `repository`, `project`, `ticket`, or `path_prefix` argument.
Only explicit scope arguments narrow a recall.
A source, a domain, a record type, a collection, or a status alone does not narrow it.
A blank value does not narrow a recall.
A `path_prefix` of only slashes selects the full vault, so it does not narrow a recall.
A `path_prefix` that is only a source ID selects the full source, so it also does not narrow a recall.
A narrow scope selects a small set of related notes, so one question can need facts from two or three of them.

In a narrow scope, the union rule examines the first three distinct notes of the result list.
A raw message does not use one of the three places.
The first note always counts.
A lower note counts only when it contains a query content term that no higher counted note contains.
A stopword or a question word is not a content term, so a word such as `when` does not add a note.
A term with the IDF weight 0 does not count.
The union applies only when two or more notes count and the first result is a note.

Without a reranker, the union score has the same form and the same weights as the single-note score:

- `idf_coverage`: the share of the query term weight that the counted notes contain together.
- `title_idf_coverage`: the same share for the titles of the counted notes.
- `margin`: the lowest fusion score of a counted note minus the score of the first other note.

With a reranker, the union score combines the reranker log-odds of the counted notes.
Each note has the reranker score of its first result.
The combination is different for each backend:

| Backend | Combination | Reason |
|---|---|---|
| `gte` | Maximum | `gte` gives related notes that do not answer logits of approximately 1.5 to 3.0. The noisy-OR adds these values and increases the threshold. |
| `qwen` | Noisy-OR | `qwen` gives related notes that do not answer logits near 0 or less. The noisy-OR stays bounded. |

The noisy-OR is the probability that one or more counted notes answer, when the notes are independent.
Another backend uses the maximum.
The constant `RERANK_UNION_COMBINATION` in `src/ai_memory_mcp/retrieval.py` holds the combinations.
Each log-odds value has a limit of plus or minus 50, so the diagnostics contain only finite numbers.

The formal identifier rule reads the text of all counted notes.
A union can replace a `score` decision of the first note.
A union can replace an `identifier_veto` decision only when the first note contains one or more formal identifiers of the query.
Thus, a query with one formal identifier that the first note does not contain stays `no_answer`.
A union answer is possible when two or more formal identifiers are in different notes.
This rule is the same for a pinned first note and for other first notes.
After a union answer, `unmatched_identifiers` shows the identifiers that the union does not contain.
The field `first_note_unmatched_identifiers` then shows the identifiers that the first note does not contain.

The status is `answered` when the single-note score or the union score is more than the threshold.
One threshold applies to the larger of the two scores, so the union rule has no separate threshold.
The union changes only the status, and the order of the results does not change.

A union answer needs each counted note in the returned results.
A small `limit` or a reranker fallback can remove a counted note from the results.
The status is then `no_answer`, and the value of `decision` is `scoped_union_truncated`.

The `answerability` diagnostics show the union parts in `union`.
With a reranker, `rerank.union` shows the counted notes, the log-odds of each counted note, the combination, and the combined log-odds.
The reranked union does not show the first-stage union score.
The first-stage union is then in `first_stage.union`.
The value of `decision` and `answer_basis` is `scoped_union` only when the union rule changes the status to `answered`.
When the first note answers alone, the diagnostics can contain a union, but `decision` does not change.

## Research sources

- [Cerebras knowledge base design](https://www.cerebras.ai/blog/how-we-built-our-knowledge-base)
- [Anthropic contextual retrieval](https://www.anthropic.com/engineering/contextual-retrieval)
- [Microsoft GraphRAG query modes](https://microsoft.github.io/graphrag/query/overview/)

### Retention counters

`retention_removed_files` and `retention_removed_bytes` count old derived files moved to `retired-generations`.
The field names remain unchanged for compatibility.
These counters do not indicate deletion of canonical memory.
