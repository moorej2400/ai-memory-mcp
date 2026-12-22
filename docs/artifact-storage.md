# Artifact Storage

## Authority

SQLite is the authority for raw external artifacts.
Markdown is the authority for distilled durable knowledge.

The two stores contain related information, but they do not have the same role.
The system can rebuild artifact search data from the canonical artifact database.
The system can rebuild memory search data from canonical Markdown.

## Storage location

The default internal data root is `AI_MEMORY_WORK_DIR/.ai-memory/`.
The raw database is `.ai-memory/raw/artifacts.sqlite3`.
The object store is `.ai-memory/raw/objects/`.
Backups, migration data, provider state, indexes, and logs use adjacent directories.

The hidden directory keeps implementation data outside the visible Markdown structure.
The active SQLite database must use a filesystem that supports the SQLite locking contract.

## Raw artifacts

The canonical artifact database stores conversations, messages, meetings, recordings, transcripts, transcript cues, attachments, revisions, and tombstones.

Each message and transcript cue is one record.
The database does not store a complete conversation as one array.

## Distilled Markdown

A meeting note contains a summary, decisions, actions, open questions, and short evidence quotations.
A conversation note contains durable resolutions, decisions, and reusable context.

A distilled note links each important claim to an `artifact://` citation.
`artifact://<entity>/<artifact-id>` is the stable raw citation format.
A distilled note does not contain a complete transcript or chat log.

Each managed note contains one distillation region.
The agent replaces only text between the managed begin and end markers.
Manual notes stay outside this region.

AI Memory stores the latest reviewed event and source digest in SQLite.
Completion fails when the source changes during distillation.
Meeting completion also requires a valid Markdown summary and artifact-linked evidence.

Messages whose parent conversation has not arrived yet stay searchable in raw search and recall.
Pending distillation lists do not include an empty placeholder parent.
When the real parent conversation arrives later, distillation lists offer that conversation normally.

## Provider boundary

The provider adapter owns authentication, paging, remote cursors, and complete-snapshot claims.
AI Memory owns validation, canonical storage, revisions, receipts, search, and citations.
Artifact import stores text, titles, and metadata as received.
Default `memory_recall` and `memory_artifact_read` mask secret-like values unless the caller sets `include_secrets=True`.

## Retrieval

`memory_recall` searches distilled Markdown and raw artifact text.
Distilled evidence can answer a general question.
Recall returns ranked raw evidence without an exact-match requirement.
Read the cited raw record before you use its content as a fact.

Use `memory_artifact_read` to read ordered source context around an artifact citation.

## Attachment files

Attachment files stay in content-addressed object storage.
SQLite stores each object hash, media type, size, and relative object path.

Each object uses the path `sha256/<digest-prefix>/<digest>`.
The intake process verifies the complete SHA-256 digest before publication.
The intake process copies the file and does not change the provider source file.
SQLite never stores the local provider source path.

A redaction removes unshared object bytes from active content-addressed storage.
The system moves those bytes to a private quarantine because automatic file deletion is not permitted.
The system preserves an object while another active artifact still references it.
Later events for a redacted artifact do not read or copy provider handoff files.

## Recovery

Create a consistent SQLite backup before each schema migration.
Keep the migration source unchanged until count and digest checks pass.

Schema version 6 adds a derived source-order table.
Intake updates its ordered keys in the same transaction as the raw records.
Context reads and incremental index updates use these keys for untimed messages and transcript cues.
Covering indexes reduce the data that unscoped identity lookup must read.
Migration builds the table from existing source records.
The migration backup preserves the previous database.
