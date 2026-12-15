---
name: ai-memory
description: Use proactively when prior knowledge can improve the current task or when new knowledge will help future sessions. Search, verify, save, and refine durable memory automatically through the AI Memory MCP tools.
---

# AI Memory

Markdown in `AI_MEMORY_WORK_DIR` is the write authority for durable memory.
Additional configured vaults are read-only retrieval sources.
Raw chat and meeting records live in the local artifact SQLite database.

Read [architecture.md](../../docs/architecture.md) before you change the retrieval engine, index, or refresh pipeline.
Read [storage-and-schemas.md](references/storage-and-schemas.md) before you create a typed collection or custom schema record.
Read [artifact-distillation.md](references/artifact-distillation.md) before you distill a pending meeting or conversation.

## Startup Context and Recall

1. At the start of a substantive task, call `memory_briefing` for global or scoped context.
2. When prior knowledge can help, call `memory_recall` without a filter.
3. Add a filter only when the first result set is too wide.
   - A `repository` or `project` filter finds only the notes that declare that value.
   - A note filter searches only notes. A raw artifact filter searches only raw artifacts. Do not combine the two kinds.
4. Check `execution` before you interpret `result_kind` in response version 2.
5. Read the evidence before you read `status`.
   - `answered` means that the first result probably answers the query.
   - `no_answer` with evidence means that the server cannot confirm the answer. The answer can still be there.
   - Only an empty result from a complete recall means that nothing was found within the filters.
6. Before you act on a ranked lead, call `memory_read` to inspect the full Markdown note or slice.
   - `memory_read` returns unmasked text. Do not copy a secret value into a reply.
7. Set `include_secrets` only when the user asks for the value of a secret.
8. When a result cites an `artifact://` URI, call `memory_artifact_read` to read ordered raw context.
9. If the MCP server is unavailable, search canonical Markdown directly.
10. State that fallback in the reply.

## Verification and Feedback

Retrieved memory is a lead until external ground truth confirms it.

- If external ground truth confirms a claim, call `memory_feedback` with `signal="validated"` and `evidence_uri`.
- If external ground truth disproves a claim, call `memory_feedback` with `signal="contradicted"` and `evidence_uri`.
- After you record a contradiction, update the canonical Markdown note.
- If a newer note replaces a claim, call `memory_feedback` with `signal="superseded"`, `superseded_by`, and `evidence_uri`.
- If a note helped complete a task without new proof, call `memory_feedback` with `signal="used"`.
- Never cite another memory note as proof for `validated`, `contradicted`, or `superseded`.

## Salience and Future-Session Prediction

Save information automatically when it will change a future session outcome.
Do not wait for an explicit save request when the write target is safe.
Do not save temporary chatter, trivial status updates, or facts that live reliably in version control.

Write each durable claim for the future agent that will search for it:

- Name each system, tool, repository, and product with its exact real name and common aliases.
- Include exact commands, flags, hostnames, ports, error strings, and ticket identifiers verbatim.
- Start with a concise standalone statement so a reader gets the core fact immediately.
- Keep notes concise and self-sufficient without source-conversation narrative.

## Capture and Update Workflow

1. Call `memory_recall` before you write so you update an existing note instead of creating a duplicate.
2. For a single durable fact, decision, preference, or procedure, call `memory_remember`.
   - Without `mode`, kinds `state`, `preference`, and `procedure` replace the matching section. Other kinds append a new section.
   - Set `mode="append"` to add a claim and keep all existing claims.
   - For `mode="replace"`, send the current `slice_sha256` as `expected_sha256`. Get it from `memory_read`.
   - If the result has `applied: false`, read `current_slice_content`. Then call again with `current_slice_sha256`.
   - Read the result field `mode` to learn which mode the server applied.
3. For a full schema-version-2 note or typed collection record, call `memory_upsert` with `expected_sha256` on updates.
4. If new verified truth replaces an older claim, call `memory_remember` with `mode="supersede"` or `supersedes_slice_id`. Do not delete the old claim.
5. If authoritative sources conflict, preserve both claims and mark them `needs-review`.
6. After a `memory_upsert` batch, call `memory_sync`.
7. If index completion matters, check `memory_status`.
8. Never write to a retrieval-only source vault or delete a canonical Markdown file.

## Reporting

Report canonical writes and derived index synchronization as separate outcomes.
If indexing fails or remains queued, report `saved, not indexed` and keep canonical Markdown unchanged.
If a task produces no durable knowledge, create no memory and add no memory noise to the reply.
