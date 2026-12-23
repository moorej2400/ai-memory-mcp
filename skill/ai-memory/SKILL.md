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
   - Default recall includes `active` and `needs-review` notes. A `needs-review` result carries the `needs review` reason so conflicting claims stay visible.
3. Add a filter only when the first result set is too wide.
   - A `repository` or `project` filter finds only the notes that declare that value.
   - A note filter searches only notes. A raw artifact filter searches only raw artifacts. Do not combine the two kinds.
   - For a question about what changed, set `date_from` and `date_to`, such as `2026-01-31`. Both local days are included.
   - A period selects the notes and the chats that changed. You can combine it with one kind of filter.
   - With a period and a note filter, recall does not search chats. Repeat the call without the note filter to search them.
   - Read the warning about the period. It tells how many sections changed, what recall did not search, and which current notes replace old ones.
   - In a period, `date_scope: note` means that the note changed, but possibly not this section. Use `memory_read` with `history=true` to compare versions.
4. Check `execution` first. A `failed` or `partial` recall does not show that a memory is absent.
5. Read the evidence. Results are evidence, not verified answers.
   - Verify each requested fact against the cited text. If the evidence does not state it, say so.
   - An exact match identifies a record, not an answer.
   - `continuation: true` means that the source has more text. Read it before you say that a fact is missing.
   - Recall shows `updated` on a returned note when a valid date is available. `date_scope: note` means that the date belongs to the full note and not to the section.
   - If a note has the `newer message` reason, read each returned message whose `occurred_at` is later than `updated`.
   - When `updated` has only a date, any message on that local date counts as newer. Compare the text to decide whether the message corrects the note.
   - Recall does not reorder results for recency alone because a newer message can mention the note and not correct it.
   - If the message corrects the note, call `memory_remember` with `mode="supersede"` and `evidence` set to the message URI.
   - Only an empty result from a complete recall means that nothing was found within the filters.
6. Before you act on a ranked lead, read its full source. The `evidence_class` field selects the tool:
   - For `distilled` evidence, call `memory_read` to read the Markdown note or slice.
   - For `raw` or `burst` evidence, call `memory_artifact_read` with the `artifact_uri` of that evidence.
   - `memory_read` returns unmasked text. Do not copy a secret value into a reply.
   - To inspect earlier versions of a note, call `memory_read` with `history=true`, then `version="<id>"`.
   - To undo a wrong note or section edit, call `memory_restore` with `version` and the current `expected_sha256`.
7. Set `include_secrets` only when the user asks for the value of a secret.
8. To inspect the sources of a note, call `memory_artifact_read` with a URI from `supporting_artifact_uris`.
9. If the MCP server is unavailable, search canonical Markdown directly.
10. State that fallback in the reply.

## Verification and Feedback

Retrieved memory is a lead until external ground truth confirms it.

- If external ground truth confirms a claim, call `memory_feedback` with `signal="validated"` and `evidence_uri`.
- If external ground truth disproves a claim, call `memory_feedback` with `signal="contradicted"` and `evidence_uri`.
- When you have the `slice_sha256` or `doc_sha256` of the text that you read, pass it as `content_sha256` to `memory_feedback`. With a `slice_sha256`, also send the `slice_id`.
- After you record a contradiction, update the canonical Markdown note.
- To supersede an older claim, update the canonical Markdown frontmatter or call `memory_remember` with `mode="supersede"`.
- If a note helped complete a task without new proof, call `memory_feedback` with `signal="used"`.
- Never cite another memory note as proof for `validated` or `contradicted`.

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
   - If the result has `applied: false`, read `current_slice_content` first. Decide whether to keep that text or write with `current_slice_sha256`.
   - Read the result field `mode` to learn which mode the server applied.
3. For a full schema-version-2 note or typed collection record, call `memory_upsert` with `expected_sha256` on updates.
   - Put a new note in `Notes/`. Use `Collections/<name>/Records/` only when typed fields or a Base view add value.
   - Do not create another top-level folder. Leave an existing note in its folder.
   - If the server refuses a stale digest, read the note with `memory_read` first. Then decide whether to write.
   - To restore an earlier note or section, call `memory_restore` with `version` and the current `expected_sha256`.
4. If new verified truth replaces an older claim, call `memory_remember` with `mode="supersede"` or `supersedes_slice_id`. Do not delete the old claim.
5. If authoritative sources conflict, preserve both claims and mark the note `needs-review`. Default `memory_recall` still shows `needs-review` notes with the `needs review` reason.
6. After a `memory_upsert` batch, call `memory_sync`.
7. If index completion matters, check `memory_status`.
8. Never write to a retrieval-only source vault or delete a canonical Markdown file.

## Reporting

Report canonical writes and derived index synchronization as separate outcomes.
If indexing fails or remains queued, report `saved, not indexed` and keep canonical Markdown unchanged.
If a task produces no durable knowledge, create no memory and add no memory noise to the reply.
