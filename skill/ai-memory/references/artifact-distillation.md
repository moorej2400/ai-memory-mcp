# Artifact Distillation

Use this workflow for pending meeting and conversation artifacts.
SQLite is the authority for the complete source material.
Markdown is the authority for the durable summary.

## Workflow

1. List pending artifacts with `ai-memory-artifact pending`.
2. Read the current Markdown note before any write.
3. Read source context with `memory_artifact_read`.
4. Remove greetings, banter, repetition, and unrelated discussion.
5. Preserve all manual Markdown outside the managed region.
6. Replace only the content between the managed markers.
7. Add short quotations with `artifact://` evidence links.
8. Write zero, one, or several concise topic notes.
9. Run `memory_sync` after the Markdown write.
10. Verify recall for the distilled claim.
11. Mark all target notes with the current event and source digest.

Do not mark an artifact before the Markdown note and source digest pass validation.
If the source digest changes, read the new source context and update the note.

## Newer message corrections

Recall adds the `newer message` reason to a returned note when a newer returned message covers the query and is not in `supporting_artifact_uris`.
Recall keeps the result order unchanged because a newer message can mention the note and not correct it.
Recall shows `updated` on a returned note only when that note has the `newer message` reason.
When `updated` has only a date, any message on that local date counts as newer.

1. If a note has the `newer message` reason, read each returned message whose `occurred_at` is later than `updated`.
   Use `memory_artifact_read` for each message.
2. Compare the text to decide whether the message corrects the note.
3. If the message corrects the note, call `memory_remember` with `mode="supersede"` and `evidence` set to the message URI.

## Managed region

Use these markers once in each distilled note:

```markdown
%% ai-memory:distilled-begin %%

Managed summary content.

%% ai-memory:distilled-end %%
```

Do not put a marker inside managed content.
Do not change text outside the markers unless the user requests that change.

## Outcome selection

Choose `no-durable-memory` when the reviewed artifact has no future value.
This outcome is valid for a meeting or conversation.

Choose one target when one topic owns all durable content.
Choose several targets when topics need independent updates, status, or evidence.

Do not create a meeting note only because the source is a meeting.

## Meeting records

A meeting note contains a summary, decisions, actions, open questions, important context, and evidence when applicable.
The `Evidence` section contains short quotations and stable artifact links.
The note does not contain a transcript section or the complete transcript.

Use this path when the meeting itself remains a durable record:

```text
Collections/Meetings/Records/<YYYY>/<YYYY-MM-DD>-<safe-title>-<short-artifact-id>.md
```

Derive the stable suffix from the artifact ID.
Do not derive the suffix from the provider external ID.

## Conversation records

Create a conversation note only when the conversation contains durable information.
Use resolutions, decisions, reusable context, open questions, and evidence when applicable.

Use this default path:

```text
Collections/Conversations/Records/<safe-title>-<short-artifact-id>.md
```

For greetings, scheduling, acknowledgements, or banter, use `no-durable-memory`.

## Required frontmatter

Add these fields to the ordinary durable-note schema:

```yaml
artifact_kind: meeting
source_artifact: artifact://meeting/<artifact-id>
distilled_through_event: evt_<event-id>
source_digest: <sha256>
```

Use `artifact_kind: conversation` for a conversation note.
Keep artifact-store provenance in the ordinary `provenance` list.

For multiple targets, repeat `--target` with one JSON object for each note:

```text
--target '{"memory_id":"mem-example","memory_source_id":"core","memory_path":"Notes/Example.md"}'
```

The legacy `--memory-id`, `--source-id`, and `--path` options remain valid for one target.
