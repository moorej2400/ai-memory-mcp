# Hard Retrieval Evaluation Suite

This directory holds the hard, less-lexical retrieval evaluation suite for AI Memory.
The suite tests semantic retrieval, distractor resistance, temporal updates, mixed statuses, cross-source synthesis, and entity-free questions.
All names, projects, people, domains, and identifiers in this suite are synthetic.

## Purpose

The primary `benchmarks/eval/` suite covers exact identifiers, paths, and mixed lexical recall.
This suite focuses on queries where keyword matching fails or misleads retrieval.
Each answerable case carries an explicit `group` label for clustered bootstrap statistics.
Every case in this public suite belongs to the `dev` split.

## Suite composition

The generator produces 178 total cases across 60 distinct project-window groups.
The suite contains 158 answerable cases and 20 no-answer cases.
The synthetic corpus contains 287 visible Markdown notes, 2 hidden Markdown notes in `fixtures/sources/private/`, and 82 text chat artifacts.
The two hidden Markdown notes carry canary markers and test `AI_MEMORY_HIDDEN_PATHS` isolation in recall.
The hidden-path check does not check briefings.
Briefings read only the writable vault, and `AI_MEMORY_HIDDEN_PATHS` applies only to read-only sources.

The 158 answerable cases divide evenly across six categories:

- `paraphrase_zero_overlap` (27 cases): Queries use natural paraphrases with zero shared stemmed content words against the target document.
- `near_miss_distractors` (26 cases): Each target competes against a sibling entity with the same attribute and the same entity with another attribute.
- `temporal_evolution` (26 cases): Each subject evolves from a superseded note to an active replacement note and then to a newer chat message.
- `mixed_status_dates` (26 cases): Active, `needs-review`, and archived notes span 2025-01 through 2026-11 and test supersession links, overdue reviews, and multi-record archive queries.
- `cross_source_note_and_chat` (26 cases): Complete answers require both one Markdown note and one chat message as grade-2 targets.
- `unidentified_entity` (27 cases): Queries omit project codes and unique identifiers and share zero stemmed content words with the target document.

## Structural rules

Every grade-2 target specifies `expected_text` for deterministic span verification.
Grading checks the target note ID (and heading or artifact ID) in addition to `expected_text`.
A short expected string in a different document does not earn credit.
Superseded notes mark old values structurally with `status: superseded`, `superseded_by`, and `supersedes` metadata.
Notes and chat messages do not rely on English obsolescence phrases to mark old values.
Long program handbooks (500+ words with tables and multi-quarter timelines) give the corpus realistic document length.

## Regenerate fixtures and lint

Run the generator only when you update the suite contract on purpose.

1. Run the generator and built-in linter:

   ```sh
   PYTHONPATH=src python benchmarks/eval-hard/generate_fixtures.py
   ```

   The command writes `fixtures/vault/`, `fixtures/artifacts.json`, and `cases.json`.
   The command removes stale Markdown files inside `fixtures/vault/`.
   The command exits with a non-zero status if any lint check fails.

2. Verify the lint report in stdout.
   Confirm that `ok` is `true` and that `paraphrase_zero_overlap` and `unidentified_entity` report `zero_overlap_share` equal to `1.0`.

3. Refresh `eval-lock.json` after an intentional contract update:

   ```sh
   PYTHONPATH=src python -m ai_memory_mcp.retrieval_eval --suite hard --refresh-lock
   ```

## Linter checks

The `lint_suite` function in `generate_fixtures.py` checks these invariants:

- All cases belong to the `dev` split.
- At least 150 answerable cases exist across at least 50 distinct groups.
- Every grade-2 target exists in `fixtures/` and contains its `expected_text`.
- Every `paraphrase_zero_overlap` and `unidentified_entity` case has zero stemmed content-word overlap with its target document using `FTS_STOPWORDS` only.
- No `unidentified_entity` query names a project slug or project title.
- Every `temporal_evolution` chain links `status: superseded`, `superseded_by`, and `supersedes` correctly.
- Every `cross_source_note_and_chat` case includes both a Markdown target and an artifact target at grade 2.
- No fixture uses banned English obsolescence phrases to mark old values.
