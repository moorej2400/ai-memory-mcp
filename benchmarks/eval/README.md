# Graded retrieval evaluation

This directory contains the graded retrieval evaluation.
The evaluation is the regression gate for ranking work.
Use it to measure each ranking fix and each model choice, such as a reranker or an embedder.

## Contract

These files form the frozen contract:

- `cases.json` contains 140 graded queries.
- `fixtures/vault/` contains 89 synthetic Markdown notes.
- `fixtures/artifacts.json` contains synthetic chat messages and meeting transcript cues.

`eval-lock.json` records the SHA-256 digest of the contract.
The runner stops when a contract file changes.
`generate_fixtures.py` writes the contract files from one source.

All projects, people, hosts, and identifiers are invented.
Do not add real data to this directory.

## Corpus

The vault has six projects. Each project has a `README.md` note, so the same file name occurs six times.
The vault also contains these items:

- Notes with frontmatter fields such as `memory_id`, `kind`, `scope_id`, `primary_scope`, `identifiers`, `related`, `supersedes`, and `tags`.
- Long hub notes with H2 and H3 sections, and wikilinks between notes.
- Superseded decision chains. One `README.md` note is superseded by a handbook note.
- Restricted folders at `Projects/Restricted/`, `References/Restricted/`, and `Projects/Halyard/Restricted/`.
- Weekly status notes and empty meeting notes as realistic distractors.

The raw artifacts include short messages with a port, a URL, or an error code.
They also include bot messages with an exact identifier, and chit-chat such as "ok" and "thanks".

## Cases

Each case has a category, a fixed split, and graded targets.
Grade 2 is the answer. Grade 1 is useful related evidence.
A grade 2 target can name a section heading.
A result from the correct note but the wrong section then counts as grade 1.

The categories are:

| Category | Purpose |
| --- | --- |
| `exact_identifier` | Ticket identifiers in the note body |
| `frontmatter_identifier` | Identifiers that occur only in frontmatter |
| `error_string` | Error codes and alert names |
| `path` | Repository paths |
| `paraphrase` | Questions with little word overlap |
| `multi_hop` | Answers that need a linked note |
| `superseded` | The active note must rank above the superseded note |
| `scope_isolation` | Scoped recall must not return other projects |
| `same_stem` | The correct `README.md` among six notes with the same name |
| `section_targeting` | The correct section of a long hub note |
| `raw_chat_lead` | Answers that occur only in raw chat or transcripts |
| `short_message` | Short messages that contain a fact |
| `bot_exact_id` | Bot messages that contain an exact identifier |
| `no_answer` | Questions that the corpus cannot answer |
| `restricted` | Questions about restricted notes |

About 60 percent of each category is in the `dev` split.
The remaining cases are in the `holdout` split.
Use only the `dev` split to tune ranking.
Use the `holdout` split only to confirm a change.

## Metrics

The runner measures the production `memory_recall` pipeline.
It also measures a plain BM25 baseline over the same Markdown chunks and raw message texts.
The BM25 baseline indexes the frontmatter identifiers of each chunk, as the production index does.
The BM25 baseline applies the same scope filter as production recall before it ranks.

Each slice of a note is a separate result.
A preface or a wrong section of the target note gets grade 1.
That result does not hide the target section at a lower rank.
The report gives these metrics for each split and each category:

- MRR@10 of the first grade 2 result
- Recall@5 of grade 2 targets
- Graded nDCG@10
- No-answer accuracy
- Restricted leak count, for recall results and briefing output
- Scope leak count
- Latency p50 and p95

The default embedding provider is `hashed`, which gives the same result on each run.
The runner also uses a fixed ranking clock, so freshness scores do not change over time.
When the `model2vec` model is in the local cache, the report also shows a `model2vec` run.
The gate does not use the `model2vec` run.
Use `--skip-model2vec` to skip that run.

Use `--reranker gte` to add the second-stage cross-encoder reranker.
The default value `none` keeps the first-stage order.
The `gte` reranker needs the optional `rerank` extra and the model files.
The pytest gate uses `none`, so the gate needs no model.

## Gate

The gate has three tiers.
A failure in any tier fails the gate.

### Tier A: invariants

Tier A applies to all embedding providers and rerankers.
The gate fails for these conditions:

- A recall result contains restricted content.
- A briefing contains restricted content.
- A scoped recall returns a note from outside the scope.
- The active-first rate for superseded cases is less than 1.0.
- The no-answer accuracy is less than 0.95.

### Tier B: fair BM25 baseline

The gate compares production with the BM25 baseline on the same corpus.
The gate fails for these conditions:

- Production MRR@10 or nDCG@10 is less than BM25 on the dev split.
- Production MRR@10 or nDCG@10 is less than BM25 on all cases.
- Production MRR@10 or nDCG@10 on the holdout split is less than BM25 minus the non-inferiority margin.
- The 95% upper confidence bound of production minus BM25 holdout MRR@10 is less than 0.

The holdout margin depends on the number of answerable holdout cases.
The schedule is frozen:

| Answerable holdout cases | MRR@10 margin | nDCG@10 margin |
|---|---:|---:|
| Fewer than 100 | 0.030 | 0.0225 |
| 100 or more | 0.015 | 0.01125 |
| 150 or more | 0.010 | 0.0075 |
| 250 or more | 0.000 | 0.000 |

The nDCG@10 margin is 0.75 times the MRR@10 margin.

The confidence interval comes from a paired bootstrap over answerable cases.
The bootstrap uses 10000 resamples and `random.Random(42)` for each split.
The interval is the 2.5 and 97.5 percentile of the mean difference.
The JSON report contains the intervals in `statistics.bootstrap`.
The text summary shows the intervals for MRR@10, Recall@5, and nDCG@10.

### Tier C: regression guard

The gate fails when a headline metric is more than the tolerance below `baseline.json`.
The default tolerance is 0.02.
The headline metrics are MRR@10, Recall@5, nDCG@10, no-answer accuracy, and active-first rate for each split.
The scope leak count and the restricted leak count must not increase.

Tier C also compares the dev advantage over BM25 with the holdout advantage over BM25.
The comparison uses MRR@10.
The gate gives a warning when the dev advantage is more than 0.08 larger.
With 150 or more answerable holdout cases, the gate fails when the dev advantage is more than 0.05 larger.

## Run the gate

Run the gate from the repository root:

```bash
./.venv/bin/ai-memory-retrieval-eval
```

The command exits with 0 when the gate passes, with 1 when the gate fails, and with 2 when the contract changed.
The JSON report goes to the ignored `benchmarks/runs/` directory.

Record a new baseline only after an intentional, reviewed change.
Use the default `hashed` provider and the default reranker `none`:

```bash
./.venv/bin/ai-memory-retrieval-eval --write-baseline --label <commit>
```

The command does not write the baseline when the gate fails.
The command then exits with 1.

Refresh the lock only after an intentional contract change:

```bash
PYTHONPATH=src ./.venv/bin/python benchmarks/eval/generate_fixtures.py
./.venv/bin/ai-memory-retrieval-eval --refresh-lock
```

## Private corpus mode

You can run the same metrics on a private local corpus.
Write a private cases file in the same format.
Keep the private cases file outside the repository.
Then run this command:

```bash
./.venv/bin/ai-memory-retrieval-eval --cases <cases.json> --vault <vault> --artifact-db <artifacts.sqlite3>
```

The runner copies the vault and the artifact database to a temporary directory.
It does not write to the source files.
The report goes only to `benchmarks/runs/`.
Do not commit private reports, cases, or data.
