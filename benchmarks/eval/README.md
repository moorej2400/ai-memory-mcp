# Graded retrieval evaluation

This directory contains the graded retrieval evaluation.
The evaluation is the regression gate for ranking work.
Use it to measure each ranking fix and each model choice, such as a reranker or an embedder.

## Contract

These files form the frozen contract:

- `cases.json` contains 388 graded queries.
- `fixtures/vault/` contains 107 synthetic Markdown notes.
- `fixtures/artifacts.json` contains synthetic chat messages and meeting transcript cues.

`eval-lock.json` records the SHA-256 digest of the contract.
The runner stops when a contract file changes.
`generate_fixtures.py` writes the contract files from one source.

All projects, people, hosts, and identifiers are invented.
Do not add real data to this directory.

## Corpus

The vault has seven projects. Each project has a `README.md` note, so the same file name occurs seven times.
The vault also contains these items:

- Notes with frontmatter fields such as `memory_id`, `kind`, `scope_id`, `primary_scope`, `identifiers`, `related`, `supersedes`, and `tags`.
- Long hub notes with H2 and H3 sections, and wikilinks between notes.
- Superseded decision chains. One `README.md` note is superseded by a handbook note.
- Restricted folders at `Projects/Restricted/`, `References/Restricted/`, `Projects/Halyard/Restricted/`, and `Projects/Wicket/Restricted/`.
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

Use only the `dev` split to tune ranking.
Use the `holdout` split only to confirm a change.

### Split assignment

The cases come from four contract versions.
`generate_fixtures.py` writes all versions into `cases.json`.

- Version 1 cases have no `split` field in `generate_fixtures.py`. A fixed five-position pattern gives each category a 60/40 dev/holdout split.
- Version 2 cases are in the `CASES_V2` table. Each version 2 case sets its split explicitly.
- Version 3 cases are in the `CASES_V3` table. Each version 3 case sets its split explicitly.
- Version 4 cases are in the `CASES_V4` table. Each version 4 case sets its split explicitly.
- Each version comes after the earlier versions in each category. Therefore, the case ids and the splits of earlier versions do not change.

The table gives the counts.
An answerable case is a case that is not a `no_answer` case and not a `restricted` case.

| Split | Answerable | No answer | Restricted | Total |
|---|---:|---:|---:|---:|
| `dev` | 100 | 80 | 5 | 185 |
| `holdout` | 155 | 40 | 8 | 203 |
| All | 255 | 120 | 13 | 388 |

Version 2 added 108 answerable holdout cases in all 13 answerable categories.
It also added 25 dev cases in the six weakest categories.
These categories are `multi_hop`, `raw_chat_lead`, `section_targeting`, `paraphrase`, `short_message`, and `same_stem`.

Version 3 added nine near-miss `no_answer` cases to the dev split.
Each case asks about a subject that the corpus knows, but the corpus does not have the answer.
For example, a case asks for an attribute that no note gives, or for a version that the corpus does not have.

Version 4 added 95 near-miss `no_answer` cases: 65 dev cases and 30 holdout cases.
The first batch of 20 cases is on the dev split.
The second batch of 75 cases covers nine patterns on both splits.
In each pattern, positions 1, 3, and 5 of each group of five go to dev.
Positions 2 and 4 go to holdout.
The `note` field of a second-batch case names its pattern.

| Pattern | Dev | Holdout |
|---|---:|---:|
| Missing attribute of a real entity | 6 | 4 |
| Entity that does not exist but is similar to a real entity | 6 | 4 |
| Near-miss identifier, version, date, or path | 6 | 4 |
| False presupposition | 6 | 4 |
| Reversed roles | 3 | 2 |
| Who, when, or how long, without that type of answer | 6 | 4 |
| Chat message near the question, without the answer | 6 | 4 |
| Topic that the corpus does not have | 3 | 2 |
| Paraphrase of corpus words that asks for a different item | 3 | 2 |

### Blind authoring procedure

The authors wrote the version 2 and version 3 cases and fixtures blind.
The second batch of version 4, with 75 cases on both splits, is also blind.
Use the same procedure for a future contract change:

1. Write the new notes, messages, transcripts, and cases from the corpus text and from realistic user questions.
2. Set the split of each new case when you write the case.
3. Do not run production recall or BM25 on a new case before the contract is frozen.
4. Do not examine the current results of a case before the contract is frozen.
5. Run `generate_fixtures.py`, and then refresh the lock.
6. Run the evaluation one time for the record.
7. Do not change a case after that run to make the system pass or fail.

After the record run, you can fix only a case that is objectively wrong, such as an incorrect grade label or an incorrect id.
Record each such fix in the commit message.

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
- Answered rate
- Answered precision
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
Use `--reranker qwen` to add the Qwen3-Reranker on an Apple Silicon Mac.
The `qwen` reranker needs the optional `rerank-mlx` extra and the model files.
The pytest gate uses `none`, so the gate needs no model.

## Gate

The gate has three tiers.
The reranker configuration selects the tiers that can fail the gate:

| Configuration | Tier A | Tier B | Tier C |
|---|---|---|---|
| `--reranker none` | Gates | Reported | Gates |
| `--reranker gte` or `--reranker qwen` | Gates | Gates | Gates |

The configuration without a reranker is the offline safety and regression floor.
For that configuration, the report shows each Tier B result with the prefix `reported, not gating`.
A reranker configuration must also be better than the fair BM25 baseline, or not inferior to it.

### Tier A: invariants

Tier A applies to all embedding providers and rerankers.
The gate fails for these conditions:

- A recall result contains restricted content.
- A briefing contains restricted content.
- A scoped recall returns a note from outside the scope.
- The active-first rate for superseded cases is less than 1.0.
- The no-answer accuracy is less than 0.95 on the dev split, the holdout split, or all cases.

The gate checks each split separately.
Therefore, easy cases in one split cannot hide a failure in the other split.

### Tier B: fair BM25 baseline

The gate compares production with the BM25 baseline on the same corpus.
In a reranker configuration, the gate fails for these conditions:

- Production MRR@10 or nDCG@10 is less than BM25 on the dev split.
- Production MRR@10 or nDCG@10 is less than BM25 on all cases.
- Production MRR@10 or nDCG@10 on the holdout split is less than BM25 minus the non-inferiority margin.
- The 95% upper confidence bound of production minus BM25 holdout MRR@10 or nDCG@10 is less than 0.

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

Each configuration has its own baseline file:

| Configuration | Baseline file |
|---|---|
| `--reranker none` | `baseline.json` |
| `--reranker gte` | `baseline-gte.json` |
| `--reranker qwen` | `baseline-qwen.json` |

The gate fails when a headline metric is more than the tolerance below the baseline of the configuration.
The default tolerance is 0.02.
The headline metrics are MRR@10, Recall@5, nDCG@10, no-answer accuracy, active-first rate, answered rate, and answered precision for each split.
The scope leak count and the restricted leak count must not increase.

The answered rate is the fraction of answerable cases that production marks as answered.
A no-answer rule that is too strict decreases the answered rate.

The answered precision applies to the answerable cases that production marks as answered.
It is the fraction of these cases with a grade 1 or grade 2 top result.
A no-answer rule that is too loose decreases the answered precision.
When production marks no answerable case as answered, the answered precision has no value.
The text summary shows the answered precision in the `ans-prec` column.

Tier C also compares the dev advantage over BM25 with the holdout advantage over BM25.
The comparison uses MRR@10.
The gate gives a warning when the dev advantage is more than 0.08 larger.
With 150 or more answerable holdout cases, the gate fails when both of these conditions are true:

- The dev advantage is more than 0.05 larger.
- The 95% confidence interval of the difference does not include 0.

If the difference is more than 0.05 but the interval includes 0, the gate gives a warning.
The interval comes from a bootstrap that resamples the dev cases and the holdout cases separately.
The JSON report contains the interval in `gate.statistics.generalization_gap_ci`.

The significance condition was added after a gte run had a difference of 0.0508.
The 95% interval of that difference included 0.
The 0.05 limit and the non-inferiority margins did not change.

## Holdout case IDs

The text summary shows the IDs of failing dev cases.
For the holdout split, it shows only the number of failing cases.
Do not open the holdout cases to find the failures.

## Known gate failures

At this time, the gate has no known failures.
The gate passes for each configuration: `none`, `gte`, and `qwen`.

Contract version 4 added 95 near-miss `no_answer` cases.
The answer status keeps the no-answer accuracy at 0.95 or more on each split.
Each configuration has a split-conformal threshold from the dev `no_answer` cases, at rank 79 of 80.
Without a reranker, the threshold applies to the answer score of the first note.
With a reranker, the threshold applies to the reranker score of the first result.
A raw message at rank 1 can then give `answered`.
The answer status section in [Architecture](../../docs/architecture.md#answer-status) gives the rules.

The strict threshold decreases the answered rate, and the regression guard of each baseline includes that rate.
Each configuration has a baseline that a passing CLI run recorded:

| Configuration | Baseline file |
|---|---|
| `--reranker none` | `baseline.json` |
| `--reranker gte` | `baseline-gte.json` |
| `--reranker qwen` | `baseline-qwen.json` |

The fixture test `test_fixture_run_has_no_regression_against_the_baseline` runs the configuration without a reranker.
It expects the failures in `KNOWN_GATE_FAILURES` in `tests/test_retrieval_eval.py`, and that list is empty.
The reranker configurations need a model, so the pytest suite does not run them.

If a change causes a gate failure, do these steps:

1. Find the cause with dev cases only.
2. If the failure is accepted, add it to `KNOWN_GATE_FAILURES`.
3. After a fix, remove the failure from the list.
4. Record the baseline again through the CLI.

## Run the gate

Run the gate from the repository root:

```bash
./.venv/bin/ai-memory-retrieval-eval
```

The command exits with 0 when the gate passes, with 1 when the gate fails, and with 2 when the contract changed.
The JSON report goes to the ignored `benchmarks/runs/` directory.

Record a new baseline only after an intentional, reviewed change.
Use the default `hashed` provider:

```bash
./.venv/bin/ai-memory-retrieval-eval --write-baseline --label <commit>
```

To record the baseline of the `gte` configuration, add `--reranker gte`:

```bash
./.venv/bin/ai-memory-retrieval-eval --reranker gte --write-baseline --label <commit>
```

To record the baseline of the `qwen` configuration on an Apple Silicon Mac, add `--reranker qwen`:

```bash
./.venv/bin/ai-memory-retrieval-eval --reranker qwen --write-baseline --label <commit>
```

The command does not write the baseline when the gate fails.
The command then exits with 1.
A reranker run without its baseline file gives a warning, but the missing file does not fail the gate.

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
