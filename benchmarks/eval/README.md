# Graded retrieval evaluation

This directory contains the graded retrieval evaluation.
The evaluation is the regression gate for ranking work.
Use it to measure each ranking fix and each model choice, such as a reranker or an embedder.

## Contract

These files form the frozen contract:

- `cases.json` contains 568 graded queries.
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
| `scoped_multi_note` | Scoped questions whose answer needs two or three notes of the scope |
| `scoped_no_answer` | Scoped questions that the notes of the scope cannot answer together |

Use only the `dev` split to tune ranking.
Use the `holdout` split only to confirm a change.

### Split assignment

The cases come from five contract versions.
`generate_fixtures.py` writes all versions into `cases.json`.

- Version 1 cases have no `split` field in `generate_fixtures.py`. A fixed five-position pattern gives each category a 60/40 dev/holdout split.
- Version 2 cases are in the `CASES_V2` table. Each version 2 case sets its split explicitly.
- Version 3 cases are in the `CASES_V3` table. Each version 3 case sets its split explicitly.
- Version 4 cases are in the `CASES_V4` table. Each version 4 case sets its split explicitly.
- Version 5 cases are in the `CASES_V5` table. Each version 5 case sets its split explicitly.
- Each version comes after the earlier versions in each category. Therefore, the case ids and the splits of earlier versions do not change.

The table gives the counts.
An answerable case is a case that is not a no-answer case and not a `restricted` case.
The no-answer cases are the `no_answer` cases and the `scoped_no_answer` cases.

| Split | Answerable | No answer | Restricted | Total |
|---|---:|---:|---:|---:|
| `dev` | 120 | 220 | 5 | 345 |
| `holdout` | 165 | 50 | 8 | 223 |
| All | 285 | 270 | 13 | 568 |

The answerable column includes the `scoped_multi_note` cases.
The no-answer column includes the `scoped_no_answer` cases.
The `no_answer` category alone has 200 dev cases and 40 holdout cases.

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

Version 5 has two parts.
The authors wrote all version 5 cases in one batch, before a run of version 5.
Version 5 did not change the vault or the raw artifacts.

The first part adds 120 near-miss `no_answer` cases to the dev split only.
The holdout `no_answer` set stays at 40 cases, so holdout results stay comparable with version 4.
The cases use the nine patterns of version 4.
The `note` field of each case names its pattern.

| Pattern | Dev |
|---|---:|
| Missing attribute of a real entity | 16 |
| Entity that does not exist but is similar to a real entity | 16 |
| Near-miss identifier, version, date, or path | 16 |
| False presupposition | 16 |
| Reversed roles | 8 |
| Who, when, or how long, without that type of answer | 16 |
| Chat message near the question, without the answer | 16 |
| Topic that the corpus does not have | 8 |
| Paraphrase of corpus words that asks for a different item | 8 |

The second part adds 60 narrow-scope cases in two new categories.
Each case has a `scope`: one project, or one folder through `path_prefix`.
A scoped recall searches only the Markdown notes of the scope, and not the raw artifacts.

- In a `scoped_multi_note` case, two or three notes of the scope each hold a different part of the answer. Each of these notes is a grade 2 target.
- In a `scoped_no_answer` case, the notes of the scope together do not answer the question.
- Most scoped cases also have `forbidden` notes outside the scope. These notes count as scope leaks.

The authors set the split rule before they wrote the cases.
In each pattern, positions 1 and 2 of each group of three go to dev.
Position 3 goes to holdout.
The `note` field of each case names its pattern.

| Category | Pattern | Dev | Holdout |
|---|---|---:|---:|
| `scoped_multi_note` | A procedure, and a setting from another note | 4 | 2 |
| `scoped_multi_note` | An error or incident, and the rule that it relates to | 4 | 2 |
| `scoped_multi_note` | Owner or team facts from two notes of one folder | 4 | 2 |
| `scoped_multi_note` | Three notes in one scope | 4 | 2 |
| `scoped_multi_note` | Two values from two notes | 4 | 2 |
| `scoped_no_answer` | Each note holds a part, but the requested part is missing | 4 | 2 |
| `scoped_no_answer` | An attribute that only another scope gives | 4 | 2 |
| `scoped_no_answer` | A link between two facts of the scope that no note gives | 4 | 2 |
| `scoped_no_answer` | False presupposition in the scope | 4 | 2 |
| `scoped_no_answer` | Who, when, or how long, without that type of answer in the scope | 4 | 2 |

### Blind authoring procedure

The authors wrote the version 2 and version 3 cases and fixtures blind.
The second batch of version 4, with 75 cases on both splits, is also blind.
All version 5 cases are also blind.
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
- Strict answer precision
- No-answer accuracy
- Restricted leak count, for recall results and briefing output
- Scope leak count
- Latency p50 and p95

Answered precision accepts a first result with grade 1 or grade 2, and it uses only the answerable cases.
Strict answer precision is the share of all `answered` results that have a grade 2 first result.
Each answered no-answer case and each answered `restricted` case also decreases this value.
Strict answer precision is a diagnostic metric, so the gate does not use it.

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

Use `--dump-dev-scores <path>` to write the answer score parts of each dev case to a JSON file.
The file contains the first-stage score parts, the reranker scores of the window, and the union scores.
Use this file to calibrate an answer threshold.
The file contains no holdout case.
The path must be new, because the runner does not replace a file.
In a Git work tree, Git must ignore the path and must not track it.
If Git cannot check a path in a repository, the runner refuses the path.
The runner checks the path before the run.
The file is valid JSON, and a log-odds value has the limits -50 and 50.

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

At this time, no configuration has a known gate failure.
A passing CLI run on contract version 5 recorded the baseline of each configuration:

| Configuration | Baseline file |
|---|---|
| `--reranker none` | `baseline.json` |
| `--reranker gte` | `baseline-gte.json` |
| `--reranker qwen` | `baseline-qwen.json` |

Contract version 4 added 95 near-miss `no_answer` cases.
Contract version 5 added 120 dev `no_answer` cases and the scoped categories.
The answer status keeps the no-answer accuracy at 0.95 or more on each split.
The answer status section in [Architecture](../../docs/architecture.md#answer-status) gives the rules.

### Answer threshold calibration

Each configuration has a split-conformal threshold from the 220 dev no-answer cases of version 5.
The dev no-answer cases are 200 `no_answer` cases and 20 `scoped_no_answer` cases.
The rule gives rank 217 of 220, from low to high.
Without a reranker, the score is the answer score of the first note.
With a reranker, the score is the log-odds of the reranker score of the first result.
In a narrow scope, the score is the larger of that score and the scoped union score.

The rank 217 is the smallest rank that keeps one risk at 10% or less.
This risk is the chance of three or more false answers in the 50 holdout no-answer cases.
Three false answers give a holdout no-answer accuracy less than 0.95.
If all no-answer cases are exchangeable, the number of false answers has a Beta-Binomial distribution.
Rank 217 gives a risk of 7.9%, and rank 216 gives 12.1%.

The holdout has a larger share of `scoped_no_answer` cases than the dev split: 10 of 50, and 20 of 220.
Thus, the rule also calculates a stratified risk.
For this risk, the cases are exchangeable only in the same category, and each category has its own Beta-Binomial count.
If the stratified risk is more than 20%, the rule uses a larger rank.
The stratified risk is an estimate and not a limit, because one threshold applies to the two categories.
The stratified risk at rank 217 is 15.3% without a reranker, 15.3% with `gte`, and 7.9% with `qwen`.
Thus, the rule keeps rank 217 for each configuration.
The thresholds are 1.1099 without a reranker, 3.3495 with `gte`, and 7.0626 with `qwen`.

The evaluation uses the default value `False` of `include_secrets`.
Thus, a case that asks for a secret value gives `no_answer`, and its score is minus infinity.

An exact match of a lookup query gives a score of plus infinity, and the identifier rule gives minus infinity.
These cases stay in the calibration set.
A question with an exact match uses the answer score, so no dev no-answer case has the score plus infinity.
The dev no-answer cases with the score minus infinity are 54 without a reranker, 35 with `gte`, and 34 with `qwen`.

The scoped union rule applies to a recall with a `repository`, `project`, `ticket`, or `path_prefix` argument.
The first two or three distinct notes can then answer together.
With `gte`, the union score is the maximum of the note log-odds.
With `qwen`, the union score is the noisy-OR of the reranker probabilities of the counted notes.
The next table compares three combinations of the note scores with the current rules.
It shows the out-of-fold dev results, leave-one-out and five folds with five repeats:

| Configuration | Combination | No-answer | Answered | `scoped_multi_note` answered |
|---|---|---|---|---|
| `gte` | Maximum | 0.982, 0.985 | 0.292, 0.293 | 0.00, 0.00 |
| `gte` | Noisy-OR | 0.986, 0.989 | 0.358, 0.358 | 0.80, 0.80 |
| `gte` | Sum of log-odds | 0.986, 0.986 | 0.392, 0.382 | 0.80, 0.80 |
| `qwen` | Maximum | 0.995, 0.994 | 0.258, 0.258 | 0.10, 0.10 |
| `qwen` | Noisy-OR | 0.995, 0.994 | 0.358, 0.358 | 0.70, 0.70 |
| `qwen` | Sum of log-odds | 0.995, 0.994 | 0.350, 0.350 | 0.65, 0.65 |

The answered precision was 1.00 in all rows.
An earlier calibration selected the maximum for `gte` and the noisy-OR for `qwen`.
With the current rules, the maximum is not the best dev combination for `gte`.
The combination is a separate design decision, so this calibration did not change it.

#### Calibration history

This section is history only, and no current rule uses rank 219.
The next table compares the current thresholds with the thresholds before the last calibration.
Each cell shows leave-one-out, then five folds with five repeats.
The folds keep the share of each kind and category.
The earlier calibration without a reranker used rank 219, so each fold then uses the rank of the rule plus 2.
The results of the reranker configurations did not change.

| Configuration | Calibration | No-answer | Answered | Precision | `scoped_multi_note` answered |
|---|---|---|---|---|---|
| No reranker | Earlier, rank 219 | 0.995, 0.997 | 0.200, 0.178 | 1.00, 1.00 | 0.05, 0.04 |
| No reranker | Current, rank 217 | 0.982, 0.983 | 0.250, 0.248 | 1.00, 1.00 | 0.15, 0.15 |
| `gte` | Earlier and current | 0.982, 0.985 | 0.292, 0.293 | 1.00, 1.00 | 0.00, 0.00 |
| `qwen` | Earlier and current | 0.995, 0.994 | 0.358, 0.358 | 1.00, 1.00 | 0.70, 0.70 |

#### Baselines and the test suite

The regression guard of each baseline includes the answered rate.
The fixture test `test_fixture_run_has_no_regression_against_the_baseline` runs the configuration without a reranker.
It expects the failures in `KNOWN_GATE_FAILURES` in `tests/test_retrieval_eval.py`.
At this time, that list is empty.
The reranker configurations need a model, so the pytest suite does not run them.

A contract change that makes the baselines stale needs the `BASELINE_IS_STALE` flag in the same file.
With this flag, the list contains the stale baseline failure.
The mutation tests then compare with a baseline of the current fixture run in memory.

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
