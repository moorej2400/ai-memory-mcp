# Development

This guide gives the development and test procedures.

## Install development dependencies

Run the setup script without the Codex option:

```powershell
.\scripts\setup.ps1 -MemoryRoot 'C:\path\to\AI-Memory'
```

```bash
./scripts/setup.sh --memory-root ~/AI-Memory
```

## Run tests

Run all automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

```bash
./.venv/bin/python -m pytest
```

## Run the frozen benchmark

Run the retrieval benchmark:

```powershell
.\.venv\Scripts\ai-memory-benchmark.exe --label local-validation
```

```bash
./.venv/bin/ai-memory-benchmark --label local-validation
```

Do not change the frozen cases during retrieval performance work.
Do not change the frozen fixtures during retrieval performance work.
The benchmark lock detects a contract change.

## Run the retrieval evaluation gate

The graded retrieval evaluation is the regression gate for ranking work.
It has 568 graded queries with a fixed dev and holdout split.
It compares the production recall pipeline with a plain BM25 baseline.

Run the gate:

```bash
./.venv/bin/ai-memory-retrieval-eval
```

On Windows, run this command:

```powershell
.\.venv\Scripts\ai-memory-retrieval-eval.exe
```

The command exits with 1 when the gate fails.
The gate fails when hidden content or out-of-scope content leaks.
The gate also fails when a superseded note comes before its active note.
A headline metric that falls more than 0.02 below the baseline also fails the gate.
These rules apply to each configuration.

The retrieval evaluation guide lists the current gate result of each configuration.

With `--reranker gte`, the gate also compares production with the BM25 baseline.
Without a reranker, the report shows the BM25 comparison, but the comparison does not fail the gate.
Each configuration has its own baseline file in `benchmarks/eval/`.

Tune ranking with the dev split only.
Do not change the cases or fixtures during ranking work.
The `ai-memory-eval` command is a smoke test for masking and mutation workflows.
It is not the retrieval gate.
See the [retrieval evaluation guide](../benchmarks/eval/README.md).

## Run the mixed real-world benchmark

Run the standard synthetic workload:

```bash
./.venv/bin/ai-memory-real-world-benchmark --profile standard
```

On Windows, run this command:

```powershell
.\.venv\Scripts\ai-memory-real-world-benchmark.exe --profile standard
```

The benchmark uses the complete `memory_recall` pipeline.
The report includes quality, latency, throughput, corpus, and storage measurements.

Use a prior report from the same machine for a performance regression gate.
See the [mixed real-world benchmark guide](../benchmarks/real-world/README.md).

## Run the check command

The command `scripts/run_checks.py` runs tests and benchmarks from one source tree.
It gives one verdict: `PASS` or `FAIL`.

### Select a level

| Level | When to use it | What a `PASS` proves |
|---|---|---|
| `quick` | After each change to ranking code. | No main value of the development questions is more than 0.02 below the baseline. It is not a release result. |
| `standard` | Before each commit that changes the system. | All tests and all benchmarks that `AGENTS.md` requires pass. |
| `full` | Before a release, and after a change to the check command or to a benchmark. | The `standard` level passes. The hashed embeddings pass. The benchmarks find three faults that the command makes on purpose. Your private lanes pass. |

A lane is one test command or one benchmark command.
`PASS (partial: N of M lanes)` shows that `--only` selected some lanes of the level.
A partial `PASS` proves only the result of these lanes.
Do not use a partial run as the check before a commit.

`scripts/record_benchmark_history.py` rejects the reports of a `quick` run and of a partial run.
If you do not use `--lanes-file`, the `full` level shows `private lanes: none`.

### Run a level

Run the `quick` level during ranking work.
Use `--tests` to add test files:

```bash
./.venv/bin/python scripts/run_checks.py quick --tests tests/test_retrieval.py
```

Run the `standard` level before a commit:

```bash
./.venv/bin/python scripts/run_checks.py standard --out /tmp/check-new
```

The output directory must be new or empty.
It must be outside the source tree, or Git must ignore it.
The command writes `summary.json`, the reports, and the log of each lane to this directory.
Do not change the source tree during a run.
If the source tree changes, the verdict is `FAIL`.

Each benchmark must run all its questions or scenarios.
If a report has fewer than the necessary number, the verdict is `FAIL` and the message shows the two numbers.
The command reads the numbers from these files:

| Benchmark | File in `benchmarks/` |
|---|---|
| Graded evaluation and hard evaluation | `eval/cases.json` and `eval-hard/cases.json` |
| End-to-end scenarios and real-world questions | The newest row in `history.jsonl` with the mode `release` or the profile `standard` |
| Real-world probe questions | `real-world/contract.json` |

When you change the number of scenarios on purpose, add the new row to `history.jsonl` first.
Then run the command again.

Use `--compare` to find the questions whose result changed after an earlier run:

```bash
./.venv/bin/python scripts/run_checks.py standard --out /tmp/check-newer --compare /tmp/check-new
```

For public development questions, the command shows the question IDs.
For holdout questions and private lanes, it shows only the number of changed rows.
For a private lane, it also shows if the summary text of the lane is the same or different.

### Lanes and times

The parallel lanes run first.
Then each lane that measures time runs alone.
Before each of these lanes, the command stops all processes that earlier lanes left behind.
Only one process at a time uses the reranker model.
This rule also applies between two runs on the same machine.
The lock file is `~/.cache/ai-memory-mcp/model.lock`.
If a run cannot write this file, it uses `/tmp/ai-memory-mcp-model.lock`.
The summary shows the model time and the time that each lane waited for the model.

The report of a parallel lane contains `latency_valid: false`.
The history script does not record the latency of such a report.

### Score cache

The `quick` level saves the reranker scores in a database outside this repository.
The database contains only hashes and scores. It contains no text.
The key of a score includes the query, the documents, the model files, and `rerank.py`.
It also includes the package versions, the device, and the operating system.

After each run, the command calculates a random 5% of the used scores again.
If one score is different, the verdict is `FAIL` and the command moves the database aside.
The cache folder also contains the Python bytecode of the `quick` level.
Python uses this bytecode only if the size and the time of the source file did not change.

Use `--cache-dir` to select a different cache folder.
Use `--no-cache` to calculate all scores:

```bash
./.venv/bin/python scripts/run_checks.py quick --no-cache
```

The `standard` level, the `full` level, and the tests do not use the score cache or its bytecode.

### Private lanes

Use `--lanes-file FILE` with the `full` level to run private benchmarks.
Keep this file and all private data outside this repository.

```json
{
  "lanes": [
    {
      "name": "private-eval-gte",
      "command": [
        "{python}", "-m", "ai_memory_mcp.retrieval_eval",
        "--cases", "/path/to/private/cases.json",
        "--vault", "/path/to/private/vault",
        "--embedding-provider", "model2vec",
        "--reranker", "gte",
        "--output-dir", "{out}/reports/private-eval-gte"
      ],
      "report": "{out}/reports/private-eval-gte/retrieval-eval-*.json",
      "kind": "eval",
      "uses_model": true,
      "est_seconds": 60
    }
  ]
}
```

The command replaces `{python}`, `{tree}`, `{out}`, and `{name}` in the values.
The report must contain a passing verdict and one or more of these values:
`cases`, `scenarios`, `suites`, `questions`, `queries`, or `lines`.
The first of these values in the report must not be empty.
Rows with the same ID count as one question.
If the command runs `ai_memory_mcp.retrieval_eval` with `--cases`, the report must have all questions of that file.
The fields `name`, `command`, and `report` are necessary.
These fields are optional:

| Field | Default | Meaning |
|---|---|---|
| `kind` | `eval` | The report format: `eval`, `e2e`, `real_world`, or `benchmark`. |
| `uses_model` | `false` | The lane uses the reranker model. A maximum of four such lanes start together while other lanes wait. |
| `est_seconds` | `40` | The time of the lane without the wait for the model. The longest lane starts first. |
| `quiet` | `false` | The lane runs alone after the parallel lanes. |
| `private` | `true` | The command does not show question IDs of the lane. |
| `env` | `{}` | More environment variables. |
| `required_counts` | `{}` | The smallest number for values in the report, for example `{"cases": 40}`. |
| `expected` | `pass` | Use `fail` for a negative control. |
| `expected_reason` | none | The text that the end-to-end report of a negative control must contain. |

The report must be in the output directory, and exactly one file must match `report`.
The command makes only the folder `{out}/reports`.
The program of the lane must make its own folder below it.

## Project directories

| Directory | Content |
|---|---|
| `src/ai_memory_mcp/` | MCP server and retrieval source |
| `tests/` | Automated tests |
| `benchmarks/` | Frozen retrieval contract |
| `scripts/` | Setup and operations scripts |
| `skill/ai-memory/` | Canonical agent skill |
| `docs/` | User and developer documentation |
| `archive/` | Recoverable files that the project no longer uses |

## Note graph tests

The note graph has three test files.

| Test file | Coverage |
|---|---|
| `tests/test_graph_baseline.py` | Ranking, neighbors, paths, scope isolation, and graph-assisted recall on the benchmark vault |
| `tests/test_graph_parsing.py` | Link parsing, frontmatter fences, snapshot validation, and corruption status |
| `tests/test_wikilink_graph.py` | Edge creation, link resolution, and unresolved link counts |

The baseline test values come from the release before the Graphify removal.
Change a baseline value only when a change to graph ranking is intentional.

## Platform support

The project runs on Windows, macOS, and Linux.

Every platform difference resolves through one module,
`src/ai_memory_mcp/platform_paths.py`, which covers environment layout,
executable suffixes, `site-packages` discovery, per-user application data
directories, and filesystem case sensitivity. The maintenance scripts use the
equivalent standalone helper `scripts/_common.py`, which must import with only
the standard library because it runs before the project is installed.

Each maintenance task has one Python implementation plus a `.ps1` and a `.sh`
wrapper. Add behaviour to the Python implementation only; the wrappers must stay
thin so the platforms cannot drift apart. `tests/test_scripts_portability.py`
asserts that every entry point keeps both wrappers and that no implementation
reintroduces a Windows-only environment path.

`tests/test_powershell_wrappers.py` checks the PowerShell wrappers without
needing a PowerShell interpreter. It enforces Windows PowerShell 5.1
compatibility — most importantly that `Join-Path` is never given three
arguments, which is valid only from PowerShell 6 and is a parse error on the
5.1 that Windows ships by default.

Process control and port checks live in `scripts/_processes.py` and use
only the standard library plus the process listing tool each platform ships, so
no third-party dependency is required.

When you add a platform-conditional path, add it to the shared module and cover
it in `tests/test_platform_paths.py` for every supported platform rather than
branching at the call site.

## Change requirements

Read `AGENTS.md` before you change the project.
Keep the note graph as derived data inside each generation.
Do not add an external graph runtime to AI Memory.
Keep Markdown as the write authority.
Preserve the last satisfactory derived state during refresh work.
Add tests when a behavior changes.
