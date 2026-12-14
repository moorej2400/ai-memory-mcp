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
It has 293 graded queries with a fixed dev and holdout split.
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
The gate fails when restricted content or out-of-scope content leaks.
The gate also fails when the no-answer accuracy is less than 0.95 on the dev split, the holdout split, or all cases.
At this time, one holdout no-answer case fails, so the gate fails.
The retrieval evaluation guide describes this open item.
A headline metric that falls more than 0.02 below the baseline also fails the gate.
These rules apply to each configuration.

With `--reranker gte` or `--reranker qwen`, the gate also compares production with the BM25 baseline.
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
