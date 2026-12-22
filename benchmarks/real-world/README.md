# Mixed Real-World Benchmark

This benchmark generates a synthetic Markdown vault and synthetic artifacts.
The committed contract contains no live user or organization data.

The benchmark tests the complete `memory_recall` pipeline.
It covers semantic recall, exact identifiers, scopes, wildcards, supersession, graph relationships, citations, chats, meetings, noise, and missing answers.

The generator provides six workload profiles:

- `smoke` supports automated tests and quick checks.
- `standard` supports normal workstation measurements.
- `scale` contains more than 150,000 artifact events.
- `regression` supplies the release-quality profile.
- `workload` models sustained workstation data.
- `growth` tests the configured resource limits.

Generated data and reports stay in the ignored `benchmarks/runs/` directory.
The repository stores only the deterministic generator and its public-safe contract.

## Run the benchmark

On macOS or Linux, run this command:

```bash
./.venv/bin/ai-memory-real-world-benchmark --profile standard
```

On Windows, run this command:

```powershell
.\.venv\Scripts\ai-memory-real-world-benchmark.exe --profile standard
```

Use the `scale` profile for a larger performance test.
The `scale` profile can require substantial time and disk space.

```bash
./.venv/bin/ai-memory-real-world-benchmark --profile scale --repeats 5
```

The default configuration matches the shipping installation.
It uses the `auto` embedding provider, the `gte` reranker, and the `auto` model host.
The report records the reranker name and the selected device (`cpu`, `mps`, `cuda`, or `none`).
The runner skips cases that require semantic retrieval when it uses the hashed fallback.

## Planted facts

The benchmark also asks questions about planted facts.
A result counts only when evidence has non-empty body text with the whole answer value.
A longer number or code does not satisfy a shorter value, such as `9410` for `410`.
Each key-holder room uses a distinct person name.
Direct latency measurements and serialized MCP latency measurements both include the planted questions.
The other notes and messages use the words of the questions, but they do not contain the answers.

| Kind | Purpose | Minimum |
|---|---|---|
| `folder` | A path filter excludes a folder with a similar name | 1.0 |
| `chat-fact` | The answer is in one chat message | 1.0 |
| `linked-note` | The answer is in a note that the named note links to | 0.9 (semantic only) |
| `late-text` | The answer is at the end of a long section | 0.6 |

`late-text` is a known weak point.
Without a reranker, a short note with the same words can still rank above the answer.
A reranker fixes most of these cases.
The runner skips the `linked-note` minimum when it uses the hashed fallback.
The automated test checks `linked-note` in the `smoke` profile.
The report gives each rate in `probe_answer_rate`.

## Compare performance

Use a prior report from the same machine as the baseline.
This method reduces differences that hardware can cause.

```bash
./.venv/bin/ai-memory-real-world-benchmark \
  --profile standard \
  --baseline benchmarks/runs/real-world-BASELINE/report.json \
  --maximum-regression-ratio 1.5
```

The comparison checks generation time and recall latency.
The command fails when a checked metric exceeds the selected ratio.

The report includes corpus size, storage size, intake time, refresh throughput, and latency percentiles.
It samples resident memory for the runner, MCP server, and worker descendants every 20 milliseconds.
It records model metadata, resource limits, and package versions.
It measures ANN candidate recall against exact search on identical vectors.
It marks exhausted exact comparisons as incomplete.
It validates serialized evidence, citations, and execution state.
It tests unscoped historical links, concurrent calls, and recall during intake.

Install the `dev` extra before a measured semantic run.
The memory sampler requires process-inspection access.
An environment that blocks process inspection cannot produce a valid memory measurement.
Synthetic contract results are not an independent held-out model comparison.
