# Configuration

The repository uses an untracked `.env` file.
Process environment variables have priority over `.env` values.

Copy `.env.example` when you create the configuration manually.

## Memory paths

| Variable | Function |
|---|---|
| `AI_MEMORY_WORK_DIR` | Sets the only writable memory vault. |
| `AI_MEMORY_PRIMARY_SOURCE_ID` | Sets the primary source ID. The default is `core`. |
| `AI_MEMORY_RETRIEVAL_SOURCES` | Maps retrieval-only source IDs to vault directories. |
| `AI_MEMORY_PERSONAL_DIR` | Sets the optional `personal` retrieval-only source. |
| `AI_MEMORY_MCP_STATE_DIR` | Sets the derived AI Memory index directory. |
| `AI_MEMORY_GRAPH_PATH` | Sets the legacy graph file. AI Memory reads this file only when no generation exists. |
| `AI_MEMORY_GRAPHIFY_STATE_DIR` | Sets the legacy Graphify state directory. The default legacy graph file is in this directory. |
| `AI_MEMORY_LOG_DIR` | Sets the local index and retrieval log directory. |
| `AI_MEMORY_ARTIFACT_DB` | Sets the canonical raw artifact database file. |
| `AI_MEMORY_ARTIFACT_OBJECTS_DIR` | Sets the attachment object directory. |
| `AI_MEMORY_ARTIFACT_BACKUP_DIR` | Sets the artifact backup directory. |
| `AI_MEMORY_ARTIFACT_BATCH_MAX_BYTES` | Sets the maximum uncompressed intake batch size. |
| `AI_MEMORY_GENERATION_RETENTION_COUNT` | Sets the minimum derived generation count. The effective minimum is two. |
| `AI_MEMORY_GENERATION_LEASE_TTL_SECONDS` | Sets the stale recall lease limit. The default is 86400 seconds. |
| `AI_MEMORY_GENERATION_RETENTION_DAYS` | Sets the minimum age of a retired generation before the prune command selects it. The default is 7 days. |

`AI_MEMORY_WORK_DIR` also sets the default internal data root.
The default internal data root is `AI_MEMORY_WORK_DIR/.ai-memory/`.

| Internal path | Default |
|---|---|
| Raw artifact database | `.ai-memory/raw/artifacts.sqlite3` |
| Attachment objects | `.ai-memory/raw/objects/` |
| Artifact backups | `.ai-memory/backups/` |
| Migration data | `.ai-memory/migration/` |
| Provider state | `.ai-memory/provider-state/` |
| Derived indexes | `.ai-memory/indexes/` |
| Logs | `.ai-memory/logs/` |

The setup command derives these paths from `AI_MEMORY_WORK_DIR`.
Do not set individual path variables for a standard installation.
Use individual path variables only for compatibility or an advanced storage layout.
An existing `.env` keeps each explicit path override.
Do not remove an override until you create and verify the applicable migration backup.

Use a JSON object for `AI_MEMORY_RETRIEVAL_SOURCES`:

```dotenv
AI_MEMORY_RETRIEVAL_SOURCES='{"archive":"C:/memory/archive","reference":"D:/memory/reference"}'
```

Source IDs must start with a letter.
Use only lowercase letters, numbers, and hyphens.

`AI_MEMORY_GRAPH_PATH` and `AI_MEMORY_GRAPHIFY_STATE_DIR` are legacy read fallbacks.
AI Memory builds the note graph in each coordinated generation.
AI Memory reads the legacy graph file only when no coordinated generation exists.
The default legacy graph file is `.ai-memory/provider-state/graphify/corpora/ai-memory/graphify-out/graph.json`.
AI Memory does not write this file.
The [retirement script](operations.md#upgrade-an-installation-that-used-graphify) uses `AI_MEMORY_GRAPHIFY_STATE_DIR` to find the legacy state.

The server writes no Markdown files.
The AI Memory skill writes new records only under `AI_MEMORY_WORK_DIR`.
The indexer reads all configured sources without changing them.
The indexer excludes the hidden `.ai-memory` directory.

The default artifact batch limit is 268435456 bytes.
Set a positive integer when you override this limit.

The system retains the active derived generation and one verified previous generation.
An active recall lease can temporarily retain an additional generation.
Generation retention never removes canonical artifacts or required attachment objects.
Sync moves superseded derived files to the `retired-generations` directory and never deletes a file.
The [prune procedure](operations.md#reclaim-disk-space-from-retired-generations) reclaims the disk space of retired files.

## Retrieval evaluation

| Variable | Function |
|---|---|
| `AI_MEMORY_RETRIEVAL_EVAL_CASES` | Sets the local retrieval evaluation cases as a JSON list of pairs. |

Each pair contains one question and one expected evidence marker.
The [retrieval evaluation](operations.md#run-the-retrieval-evaluation) requires at least one pair.

```dotenv
AI_MEMORY_RETRIEVAL_EVAL_CASES='[["<question>","<expected-marker>"]]'
```

The evaluation also reads `GRAPHIFY_MEMORY_RETRIEVAL_EVAL_CASES` when `AI_MEMORY_RETRIEVAL_EVAL_CASES` has no value.
Earlier releases used this legacy name.

## Removed variables

AI Memory does not read these variables:

- `GRAPHIFY_GLOBAL_MCP_URL`
- `GRAPHIFY_OPENAI_BASE_URL`
- `GRAPHIFY_OPENAI_API_KEY`
- `GRAPHIFY_OPENAI_MODEL`
- `GRAPHIFY_OPENAI_TOKEN_BUDGET`
- `GRAPHIFY_OPENAI_MAX_CONCURRENCY`
- `GRAPHIFY_OPENAI_API_TIMEOUT`
- `GRAPHIFY_MAX_RETRIES`
- `GRAPHIFY_MEMORY_REFRESH_SCRIPT`
- `GRAPHIFY_MEMORY_EXTRACT_SCRIPT`
- `AI_MEMORY_GRAPHIFY_PYTHON`
- `AI_MEMORY_GRAPHIFY_MCP_EXE`

An existing `.env` file can contain these variables from an earlier release.
Remove each variable that no other tool uses.

The setup command installs `.graphify-runtime` only with `--with-graphify-codebase` or `-WithGraphifyCodebase`.
Only the independent Graphify Codebase skill uses this runtime.

## MCP server

| Variable | Default | Function |
|---|---:|---|
| `AI_MEMORY_MCP_HOST` | `127.0.0.1` | Sets the HTTP host. |
| `AI_MEMORY_MCP_PORT` | `4334` | Sets the HTTP port. |
| `AI_MEMORY_MCP_RESULT_LIMIT` | `8` | Sets the default result limit. |
| `AI_MEMORY_MCP_RECALL_TIMEOUT_SECONDS` | `30` | Sets the recall worker deadline. |
| `AI_MEMORY_RECALL_WORKERS` | `2` | Sets the supervised worker count. |
| `AI_MEMORY_RECALL_QUEUE_CAPACITY` | `8` | Sets the bounded waiting request count. |
| `AI_MEMORY_RECALL_WORKER_MAX_REQUESTS` | `500` | Sets the worker recycle interval. |
| `AI_MEMORY_VECTOR_BLOCK_SIZE` | `1024` | Sets the exact-search vector block size. |
| `AI_MEMORY_VECTOR_MAX_VECTORS` | `200000` | Sets the exact-search vector work limit. |
| `AI_MEMORY_VECTOR_MAX_SECONDS` | `8` | Sets the exact-search elapsed work limit. |
| `AI_MEMORY_ANN_CANDIDATE_LIMIT` | `10000` | Sets the maximum ANN candidate count. |
| `AI_MEMORY_CONTEXT_MAX_CHARACTERS` | `5000` | Sets the expanded context limit. |
| `AI_MEMORY_MCP_SEMANTIC_DIMENSIONS` | `1024` | Sets the hashed semantic vector size. |
| `AI_MEMORY_MCP_EMBEDDING_PROVIDER` | `auto` | Selects `model2vec`, `hashed`, or `auto`. |
| `AI_MEMORY_MCP_EMBEDDING_MODEL` | `minishlab/potion-base-8M` | Sets the Model2Vec model name. |
| `AI_MEMORY_MCP_RRF_K` | `60` | Sets the RRF constant. |
| `AI_MEMORY_MCP_GRAPH_DEPTH` | `2` | Sets the graph traversal depth. |
| `AI_MEMORY_AUDIT_LOGGING` | `true` | Enables local index and retrieval logs. |
| `AI_MEMORY_QUERY_LOG_CONTENT` | `false` | Enables private query, response, and stage logs. |
| `AI_MEMORY_AUDIT_LOG_MAX_BYTES` | `25000000` | Sets the active JSONL log size limit. |
| `AI_MEMORY_AUDIT_LOCK_TIMEOUT_SECONDS` | `10` | Sets the audit log lock timeout. |
| `AI_MEMORY_INDEX_LOCK_TIMEOUT_SECONDS` | `300` | Sets the index publisher lock timeout. |
| `AI_MEMORY_FEEDBACK_RANKING_ENABLED` | `false` | Lets recorded feedback change ranking and redirect superseded notes. |
| `AI_MEMORY_SELF_ECHO_AUTHORS` | `ai-memory,ai-memory-bot` | Sets the comma-separated author names that recall treats as server echoes. |
| `AI_MEMORY_RERANKER` | `none` | Selects the second-stage reranker: `none`, `gte`, or `qwen`. |
| `AI_MEMORY_RERANKER_MODEL` | Empty | Sets a different model identifier or local model path for the selected reranker. |
| `AI_MEMORY_MLX_MEMORY_LIMIT_MB` | `4096` | Sets the MLX memory limit in MB for the `qwen` reranker. The range is 512 through 65536. |
| `AI_MEMORY_RERANK_DEPTH` | `20` | Sets the number of first-stage results that the reranker reorders. The range is 2 through 25. |
| `AI_MEMORY_RERANK_ANSWER_THRESHOLD` | Empty | Sets the answer threshold of the reranker in log-odds. The range is -50 through 50. |
| `AI_MEMORY_MODEL_HOST` | `auto` | Selects where the reranker model runs: `auto` or `off`. |
| `AI_MEMORY_MODEL_HOST_IDLE_SECONDS` | `900` | Sets the idle time before the model host stops. The range is 10 through 86400. |
| `AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS` | `20` | Sets the time limit of one model host request, including the host start. The range is 1 through 300. |

The server accepts only a loopback host.
The HTTP transport does not provide authentication.

The server always records `memory_feedback` events.
Recorded feedback has no effect on ranking while `AI_MEMORY_FEEDBACK_RANKING_ENABLED` is `false`.
After the feedback benchmark gate passes, set the value to `true`.

Recall drops raw artifacts from the authors in `AI_MEMORY_SELF_ECHO_AUTHORS`.
Recall keeps other bot and automation accounts.
An exact identifier query or an exact quoted phrase keeps a matching artifact.

### Recall deadline and logs

The recall deadline contains failed work.
It does not define acceptable retrieval performance.
Response version 2 reports a deadline as failed execution, not an empty search.

The standard retrieval log contains query hashes, evidence digests, and metadata.
The optional private query log contains full query arguments and returned values.
Both flags must be `true` for private query logs.
Keep the log directory outside the repository.
See [Query Logging](query-logging.md) for setup, record fields, and failure limits.

### Second-stage reranker

The default reranker value `none` keeps the first-stage order.
The other values score notes and raw messages together with a local model.
The reranker changes the order of results.
The reranker score of the first result also sets `answer_status`.
Each backend has a calibrated answer threshold.
With a reranker, a raw message at rank 1 can give `answered`.
See [Answer status with a reranker](architecture.md#answer-status-with-a-reranker).
Results with an exact identifier or an exact phrase match stay at the top.
Superseded-note redirects and multi-hop bridge results keep their first-stage positions.

| Value | Model | Optional extra | Platform |
|---|---|---|---|
| `none` | No model | None | All |
| `gte` | `Alibaba-NLP/gte-reranker-modernbert-base` | `rerank` | All. PyTorch uses the GPU when one is available, and the CPU otherwise. |
| `qwen` | `Qwen/Qwen3-Reranker-0.6B` | `rerank-mlx` | Apple Silicon Mac only. MLX runs the model on the Apple GPU. |

The table shows the recommended installations:

| Installation | Extras | `AI_MEMORY_RERANKER` | Use |
|---|---|---|---|
| Normal | `semantic,rerank` | `gte` | The recommended installation on all platforms. |
| Apple Silicon | `semantic,rerank-mlx` | `qwen` | The recommended installation on an Apple Silicon Mac. |
| Fallback | None | `none` | Offline hosts and continuous integration. Recall loads no model. |

The `semantic` extra adds the `model2vec` embedding provider.
The fallback installation uses the `hashed` embedding provider and keeps the first-stage order.
The fallback installation gives lower ranking quality than the normal installation.

On the evaluation fixture, `gte` and `qwen` give approximately the same ranking quality.
The `qwen` model loads faster than the `gte` model.
The `qwen` reranker does not need PyTorch.
The `qwen` reranker keeps approximately 1.1 GB of bf16 model weights in memory.
Both models use the Apache-2.0 license.

To make the normal installation, install the optional extras:

```bash
python -m pip install -e '.[semantic,rerank]'
```

Then set `AI_MEMORY_RERANKER=gte` in `.env`.

To make the Apple Silicon installation, install the optional extras:

```bash
python -m pip install -e '.[semantic,rerank-mlx]'
```

Then set `AI_MEMORY_RERANKER=qwen` in `.env`.

The `qwen` reranker loads the published bf16 weights.
To use less memory, set `AI_MEMORY_RERANKER_MODEL` to the path of an 8-bit MLX conversion.
An 8-bit conversion keeps approximately 0.6 GB of model weights in memory.
On the evaluation fixture, the 8-bit conversion gives the same ranking quality as the bf16 weights.
To make an 8-bit conversion, use this command:

```bash
python -m mlx_lm convert --hf-path Qwen/Qwen3-Reranker-0.6B --mlx-path ./qwen3-reranker-8bit -q --q-bits 8
```

`AI_MEMORY_MLX_MEMORY_LIMIT_MB` limits the memory of the `qwen` reranker.
The default value is 4096 MB.
The value limits the MLX memory, the MLX buffer cache, and the wired memory.
The reranker scores in small batches, so that one request stays in the limit.
Do not increase the value unless a larger model needs more memory.
A change to the value restarts the model host at the next recall.

The answer status with a reranker uses a threshold for the reranker score of the first result.
The project calibrated one threshold for the default model of each backend.
A different model in `AI_MEMORY_RERANKER_MODEL` does not use that threshold.
For such a model, the answer status without a reranker applies, also after the reranker changes the order.
`AI_MEMORY_RERANK_ANSWER_THRESHOLD` sets a threshold for any model, also for the default model.
The value is in log-odds: 0 is the probability 0.5, and 4.6 is the probability 0.99.

The calibrated thresholds are 3.3495 for `gte` and 7.0626 for `qwen`.
Each threshold is the dev no-answer score at rank 217 of 220 in the retrieval evaluation.
The chance of a holdout no-answer accuracy less than 0.95 is an estimate.
If all no-answer cases are exchangeable, this chance is approximately 8%.
The holdout has a larger share of `scoped_no_answer` cases than the dev split.
If the cases are exchangeable only in the same category, the chance is approximately 15% for `gte` and 8% for `qwen`.
The same threshold applies to the scoped union rule.
In a recall with a `repository`, `project`, `ticket`, or `path_prefix` argument, two or three notes can answer together.
The section [Scoped union answers](architecture.md#scoped-union-answers) describes this rule.

An 8-bit conversion gives scores that are different from the bf16 scores.
Thus, an 8-bit conversion of the `qwen` model also uses the answer status without a reranker.
The dev no-answer cases of the retrieval evaluation can give a calibrated threshold for a different model.
The [retrieval evaluation guide](../benchmarks/eval/README.md) describes these cases.
A change to `AI_MEMORY_RERANK_ANSWER_THRESHOLD` does not restart the model host.

A relative path in `AI_MEMORY_RERANKER_MODEL` or `AI_MEMORY_MCP_STATE_DIR` starts from the working directory of the server.
The server changes a relative path to an absolute path when it starts.
The model host then uses the same absolute path.
A reranker model value that is not an existing local path is a model identifier.
The server does not change a model identifier.
Use an absolute path when you start the server from different directories.

On a host without a GPU, the `gte` reranker runs on the CPU.
The CPU is much slower than a GPU.
On such a host, set `AI_MEMORY_RERANK_DEPTH` to a lower value or use `none`.
The project does not supply an ONNX runtime path for `gte` at this time.

On a platform that is not Apple Silicon, the `qwen` reranker is not available.
In this condition, recall keeps the first-stage order and adds a warning to the response.
The same rule applies when the optional extra for the selected reranker is not installed.

The first recall loads the model.
The model download requires network access when the model is not in the local cache.

### Model host

With the `auto` value, one model host process loads the reranker model.
All recall workers of one state directory use this model host.
A recall worker that the server replaces does not load the model again.
With the `off` value, each recall worker loads its own copy of the model.

The `auto` value has an effect only when `AI_MEMORY_RERANKER` is not `none`.
The default installation does not start a model host.

The first recall that needs the model starts the model host.
The model host stops after the idle time in `AI_MEMORY_MODEL_HOST_IDLE_SECONDS`.
The next recall starts it again.

When the model host cannot start, does not answer, or stops, recall continues.
Recall then uses the first-stage order and adds the `reranker_unavailable` reason code.
After a failed start, recall does not try to start the model host for 30 seconds.

Keep `AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS` less than `AI_MEMORY_MCP_RECALL_TIMEOUT_SECONDS`.
If the model host time limit is longer, the recall deadline can stop the recall first.
The time limit includes the model load after a start.
If the model load takes longer than the time limit, that recall uses the first-stage order.
The model host continues to load the model for the next recall.

The model host keeps its files in the `model-host` directory of the derived index directory.
The directory has owner-only permissions on macOS and Linux.
The model host accepts a connection only when the client proves that it knows a random key.
The model host writes a new key to an owner-only file at each start.
The model host log does not contain query text.

Use one reranker configuration for each state directory.
When the model configuration changes, the next recall stops the old model host and starts a new one.

### Embedding model

The `model2vec` provider accepts other Model2Vec models.
`AI_MEMORY_MCP_EMBEDDING_MODEL` sets the model name.
The provider reads the model only from the local Hugging Face cache.
Before you change the model, put the model in the cache:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('minishlab/potion-retrieval-32M')"
```

The index records the provider, the model name, and the vector dimensions.
A change to one of these values causes a full index rebuild at the next sync.

The table shows the fixture evaluation on the dev split, with 75 answerable cases.
The last column uses `AI_MEMORY_RERANKER=gte`.
Top-20 recall is the part of the expected answers in the 20 results that the reranker reads.

| Model | Size on disk | Top-20 recall | MRR@10 | MRR@10 with `gte` |
|---|---|---|---|---|
| `minishlab/potion-base-8M` (default) | 30 MB | 0.987 | 0.846 | 0.908 |
| `minishlab/potion-retrieval-32M` | 130 MB | 0.973 | 0.846 | 0.919 |

The differences between the two models are not significant.
The paired bootstrap 95% intervals include zero for each metric.
Therefore, the default model stays `minishlab/potion-base-8M`.

## Repository privacy

| Variable | Function |
|---|---|
| `AI_MEMORY_PRIVATE_REPOSITORY_TERMS` | Sets local terms that must not occur in commit-eligible files. Separate each term with a vertical bar. |

The portability test reads this value from the ignored `.env` file.
Keep organization names, private domains, ticket prefixes, and user-specific paths in this local value.

## Client configuration

The client installer registers one local stdio server named `ai-memory`.
Each registration runs the repository-owned Python environment.

| Client | Configuration file | Skill locations |
|---|---|---|
| Codex | `~/.codex/config.toml` | `~/.codex/skills/ai-memory/` and `~/.codex/skills/graphify/` |
| Claude Code | `~/.claude.json` | `~/.claude/skills/ai-memory/` and `~/.claude/skills/graphify/` |
| Claude Desktop | `%APPDATA%/Claude/claude_desktop_config.json` | Uses Claude Code skills |
| Copilot CLI | `~/.copilot/mcp-config.json` | `~/.copilot/skills/ai-memory/` and `~/.copilot/skills/graphify/` |
| OpenCode | `~/.config/opencode/opencode.jsonc` | `~/.config/opencode/skills/ai-memory/` and `~/.config/opencode/skills/graphify/` |
| VS Code | `%APPDATA%/Code/User/mcp.json` | Uses Copilot personal skills |
| Shared agents | Not applicable | `~/.agents/skills/ai-memory/` and `~/.agents/skills/graphify/` |

The installer keeps both canonical skills in this repository.
Each installed skill file is a discovery stub.
Each stub points to its canonical source.
The installer enables the VS Code Agent Skills feature.

The installer supports the OpenCode version 1 and version 2 MCP structures.

For format details, read these official guides:

- [Codex MCP](https://developers.openai.com/codex/mcp)
- [Claude Code MCP](https://code.claude.com/docs/en/mcp)
- [Copilot CLI MCP](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-mcp-servers)
- [OpenCode MCP](https://opencode.ai/docs/mcp-servers)
- [VS Code MCP](https://code.visualstudio.com/docs/agent-customization/mcp-servers)

## Security

Do not commit `.env`.
Do not put user memory in this repository.
Do not put production secrets in `.env.example`.
Do not put organization-specific values in tracked files.
