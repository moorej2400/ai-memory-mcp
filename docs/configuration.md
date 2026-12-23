# Configuration

The repository uses an untracked `.env` file.
Process environment variables have priority over `.env` values.

Most installations need only `AI_MEMORY_WORK_DIR`.
Run setup, set the notes folder, and start your client.

## User settings

| Variable | Default | Function |
|---|---|---|
| `AI_MEMORY_WORK_DIR` | `~/AI-Memory` | Sets the only writable Markdown notes folder. |
| `AI_MEMORY_RETRIEVAL_SOURCES` | `{}` | Maps optional extra read-only Markdown source IDs to folders as JSON. |
| `AI_MEMORY_HIDDEN_PATHS` | `[]` | Lists exact folders or files inside read-only sources that the server hides as JSON. |
| `AI_MEMORY_DATA_DIR` | `<AI_MEMORY_WORK_DIR>/.ai-memory` | Sets the folder for derived indexes, logs, raw artifacts, and backups. |

Use a JSON object for `AI_MEMORY_RETRIEVAL_SOURCES`:

```dotenv
AI_MEMORY_RETRIEVAL_SOURCES='{"archive":"C:/memory/archive","reference":"D:/memory/reference"}'
```

Source IDs must start with a letter.
Use only lowercase letters, numbers, and hyphens.

The server writes no Markdown files outside `AI_MEMORY_WORK_DIR`.
The indexer reads all configured sources without changing them.
The indexer excludes the hidden `.ai-memory` folder.

### Hidden paths in read-only sources

Use a JSON array of absolute folder or file paths for `AI_MEMORY_HIDDEN_PATHS`:

```dotenv
AI_MEMORY_HIDDEN_PATHS='["~/Reference/Private", "~/Reference/notes-draft.md"]'
```

Wildcard patterns are not allowed.
Each path must be inside a directory listed in `AI_MEMORY_RETRIEVAL_SOURCES`.
If a hidden path is outside all read-only sources or inside `AI_MEMORY_WORK_DIR`, startup stops with an error.
If a hidden path does not exist on disk at startup, the server writes its list position to `stderr` and continues.
The server hides matching folders, matching files, and symbolic links that point to them from indexing, recall, note reads, briefings, graphs, warnings, and logs.
Older kept index copies can hold the text of a note that you hid after those copies were built, until tiered retention removes them (up to one month or longer for the oldest kept copy).
No tool returns hidden text from any index copy.
To delete older kept index copies immediately, stop the server, delete the older `generation-*.json`, `index-*.sqlite`, and `graph-*.json` files in `AI_MEMORY_DATA_DIR/indexes/` that `current-generation.json` does not name, and start the server again.

## Data folder layout

`AI_MEMORY_DATA_DIR` holds all internal data under one folder.
If you do not set `AI_MEMORY_DATA_DIR`, the server uses `<AI_MEMORY_WORK_DIR>/.ai-memory`.

| Internal path | Location under `AI_MEMORY_DATA_DIR` |
|---|---|
| Raw artifact database | `raw/artifacts.sqlite3` |
| Attachment objects | `raw/objects/` |
| Artifact backups | `backups/` |
| Migration data | `migration/` |
| Provider state | `provider-state/` |
| Derived indexes | `indexes/` |
| Logs | `logs/` |

Small vault-scoped coordination files (capture locks, pending note IDs, history lock, and vault migration state) stay in `<AI_MEMORY_WORK_DIR>/.ai-memory/` so they remain with the notes folder.

The system retains the latest 2 valid derived generations plus up to 4 older copies across day, week, and month windows.
After each publication, sync deletes other obsolete derived index files permanently and never touches canonical notes, raw artifacts, backups, or logs.
The [prune procedure](operations.md#reclaim-disk-space-on-demand) runs the same retention plan on demand.

## Models and defaults

Setup installs and downloads two local models:

- Embedding model: `minishlab/potion-base-8M` (`model2vec`).
- Second-stage reranker: `Alibaba-NLP/gte-reranker-modernbert-base` (`gte`).

At runtime, the server loads both models from the local cache only.
The server makes no network calls after setup.
If a model is missing from the local cache, recall continues with the fallback order and reports a warning to run setup.

One shared local model host loads the `gte` reranker for all recall workers in a state folder.
The model host stops after 900 seconds of idle time and starts again on the next recall.
Tuned constants and limits live in `src/ai_memory_mcp/constants.py`.

### Computer without a GPU

On a computer without a GPU, the `gte` reranker runs on the processor.
Each recall takes about 1 to 2 seconds on a fast processor, and longer on an older processor.
If reranking takes too long and times out, recall answers in first-stage order with a warning.

On Linux without a GPU, install the CPU build of PyTorch in `.venv` before running setup so `pip` does not download CUDA wheels:

```bash
pip3 install torch --index-url https://download.pytorch.org/whl/cpu
```

## Upgrading from earlier `.env` files

Earlier releases accepted individual path variables and tuning variables.

- If your `.env` sets a removed data path (`AI_MEMORY_MCP_STATE_DIR`, `AI_MEMORY_LOG_DIR`, `AI_MEMORY_ARTIFACT_DB`, `AI_MEMORY_ARTIFACT_OBJECTS_DIR`, `AI_MEMORY_ARTIFACT_BACKUP_DIR`), `AI_MEMORY_DIR`, or `AI_MEMORY_PERSONAL_DIR` to a different location than the standard layout, startup stops and lists all mismatches in one error message.
- If your `.env` sets `AI_MEMORY_PRIMARY_SOURCE_ID` to a value other than `core`, startup stops and names `PRIMARY_SOURCE_ID` in `src/ai_memory_mcp/constants.py`.
- If your `.env` sets `AI_MEMORY_ARCHIVE_SOURCES`, startup stops; remove that folder from `AI_MEMORY_RETRIEVAL_SOURCES` and remove `AI_MEMORY_ARCHIVE_SOURCES`.
- To migrate an external data folder, set `AI_MEMORY_DATA_DIR` to the folder that holds `indexes`, `logs`, `raw`, and `backups`, and remove the old path variables.
- If your database file has another name, stop all servers and make a backup of the file.
  If `raw/artifacts.sqlite3` already exists, move that file aside first. Do not overwrite it.
  Then rename your database file to `raw/artifacts.sqlite3` and remove `AI_MEMORY_ARTIFACT_DB`.
- To migrate `AI_MEMORY_PERSONAL_DIR`, move that path into `AI_MEMORY_RETRIEVAL_SOURCES` and remove `AI_MEMORY_PERSONAL_DIR`.
- If a removed path variable already matches the standard layout, startup continues.
- For any other unknown or removed `AI_MEMORY_*` variable (including legacy graph paths `AI_MEMORY_GRAPHIFY_STATE_DIR` and `AI_MEMORY_GRAPH_PATH`, removed tuning variables, or spelling errors), startup prints one warning line saying the names have no effect and can be removed, then continues.
- If you go back to an older release, feedback marks on sections with a date are not visible until the next upgrade.

## Developer-only variables

| Variable | Function |
|---|---|
| `AI_MEMORY_PRIVATE_REPOSITORY_TERMS` | Sets pipe-separated local terms banned from commit-eligible files by `tests/test_portability.py`. |
| `AI_MEMORY_RETRIEVAL_EVAL_CASES` | Sets local retrieval evaluation pairs `[question, marker]` for `scripts/run_retrieval_eval.py`. |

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
