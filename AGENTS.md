# Repository Instructions

These instructions apply to all files in this repository.
They also apply to `graphify-codebase/` and all future subdirectories.

## Safety

- Do not delete a file.
- Move an obsolete file to a recoverable archive.
- Do not commit secrets, user memory, indexes, logs, or generated environments.
- Do not commit organization names, private domains, ticket prefixes, or user-specific paths.
- Put machine-specific and organization-specific configuration in the ignored `.env`.
- Use neutral names and identifiers in documentation, tests, and benchmark fixtures.
- Keep Markdown as the authority for distilled durable memory.
- Keep the artifact SQLite database as the authority for raw artifacts.
- Treat Markdown search SQLite, artifact burst indexes, and note graph snapshots as derived data.

## Public repository privacy

This repository is public.

- Commit only information that is necessary for this public project.
- Never commit information from a person, another project, or an organization.
- Never commit real memory records, ticket identifiers, customer data, private URLs, machine names, account names, or email addresses.
- Never commit user-specific paths, credentials, tokens, or private keys.
- Use neutral synthetic values in documentation, tests, and fixtures.
- Keep all local configuration in the ignored `.env` file.
- Apply these rules to files, paths, branches, tags, commit messages, commit metadata, and all reachable Git history.
- Apply these rules to every skill, script, example, fixture, and generated stub.
- Run the privacy tests and inspect the staged diff before each commit.
- Inspect the complete reachable Git history before each public push.
- Stop the push if the privacy status is uncertain.

## Documentation language

Write all new or changed technical documentation in ASD-STE100 Simplified Technical English.
Use Issue 9, dated January 2025.

Apply this requirement to these items:

- `README.md`
- Files in `docs/`
- Setup instructions
- Operational instructions
- User-facing command help
- User-facing error text

Use these rules:

- Use active voice.
- Use one topic in each sentence.
- Use one topic in each paragraph.
- Use a maximum of 20 words in each procedure sentence.
- Use a maximum of 25 words in each descriptive sentence.
- Use a maximum of six sentences in each paragraph.
- Use the same term for the same item.
- Do not use contractions.
- Put a required condition before its instruction.
- Use the imperative form for procedure steps.
- Do not use the imperative form in descriptive text.
- Keep exact commands, paths, identifiers, and API names unchanged.
- Treat project terms as technical nouns or technical verbs when necessary.

Read [docs/writing-standard.md](docs/writing-standard.md) before you change technical documentation.

## Source organization

- Keep user documentation in `docs/`.
- Keep the root `README.md` short.
- Link the root `README.md` to the applicable guide.
- Keep private historical documents in the ignored `docs/archive/` directory.
- Keep the canonical skill in `skill/ai-memory/`.
- Keep the canonical Graphify skill in `graphify-codebase/skill/graphify/`.
- Keep harness-local skill files as discovery stubs.
- For a new system, follow `docs/agent-new-system-setup.md`.
- Keep Graphify Codebase independent from AI Memory.
- Do not add memory storage, recall, feedback, or learning behavior to the Graphify skill.

## Verification

- Test each command that you add to the documentation.
- Check all changed Markdown links.
- Run the applicable tests before you finish.
- Review changed documentation against the STE checklist.

## Benchmarks for each change

Do these steps for each change to the system. The owner does not have to ask.
A change to documentation only does not need them.

1. Run the benchmarks before you commit. Use the same commands on the parent
   commit when you need a "before" value that the history does not have.
   Use `python scripts/run_checks.py standard --out <dir>` to run all required
   suites from one source tree. The verdict must be `PASS`. The verdicts of the
   `quick` level and `PASS (partial: ...)` are not sufficient. Use the `full`
   level before a release, and after a change to the check command or to a
   benchmark. `docs/development.md` describes the levels. The required suites
   are:
   - The full test suite.
   - The graded benchmark (`benchmarks/eval`): `model2vec` with reranker `none`
     and with reranker `gte`.
   - The hard benchmark (`benchmarks/eval-hard`): `model2vec` with reranker
     `none` and with reranker `gte`.
   - The planted-fact benchmark (`real_world_benchmark`) at size `standard`.
   - The end-to-end benchmark (`e2e_benchmark`) in release mode.
2. Compare each value with the last row for the same benchmark version in
   `benchmarks/history.jsonl`. If a value is worse, fix the cause, or write the
   loss and the reason in the commit message and in the report to the owner.
   Do not hide a loss in a tolerance.
3. Add one row for each benchmark run to `benchmarks/history.jsonl`. Commit the
   rows in the same commit as the change. The commit then shows the code and
   its values together, and `git log -p benchmarks/history.jsonl` shows the
   values over time. Use the record script. Give it the JSON report of each
   run and a short note:
   `python scripts/record_benchmark_history.py <report.json>... --note "<change>"`.

Each row is one JSON object on one line. Put these fields in it:
- `date`: the UTC date of the run.
- `benchmark` and `version`: the benchmark name and its contract version or
  lock hash. Compare values only when the version is the same.
- `config`: the embedding provider and the reranker.
- `metrics`: the headline values, for example MRR@10, R@1, R@5, nDCG@10, leaks,
  and pass counts.
- `latency_ms` and `device`: the latency and `cpu` or `gpu`. Latency changes
  with the machine, so use it only to find large changes.
- `note`: one short line about the change.

The benchmarks will become harder and more realistic over time. That is
correct. When you change a benchmark, its version changes. In the same commit,
also run the new version on the parent commit and add those rows with the note
`new benchmark version, parent code`. The history then has a "before" and an
"after" value on the same version for each benchmark change.

Do not put private data in the history: no private benchmark sets, private
results, machine names, user names, or paths. Keep results of private sets
outside the repository.
