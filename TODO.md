# TODO

## Secrets

- **Masking hides plain words.** The base rules hide the word after a key, as in
  `password: rotated`. The value is saved, but the default response does not show it.

## Recall quality

- **Path to an MRR of 0.90.** The order of the results is the limit, not the candidate
  pool. Compare rerankers and embedders with a fixed pool, then test a note quota.
  Show quality against speed before a default changes.
- **The merge favors weak word overlap.** An item that is weak in both channels can pass
  an item that is the best in one channel. Fix this with no loss on the graded suite.
- **The parent row has no S14 rates.** The end-to-end journey stops at a failed check.
  Record the rates also when a check fails.

## Scale

- **Growth to 50,000 notes.** Two expert code reviews replace a scale test. Fix the real
  problems that they find. Add an approximate vector index only if it is necessary.
- **What the two reviews agree on, in order.** (1) Old index copies are never deleted, and
  each saved note adds one. (2) The chat index merge copies all rows each time and has a
  limit of 120 s. (3) Context for a chat hit reads the full conversation. (4) Vector
  search reads all allowed rows from SQLite for each query. (5) Each server scans the
  vault every 2 s. (6) Briefing, status and dream parse all notes.
