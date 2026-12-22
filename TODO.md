# TODO

## Secrets

- **Masking hides plain words.** The base rules hide the word after a key, as in
  `password: rotated`. The value is saved, but the default response does not show it.

## Recall quality

- **Path to an MRR of 0.90.** A second reranker (Qwen3-Reranker-4B) that orders the best
  eight gte results gives 0.911 on the hard benchmark, against 0.811 with gte only. It
  needs about 9 GB more memory and several times more time for each search. The owner has
  not decided. It is not in the product.
- **The merge favors weak word overlap.** An item that is weak in both channels can pass
  an item that is the best in one channel. No tested rule fixes this with no loss. The best
  one adds the two votes only when each rank is 60 or better: hard 0.617 to 0.630 with no
  reranker, 0.796 to 0.800 with gte, but it lowers some exact identifiers and one holdout
  case. Test it again only if the reranker changes.

## Scale

- **Growth to 50,000 notes.** Two expert code reviews replace a scale test. Fix the real
  problems that they find. Add an approximate vector index only if it is necessary.
- **What the two reviews agree on, and what is still open, in order.** (1) The chat index
  merge copies all rows each time and has a limit of 120 s. (2) Each server scans the vault
  every 2 s. (3) Briefing, status and dream parse all notes.
