# TODO

## Secrets

- **Masking hides plain words.** The base rules hide the word after a key, as in
  `password: rotated`. The value is saved, but the default response does not show it.

## Recall quality

- **Path to an MRR of 0.90.** A second reranker (Qwen3-Reranker-4B) that orders the best
  eight gte results gives 0.911 on the hard benchmark, against 0.811 with gte only. It
  needs about 9 GB more memory and several times more time for each search. Decision: do not use it for now.
- **First section of a note.** A contradiction mark on a note without sections disappears when
  the note gets its first section, because the title leaves the hashed text. A fix changes the
  stored hashes.
- **The merge favors weak word overlap.** An item that is weak in both channels can pass
  an item that is the best in one channel. No tested rule fixes this with no loss. The best
  one adds the two votes only when each rank is 60 or better: hard 0.617 to 0.630 with no
  reranker, 0.796 to 0.800 with gte, but it lowers some exact identifiers and one holdout
  case. Test it again only if the reranker changes.
- **Newer search models (tested for v2.7, not the default).** Ettin reranker 150M with at most
  256 tokens for each passage: hard MRR 0.860 against 0.811 with gte, in half the time. Ettin
  400M: 0.868, in about the same time on a GPU, with two times the memory. Both put a newer
  chat message first less often when it updates a note (12 and 10 of 26, gte 17). A cut at 256
  tokens is necessary: with 512 tokens both models miss an answer in the middle of a long section.
- **Warning for a probable copy after a save (tested, not kept).** Word vectors do not see the
  direction of a statement ("push to", "pull from") or a negation that a new wording removes.
  On new examples, 6 of 8 warnings were correct.
- **Move repeated template text down (tested, not kept).** The reranker already does most of
  this. The move found no more answers, and it could remove correct notes from a list answer.

## Scale

- **Growth to 50,000 notes.** Two expert code reviews replace a scale test. Fix the real
  problems that they find. Add an approximate vector index only if it is necessary.
