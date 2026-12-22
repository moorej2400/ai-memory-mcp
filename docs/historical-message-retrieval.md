# Historical message retrieval

Use message filters when you need an original conversation message, not a general summary.

```json
{
  "query": "dashboard local setup",
  "artifact_kind": "message",
  "author_name": "Morgan, Casey",
  "limit": 8
}
```

`author_name` matches the complete display name without ASCII case sensitivity.
`conversation` accepts a parent conversation artifact URI or artifact ID.
These filters apply to exact, lexical, and vector candidates.
The filters select message anchors. Context can include nearby speakers.
Recall includes `author_name` and `parent_artifact_uri` with each source result.
Use `memory_artifact_read` to verify the original text and its surrounding messages.

## Local embedding model

Setup installs `model2vec` and downloads `minishlab/potion-base-8M` into the local Hugging Face cache.
Run `ai-memory-sync` to publish compatible indexes, then check `memory_status`.

Normal queries load the cached model without network access.
Queries use the provider recorded in each index until a new generation replaces it.
When the cached model is unavailable, recall uses hashed features and adds a warning to run setup.
Recall warnings identify this limited similarity mode.
A completed search does not prove that every relevant historical message was found.
