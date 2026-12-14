# Modular Local Models and Apple Silicon Research

This document analyzes modular local retrieval and maintenance models for `ai-memory-mcp`.
It defines a four-slot plug-and-play architecture across four hardware profiles.
It focuses on keeping Apple Silicon GPU setups within a 2 to 8 GB unified memory budget.
All benchmark figures come from published 2025 and 2026 evaluations.

## 1. Modular Plug-and-Play Framework Design

`ai-memory-mcp` separates retrieval and maintenance into four independent model slots.
Each slot uses a narrow interface and a separate `.env` configuration.
Users can pick a named profile or override any single slot.
Each slot degrades cleanly to a lighter fallback when a model is absent.

### Slot 1: Distilled Markdown Slice Embedder

Slot 1 encodes distilled durable memory slices (thousands of slices in a typical workspace).
This corpus is small, so indexing latency is minor and semantic accuracy is the primary goal.
Slot 1 benefits most from a contextual transformer encoder with an 8K to 32K context window.
Matryoshka Representation Learning (MRL) lets Slot 1 store compact 256d to 1024d vectors in SQLite.

### Slot 2: Raw Chat and Transcript Burst Embedder

Slot 2 encodes raw session bursts (hundreds of thousands of bursts in a mature workspace).
High throughput and low storage size matter most for this corpus.
A static lookup embedder or a small quantized neural embedder keeps full re-indexing fast.
Slot 2 can run a different model from Slot 1 because the artifact index is separate from the Markdown index.

### Slot 3: Stage-2 Cross-Encoder or Listwise Reranker

Slot 3 scores the top 20 to 30 candidates returned by Stage-1 hybrid search.
It runs only at query time on a small candidate set.
This stage delivers the largest precision gain per gigabyte of RAM.
Listwise and modern cross-encoder rerankers handle long memory slices and code blocks accurately.

### Slot 4: Optional Offline Maintenance ("Dreaming") LLM

Slot 4 runs during idle maintenance windows, never on the interactive query path.
It performs mechanical memory hygiene such as deduplication, burst summarization, entity tagging, and contradiction checks.
The runtime loads Slot 4 weights on demand and releases them after the maintenance batch completes.
This load-and-release lifecycle keeps steady-state memory usage inside the 2 to 8 GB target.

### Example `.env` Configuration Schema

This proposed schema uses the `AI_MEMORY_` prefix of the existing settings.
The implemented reranker settings are `AI_MEMORY_RERANKER`, `AI_MEMORY_RERANKER_MODEL`, and `AI_MEMORY_RERANK_DEPTH`.
The other names in this example are proposals.

```dotenv
# Preset profile: zero | cpu | apple-mlx | cloud
AI_MEMORY_MODEL_PROFILE=apple-mlx

# Optional per-slot overrides (provider:model_id)
AI_MEMORY_SLICE_EMBEDDER=mlx:Qwen/Qwen3-Embedding-0.6B
AI_MEMORY_BURST_EMBEDDER=model2vec:minishlab/potion-retrieval-32M
AI_MEMORY_RERANKER=qwen
AI_MEMORY_DREAM_LLM=mlx:mlx-community/Qwen3-4B-Instruct-4bit

# Memory guardrails
AI_MEMORY_SLICE_EMBED_DIM=512
AI_MEMORY_RERANK_DEPTH=20
AI_MEMORY_DREAM_UNLOAD_AFTER_RUN=true
```

Each slot records a fingerprint in index metadata.
The fingerprint contains the model identifier, the model revision, the output dimension, and the query and document prompt prefixes.
A change to the MRL output dimension or to a prompt prefix therefore also forces a rebuild.
When a user changes an embedder slot, the indexer detects the mismatch and triggers a targeted rebuild of that derived index only.
Markdown files and the raw artifact SQLite database remain untouched.

---

## 2. Four Hardware and User Profiles

The table below summarizes the four target profiles and their steady-state footprints.

| Profile | Target Hardware | Steady-State RAM | Query Latency (Top-25) | Local Downloads |
| :--- | :--- | :--- | :--- | :--- |
| Profile 0: No Local AI | Any machine | Under 50 MB | Under 15 ms | None |
| Profile 1: Standard CPU | 8 to 16 GB laptop | 0.5 to 1.0 GB | 90 to 130 ms | ~250 to 450 MB |
| Profile 2: Apple Silicon GPU | M-series Pro or Max (32 to 128 GB UMA) | 2.0 to 5.5 GB (8 GB max with Slot 4) | 40 to 120 ms | ~1.5 to 5.5 GB |
| Profile 3: Cloud or Harness Proxy | Thin client or API user | Under 50 MB | 150 to 400 ms (network) | None |

### Profile 0: No Local AI

Profile 0 uses SQLite FTS5 BM25 plus an optional deterministic hashed vector fallback.
It requires zero model downloads, zero GPU drivers, and less than 50 MB of RAM.
Profile 0 suits restricted environments, CI containers, and instant first-run setups.
Exact identifier lookups and error string searches remain fast and reliable.

### Profile 1: Standard CPU Laptop (8 to 16 GB RAM)

Profile 1 runs quantized ONNX models through `onnxruntime` or `fastembed` with no GPU requirement.
It stays under 1 GB of RAM and returns hybrid plus reranked results in roughly 90 to 130 ms.

- **Slot 1 (Slices):** `nomic-embed-text-v1.5-Q` (137M, 8K context, MRL) or `snowflake-arctic-embed-s` (33M, Apache 2.0).
- **Slot 2 (Bursts):** `minishlab/potion-retrieval-32M` (Model2Vec static lookup, pure NumPy, ~128 MB RAM).
- **Slot 3 (Reranker):** `gte-reranker-modernbert-base` (149M, 8K context, Apache 2.0) or `ms-marco-MiniLM-L-6-v2` (22M, 512 tokens, ultra-fast fallback).
- **Slot 4 (Dreaming):** Disabled locally, or delegated to the active host agent harness.

### Profile 2: Apple Silicon GPU / MLX (2 to 8 GB Unified Memory Budget)

Apple Silicon Max systems offer 36 to 128 GB of unified memory and 300 to 540+ GB/s of memory bandwidth.
A local memory server should still stay polite and use only 2 to 8 GB, leaving the rest for IDEs, browsers, and local development tools.
Do not allocate 20 to 64 GB to background memory retrieval.

#### Apple Silicon Runtime Options

Three runtimes support Apple Silicon acceleration in 2026:

1. **`mlx-embeddings` and `mlx-lm`:** Native Apple Silicon Python packages built on MLX unified memory. They load 4-bit and 8-bit weights directly into Metal GPU memory with zero CPU-to-GPU copy overhead.
2. **`llama.cpp` (Metal backend):** Mature C++ runtime for GGUF embeddings, rerankers, and LLMs. It works across macOS, Linux, and Windows with consistent `.gguf` files.
3. **`onnxruntime` (CoreML Execution Provider):** Good fallback for standard BERT and ModernBERT ONNX models without separate MLX conversions.

`mlx-embeddings` and `mlx-lm` give the best memory efficiency and speed on Apple Silicon.
`llama.cpp` Metal is the best cross-platform alternative when a single runtime must serve both macOS and Linux GPU users.

#### Candidate Models for Profile 2 (2 to 8 GB Total Budget)

**Slot 1 and Slot 2 Embeddings on Apple Silicon GPU:**

| Model | Params | Context | 4-bit / QAT RAM | License | Role Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `google/embeddinggemma-300m` | 300M | 2K | ~0.2 GB (int4 QAT) | Gemma Terms | Fast Slot 2 or compact Slot 1 |
| `BAAI/bge-m3` | 568M | 8K | ~0.6 to 1.1 GB | MIT | Multilingual hybrid (dense + sparse) |
| `Qwen3-Embedding-0.6B` | 0.6B | 32K | ~0.4 to 0.6 GB | Apache 2.0 | Fast high-accuracy Slot 1 or Slot 2 |
| `Qwen3-Embedding-4B` | 4.0B | 32K | ~2.3 to 2.5 GB | Apache 2.0 | Top-tier Slot 1 (thousands of slices) |

**Slot 3 Rerankers on Apple Silicon GPU:**

| Model | Params | Architecture | 4-bit MLX/GGUF RAM | License | Strength |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `jina-reranker-v3` | 0.6B | Listwise LBNL (Qwen3-0.6B) | ~0.56 GB | Dual (non-commercial / commercial) | High BEIR precision per GB |
| `jina-reranker-v3.5` | 0.6B | Hybrid-attention LBNL | ~0.60 GB | Dual (non-commercial / commercial) | Best BEIR (63.20) under 1 GB |
| `Qwen3-Reranker-0.6B` | 0.6B | Causal yes/no logit | ~0.50 GB | Apache 2.0 | Permissive lightweight baseline |
| `mxbai-rerank-large-v2` | 1.5B | RL-trained reranker | ~1.0 to 1.2 GB | Apache 2.0 | Strong permissive BEIR + CoIR |
| `Qwen3-Reranker-4B` | 4.0B | Causal yes/no logit | ~2.3 to 2.5 GB | Apache 2.0 | Dominant code reranking (CoIR 73.91) |
| `bge-reranker-v2-m3` | 568M | XLM-RoBERTa cross-encoder | ~0.6 to 1.1 GB | Apache 2.0 | Multilingual prose (weak on code) |

Note the license distinction for public projects.
`Qwen3-Embedding`, `Qwen3-Reranker`, `mxbai-rerank-large-v2`, and `gte-reranker-modernbert-base` use the permissive Apache 2.0 license.
`jina-reranker-v3` and `jina-reranker-v3.5` use a dual non-commercial and commercial license, so commercial deployments should prefer Apache 2.0 alternatives or obtain a license.

**Slot 4 Offline Dreaming LLMs on Apple Silicon Max (4-bit MLX):**

| Model (4-bit MLX) | Weight RAM | Peak RAM (8K KV) | M3/M4 Max Decode Speed | Budget Fit (2 to 8 GB) |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen3-4B-Instruct-4bit` | ~2.3 to 2.5 GB | ~3.5 to 5.0 GB | 130 to 160+ tok/s | Fits easily alongside retrieval stack |
| `Qwen3-8B-Instruct-4bit` | ~4.5 to 5.2 GB | ~7.0 to 9.0 GB | 80 to 110 tok/s | Fits on demand when run solo |
| `Llama-3.1-8B-Instruct-4bit` | ~4.5 GB | ~6.5 to 8.0 GB | 60 to 95 tok/s (35 to 50 on M1/M2 Max) | Fits on demand when run solo |
| `Gemma-3-12B-it-4bit` | ~6.8 to 7.5 GB | ~10.0 to 12.5 GB | 55 to 75 tok/s | Exceeds 8 GB peak; optional power tier |

On M3 Max and M4 Max chips, `Llama-3.1-8B-Instruct-4bit` prefill reaches 300 to 450+ tokens per second.
Local 4B and 8B MLX models handle mechanical maintenance well: burst summarization, duplicate detection, entity normalization, and metadata tagging run privately at zero API cost.
Frontier cloud LLMs still beat local 4B to 8B models on subtle cross-session synthesis, nuanced preference distillation, and ambiguous contradiction resolution.
Therefore, Slot 4 should stay optional and support both local on-demand MLX batches and host-harness delegation.

#### Two Concrete Apple Silicon Memory Budgets

**Budget A: Compact Always-Warm Stack (~2.1 GB steady-state, all Apache 2.0):**

- Slot 1: `Qwen3-Embedding-0.6B` (4-bit MLX, ~0.5 GB)
- Slot 2: `potion-retrieval-32M` (~0.13 GB) or `embeddinggemma-300m` int4 (~0.2 GB)
- Slot 3: `mxbai-rerank-large-v2` (4-bit MLX, ~1.1 GB)
- Slot 4: `Qwen3-4B-Instruct-4bit` loaded on demand (~3.5 GB temporary peak during idle dreaming)

**Budget B: High-Accuracy Retrieval Stack (~3.3 to 5.2 GB steady-state):**

- Slot 1: `Qwen3-Embedding-4B` (4-bit MLX, ~2.4 GB)
- Slot 2: `potion-retrieval-32M` (~0.13 GB) or `Qwen3-Embedding-0.6B` (~0.5 GB)
- Slot 3: `Qwen3-Reranker-0.6B` (8-bit MLX, ~0.6 GB). The `jina-reranker-v3.5` model has a higher BEIR score, but its license prohibits commercial use without a separate agreement.
- Slot 3 Apache 2.0 option: `mxbai-rerank-large-v2` (~1.1 GB) or `Qwen3-Reranker-4B` (~2.4 GB) for top code search.
- Slot 4: `Qwen3-4B-Instruct-4bit` or `Qwen3-8B-Instruct-4bit` loaded on demand during idle windows

### Profile 3: Cloud or Harness Proxy

Profile 3 keeps zero model weights on disk and routes slot calls through an OpenAI-compatible or harness-provided proxy endpoint.
Users can mix profiles by running local retrieval (Profile 1 or Profile 2) while routing Slot 4 dreaming to a frontier cloud model.
When network access fails, Profile 3 falls back automatically to Profile 0 SQLite FTS5 BM25.

---

## 3. Published Online Benchmark Comparisons

The tables below compile published 2025 and 2026 scores across BEIR, MTEB Retrieval, CoIR, and LoCo.
All BEIR, MTEB Retrieval, and CoIR scores use nDCG@10.
Dash entries (`-`) indicate that the model report did not publish a directly comparable aggregate for that suite.

### Table A: First-Stage Retrievers and Embedders (Slots 1 and 2)

| Tier | Model | Params | Footprint | BEIR / MTEB-R (nDCG@10) | MTEB-Code / CoIR | LoCo / Context |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Profile 0 (Lexical) | BM25 (SQLite FTS5) | 0 | Under 50 MB | 41.7 to 43.7 (BEIR avg) | Lexical baseline | Exact match only |
| Static CPU | `potion-base-8M` | 8M | ~30 MB | 31.11 (MTEB-R) | - | Bag-of-tokens |
| Static CPU | `potion-retrieval-32M` | 32M | ~128 MB | 35.06 (MTEB-R) | - | Bag-of-tokens |
| CPU Neural | `snowflake-arctic-embed-s` | 33M | ~65 MB | 51.98 (MTEB-R) | - | 512 tokens |
| CPU Neural | `nomic-embed-text-v1.5` | 137M | ~140 MB (Q) | 53.01 (MTEB-R) | - | 8K (v1 LoCo: 85.53) |
| Edge / GPU | `embeddinggemma-300m` | 300M | ~200 MB (int4) | 69.67 (MTEB-en v2 mean) | 68.76 (MTEB-Code) | 2K context |
| GPU (1 GB) | `BAAI/bge-m3` | 568M | ~0.6 to 1.1 GB | ~55 to 56 (BEIR dense) | - | 8K context |
| Apple GPU (0.5 GB) | `Qwen3-Embedding-0.6B` | 0.6B | ~0.5 GB (4-bit) | 61.83 (MTEB-en v2 Ret.) | 75.41 (MTEB-Code) | 32K context |
| Apple GPU (2.4 GB) | `Qwen3-Embedding-4B` | 4.0B | ~2.4 GB (4-bit) | 68.46 (MTEB-en v2 Ret.) | 80.06 (MTEB-Code) | 32K context |
| Large GPU (5 GB+) | `Qwen3-Embedding-8B` | 8.0B | ~4.8 GB (4-bit) | 69.44 (MTEB-en v2 Ret.) | 80.68 (MTEB-Code) | 32K context |

### Table B: Stage-2 Rerankers (Slot 3, Top-K Candidates)

| Tier | Model | Params | Footprint | BEIR (nDCG@10) | MTEB-R | CoIR / MTEB-Code | LoCo / Context |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CPU Fast | `ms-marco-MiniLM-L-6-v2` | 22M | ~90 MB | Short-text baseline | - | Weak on code | 512 tokens |
| CPU Modern | `gte-reranker-modernbert-base` | 149M | ~300 MB | 56.19 | - | 79.99 (CoIR) | 90.68 (LoCo, 8K) |
| Multilingual | `bge-reranker-v2-m3` | 568M | ~0.6 to 1.1 GB | 56.51 | - | 36.28 (CoIR) | 8K context |
| Apple GPU (0.5 GB) | `Qwen3-Reranker-0.6B` | 0.6B | ~0.5 GB (4-bit) | 56.28 | 65.80 | 65.18 (CoIR) / 73.42 (Code) | 32K context |
| Apple GPU (0.6 GB) | `jina-reranker-v3` | 0.6B | ~0.56 GB (4-bit) | 61.94 | - | 70.64 (CoIR) | 131K listwise |
| Apple GPU (0.6 GB) | `jina-reranker-v3.5` | 0.6B | ~0.60 GB (4-bit) | 63.20 | - | High (+9.6 Struct-IR) | Hybrid listwise |
| Apple GPU (1.1 GB) | `mxbai-rerank-large-v2` | 1.5B | ~1.1 GB (4-bit) | 61.44 | - | 70.87 (CoIR) | 8K to 32K |
| Apple GPU (2.4 GB) | `Qwen3-Reranker-4B` | 4.0B | ~2.4 GB (4-bit) | 61.16 | 69.76 | 73.91 (CoIR) / 81.20 (Code) | 32K (MLDR 69.97) |
| Large GPU (5 GB+) | `Qwen3-Reranker-8B` | 8.0B | ~4.8 GB (4-bit) | - | 69.02 | 81.22 (MTEB-Code) | 32K (MLDR 70.19) |

Note on `gte-reranker-modernbert-base` CoIR: the official model card reports 79.99 on its CoIR evaluation split.
The Jina cross-model table instead uses one shared candidate pipeline across `jina-reranker-v3`, `mxbai-rerank-large-v2`, `bge-reranker-v2-m3`, and `Qwen3-Reranker`.
Always compare cross-encoder scores within the same first-stage candidate pipeline when running local ablations.

---

## 4. Diminishing Returns Analysis

Published benchmarks reveal a sharp quality knee between 0.5 GB and 5.5 GB of RAM, followed by an almost flat plateau above 6 GB.

### Jump 1: BM25 Only to CPU Contextual (~50 MB to ~1 GB) — Massive Gain

- Moving from BM25 (41.7 to 43.7 BEIR) to `nomic-embed-text-v1.5` (53.01) plus `gte-reranker-modernbert-base` (56.19) delivers a **+12 to +14 point nDCG@10 lift**.
- Static Model2Vec (`potion-retrieval-32M`, 35.06 MTEB-R) cannot replace a contextual embedder on Slot 1, because it lacks word-order and negation awareness.
- Static Model2Vec works well on Slot 2 (hundreds of thousands of raw bursts) only when paired with BM25 hybrid fusion and a Stage-2 neural reranker.

### Jump 2: CPU Contextual (~1 GB) to Apple Silicon GPU (3 to 5.5 GB) — Big Real-World Lift

- **Stage-1 Embeddings:** Upgrading from `nomic-embed-text-v1.5` (53.01 MTEB-R) to `Qwen3-Embedding-0.6B` (61.83) adds **+8.8 points** for only ~0.5 GB of 4-bit MLX RAM.
- Upgrading further from `Qwen3-Embedding-0.6B` (61.83) to `Qwen3-Embedding-4B` (68.46, MTEB-Code 80.06) adds another **+6.6 retrieval points and +4.65 code points** for ~2.4 GB RAM.
- **Stage-2 Reranking:** Moving from 56-point rerankers (`gte-reranker-modernbert-base` or `Qwen3-Reranker-0.6B`) to `jina-reranker-v3.5` (63.20) or `mxbai-rerank-large-v2` (61.44) adds **+5.0 to +7.0 BEIR points**.
- Upgrading to `Qwen3-Reranker-4B` (73.91 CoIR) adds **+8.7 CoIR points** over `Qwen3-Reranker-0.6B` (65.18 CoIR).
- On Apple Silicon Max, this 3 to 5.5 GB GPU tier runs in ~40 to 120 ms per query.
- It uses a small part of the unified memory on a large Apple Silicon system.

### Jump 3: Apple Silicon 3 to 6 GB to 8B+ / 30+ GB Models — Severe Diminishing Returns

- **Embeddings (4B to 8B):** Doubling `Qwen3-Embedding-4B` (~2.4 GB) to `8B` (~4.8 GB) adds only **+0.98 MTEB-R** and **+0.62 MTEB-Code points**.
- **Rerankers (4B to 8B):** Doubling `Qwen3-Reranker-4B` to `8B` drops English MTEB-R by **-0.74 points** (69.76 to 69.02).
- On MTEB-Code, `Qwen3-Reranker-8B` adds only **+0.02 points** (81.20 to 81.22).
- **Dreaming LLMs (4B/8B to 30B+):** Moving from 4B/8B MLX (~4 to 7 GB) to 32B+ (20 to 45 GB) cuts decode speed by 4x to 8x.
- Large local LLMs also crowd out developer workloads while still lagging frontier cloud models on deep synthesis.

### The Practical Sweet Spot

| Memory Tier | Best Allocation | Expected Lift Over Previous Tier | Recommendation |
| :--- | :--- | :--- | :--- |
| Under 50 MB | BM25 FTS5 only | Baseline | Zero-install fallback |
| ~0.8 to 1.0 GB | CPU ONNX (`nomic-v1.5-Q` + `potion-32M` + `gte-modernbert`) | +12 to +14 BEIR points | Default for non-GPU laptops |
| ~3.2 to 5.2 GB | Apple Silicon MLX (`Qwen3-Embed-4B` + `potion-32M` + `Qwen3-Reranker-0.6B` or `mxbai-v2`) | +5 to +10 BEIR and CoIR points | **Primary sweet spot for Apple Silicon** |
| 10 to 64 GB | 8B+ embedders, 8B+ rerankers, 32B+ local LLMs | Under +1 retrieval point | Avoid; delegate rare deep synthesis to cloud |

---

## 5. Recommended Implementation Path for `ai-memory-mcp`

1. Define four abstract provider protocols in Python: `SliceEmbedder`, `BurstEmbedder`, `Reranker`, and `DreamLLM`.
2. Ship Profile 0 (SQLite FTS5) with zero extra dependencies as the always-available base.
3. Add optional extras groups in `pyproject.toml`: `[cpu]` (`onnxruntime`, `fastembed`, `model2vec`) and `[mlx]` (`mlx-embeddings`, `mlx-lm`).
4. Add `AI_MEMORY_MODEL_PROFILE` resolution with per-slot `.env` overrides and automatic index metadata validation.
5. Enforce `AI_MEMORY_DREAM_UNLOAD_AFTER_RUN=true` by default so Slot 4 releases unified memory immediately after offline maintenance.
6. Benchmark Profile 0, Profile 1, and Profile 2 on the synthetic retrieval suite before changing any default profile.

## 6. Measured Results on the Synthetic Retrieval Suite

The retrieval suite has 140 synthetic cases with a dev split and a holdout split.
The team tuned changes on the dev split only and ran each final candidate on the holdout split once.

| System | Dev MRR@10 | Holdout MRR@10 |
| :--- | :--- | :--- |
| BM25 baseline | 0.767 | 0.788 |
| Hybrid search before Phase 2 | 0.796 | 0.786 |
| Hybrid search with multi-hop link expansion (default) | 0.843 | 0.807 |
| Default plus `gte-reranker-modernbert-base` (`AI_MEMORY_RERANKER=gte`) | 0.916 | 0.908 |

The reranker reorders the top 20 Markdown and raw chat results on one scale.
Exact identifier and exact phrase matches keep the first positions.
A learned ranking model overfit the 75 dev cases, so the project does not use one.

