# Archived Qwen3-Reranker MLX Backend

This archive holds the removed `qwen` reranker files:

- `src/ai_memory_mcp/rerank_mlx.py`
- `tests/test_rerank_mlx.py`
- `benchmarks/eval/baseline-qwen.json`

AI Memory MCP now uses `gte` (`Alibaba-NLP/gte-reranker-modernbert-base`) as the single second-stage reranker across platforms.
