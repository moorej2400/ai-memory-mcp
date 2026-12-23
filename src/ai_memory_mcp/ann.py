from __future__ import annotations

from itertools import islice
from typing import Any
from .query_log import query_stage

ANN_BACKEND = "int8-flat-v4"


def _numpy() -> Any | None:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def available() -> bool:
    return _numpy() is not None


def quantized_vector(vector: dict[int, float], dimensions: int) -> bytes:
    """Return one normalized int8 vector for bounded candidate selection."""
    numpy = _numpy()
    if numpy is None or dimensions <= 0 or not vector:
        return b""
    dense = numpy.zeros(dimensions, dtype=numpy.float32)
    indices = numpy.fromiter(vector.keys(), dtype=numpy.int64, count=len(vector))
    values = numpy.fromiter(vector.values(), dtype=numpy.float64, count=len(vector))
    inside = (indices >= 0) & (indices < dimensions)
    dense[indices[inside]] = values[inside]
    norm = float(numpy.linalg.norm(dense))
    if norm == 0:
        return b""
    return numpy.rint(numpy.clip(dense / norm, -1.0, 1.0) * 127.0).astype(
        numpy.int8
    ).tobytes()


@query_stage("compact_vector_selection")
def row_blocks(rows: Any, dimensions: int, block_size: int = 8192) -> Any:
    """Yield (matrix, id_array, None) blocks from an iterable of (id, bytes) rows."""
    numpy = _numpy()
    fetchmany = getattr(rows, "fetchmany", None)
    iterator = None if callable(fetchmany) else iter(rows)
    while raw_block := (fetchmany(block_size) if callable(fetchmany) else list(islice(iterator, block_size))):
        if not (block := [row for row in raw_block if row[1]]):
            continue
        payload = b"".join(row[1] if isinstance(row[1], bytes) else bytes(row[1]) for row in block)
        if len(payload) != len(block) * dimensions:
            raise ValueError("Stored ANN vector has an invalid byte length.")
        yield (
            numpy.frombuffer(payload, dtype=numpy.int8).reshape(len(block), dimensions),
            numpy.asarray([str(row[0]) for row in block], dtype=object),
            None,
        )


@query_stage("compact_vector_selection")
def quantized_score_blocks(
    blocks: Any, query_vector: bytes, dimensions: int, *, limit: int, block_size: int = 8192,
) -> tuple[Any, Any]:
    """Score (matrix, ids, mask) blocks; return (scores, ids) arrays."""
    numpy = _numpy()
    if numpy is None or not query_vector or dimensions <= 0 or limit <= 0:
        return (numpy.empty(0, dtype=numpy.float32), numpy.empty(0, dtype=object)) if numpy else ([], [])
    if len(query_vector) != dimensions:
        raise ValueError("Query ANN vector has an invalid byte length.")
    query = numpy.frombuffer(query_vector, dtype=numpy.int8).astype(numpy.float32)
    all_scores, all_ids = [], []
    compact_at = limit * 2

    def _trim(sc: Any, id_arr: Any) -> tuple[Any, Any]:
        if len(sc) <= limit:
            return sc, id_arr
        keep = sc >= float(numpy.partition(sc, -limit)[-limit])
        sc, id_arr = sc[keep], id_arr[keep]
        if len(sc) > compact_at:
            order = numpy.lexsort((id_arr, -sc))[:limit]
            sc, id_arr = sc[order], id_arr[order]
        return sc, id_arr

    for matrix, ids, mask in blocks:
        if not (n := int(matrix.shape[0])):
            continue
        if int(matrix.shape[1]) != dimensions:
            raise ValueError("Stored ANN matrix has an invalid dimension.")
        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            cm = None if mask is None else mask[start:end]
            if cm is not None and not cm.any():
                continue
            if cm is None or cm.all():
                scores = matrix[start:end] @ query
                local = None
            else:
                local = numpy.flatnonzero(cm)
                scores = (
                    (matrix[start:end] @ query)[local]
                    if len(local) * 4 >= (end - start) * 3
                    else matrix[start + local] @ query
                )
            sc, id_arr = _trim(scores, ids[start:end] if local is None else ids[start + local])
            all_scores.append(sc)
            all_ids.append(id_arr)
            if sum(len(s) for s in all_scores) >= compact_at:
                ms, mi = _trim(numpy.concatenate(all_scores), numpy.concatenate(all_ids))
                all_scores, all_ids = [ms], [mi]
    if not all_scores:
        return numpy.empty(0, dtype=numpy.float32), numpy.empty(0, dtype=object)
    ms, mi = numpy.concatenate(all_scores), numpy.concatenate(all_ids)
    if len(ms) > 1:
        order = numpy.lexsort((mi, -ms))[:limit]
        ms, mi = ms[order], mi[order]
    return ms, mi


def quantized_shortlist(
    rows: Any, query_vector: bytes, dimensions: int, limit: int, *, block_size: int = 8192
) -> list[tuple[float, str]]:
    """Select int8 cosine candidates with bounded working memory."""
    scores, ids = quantized_score_blocks(
        row_blocks(rows, dimensions, block_size), query_vector, dimensions, limit=limit, block_size=block_size
    )
    return [(-float(score), str(identity)) for score, identity in zip(scores, ids)]


def candidate_recall_at_k(
    exact_ids: list[str] | tuple[str, ...],
    candidate_ids: list[str] | tuple[str, ...],
    k: int,
) -> float:
    """Measure approximate candidate retention against the exact neighbors."""
    if k <= 0:
        raise ValueError("The ANN recall rank must be positive.")
    expected = set(exact_ids[:k])
    if not expected:
        return 1.0
    return len(expected & set(candidate_ids)) / len(expected)


def tie_aware_candidate_recall_at_k(
    exact_items: list[tuple[str, float]] | tuple[tuple[str, float], ...],
    candidate_ids: list[str | tuple[str, float]] | tuple[str | tuple[str, float], ...],
    k: int,
    *,
    tolerance: float = 1e-5,
) -> float:
    """Measure required neighbors without assigning meaning to a boundary tie."""
    if k <= 0:
        raise ValueError("The ANN recall rank must be positive.")
    top = list(exact_items[:k])
    if not top:
        return 1.0
    boundary = top[-1][1]
    required = {
        identity for identity, score in top if score > boundary + tolerance
    }
    exact_ids = {identity for identity, _score in top}
    candidates = {
        item if isinstance(item, str) else item[0]: (
            None if isinstance(item, str) else item[1]
        )
        for item in candidate_ids
    }
    strict_matches = len(required & candidates.keys())
    # Equal-score substitutions need their exact rerank score as proof. Empty
    # candidate sets receive no credit even when every exact neighbor is tied.
    boundary_matches = sum(
        identity not in required
        and (
            score >= boundary - tolerance
            if score is not None
            else identity in exact_ids
        )
        for identity, score in candidates.items()
    )
    boundary_slots = len(exact_ids) - len(required)
    return (strict_matches + min(boundary_slots, boundary_matches)) / len(exact_ids)
