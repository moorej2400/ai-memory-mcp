from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable


GRAPH_SNAPSHOT_FORMAT = "ai-memory-graph@1"


class GraphSnapshotError(ValueError):
    """A graph snapshot that does not have the node-link structure."""


def parse_graph_snapshot(payload: object) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    """Validate one node-link graph snapshot and return its parts.

    The format is the NetworkX node-link JSON that earlier releases also read,
    so existing snapshots stay valid. A malformed snapshot must fail here as a
    `ValueError`; status and recall then report the graph as unavailable instead
    of failing with a `KeyError` or `TypeError` deep in traversal.
    """
    if not isinstance(payload, dict):
        raise GraphSnapshotError("The graph snapshot must contain one JSON object.")
    metadata = payload.get("graph", {})
    if not isinstance(metadata, dict):
        raise GraphSnapshotError("The graph metadata must be a JSON object.")
    raw_nodes = payload.get("nodes")
    if not isinstance(raw_nodes, list):
        raise GraphSnapshotError("The graph snapshot must contain a node list.")
    # Older snapshots name the edge list `edges` instead of `links`.
    raw_links = payload.get("links", payload.get("edges", []))
    if not isinstance(raw_links, list):
        raise GraphSnapshotError("The graph snapshot must contain an edge list.")
    nodes: dict[str, dict[str, Any]] = {}
    for position, node in enumerate(raw_nodes):
        if not isinstance(node, dict):
            raise GraphSnapshotError(f"Graph node {position} is not a JSON object.")
        node_id = node.get("id")
        if not isinstance(node_id, (str, int)) or isinstance(node_id, bool) or str(node_id) == "":
            raise GraphSnapshotError(f"Graph node {position} has no identifier.")
        if str(node_id) in nodes:
            raise GraphSnapshotError(f"Graph node identifier {node_id!r} is not unique.")
        nodes[str(node_id)] = node
    links: list[dict[str, Any]] = []
    for position, edge in enumerate(raw_links):
        if not isinstance(edge, dict):
            raise GraphSnapshotError(f"Graph edge {position} is not a JSON object.")
        for endpoint in ("source", "target"):
            value = edge.get(endpoint)
            if not isinstance(value, (str, int)) or isinstance(value, bool):
                raise GraphSnapshotError(f"Graph edge {position} has no {endpoint}.")
            if str(value) not in nodes:
                raise GraphSnapshotError(
                    f"Graph edge {position} names a missing {endpoint} node."
                )
        links.append(edge)
    return metadata, nodes, links


class MemoryGraph:
    """Rank, expand, and connect memory notes through the derived note graph."""

    def __init__(
        self,
        graph_path: Path,
        *,
        primary_source_id: str = "core",
        source_ids: tuple[str, ...] = (),
    ):
        self.graph_path = graph_path
        self.primary_source_id = primary_source_id
        self.source_ids = frozenset((primary_source_id, *source_ids))
        self._stamp: tuple[int, int] | None = None
        self._available = False
        self.metadata: dict[str, Any] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        self.source_nodes: dict[str, set[str]] = defaultdict(set)

    def _source_path(self, value: object) -> str:
        path = str(value or "").replace("\\", "/").lstrip("./")
        if not path:
            return ""
        prefix = path.split("/", 1)[0].casefold()
        if prefix in self.source_ids:
            return path
        return f"{self.primary_source_id}/{path}"

    def _load(self) -> None:
        if not self.graph_path.exists():
            self.nodes = {}
            self.adjacency = defaultdict(list)
            self.source_nodes = defaultdict(set)
            self.metadata = {}
            self._stamp = None
            self._available = False
            return
        stat = self.graph_path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._stamp:
            return
        payload = json.loads(self.graph_path.read_text(encoding="utf-8"))
        metadata, nodes, links = parse_graph_snapshot(payload)
        self.metadata = metadata
        self.nodes = nodes
        self.adjacency = defaultdict(list)
        self.source_nodes = defaultdict(set)
        for node_id, node in self.nodes.items():
            canonical_source = self._source_path(node.get("source_file"))
            source = canonical_source.casefold()
            if source:
                node["source_file"] = canonical_source
                self.source_nodes[source].add(node_id)
        for edge in links:
            source = str(edge["source"])
            target = str(edge["target"])
            self.adjacency[source].append((target, edge))
            self.adjacency[target].append((source, edge))
        self._stamp = stamp
        self._available = True

    def health(self) -> dict[str, Any]:
        self._load()
        return {
            "available": self._available,
            "path": str(self.graph_path),
            "nodes": len(self.nodes),
            "edges": sum(len(values) for values in self.adjacency.values()) // 2,
            "modified_ns": self._stamp[0] if self._stamp else None,
            "build_mode": self.metadata.get("build_mode"),
            "index_snapshot": self.metadata.get("index_snapshot"),
        }

    @staticmethod
    def _path_key(value: object) -> str:
        return str(value or "").replace("\\", "/").casefold()

    def _node_allowed(
        self,
        node_id: str,
        path_filter: Callable[[str], bool] | None = None,
    ) -> bool:
        if path_filter is None:
            return True
        raw = str(self.nodes[node_id].get("source_file") or "")
        # Scope nodes contain no source document. They can connect allowed
        # documents, but a disallowed document can never become an intermediate.
        if not raw:
            return True
        return path_filter(raw)

    def direct_note_neighbors(
        self,
        path: str,
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Return 1-hop note-to-note neighbors linked by declared-related or body-link."""
        self._load()
        starts = {
            node_id
            for node_id in self.source_nodes.get(self._path_key(path), set())
            if self._node_allowed(node_id, path_filter)
        }
        if not starts:
            return []
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for node_id in starts:
            for neighbor_id, edge in self.adjacency.get(node_id, []):
                relation = str(edge.get("relation") or "")
                if relation not in {"declared-related", "body-link"}:
                    continue
                if neighbor_id in starts or not self._node_allowed(
                    neighbor_id, path_filter
                ):
                    continue
                node = self.nodes[neighbor_id]
                neighbor_path = self._source_path(node.get("source_file"))
                if not neighbor_path:
                    continue
                key = self._path_key(neighbor_path)
                if key in seen:
                    continue
                seen.add(key)
                results.append(
                    {
                        "node_id": neighbor_id,
                        "label": str(node.get("label") or ""),
                        "path": neighbor_path,
                        "relation": relation,
                        "confidence": str(edge.get("confidence") or ""),
                        "anchor": str(edge.get("anchor") or ""),
                    }
                )
        return results

    def neighbors(
        self,
        path: str,
        depth: int = 1,
        limit: int = 20,
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        self._load()
        starts = {
            node_id
            for node_id in self.source_nodes.get(self._path_key(path), set())
            if self._node_allowed(node_id, path_filter)
        }
        if not starts:
            return []
        queue = deque((node_id, 0) for node_id in starts)
        visited = set(starts)
        results: list[dict[str, Any]] = []
        while queue and len(results) < limit:
            node_id, distance = queue.popleft()
            if distance >= depth:
                continue
            for neighbor_id, edge in self.adjacency.get(node_id, []):
                if len(results) >= limit:
                    break
                if (
                    neighbor_id in visited
                    or not self._node_allowed(neighbor_id, path_filter)
                ):
                    continue
                visited.add(neighbor_id)
                node = self.nodes[neighbor_id]
                results.append(
                    {
                        "node_id": neighbor_id,
                        "label": node.get("label"),
                        "path": node.get("source_file"),
                        "distance": distance + 1,
                        "relation": edge.get("relation"),
                        "confidence": edge.get("confidence"),
                    }
                )
                queue.append((neighbor_id, distance + 1))
        return results

    def path(
        self,
        source_path: str,
        target_path: str,
        max_depth: int = 6,
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        self._load()
        starts = {
            node_id
            for node_id in self.source_nodes.get(self._path_key(source_path), set())
            if self._node_allowed(node_id, path_filter)
        }
        targets = {
            node_id
            for node_id in self.source_nodes.get(self._path_key(target_path), set())
            if self._node_allowed(node_id, path_filter)
        }
        if not starts or not targets:
            return []
        queue = deque(starts)
        parents: dict[str, tuple[str, dict[str, Any]] | None] = {
            node_id: None for node_id in starts
        }
        depths = {node_id: 0 for node_id in starts}
        found: str | None = None
        while queue:
            node_id = queue.popleft()
            if node_id in targets:
                found = node_id
                break
            if depths[node_id] >= max_depth:
                continue
            for neighbor_id, edge in self.adjacency.get(node_id, []):
                if (
                    neighbor_id in parents
                    or not self._node_allowed(neighbor_id, path_filter)
                ):
                    continue
                parents[neighbor_id] = (node_id, edge)
                depths[neighbor_id] = depths[node_id] + 1
                queue.append(neighbor_id)
        if not found:
            return []
        chain: list[dict[str, Any]] = []
        cursor = found
        while parents[cursor] is not None:
            parent, edge = parents[cursor]
            chain.append(
                {
                    "source": self.nodes[parent].get("label"),
                    "source_path": self.nodes[parent].get("source_file"),
                    "relation": edge.get("relation"),
                    "confidence": edge.get("confidence"),
                    "target": self.nodes[cursor].get("label"),
                    "target_path": self.nodes[cursor].get("source_file"),
                }
            )
            cursor = parent
        return list(reversed(chain))
