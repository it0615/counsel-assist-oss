from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from datetime import date

from counsel_assist.models import KnowledgeEdge, KnowledgeNode, KnowledgeVersionStats
from counsel_assist.rag.text import cosine, hashed_embedding, tokenize


class KnowledgeStore(ABC):
    @abstractmethod
    async def lexical_search(self, tenant_id: str, version: str, query: str, top_k: int) -> list[tuple[KnowledgeNode, float]]: ...

    @abstractmethod
    async def vector_search(
        self,
        tenant_id: str,
        version: str,
        query: str,
        top_k: int,
        query_embedding: list[float] | None = None,
    ) -> list[tuple[KnowledgeNode, float]]: ...

    @abstractmethod
    async def expand(
        self,
        tenant_id: str,
        version: str,
        seed_ids: list[str],
        relations: set[str],
        max_hops: int,
        neighbor_ids: set[str] | None = None,
    ) -> dict[str, list[list[str]]]: ...

    @abstractmethod
    async def get_nodes(self, tenant_id: str, version: str, node_ids: list[str]) -> list[KnowledgeNode]: ...

    @abstractmethod
    async def list_nodes(
        self,
        tenant_id: str,
        version: str,
        kinds: set[str] | None = None,
        after_id: str | None = None,
        limit: int | None = None,
    ) -> list[KnowledgeNode]: ...

    @abstractmethod
    async def update_embeddings(
        self,
        tenant_id: str,
        version: str,
        embeddings: dict[str, list[float]],
        model_id: str,
        revision: str,
        dimension: int,
    ) -> None: ...

    @abstractmethod
    async def copy_case_embeddings(
        self,
        tenant_id: str,
        source_version: str,
        target_version: str,
        model_id: str,
        revision: str,
        dimension: int,
    ) -> dict[str, int]: ...

    @abstractmethod
    async def stage_version(self, tenant_id: str, version: str, nodes: list[KnowledgeNode], edges: list[KnowledgeEdge]) -> None: ...

    @abstractmethod
    async def publish_version(self, tenant_id: str, version: str) -> None: ...

    @abstractmethod
    async def is_published(self, tenant_id: str, version: str) -> bool: ...

    @abstractmethod
    async def synthetic_evaluation_counts(
        self,
        tenant_id: str,
        version: str,
    ) -> tuple[int, int]: ...

    @abstractmethod
    async def version_stats(self, tenant_id: str, version: str) -> KnowledgeVersionStats: ...

    @abstractmethod
    async def record_evaluation(self, tenant_id: str, version: str, evaluation: dict) -> None: ...


class InMemoryKnowledgeStore(KnowledgeStore):
    """Deterministic local store used by tests and the zero-infrastructure demo."""

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], dict[str, KnowledgeNode]] = defaultdict(dict)
        self._edges: dict[tuple[str, str], list[KnowledgeEdge]] = defaultdict(list)
        self._embeddings: dict[tuple[str, str, str], list[float]] = {}
        self._published: set[tuple[str, str]] = set()
        self._evaluations: dict[tuple[str, str], dict] = {}

    def _searchable(self, tenant_id: str, version: str) -> list[KnowledgeNode]:
        return [
            node
            for node in self._nodes[(tenant_id, version)].values()
            if node.active
            and node.retrieval_eligible
            and node.kind in {"case", "policy", "exception", "check", "action", "escalation", "template", "chunk", "exchange", "knowledge_concept"}
        ]

    async def lexical_search(self, tenant_id: str, version: str, query: str, top_k: int) -> list[tuple[KnowledgeNode, float]]:
        nodes = self._searchable(tenant_id, version)
        query_terms = tokenize(query)
        if not nodes or not query_terms:
            return []
        documents = [
            tokenize(
                f"{node.title} {node.bm25_text or node.text} "
                f"{' '.join(node.entities)}"
            )
            for node in nodes
        ]
        average_length = sum(map(len, documents)) / len(documents)
        document_frequency = Counter()
        for document in documents:
            document_frequency.update(set(document))
        scored: list[tuple[KnowledgeNode, float]] = []
        k1, b = 1.5, 0.75
        for node, document in zip(nodes, documents, strict=True):
            frequencies = Counter(document)
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                count = document_frequency[term]
                inverse_document_frequency = math.log(1 + (len(nodes) - count + 0.5) / (count + 0.5))
                denominator = frequency + k1 * (1 - b + b * len(document) / max(average_length, 1))
                score += inverse_document_frequency * frequency * (k1 + 1) / denominator
            if score > 0:
                scored.append((node, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]

    async def vector_search(
        self,
        tenant_id: str,
        version: str,
        query: str,
        top_k: int,
        query_embedding: list[float] | None = None,
    ) -> list[tuple[KnowledgeNode, float]]:
        query_vector = query_embedding or hashed_embedding(query)
        scored: list[tuple[KnowledgeNode, float]] = []
        for node in self._searchable(tenant_id, version):
            key = (tenant_id, version, node.id)
            embedding = self._embeddings.setdefault(
                key,
                node.embedding
                or hashed_embedding(
                    f"{node.title} {node.dense_text or node.text} "
                    f"{' '.join(node.entities)}",
                    dimensions=len(query_vector),
                ),
            )
            if len(embedding) != len(query_vector):
                continue
            score = max(0.0, cosine(query_vector, embedding))
            if score > 0:
                scored.append((node, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]

    async def expand(
        self,
        tenant_id: str,
        version: str,
        seed_ids: list[str],
        relations: set[str],
        max_hops: int,
        neighbor_ids: set[str] | None = None,
    ) -> dict[str, list[list[str]]]:
        adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for edge in self._edges[(tenant_id, version)]:
            if edge.relation in relations:
                adjacency[edge.source_id].append((edge.relation, edge.target_id))
                adjacency[edge.target_id].append((edge.relation, edge.source_id))
        paths: dict[str, list[list[str]]] = defaultdict(list)
        for seed in seed_ids:
            queue: list[tuple[str, list[str], int]] = [(seed, [seed], 0)]
            visited = {seed}
            while queue:
                current, path, hops = queue.pop(0)
                if hops >= max_hops:
                    continue
                for relation, neighbor in adjacency[current]:
                    if neighbor in visited:
                        continue
                    neighbor_node = self._nodes[(tenant_id, version)].get(neighbor)
                    if (
                        hops + 1 == max_hops
                        and neighbor_ids is not None
                        and neighbor not in neighbor_ids
                        and (neighbor_node is None or neighbor_node.kind not in {"intent", "entity"})
                    ):
                        continue
                    visited.add(neighbor)
                    next_path = [*path, relation, neighbor]
                    paths[neighbor].append(next_path)
                    queue.append((neighbor, next_path, hops + 1))
        return dict(paths)

    async def get_nodes(self, tenant_id: str, version: str, node_ids: list[str]) -> list[KnowledgeNode]:
        collection = self._nodes[(tenant_id, version)]
        return [collection[node_id] for node_id in node_ids if node_id in collection]

    async def list_nodes(
        self,
        tenant_id: str,
        version: str,
        kinds: set[str] | None = None,
        after_id: str | None = None,
        limit: int | None = None,
    ) -> list[KnowledgeNode]:
        nodes = sorted(self._nodes[(tenant_id, version)].values(), key=lambda node: node.id)
        selected = [
            node
            for node in nodes
            if (kinds is None or node.kind in kinds) and (after_id is None or node.id > after_id)
        ]
        return selected[:limit] if limit is not None else selected

    async def synthetic_evaluation_counts(
        self,
        tenant_id: str,
        version: str,
    ) -> tuple[int, int]:
        nodes = self._nodes[(tenant_id, version)].values()
        total = len(self._nodes[(tenant_id, version)])
        marked = sum(
            node.metadata.get("synthetic_evaluation_only") is True
            for node in nodes
        )
        return total, marked

    async def update_embeddings(
        self,
        tenant_id: str,
        version: str,
        embeddings: dict[str, list[float]],
        model_id: str,
        revision: str,
        dimension: int,
    ) -> None:
        if (tenant_id, version) in self._published:
            raise ValueError("published knowledge versions are immutable")
        nodes = self._nodes[(tenant_id, version)]
        for node_id, vector in embeddings.items():
            if node_id not in nodes:
                raise ValueError(f"embedding references an unknown node: {node_id}")
            if len(vector) != dimension:
                raise ValueError(f"embedding dimension mismatch for {node_id}")
            node = nodes[node_id]
            node.embedding = vector
            node.embedding_model = model_id
            node.embedding_revision = revision
            node.embedding_dimension = dimension
            self._embeddings[(tenant_id, version, node_id)] = vector

    async def copy_case_embeddings(
        self,
        tenant_id: str,
        source_version: str,
        target_version: str,
        model_id: str,
        revision: str,
        dimension: int,
    ) -> dict[str, int]:
        if (tenant_id, target_version) in self._published:
            raise ValueError("published knowledge versions are immutable")
        source_nodes = self._nodes[(tenant_id, source_version)]
        target_nodes = self._nodes[(tenant_id, target_version)]
        mismatched = [
            node_id
            for node_id, target in target_nodes.items()
            if target.kind == "case"
            and node_id in source_nodes
            and source_nodes[node_id].kind == "case"
            and (
                source_nodes[node_id].content_hash != target.content_hash
                or source_nodes[node_id].retrieval_document_hash
                != target.retrieval_document_hash
            )
        ]
        if mismatched:
            raise ValueError(f"case content hash mismatch for {len(mismatched)} nodes")
        copied = 0
        target_cases = 0
        for node_id, target in target_nodes.items():
            if target.kind != "case":
                continue
            target_cases += 1
            source = source_nodes.get(node_id)
            if (
                source is None
                or source.kind != "case"
                or source.embedding is None
                or source.embedding_model != model_id
                or source.embedding_revision != revision
                or source.embedding_dimension != dimension
                or len(source.embedding) != dimension
            ):
                continue
            target.embedding = list(source.embedding)
            target.embedding_model = model_id
            target.embedding_revision = revision
            target.embedding_dimension = dimension
            self._embeddings[(tenant_id, target_version, node_id)] = list(source.embedding)
            copied += 1
        return {
            "target_cases": target_cases,
            "copied": copied,
            "missing_or_incompatible": target_cases - copied,
            "hash_mismatches": 0,
        }

    async def stage_version(self, tenant_id: str, version: str, nodes: list[KnowledgeNode], edges: list[KnowledgeEdge]) -> None:
        if (tenant_id, version) in self._published:
            raise ValueError("published knowledge versions are immutable")
        if any(node.tenant_id != tenant_id or node.version != version for node in nodes):
            raise ValueError("all nodes must match the staged tenant and version")
        node_ids = {node.id for node in nodes}
        if len(node_ids) != len(nodes):
            raise ValueError("duplicate node id in knowledge version")
        for edge in edges:
            if edge.source_id not in node_ids or edge.target_id not in node_ids:
                raise ValueError(f"edge references an unknown node: {edge.source_id}->{edge.target_id}")
            if edge.source_id == edge.target_id:
                raise ValueError(f"self-loop is not allowed: {edge.source_id}")
        self._nodes[(tenant_id, version)] = {node.id: node for node in nodes}
        self._edges[(tenant_id, version)] = list(edges)
        for key in [key for key in self._embeddings if key[:2] == (tenant_id, version)]:
            del self._embeddings[key]

    async def publish_version(self, tenant_id: str, version: str) -> None:
        if not self._nodes[(tenant_id, version)]:
            raise ValueError("cannot publish an empty knowledge version")
        if any(
            bool(node.metadata.get("synthetic_evaluation_only"))
            for node in self._nodes[(tenant_id, version)].values()
        ):
            raise ValueError("synthetic evaluation knowledge versions cannot publish")
        if version.startswith("aihub98-") and not self._evaluations.get((tenant_id, version), {}).get("passed"):
            raise ValueError("AI Hub knowledge version cannot publish without a passing evaluation")
        self._published.add((tenant_id, version))

    async def is_published(self, tenant_id: str, version: str) -> bool:
        return (tenant_id, version) in self._published

    async def version_stats(self, tenant_id: str, version: str) -> KnowledgeVersionStats:
        nodes = list(self._nodes[(tenant_id, version)].values())
        counts: Counter[str] = Counter(node.source_type for node in nodes)
        status = "published" if (tenant_id, version) in self._published else ("staged" if nodes else "missing")
        return KnowledgeVersionStats(
            tenant_id=tenant_id,
            version=version,
            status=status,
            node_count=len(nodes),
            edge_count=len(self._edges[(tenant_id, version)]),
            vector_count=sum(1 for node in nodes if node.embedding is not None),
            searchable_node_count=sum(
                1
                for node in nodes
                if node.retrieval_eligible
                and node.kind in {"case", "exchange", "knowledge_concept", "policy", "exception", "check", "action", "escalation", "template", "prohibited_phrase", "chunk"}
            ),
            source_type_counts=dict(counts),
            quarantine_count=sum(int(node.metadata.get("quarantine_count", 0)) for node in nodes if node.kind == "domain"),
            evaluation=self._evaluations.get((tenant_id, version), {}),
        )

    async def record_evaluation(self, tenant_id: str, version: str, evaluation: dict) -> None:
        self._evaluations[(tenant_id, version)] = dict(evaluation)


def is_effective(node: KnowledgeNode, today: date) -> bool:
    return node.active and (node.effective_from is None or node.effective_from <= today) and (node.effective_to is None or node.effective_to >= today)
