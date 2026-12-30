from __future__ import annotations

import asyncio
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import httpx

from counsel_assist.rag.text import cosine, hashed_embedding, normalized_overlap


QWEN3_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN3_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
QWEN3_RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
QWEN3_EMBEDDING_DIMENSION = 1024
RETRIEVAL_INSTRUCTION = (
    "Given a Korean customer-center utterance, retrieve relevant company policies, "
    "validated actions, and similar 상담 exchanges."
)


class EmbeddingModel(ABC):
    model_id: str
    revision: str
    dimension: int

    @abstractmethod
    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class RerankerModel(ABC):
    model_id: str
    revision: str

    @abstractmethod
    async def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class DeterministicEmbeddingModel(EmbeddingModel):
    """Offline/test fallback with the same 1024-dimensional contract."""

    model_id = "deterministic-hash-embedding"
    revision = "v1"
    dimension = QWEN3_EMBEDDING_DIMENSION

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [hashed_embedding(text, self.dimension) for text in texts]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [hashed_embedding(text, self.dimension) for text in texts]


class DeterministicReranker(RerankerModel):
    model_id = "deterministic-overlap-reranker"
    revision = "v1"

    async def score(self, query: str, documents: Sequence[str]) -> list[float]:
        query_vector = hashed_embedding(query, QWEN3_EMBEDDING_DIMENSION)
        return [
            min(
                1.0,
                0.65 * normalized_overlap(query, document)
                + 0.35 * max(0.0, cosine(query_vector, hashed_embedding(document, QWEN3_EMBEDDING_DIMENSION))),
            )
            for document in documents
        ]


class Qwen3EmbeddingModel(EmbeddingModel):
    model_id = QWEN3_EMBEDDING_MODEL
    revision = QWEN3_EMBEDDING_REVISION
    dimension = QWEN3_EMBEDDING_DIMENSION

    def __init__(self, query_max_tokens: int = 512, document_max_tokens: int = 1024) -> None:
        self.query_max_tokens = query_max_tokens
        self.document_max_tokens = document_max_tokens
        self.device = os.getenv("QWEN_EMBEDDING_DEVICE", "cpu").strip().lower()
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("QWEN_EMBEDDING_DEVICE must be cpu or cuda")
        self.dtype = (
            os.getenv("QWEN_EMBEDDING_DTYPE", "bfloat16").strip().lower()
            if self.device == "cuda"
            else "float32"
        )
        if self.device == "cuda" and self.dtype != "bfloat16":
            raise ValueError("CUDA embedding currently requires bfloat16")
        self.revision = (
            f"{QWEN3_EMBEDDING_REVISION}+cuda-bfloat16-v1"
            if self.device == "cuda"
            else QWEN3_EMBEDDING_REVISION
        )
        self._tokenizer = None
        self._model = None
        self._load_lock = asyncio.Lock()

    async def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is not None:
                return
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("install the 'ml' extra to load Qwen3 embedding") from exc
            self._tokenizer, self._model = await asyncio.to_thread(
                self._load,
                AutoTokenizer,
                AutoModel,
            )

    def _load(self, tokenizer_class, model_class):
        tokenizer = tokenizer_class.from_pretrained(
            self.model_id,
            revision=QWEN3_EMBEDDING_REVISION,
            padding_side="left",
            trust_remote_code=False,
        )
        if self.device == "cuda":
            import torch

            model = model_class.from_pretrained(
                self.model_id,
                revision=QWEN3_EMBEDDING_REVISION,
                trust_remote_code=False,
                torch_dtype=torch.bfloat16,
            ).to("cuda").eval()
        else:
            model = model_class.from_pretrained(
                self.model_id,
                revision=QWEN3_EMBEDDING_REVISION,
                trust_remote_code=False,
                device_map="cpu",
            ).eval()
        return tokenizer, model

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        instructed = [f"Instruct: {RETRIEVAL_INSTRUCTION}\nQuery:{text}" for text in texts]
        return await self._embed(instructed, self.query_max_tokens)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(list(texts), self.document_max_tokens)

    async def _embed(self, texts: list[str], max_length: int) -> list[list[float]]:
        if not texts:
            return []
        await self._ensure_loaded()
        return await asyncio.to_thread(self._embed_sync, texts, max_length)

    def _embed_sync(self, texts: list[str], max_length: int) -> list[list[float]]:
        import torch
        import torch.nn.functional as functional

        batch = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        if self.device == "cuda":
            batch = {
                name: tensor.to("cuda")
                for name, tensor in batch.items()
            }
        with torch.inference_mode():
            output = self._model(**batch)
            mask = batch["attention_mask"]
            if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                vectors = output.last_hidden_state[:, -1]
            else:
                sequence_lengths = mask.sum(dim=1) - 1
                vectors = output.last_hidden_state[
                    torch.arange(mask.shape[0], device=output.last_hidden_state.device),
                    sequence_lengths,
                ]
            vectors = functional.normalize(vectors[:, : self.dimension], p=2, dim=1)
        return vectors.float().cpu().tolist()


class RemoteEmbeddingModel(EmbeddingModel):
    """Round-robin client for isolated CPU embedding workers with failover."""

    model_id = QWEN3_EMBEDDING_MODEL
    revision = QWEN3_EMBEDDING_REVISION
    dimension = QWEN3_EMBEDDING_DIMENSION

    def __init__(self, urls: Sequence[str], timeout_seconds: float = 15.0) -> None:
        self.urls = tuple(url.rstrip("/") for url in urls if url.strip())
        if not self.urls:
            raise ValueError("at least one embedding worker URL is required")
        self._client = httpx.AsyncClient(timeout=timeout_seconds)
        self.revision = os.getenv(
            "EMBEDDING_SERVICE_REVISION",
            QWEN3_EMBEDDING_REVISION,
        ).strip()
        allowed_revisions = {
            value.strip()
            for value in os.getenv(
                "EMBEDDING_SERVICE_ALLOWED_REVISIONS",
                self.revision,
            ).split(",")
            if value.strip()
        }
        if self.revision not in allowed_revisions:
            raise ValueError(
                "primary embedding revision must be allowed"
            )
        self.allowed_revisions = frozenset(allowed_revisions)
        self.routing = os.getenv(
            "EMBEDDING_SERVICE_ROUTING",
            "round_robin",
        ).strip().lower()
        if self.routing not in {"round_robin", "priority_failover"}:
            raise ValueError("invalid EMBEDDING_SERVICE_ROUTING")
        self.max_service_batch = max(
            1,
            int(os.getenv("EMBEDDING_SERVICE_MAX_BATCH", "32")),
        )
        self._next_worker = 0
        self._round_robin_lock = asyncio.Lock()

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed("query", texts)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed("document", texts)

    async def _embed(self, kind: str, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.routing == "priority_failover":
            start = 0
            worker_count = 1
        else:
            async with self._round_robin_lock:
                start = self._next_worker
                self._next_worker = (
                    self._next_worker + 1
                ) % len(self.urls)
            worker_count = min(len(self.urls), len(texts))
        shards: list[list[tuple[int, str]]] = [[] for _ in range(worker_count)]
        for index, value in enumerate(texts):
            shards[index % worker_count].append((index, value))

        async def request_shard(offset: int, shard: list[tuple[int, str]]):
            primary = (start + offset) % len(self.urls)
            vectors = await self._request_with_failover(
                kind,
                [text for _, text in shard],
                primary,
            )
            return [(index, vector) for (index, _), vector in zip(shard, vectors, strict=True)]

        chunked_shards = [
            (offset, shard[start_index : start_index + self.max_service_batch])
            for offset, shard in enumerate(shards)
            for start_index in range(
                0,
                len(shard),
                self.max_service_batch,
            )
        ]
        shard_results = await asyncio.gather(
            *(
                request_shard(offset, shard)
                for offset, shard in chunked_shards
            )
        )
        ordered: list[list[float] | None] = [None] * len(texts)
        for shard in shard_results:
            for index, vector in shard:
                ordered[index] = vector
        if any(vector is None for vector in ordered):
            raise RuntimeError("embedding worker response could not be reassembled")
        return [vector for vector in ordered if vector is not None]

    async def _request_with_failover(
        self,
        kind: str,
        texts: Sequence[str],
        primary: int,
    ) -> list[list[float]]:
        errors: list[str] = []
        for offset in range(len(self.urls)):
            url = self.urls[(primary + offset) % len(self.urls)]
            try:
                response = await self._client.post(
                    f"{url}/v1/embeddings/{kind}",
                    json={"texts": list(texts)},
                )
                response.raise_for_status()
                payload = response.json()
                if payload.get("revision") not in self.allowed_revisions:
                    raise ValueError(
                        "embedding worker revision does not match client"
                    )
                vectors = payload.get("vectors")
                if not isinstance(vectors, list) or len(vectors) != len(texts):
                    raise ValueError("embedding worker returned an invalid vector count")
                if any(not isinstance(vector, list) or len(vector) != self.dimension for vector in vectors):
                    raise ValueError("embedding worker returned an invalid dimension")
                return [[float(value) for value in vector] for vector in vectors]
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{url}:{type(exc).__name__}")
        raise RuntimeError(f"all embedding workers failed ({', '.join(errors)})")

    async def health(self) -> list[dict[str, object]]:
        async def check(url: str) -> dict[str, object]:
            try:
                response = await self._client.get(f"{url}/health")
                response.raise_for_status()
                return {"url": url, "healthy": True, **response.json()}
            except (httpx.HTTPError, ValueError) as exc:
                return {"url": url, "healthy": False, "error": type(exc).__name__}

        return await asyncio.gather(*(check(url) for url in self.urls))

    async def close(self) -> None:
        await self._client.aclose()


class Qwen3RerankerModel(RerankerModel):
    model_id = QWEN3_RERANKER_MODEL
    revision = QWEN3_RERANKER_REVISION
    prefix = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
        'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, max_tokens: int = 256) -> None:
        self.max_tokens = max_tokens
        self._tokenizer = None
        self._model = None
        self._load_lock = asyncio.Lock()
        self._tokenizer_lock = threading.Lock()
        self._inference_semaphore = asyncio.Semaphore(
            max(1, int(os.getenv("QWEN_RERANKER_CONCURRENCY", "2")))
        )

    async def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is not None:
                return
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("install the 'ml' extra to load Qwen3 reranker") from exc
            self._tokenizer, self._model = await asyncio.to_thread(
                self._load,
                AutoTokenizer,
                AutoModelForCausalLM,
            )

    def _load(self, tokenizer_class, model_class):
        tokenizer = tokenizer_class.from_pretrained(
            self.model_id,
            revision=self.revision,
            padding_side="left",
            trust_remote_code=False,
        )
        model = model_class.from_pretrained(
            self.model_id,
            revision=self.revision,
            trust_remote_code=False,
            device_map="cpu",
        ).eval()
        return tokenizer, model

    async def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return await self.score_pairs([query] * len(documents), documents)

    async def score_pairs(
        self,
        queries: Sequence[str],
        documents: Sequence[str],
    ) -> list[float]:
        if len(queries) != len(documents):
            raise ValueError("queries and documents must have the same length")
        if not documents:
            return []
        await self._ensure_loaded()
        async with self._inference_semaphore:
            return await asyncio.to_thread(
                self._score_pairs_sync,
                list(queries),
                list(documents),
            )

    def _score_pairs_sync(self, queries: list[str], documents: list[str]) -> list[float]:
        import torch

        pairs = [
            f"<Instruct>: {RETRIEVAL_INSTRUCTION}\n<Query>: {query}\n<Document>: {document}"
            for query, document in zip(queries, documents, strict=True)
        ]
        with self._tokenizer_lock:
            prefix_tokens = self._tokenizer.encode(self.prefix, add_special_tokens=False)
            suffix_tokens = self._tokenizer.encode(self.suffix, add_special_tokens=False)
            body_limit = max(32, self.max_tokens - len(prefix_tokens) - len(suffix_tokens))
            encoded = self._tokenizer(
                pairs,
                padding=False,
                truncation="longest_first",
                max_length=body_limit,
                return_attention_mask=False,
            )
            encoded["input_ids"] = [prefix_tokens + ids + suffix_tokens for ids in encoded["input_ids"]]
            batch = self._tokenizer.pad(encoded, padding=True, return_tensors="pt")
            true_id = self._tokenizer.convert_tokens_to_ids("yes")
            false_id = self._tokenizer.convert_tokens_to_ids("no")
        with torch.inference_mode():
            logits = self._model(**batch).logits[:, -1, :]
            yes_no = torch.stack([logits[:, false_id], logits[:, true_id]], dim=1)
            probabilities = torch.nn.functional.log_softmax(yes_no, dim=1)[:, 1].exp()
        return probabilities.float().cpu().tolist()


@dataclass
class _EmbeddingRequest:
    text: str
    is_query: bool
    future: asyncio.Future[list[float]]


class MicroBatchEmbeddingWorker:
    """Combines requests arriving within 5 ms, capped at 32 items."""

    def __init__(self, model: EmbeddingModel, window_ms: float = 5.0, max_batch: int = 32) -> None:
        self.model = model
        self.window_seconds = window_ms / 1000
        self.max_batch = max_batch
        self._queue: asyncio.Queue[_EmbeddingRequest] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def embed_query(self, text: str) -> list[float]:
        return await self._submit(text, True)

    async def embed_document(self, text: str) -> list[float]:
        return await self._submit(text, False)

    async def _submit(self, text: str, is_query: bool) -> list[float]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[float]] = loop.create_future()
        await self._queue.put(_EmbeddingRequest(text, is_query, future))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())
        return await future

    async def _drain(self) -> None:
        await asyncio.sleep(self.window_seconds)
        batch: list[_EmbeddingRequest] = []
        while len(batch) < self.max_batch and not self._queue.empty():
            batch.append(self._queue.get_nowait())
        try:
            for is_query in (True, False):
                group = [request for request in batch if request.is_query is is_query]
                if not group:
                    continue
                vectors = await (
                    self.model.embed_queries([request.text for request in group])
                    if is_query
                    else self.model.embed_documents([request.text for request in group])
                )
                for request, vector in zip(group, vectors, strict=True):
                    request.future.set_result(vector)
        except Exception as exc:
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(exc)
        if not self._queue.empty():
            self._task = asyncio.create_task(self._drain())


def build_retrieval_models(mode: str) -> tuple[EmbeddingModel, RerankerModel]:
    if mode.lower() == "qwen3":
        worker_urls = [
            item.strip()
            for item in os.getenv("EMBEDDING_SERVICE_URLS", "").split(",")
            if item.strip()
        ]
        embedding_model: EmbeddingModel = (
            RemoteEmbeddingModel(worker_urls) if worker_urls else Qwen3EmbeddingModel()
        )
        return embedding_model, Qwen3RerankerModel()
    if mode.lower() != "deterministic":
        raise ValueError(f"unknown retrieval model mode: {mode}")
    return DeterministicEmbeddingModel(), DeterministicReranker()
